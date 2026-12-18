"""Train a challenger after a drift alert. A human decides whether to promote it.

python -m credit_risk.retrain --month 2018-12    train and compare
python -m credit_risk.retrain --promote          make the winning challenger the champion
"""

import argparse
import json
import shutil

import joblib
import pandas as pd

from credit_risk import calibrate, evaluate, tracking
from credit_risk.config import CONFIG, ROOT, path
from credit_risk.data import in_window
from credit_risk.features import get_X
from credit_risk.models import Booster
from credit_risk.monitor import build_reference, shift_month
from credit_risk.train import package

OUT = ROOT / "monitoring" / "retrain"
CALIB_MONTHS = 6


def retrain_windows(month):
    """Use only loans whose 36 months were over by `month`, so we never peek ahead."""
    cfg = CONFIG["retrain"]
    holdout_end = shift_month(month, -36)
    holdout_start = shift_month(holdout_end, -cfg["holdout_months"] + 1)
    train_end = shift_month(holdout_start, -1)
    calib_start = shift_month(train_end, -CALIB_MONTHS + 1)
    first_usable_month = CONFIG["windows"]["fit"][0]  # bureau data is missing before this
    train_start = max(shift_month(train_end, -cfg["train_months"] + 1), first_usable_month)
    return {
        "train": [train_start, shift_month(calib_start, -1)],
        "calib": [calib_start, train_end],
        "holdout": [holdout_start, holdout_end],
    }


def challenger_wins(champion, challenger):
    """Clearly better ranking, and probabilities that are at least as good."""
    better_auc = challenger["auc"] >= champion["auc"] + CONFIG["retrain"]["min_auc_gain"]
    return better_auc and challenger["brier"] <= champion["brier"]


def remove_challenger():
    """An old challenger must never be promoted by accident."""
    for name in ["challenger.joblib", "challenger_reference.json"]:
        (path("models") / name).unlink(missing_ok=True)
    tracking.remove_alias("challenger")


def save_note(month, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join([f"# Retrain {month}", "", *lines, ""])
    (OUT / f"{month}.md").write_text(text, encoding="utf-8")
    tracking.log_files(OUT / f"{month}.md")
    print(text)


def retrain(month):
    with tracking.run(f"retrain {month}", stage="retraining", alert_month=month):
        train_challenger(month)


def train_challenger(month):
    remove_challenger()
    champion = joblib.load(path("models") / "champion.joblib")
    windows = retrain_windows(month)
    tracking.log_params({f"window.{name}": months for name, months in windows.items()})
    if windows["holdout"][0] <= champion.train_end:
        tracking.log_tags(outcome="skipped")
        save_note(
            month,
            [
                "Skipped: no newly matured loans.",
                f"The holdout {windows['holdout']} would overlap the champion's training data "
                f"(up to {champion.train_end}), so the comparison would be unfair.",
            ],
        )
        return

    loans = pd.read_parquet(path("processed") / "features.parquet").dropna(subset=["target"])
    train, calib, holdout = [in_window(loans, windows[w]) for w in ["train", "calib", "holdout"]]

    # Same settings as the original LightGBM, newer data
    best = json.loads((path("models") / "metrics.json").read_text())["lightgbm_params"]
    model = Booster(best["params"], best["n_trees"]).fit(get_X(train), train["target"])
    lgd = calibrate.estimate_lgd(pd.concat([train, calib]))
    challenger, _ = package(model, calib, lgd, windows["calib"][1])

    old = evaluate.all_metrics(holdout["target"], champion.pd(holdout))
    new = evaluate.all_metrics(holdout["target"], challenger.pd(holdout))
    wins = challenger_wins(old, new)
    tracking.log_metrics({"champion": old, "challenger": new}, "holdout.")
    tracking.log_tags(outcome="challenger wins" if wins else "champion kept")

    lines = [f"- {name}: {first} to {last}" for name, (first, last) in windows.items()]
    lines += ["", "| Metric | Champion | Challenger |", "|---|---|---|"]
    lines += [f"| {m} | {old[m]:.4f} | {new[m]:.4f} |" for m in ["auc", "ks", "brier", "mean_pd"]]
    lines += [f"| actual default rate | {old['default_rate']:.4f} | {new['default_rate']:.4f} |"]
    lines += ["", f"**Challenger wins: {'yes' if wins else 'no'}**"]
    if wins:
        joblib.dump(challenger, path("models") / "challenger.joblib")
        reference = build_reference(challenger, calib)
        (path("models") / "challenger_reference.json").write_text(json.dumps(reference, indent=2))
        version = tracking.log_credit_model(
            path("models") / "challenger.joblib", holdout, f"Challenger after the {month} alert"
        )
        tracking.set_alias("challenger", version)
        lines += ["", "To approve it: `python -m credit_risk.retrain --promote`"]
    save_note(month, lines)


def promote():
    """Local stand-in for a human merging the pull request. Keeps the old champion."""
    folder = path("models")
    if not (folder / "challenger.joblib").exists():
        print("No winning challenger to promote.")
        return
    shutil.copy(folder / "champion.joblib", folder / "previous_champion.joblib")
    shutil.copy(folder / "reference.json", folder / "previous_reference.json")
    shutil.move(folder / "challenger.joblib", folder / "champion.joblib")
    shutil.move(folder / "challenger_reference.json", folder / "reference.json")
    print("Challenger promoted. The old model is saved as previous_champion.joblib.")
    version = tracking.promote_challenger()
    if version is not None:
        print(f"MLflow: alias 'champion' now points to version {version}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", help="month of the drift alert, e.g. 2018-12")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    if args.promote:
        promote()
    elif args.month:
        retrain(args.month)
    else:
        parser.error("use --month YYYY-MM or --promote")


if __name__ == "__main__":
    main()
