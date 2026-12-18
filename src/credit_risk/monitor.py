"""Drift checks: PSI on the score and features, plus early-default performance."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from credit_risk import evaluate
from credit_risk.config import CONFIG, ROOT, path
from credit_risk.features import CATEGORIES, FEATURES, get_X

STATE_FILE = ROOT / "monitoring" / "state.json"
ALERTS = ROOT / "monitoring" / "alerts"


def shares(values, edges):
    """Share of values in each bin, with missing values as their own last bin."""
    values = np.asarray(values, dtype=float)
    present = values[~np.isnan(values)]
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    counts = np.append(counts, np.isnan(values).sum())
    return counts / len(values)


def category_shares(values, categories):
    return np.array([(values == c).mean() for c in categories])


def psi(expected, actual):
    """Population Stability Index between two lists of bin shares.

    PSI = sum of (actual - expected) * ln(actual / expected)
    Empty bins get a tiny share so the log exists.
    """
    expected = np.clip(expected, 1e-4, None)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_reference(values):
    edges = np.unique(np.nanquantile(values, np.arange(0.1, 1.0, 0.1)))
    return {"edges": edges.tolist(), "shares": shares(values, edges).tolist()}


def build_reference(model, df):
    """Save what "normal" looks like: bin edges and shares for the score and features."""
    X, pd_values = get_X(df), model.pd(df)
    features = {}
    for f in FEATURES:
        if f in CATEGORIES:
            features[f] = {"shares": category_shares(X[f], CATEGORIES[f]).tolist()}
        else:
            features[f] = numeric_reference(X[f])
    return {
        "score": numeric_reference(pd_values),
        "features": features,
        "early_ks": evaluate.ks(df["early_default"], pd_values),
    }


def shift_month(month, n):
    return str(pd.Period(month, "M") + n)


def drift_status(value):
    cfg = CONFIG["monitoring"]
    if value > cfg["psi_action"]:
        return "action"
    return "watch" if value > cfg["psi_watch"] else "stable"


def run_monitoring(month, loans, model, reference):
    """Build one month's report. `loans` holds the features of every loan."""
    cfg = CONFIG["monitoring"]
    batch = loans[loans["issue_month"] == month]
    X, pd_values = get_X(batch), model.pd(batch)

    feature_psi, feature_shares = {}, {}
    for f, ref in reference["features"].items():
        if f in CATEGORIES:
            now = category_shares(X[f], CATEGORIES[f])
        else:
            now = shares(X[f], ref["edges"])
        feature_psi[f] = psi(ref["shares"], now)
        feature_shares[f] = [round(float(v), 6) for v in now]
    score_ref = reference["score"]
    score_psi = psi(score_ref["shares"], shares(pd_values, score_ref["edges"]))

    # Labels arrive late: this month we can finally judge loans issued a year ago.
    cohort_month = shift_month(month, -cfg["label_lag_months"])
    cohort = loans[loans["issue_month"] == cohort_month]
    cohort_pd = model.pd(cohort)
    early_ks = evaluate.ks(cohort["early_default"], cohort_pd)

    breaches = [f"PSI of {f} is {v:.3f}" for f, v in feature_psi.items() if v > cfg["psi_action"]]
    if score_psi > cfg["psi_action"]:
        breaches.insert(0, f"PSI of the score is {score_psi:.3f}")
    if reference["early_ks"] - early_ks > cfg["ks_drop"]:
        breaches.append(f"KS fell from {reference['early_ks']:.3f} to {early_ks:.3f}")

    return {
        "month": month,
        "model_train_end": model.train_end,
        "loans": int(len(batch)),
        "mean_pd": float(pd_values.mean()),
        "score_psi": score_psi,
        "score_status": drift_status(score_psi),
        "feature_psi": feature_psi,
        # This month's share of loans in each reference bin, so the app can draw the
        # distributions without the full loan data
        "feature_shares": feature_shares,
        "performance": {
            "cohort_month": cohort_month,
            "early_default_rate": float(cohort["early_default"].mean()),
            "early_ks": early_ks,
            "early_auc": evaluate.auc(cohort["early_default"], cohort_pd),
            "reference_early_ks": reference["early_ks"],
        },
        "breaches": breaches,
    }


def next_month():
    """Read the pointer. Returns None once the replay window is finished."""
    first, last = CONFIG["windows"]["replay"]
    month = first
    if STATE_FILE.exists():
        month = json.loads(STATE_FILE.read_text())["next_month"]
    return month if month <= last else None


def write_alert(report):
    """Local stand-in for opening a GitHub Issue."""
    ALERTS.mkdir(parents=True, exist_ok=True)
    lines = [f"# Drift alert: {report['month']}", ""]
    lines += [f"- {b}" for b in report["breaches"]]
    lines += ["", f"Next step: `python -m credit_risk.retrain --month {report['month']}`", ""]
    (ALERTS / f"{report['month']}.md").write_text("\n".join(lines), encoding="utf-8")


def run_months(n):
    """Check the next n months of replayed loans."""
    loans = pd.read_parquet(path("processed") / "features.parquet")
    model = joblib.load(path("models") / "champion.joblib")
    reference = json.loads((path("models") / "reference.json").read_text())
    path("reports").mkdir(parents=True, exist_ok=True)

    for _ in range(n):
        month = next_month()
        if month is None:
            print("Replay window finished.")
            return
        report = run_monitoring(month, loans, model, reference)
        (path("reports") / f"{month}.json").write_text(json.dumps(report, indent=2))
        if report["breaches"]:
            write_alert(report)
        STATE_FILE.write_text(json.dumps({"next_month": shift_month(month, 1)}))
        print(
            f"{month}: score PSI {report['score_psi']:.3f} ({report['score_status']}), "
            f"early KS {report['performance']['early_ks']:.3f}, breaches: {report['breaches']}"
        )


def main():
    parser = argparse.ArgumentParser(description="Check the next month(s) of replayed loans.")
    parser.add_argument("--months", type=int, default=1, help="how many months to move forward")
    run_months(parser.parse_args().months)


if __name__ == "__main__":
    main()
