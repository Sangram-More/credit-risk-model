"""Train the scorecard and LightGBM, calibrate both, choose the champion."""

import json

import joblib
import numpy as np
import optuna
import pandas as pd

from credit_risk import calibrate, evaluate, tracking
from credit_risk.config import CONFIG, path
from credit_risk.data import load_split
from credit_risk.features import get_X
from credit_risk.models import Booster, CreditModel, Scorecard
from credit_risk.monitor import build_reference


def tune_booster(fit, valid):
    """Try parameter sets and keep the one with the best AUC on later (valid) loans."""
    X_fit, y_fit = get_X(fit), fit["target"]
    X_valid, y_valid = get_X(valid), valid["target"]

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 1000, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True),
        }
        with tracking.run(f"trial {trial.number}", nested=True, stage="tuning"):
            booster = Booster(params, n_trees=1500).fit(X_fit, y_fit, valid=(X_valid, y_valid))
            valid_auc = evaluate.auc(y_valid, booster.predict(X_valid))
            tracking.log_params(params)
            tracking.log_metrics({"valid_auc": valid_auc, "n_trees": booster.n_trees})
        trial.set_user_attr("params", params)
        trial.set_user_attr("n_trees", int(booster.n_trees))
        return valid_auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=CONFIG["seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=CONFIG["n_trials"])
    print(f"Best validation AUC {study.best_value:.4f} with {study.best_trial.user_attrs}")
    return study.best_trial.user_attrs


def package(model, calib, lgd, train_end):
    """Calibrate a fitted model on loans it has not seen and set its grades and cutoff."""
    raw = model.predict(get_X(calib))
    calibrator, scores = calibrate.choose_calibrator(raw, calib["target"])
    pd_values = calibrator.predict(raw)
    cuts = calibrate.grade_cuts(pd_values)
    cutoff = float(np.quantile(pd_values, CONFIG["approval_rate"]))
    return CreditModel(model, calibrator, cuts, cutoff, lgd, train_end), scores


def evaluate_model(credit_model, df):
    pd_values = credit_model.pd(df)
    metrics = evaluate.all_metrics(df["target"], pd_values)
    metrics["at_cutoff"] = evaluate.cutoff_metrics(df["target"], pd_values, credit_model.cutoff)
    return metrics


def main():
    with tracking.run("train", stage="development"):
        train_and_choose()


def train_and_choose():
    fit, valid, calib, oot = [load_split(s) for s in ["fit", "valid", "calib", "oot"]]
    train = pd.concat([fit, valid])
    X_train, y_train = get_X(train), train["target"]
    lgd = calibrate.estimate_lgd(pd.concat([train, calib]))
    print(f"LGD estimated on the development window: {lgd:.3f}")
    tracking.log_params(
        {"seed": CONFIG["seed"], "n_trials": CONFIG["n_trials"], "lgd": round(lgd, 4)}
        | {f"window.{name}": months for name, months in CONFIG["windows"].items()}
    )

    best = tune_booster(fit, valid)
    tracking.log_params({f"lightgbm.{k}": v for k, v in best["params"].items()})
    tracking.log_params({"lightgbm.n_trees": best["n_trees"]})
    models = {
        "scorecard": Scorecard().fit(X_train, y_train),
        "lightgbm": Booster(best["params"], best["n_trees"]).fit(X_train, y_train),
    }

    path("models").mkdir(exist_ok=True)
    train_end = CONFIG["windows"]["calib"][1]
    packaged, results = {}, {}
    for name, model in models.items():
        packaged[name], calibration_brier = package(model, calib, lgd, train_end)
        results[name] = {
            "calibrator": type(packaged[name].calibrator).__name__,
            "calibration_brier": calibration_brier,
            # raw scores: neither model was fitted on the calib loans
            "calib_auc": evaluate.auc(calib["target"], model.predict(get_X(calib))),
            "oot": evaluate_model(packaged[name], oot),
        }
        joblib.dump(packaged[name], path("models") / f"{name}.joblib")
        tracking.log_metrics(results[name], f"{name}.")

    # The champion is chosen on calib, so the oot numbers stay an honest test.
    champion = max(results, key=lambda name: results[name]["calib_auc"])
    joblib.dump(packaged[champion], path("models") / "champion.joblib")
    reference = build_reference(packaged[champion], calib)
    (path("models") / "reference.json").write_text(json.dumps(reference, indent=2))

    scorecard = models["scorecard"]
    summary = {
        "champion": champion,
        "lgd": lgd,
        "lightgbm_params": best,
        "results": results,
        "scorecard_coefficients": dict(
            zip(scorecard.features, scorecard.lr.coef_[0].tolist(), strict=True)
        ),
    }
    (path("models") / "metrics.json").write_text(json.dumps(summary, indent=2))
    iv = scorecard.binning.summary()[["name", "n_bins", "iv"]]
    iv.sort_values("iv", ascending=False).to_csv(path("models") / "iv_table.csv", index=False)

    table = pd.DataFrame({name: r["oot"] for name, r in results.items()}).drop("at_cutoff")
    print(table.astype(float).round(4))
    print("Champion:", champion)

    tracking.log_tags(champion=champion)
    tracking.log_files(
        *[path("models") / f for f in ["metrics.json", "iv_table.csv", "reference.json"]]
    )
    version = tracking.log_credit_model(
        path("models") / "champion.joblib", oot, f"Champion: {champion}, trained up to {train_end}"
    )
    tracking.set_alias("champion", version)


if __name__ == "__main__":
    main()
