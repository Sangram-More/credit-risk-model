"""Make the figures, the fairness tables and the small dataset the app reads."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import roc_curve

from credit_risk import calibrate, evaluate
from credit_risk.config import CONFIG, ROOT, path
from credit_risk.data import load_split
from credit_risk.explain import explain, make_explainer

BLUE, ORANGE, GREY, RED = "#257de0", "#f47230", "#666666", "#dc3c3d"
NAMES = {"lightgbm": ("LightGBM", BLUE), "scorecard": ("Scorecard", ORANGE)}


def save(name):
    path("figures").mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path("figures") / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close("all")


def clean_axes(title, xlabel, ylabel):
    ax = plt.gca()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_models(oot):
    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    for key, (label, color) in NAMES.items():
        x, y, _ = roc_curve(oot["target"], oot[f"pd_{key}"])
        auc = evaluate.auc(oot["target"], oot[f"pd_{key}"])
        plt.plot(x, y, color=color, lw=2, label=f"{label} (AUC {auc:.3f})")
    clean_axes("ROC curve, 2015 loans", "Share of good loans flagged", "Share of defaults caught")
    plt.legend(frameon=False)
    save("roc")

    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 0.4], [0, 0.4], "--", color=GREY, lw=1)
    for key, (label, color) in NAMES.items():
        table = evaluate.calibration_table(oot["target"], oot[f"pd_{key}"])
        plt.plot(table["predicted"], table["observed"], "o-", color=color, lw=2, label=label)
    clean_axes("Calibration, 2015 loans", "Predicted PD", "Observed default rate")
    plt.legend(frameon=False)
    save("calibration")


def plot_grades(oot):
    rates = oot.groupby("grade")["target"].mean()
    plt.figure(figsize=(6, 4))
    bars = plt.bar(rates.index, rates * 100, color=BLUE, width=0.6)
    plt.bar_label(bars, fmt="%.1f%%", color=GREY)
    clean_axes("Observed default rate by grade, 2015 loans", "Grade", "Default rate (%)")
    save("grades")


def plot_approval(curve):
    plt.figure(figsize=(6, 4))
    plt.plot(curve["approval_rate"] * 100, curve["expected_loss"] / 1e6, color=BLUE, lw=2)
    clean_axes("What each approval rate costs, 2015 loans", "Approval rate (%)",
               "Expected loss ($ millions)")  # fmt: skip
    save("approval_vs_loss")


def plot_shap(model, oot):
    explanation = explain(make_explainer(model), oot.sample(3000, random_state=CONFIG["seed"]))
    # The beeswarm colours by value, so it needs numbers; categories are shown in grey.
    numeric = pd.DataFrame(explanation.data).apply(pd.to_numeric, errors="coerce")
    values = explanation.values
    shap.summary_plot(
        values, numeric.to_numpy(float), feature_names=explanation.feature_names,
        max_display=15, show=False,
    )  # fmt: skip
    save("shap_beeswarm")
    shap.plots.waterfall(explanation[0], max_display=10, show=False)
    save("shap_waterfall_example")


def plot_drift():
    reports = [json.loads(f.read_text()) for f in sorted(path("reports").glob("*.json"))]
    if not reports:
        return
    months = [r["month"] for r in reports]
    cfg = CONFIG["monitoring"]
    plt.figure(figsize=(8, 4))
    plt.plot(months, [r["score_psi"] for r in reports], color=BLUE, lw=2, label="Score PSI")
    worst = [max(r["feature_psi"].values()) for r in reports]
    plt.plot(months, worst, color=ORANGE, lw=2, label="Worst feature PSI")
    plt.axhline(cfg["psi_watch"], ls=":", color=GREY, lw=1)
    plt.axhline(cfg["psi_action"], ls="--", color=RED, lw=1)
    plt.text(0, cfg["psi_action"] + 0.005, "action", color=RED)
    plt.text(0, cfg["psi_watch"] + 0.005, "watch", color=GREY)
    ax = clean_axes("Drift by month", "", "PSI")
    ax.set_xticks(months[::3], months[::3], rotation=45)
    plt.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.8))
    save("drift")


def fairness_tables(oot):
    """Compare approval, default rate and calibration between segments."""
    df = oot.copy()
    bands = [0, 35_000, 50_000, 75_000, 100_000, float("inf")]
    labels = ["under 35k", "35-50k", "50-75k", "75-100k", "over 100k"]
    df["income_band"] = pd.cut(df["annual_inc"], bands, labels=labels, right=False)
    folder = ROOT / "docs" / "fairness"
    folder.mkdir(parents=True, exist_ok=True)
    for col in ["addr_state", "income_band", "zip_code"]:
        table = evaluate.metrics_by_segment(df, col)
        table.round(4).to_csv(folder / f"{col}.csv", index=False)


def main():
    oot = load_split("oot")
    models = {name: joblib.load(path("models") / f"{name}.joblib") for name in NAMES}
    for name, model in models.items():
        oot[f"pd_{name}"] = model.pd(oot)
    champion = joblib.load(path("models") / "champion.joblib")
    oot["pd"] = champion.pd(oot)
    oot["grade"] = champion.grade(oot["pd"])
    oot["approved"] = oot["pd"] < champion.cutoff

    plot_models(oot)
    plot_grades(oot)
    plot_approval(calibrate.approval_curve(oot, champion.lgd))
    plot_shap(models["lightgbm"], oot)
    plot_drift()
    fairness_tables(oot)

    # Small random sample for the app
    sample = oot.sample(30_000, random_state=CONFIG["seed"])
    sample.to_parquet(path("models") / "app_data.parquet", index=False)
    print(f"Figures saved to {path('figures')}")


if __name__ == "__main__":
    main()
