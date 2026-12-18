"""One function to score one applicant. Used by the app; easy to turn into an API."""

from functools import lru_cache

import joblib
import pandas as pd

from credit_risk.calibrate import expected_loss, to_points
from credit_risk.config import path
from credit_risk.explain import explain, make_explainer, reason_codes
from credit_risk.features import FEATURES, add_ratios


@lru_cache(maxsize=1)
def load_champion():
    return joblib.load(path("models") / "champion.joblib")


@lru_cache(maxsize=1)
def load_explainer():
    return make_explainer(load_champion())


def score_applicant(row):
    """row: dict of features. The two ratio features are computed here."""
    model = load_champion()
    df = add_ratios(pd.DataFrame([row]))
    missing = [f for f in FEATURES if f not in df]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    pd_value = float(model.pd(df)[0])
    explanation = explain(load_explainer(), df)[0]
    return {
        "pd": pd_value,
        "grade": str(model.grade([pd_value])[0]),
        "points": int(to_points([pd_value])[0]),
        "decision": "Approve" if pd_value < model.cutoff else "Decline",
        "expected_loss": float(expected_loss(pd_value, model.lgd, row["loan_amnt"])),
        "reasons": reason_codes(explanation.values),
        "explanation": explanation,
    }
