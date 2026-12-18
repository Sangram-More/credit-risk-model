"""Calibration, grade bands, points score and expected loss."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import KFold

from credit_risk.config import CONFIG


def log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """Logistic regression on the model's log-odds: a smooth two-number correction."""

    def fit(self, p, y):
        self.model = LogisticRegression().fit(log_odds(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.model.predict_proba(log_odds(p).reshape(-1, 1))[:, 1]


class Isotonic:
    """A step function that only goes up: flexible, but creates tied PDs."""

    def fit(self, p, y):
        self.model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.model.predict(p)


def choose_calibrator(p, y):
    """Compare both on loans they did not see. Isotonic must win clearly (it adds ties)."""
    p, y = np.asarray(p), np.asarray(y)
    scores = {}
    for name, calibrator in {"platt": Platt, "isotonic": Isotonic}.items():
        out_of_fold = np.zeros(len(p))
        for a, b in KFold(5, shuffle=True, random_state=CONFIG["seed"]).split(p):
            out_of_fold[b] = calibrator().fit(p[a], y[a]).predict(p[b])
        scores[name] = float(brier_score_loss(y, out_of_fold))
    best = Isotonic if scores["isotonic"] < scores["platt"] - 1e-4 else Platt
    return best().fit(p, y), scores


def grade_cuts(pd_values):
    """PD cut points between grades, from the applicant shares in config.yaml."""
    return np.quantile(pd_values, CONFIG["grades"]["quantiles"])


def to_grade(pd_values, cuts):
    position = np.searchsorted(cuts, pd_values, side="right")
    return np.array(CONFIG["grades"]["labels"])[position]


def to_points(pd_values):
    """Points score: 600 points = 50 good loans per bad one; +20 points doubles the odds."""
    cfg = CONFIG["points"]
    factor = cfg["pdo"] / np.log(2)
    offset = cfg["base_score"] - factor * np.log(cfg["base_odds"])
    good_bad_odds = -log_odds(pd_values)  # ln((1 - PD) / PD)
    return np.round(offset + factor * good_bad_odds).astype(int)


def estimate_lgd(loans):
    """Share of the loan lost on default, net of repaid principal and recoveries.

    This uses post-issue columns. That is fine here: LGD is one portfolio number,
    not a model feature.
    """
    bad = loans[loans["target"] == 1]
    recovered = bad["total_rec_prncp"] + bad["recoveries"] - bad["collection_recovery_fee"]
    return float(1 - recovered.sum() / bad["loan_amnt"].sum())


def expected_loss(pd_values, lgd, loan_amnt):
    """EL = PD x LGD x EAD. EAD is the full loan amount (LGD is measured the same way)."""
    return pd_values * lgd * loan_amnt


def approval_curve(df, lgd):
    """For each approval rate: the PD cutoff, expected loss and actual default rate.

    df needs pd, loan_amnt and target.
    """
    df = df.sort_values("pd")
    el = expected_loss(df["pd"], lgd, df["loan_amnt"]).cumsum().to_numpy()
    amount = df["loan_amnt"].cumsum().to_numpy()
    bad = df["target"].cumsum().to_numpy()
    rows = []
    for rate in np.arange(0.05, 1.001, 0.05):
        n = max(int(round(rate * len(df))), 1)
        rows.append(
            {
                "approval_rate": round(float(rate), 2),
                "pd_cutoff": float(df["pd"].iloc[n - 1]),
                "expected_loss": float(el[n - 1]),
                "el_rate": float(el[n - 1] / amount[n - 1]),
                "actual_default_rate": float(bad[n - 1] / n),
            }
        )
    return pd.DataFrame(rows)
