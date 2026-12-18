"""Metrics credit teams use. y = 1 means default, p = predicted PD."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def auc(y, p):
    """Chance that a random defaulter gets a higher PD than a random good loan."""
    return float(roc_auc_score(y, p))


def gini(y, p):
    return 2 * auc(y, p) - 1


def ks(y, p):
    """Biggest gap between the cumulative score curves of bad and good loans."""
    table = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    counts = table.groupby("p")["y"].agg(bad="sum", total="count")  # sorted by score
    good = counts["total"] - counts["bad"]
    cum_bad = counts["bad"].cumsum() / counts["bad"].sum()
    cum_good = good.cumsum() / good.sum()
    return float((cum_bad - cum_good).abs().max())


def calibration_table(y, p, bins=10):
    """Predicted vs. observed default rate in equal-sized groups."""
    table = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    table["bin"] = pd.qcut(table["p"], bins, labels=False, duplicates="drop")
    return table.groupby("bin").agg(
        predicted=("p", "mean"), observed=("y", "mean"), loans=("y", "size")
    )


def cutoff_metrics(y, p, cutoff):
    """Treat PD >= cutoff as a decline, then ask how good those declines were."""
    y = np.asarray(y)
    declined = np.asarray(p) >= cutoff
    caught = (declined & (y == 1)).sum()
    return {
        "cutoff": float(cutoff),
        "approval_rate": float(1 - declined.mean()),
        "precision": float(caught / max(declined.sum(), 1)),
        "recall": float(caught / max((y == 1).sum(), 1)),
        "approved_default_rate": float(y[~declined].mean()) if (~declined).any() else None,
    }


def all_metrics(y, p):
    return {
        "loans": int(len(y)),
        "default_rate": float(np.mean(y)),
        "mean_pd": float(np.mean(p)),
        "auc": auc(y, p),
        "gini": gini(y, p),
        "ks": ks(y, p),
        "brier": float(brier_score_loss(y, p)),
    }


def metrics_by_segment(df, col, min_loans=500):
    """Compare segments. df needs target, pd and approved columns."""
    rows = []
    for segment, part in df.groupby(col, observed=True):
        if len(part) < min_loans or part["target"].nunique() < 2:
            continue
        rows.append(
            {
                col: segment,
                "loans": len(part),
                "approval_rate": part["approved"].mean(),
                "default_rate": part["target"].mean(),
                "mean_pd": part["pd"].mean(),
                "pd_minus_actual": part["pd"].mean() - part["target"].mean(),
                "auc": auc(part["target"], part["pd"]),
            }
        )
    return pd.DataFrame(rows)
