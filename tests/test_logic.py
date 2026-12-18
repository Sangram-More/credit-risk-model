"""Tests that need no data files, so they run anywhere (including CI)."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import calibrate, evaluate, features, monitor, retrain
from credit_risk.config import CONFIG
from credit_risk.data import APPLICATION_COLS, make_target, time_split
from credit_risk.explain import REASONS, reason_codes


def test_ks_known_answers():
    y = [0, 0, 1, 1]
    assert evaluate.ks(y, [0.1, 0.2, 0.8, 0.9]) == 1
    assert evaluate.ks(y, [0.5, 0.5, 0.5, 0.5]) == 0
    # good scores 1,3 and bad scores 2,4: the largest gap is 0.5
    assert evaluate.ks([0, 1, 0, 1], [1, 2, 3, 4]) == pytest.approx(0.5)


def test_gini_from_auc():
    assert evaluate.gini([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1
    assert evaluate.gini([0, 1], [0.5, 0.5]) == 0


def test_cutoff_metrics():
    m = evaluate.cutoff_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], cutoff=0.5)
    assert m["approval_rate"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["approved_default_rate"] == 0.5


def test_no_leakage_column_is_a_feature():
    assert not set(features.LEAKAGE_COLS) & set(features.FEATURES)
    assert not set(features.LEAKAGE_COLS) & set(APPLICATION_COLS)
    assert set(features.MONOTONE) <= set(features.NUMERIC_FEATURES)


def test_target_definition():
    loans = pd.DataFrame(
        {
            "loan_status": ["Fully Paid", "Charged Off", "Charged Off", "Current"],
            "issue_d": pd.to_datetime(["2015-01-01"] * 4),
            "last_pymnt_d": pd.to_datetime(["2018-01-01", None, "2017-01-01", "2016-01-01"]),
        }
    )
    out = make_target(loans)
    assert out["target"].tolist()[:3] == [0, 1, 1]
    assert np.isnan(out["target"][3])
    assert out["early_default"].tolist() == [0, 1, 0, 0]  # never paid = early default


def test_time_splits_do_not_overlap():
    months = pd.period_range("2012-01", "2018-12", freq="M").astype(str)
    splits = time_split(pd.DataFrame({"issue_month": months, "target": 0.0}))
    used = [set(s["issue_month"]) for s in splits.values()]
    assert sum(len(u) for u in used) == len(set.union(*used))
    order = ["fit", "valid", "calib", "oot", "replay"]
    ends = [splits[s]["issue_month"].max() for s in order]
    assert ends == sorted(ends)


def test_points():
    # 50:1 odds -> 600 points; doubling the odds adds 20
    assert calibrate.to_points(np.array([1 / 51]))[0] == 600
    assert calibrate.to_points(np.array([1 / 101]))[0] == 620


def test_grades():
    cuts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert calibrate.to_grade([0.05, 0.1, 0.99], cuts).tolist() == ["A", "B", "G"]


def test_expected_loss():
    assert calibrate.expected_loss(0.1, 0.5, 1000) == pytest.approx(50)


def test_calibration_repairs_bias():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.02, 0.4, 20_000)
    y = (rng.uniform(size=true.size) < true).astype(int)
    calibrator, _ = calibrate.choose_calibrator(true / 2, y)
    assert calibrator.predict(true / 2).mean() == pytest.approx(y.mean(), abs=0.005)


def test_psi():
    same = np.array([0.25, 0.25, 0.5])
    assert monitor.psi(same, same) == 0
    assert monitor.psi(same, np.array([0.8, 0.2, 0.0])) > CONFIG["monitoring"]["psi_action"]
    # hand calculation: (0.6-0.5)ln(0.6/0.5) + (0.4-0.5)ln(0.4/0.5)
    assert monitor.psi(np.array([0.5, 0.5]), np.array([0.6, 0.4])) == pytest.approx(
        0.0405, abs=1e-4
    )


def test_shares_count_missing_values():
    assert monitor.shares([1, 5, np.nan, 9], [3, 7]).tolist() == [0.25, 0.25, 0.25, 0.25]


def test_drift_status():
    assert [monitor.drift_status(v) for v in [0.05, 0.2, 0.3]] == ["stable", "watch", "action"]


def test_retrain_never_uses_immature_loans():
    windows = retrain.retrain_windows("2018-12")
    assert windows["holdout"] == ["2015-10", "2015-12"]  # 36 months before
    assert windows["train"][1] < windows["calib"][0]
    assert windows["calib"][1] < windows["holdout"][0]


def test_challenger_rule():
    champion = {"auc": 0.68, "brier": 0.12}
    assert retrain.challenger_wins(champion, {"auc": 0.69, "brier": 0.119})
    assert not retrain.challenger_wins(champion, {"auc": 0.6805, "brier": 0.119})
    assert not retrain.challenger_wins(champion, {"auc": 0.69, "brier": 0.121})


def test_reason_codes_only_raise_risk():
    assert set(REASONS) == set(features.FEATURES)
    values = np.linspace(-1, 1, len(features.FEATURES))
    codes = reason_codes(values, top=4)
    assert len(codes) == 4
    assert all(c["impact"] > 0 for c in codes)
    assert codes[0]["impact"] == 1
    assert reason_codes(-np.ones(len(features.FEATURES))) == []


def test_unknown_category_becomes_other():
    df = pd.DataFrame({"home_ownership": ["ANY", "RENT"], "purpose": ["wedding", "car"]})
    out = features.set_categories(df)
    assert out["home_ownership"].tolist() == ["OTHER", "RENT"]
    assert out["purpose"].tolist() == ["other", "car"]


def test_flat_keeps_numbers_only():
    from credit_risk.tracking import flat

    nested = {"oot": {"auc": 0.7, "at_cutoff": {"approval_rate": 0.7}}, "name": "x", "ok": True}
    assert flat(nested, "lightgbm.") == {
        "lightgbm.oot.auc": 0.7,
        "lightgbm.oot.at_cutoff.approval_rate": 0.7,
    }
