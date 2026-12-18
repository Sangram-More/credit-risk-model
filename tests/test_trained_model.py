"""Tests on the real data and trained models. Skipped until the pipeline has run."""

import joblib
import numpy as np
import pytest

from credit_risk import evaluate
from credit_risk.config import CONFIG, path
from credit_risk.data import load_split
from credit_risk.explain import explain, make_explainer, reason_codes
from credit_risk.features import FEATURES, MONOTONE, check_schema
from credit_risk.scoring import score_applicant

pytestmark = pytest.mark.skipif(
    not (path("processed") / "oot.parquet").exists(),
    reason="needs the processed data: run `python -m credit_risk.pipeline` first",
)


@pytest.fixture(scope="module")
def oot():
    return load_split("oot")


def load(name):
    return joblib.load(path("models") / f"{name}.joblib")


def test_schema(oot):
    check_schema(oot)
    assert set(oot["target"]) == {0, 1}


@pytest.mark.parametrize("name", ["scorecard", "lightgbm"])
def test_auc_floor(oot, name):
    assert evaluate.auc(oot["target"], load(name).pd(oot)) >= CONFIG["auc_floor"][name]


def test_default_rate_rises_with_grade(oot):
    champion = load("champion")
    rates = oot["target"].groupby(champion.grade(champion.pd(oot))).mean()
    assert list(rates.index) == CONFIG["grades"]["labels"]
    assert rates.is_monotonic_increasing


def test_scorecard_coefficients_are_negative():
    assert (load("scorecard").model.lr.coef_ < 0).all()


@pytest.mark.parametrize("feature", list(MONOTONE))
def test_monotonicity(oot, feature):
    """Move one feature and hold the rest: the PD may never go the wrong way."""
    champion = load("champion")
    rows = oot.sample(300, random_state=1)
    values = np.nanquantile(oot[feature], np.linspace(0, 1, 15))
    pds = np.array([champion.pd(rows.assign(**{feature: v})) for v in values])
    steps = np.diff(pds, axis=0) * MONOTONE[feature]
    assert steps.min() >= -1e-9


def test_declined_applicants_get_reasons(oot):
    champion = load("champion")
    rows = oot.sample(3000, random_state=1)
    declined = rows[champion.pd(rows) >= champion.cutoff]
    explanation = explain(make_explainer(champion), declined)
    for shap_row in explanation.values:
        codes = reason_codes(shap_row)
        assert 1 <= len(codes) <= 4


def test_score_applicant_matches_batch(oot):
    row = oot.iloc[[0]]
    result = score_applicant(row[FEATURES].iloc[0].to_dict())
    assert result["pd"] == pytest.approx(load("champion").pd(row)[0])
    assert result["grade"] in CONFIG["grades"]["labels"]


def test_score_applicant_needs_every_feature():
    with pytest.raises(ValueError, match="Missing features"):
        score_applicant({"loan_amnt": 1000, "annual_inc": 50_000, "revol_bal": 0})


def test_model_registry_round_trip(oot, tmp_path, monkeypatch):
    """A registered model loads back from MLflow, and promotion moves the aliases."""
    import mlflow

    from credit_risk import tracking

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("CREDIT_RISK_MLFLOW_ARTIFACTS", str(tmp_path / "artifacts"))
    monkeypatch.setenv("CREDIT_RISK_MLFLOW", "1")
    monkeypatch.setattr(tracking, "_ready", False)
    sample = oot.head(300)
    model_file = path("models") / "champion.joblib"
    with tracking.run("test"):
        first = tracking.log_credit_model(model_file, sample)
        second = tracking.log_credit_model(model_file, sample)
    tracking.set_alias("champion", first)
    tracking.set_alias("challenger", second)

    served = mlflow.pyfunc.load_model(f"models:/{tracking.MODEL_NAME}@champion")
    predicted = served.predict(tracking.model_input(sample))
    assert np.allclose(predicted, load("champion").pd(sample))

    assert tracking.promote_challenger() == second
    assert tracking.alias_version("champion") == second
    assert tracking.alias_version("previous_champion") == first
    assert tracking.alias_version("challenger") is None
    monkeypatch.setattr(tracking, "_ready", False)
