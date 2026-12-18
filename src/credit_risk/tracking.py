"""MLflow experiment tracking and model registry.

Every training, tuning trial and retraining run is logged as an MLflow run. Models are
registered as versions of one registered model, and aliases say which version does what:

    champion           the model in production
    challenger         a retrained model waiting for human approval
    previous_champion  the model the last promotion replaced (for a rollback)

See the runs:          mlflow ui --backend-store-uri sqlite:///mlflow.db
Log existing models:   python -m credit_risk.tracking --backfill
Load the champion:     mlflow.pyfunc.load_model("models:/credit-risk-pd@champion")
"""

import argparse
import contextlib
import json
import os
import warnings
from importlib.metadata import version as package_version
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from credit_risk.config import CONFIG, ROOT, path
from credit_risk.features import CATEGORIES, FEATURES

SETTINGS = CONFIG["mlflow"]
MODEL_NAME = SETTINGS["registered_model"]
# Packages the logged model needs. Listed by hand: inferring them means loading the model.
REQUIREMENTS = ["joblib", "lightgbm", "numpy", "optbinning", "pandas", "pyarrow", "scikit-learn"]

_ready = False
# PDModel takes a DataFrame and is checked against the logged signature instead
warnings.filterwarnings("ignore", message=".*type hints to the `predict` method")


def enabled():
    """Tracking is on unless config.yaml or CREDIT_RISK_MLFLOW=0 turns it off."""
    return SETTINGS["enabled"] and os.environ.get("CREDIT_RISK_MLFLOW", "1") != "0"


def setup():
    """Point MLflow at the project's SQLite store and experiment (once per process)."""
    global _ready
    if _ready or not enabled():
        return
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    uri = (
        os.environ.get("MLFLOW_TRACKING_URI")
        or "sqlite:///" + (ROOT / SETTINGS["tracking_uri"]).as_posix()
    )
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(SETTINGS["experiment"]) is None:
        artifacts = Path(
            os.environ.get("CREDIT_RISK_MLFLOW_ARTIFACTS", ROOT / SETTINGS["artifacts"])
        )
        mlflow.create_experiment(SETTINGS["experiment"], artifact_location=artifacts.as_uri())
    mlflow.set_experiment(SETTINGS["experiment"])
    _ready = True


@contextlib.contextmanager
def run(name, nested=False, **tags):
    """An MLflow run, or nothing at all when tracking is off."""
    if not enabled():
        yield None
        return
    setup()
    with mlflow.start_run(run_name=name, nested=nested, tags=tags) as active:
        yield active


def _active():
    return enabled() and mlflow.active_run() is not None


def flat(values, prefix=""):
    """{"oot": {"auc": 0.7}} -> {"oot.auc": 0.7}, keeping numbers only."""
    out = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out |= flat(value, name + ".")
        elif isinstance(value, int | float) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def log_params(params):
    if _active():
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})


def log_metrics(metrics, prefix=""):
    if _active():
        mlflow.log_metrics(flat(metrics, prefix))


def log_tags(**tags):
    if _active():
        mlflow.set_tags(tags)


def log_files(*files):
    if _active():
        for file in files:
            if Path(file).exists():
                mlflow.log_artifact(str(file))


def log_dict(values, file_name):
    if _active():
        mlflow.log_dict(values, file_name)


class PDModel(mlflow.pyfunc.PythonModel):
    """Serves a CreditModel: a table of applicant features in, calibrated PD out."""

    def load_context(self, context):
        self.credit_model = joblib.load(context.artifacts["credit_model"])

    def predict(self, context, model_input, params=None):
        return pd.Series(self.credit_model.pd(model_input), name="pd")


def model_input(df):
    """The features as MLflow can describe them (categories become plain text)."""
    X = df[FEATURES].copy()
    for column in CATEGORIES:
        X[column] = X[column].astype("string").astype(object)
    return X


def log_credit_model(model_file, sample, description=""):
    """Log a saved CreditModel in the active run and register it. Returns the version."""
    if not _active():
        return None
    credit_model = joblib.load(model_file)
    example = model_input(sample.head(200))
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=PDModel(),
        artifacts={"credit_model": str(model_file)},
        code_paths=[str(ROOT / "src" / "credit_risk")],
        signature=infer_signature(example, credit_model.pd(example)),
        input_example=example.head(5),
        pip_requirements=[f"{p}=={package_version(p)}" for p in REQUIREMENTS],
        registered_model_name=MODEL_NAME,
    )
    version = info.registered_model_version
    client = MlflowClient()
    if description:
        client.update_model_version(MODEL_NAME, version, description=description)
    client.set_model_version_tag(MODEL_NAME, version, "train_end", credit_model.train_end)
    return version


def alias_version(alias):
    """The registered version behind an alias, or None."""
    if not enabled():
        return None
    setup()
    try:
        return MlflowClient().get_model_version_by_alias(MODEL_NAME, alias).version
    except MlflowException:
        return None


def set_alias(alias, version):
    if enabled() and version is not None:
        setup()
        MlflowClient().set_registered_model_alias(MODEL_NAME, alias, version)


def remove_alias(alias):
    if alias_version(alias) is not None:
        MlflowClient().delete_registered_model_alias(MODEL_NAME, alias)


def promote_challenger():
    """Move the aliases the way retrain --promote moves the files. Returns the new champion."""
    challenger = alias_version("challenger")
    if challenger is None:
        return None
    set_alias("previous_champion", alias_version("champion"))
    set_alias("champion", challenger)
    remove_alias("challenger")
    return challenger


def backfill():
    """Log the models already in models/ so the registry matches them without retraining."""
    from credit_risk.data import load_split

    summary = json.loads((path("models") / "metrics.json").read_text())
    sample = load_split("oot").sample(1000, random_state=CONFIG["seed"])
    with run("train (backfill)", source="backfill"):
        log_params({"seed": CONFIG["seed"], "n_trials": CONFIG["n_trials"], "lgd": summary["lgd"]})
        log_params({f"window.{k}": v for k, v in CONFIG["windows"].items()})
        log_params({f"lightgbm.{k}": v for k, v in summary["lightgbm_params"]["params"].items()})
        for name, result in summary["results"].items():
            log_metrics(result, f"{name}.")
        log_tags(champion=summary["champion"])
        log_files(*[path("models") / f for f in ["metrics.json", "iv_table.csv", "reference.json"]])
        champion = log_credit_model(
            path("models") / "champion.joblib", sample, f"Champion: {summary['champion']}"
        )
    set_alias("champion", champion)
    print(f"Registered the champion as {MODEL_NAME} version {champion}")

    if (path("models") / "challenger.joblib").exists():
        with run("retrain (backfill)", source="backfill"):
            challenger = log_credit_model(
                path("models") / "challenger.joblib", sample, "Challenger waiting for approval"
            )
            notes = sorted((ROOT / "monitoring" / "retrain").glob("20*.md"))
            log_files(*notes[-1:])
        set_alias("challenger", challenger)
        print(f"Registered the challenger as version {challenger}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backfill", action="store_true", help="log the models in models/")
    args = parser.parse_args()
    if args.backfill:
        backfill()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
