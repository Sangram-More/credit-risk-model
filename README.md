# Credit Risk Model

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-risk-sangram.streamlit.app/) [![CI](https://github.com/Sangram-More/credit-risk-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Sangram-More/credit-risk-model/actions/workflows/ci.yml)

Estimates the probability that a LendingClub applicant will default (PD), and covers the full
model lifecycle: calibration, grades, reason codes, a demo app, drift monitoring and
human-approved retraining.

## Results (2015 loans, never used for training)

| | Scorecard (WoE + logistic) | LightGBM (champion) |
|---|---|---|
| AUC | 0.670 | **0.686** |
| Gini | 0.340 | **0.372** |
| KS | 0.247 | **0.272** |
| Brier (lower is better) | 0.1210 | **0.1198** |
| Mean PD vs. actual 14.9% | 13.7% | 14.0% |

Published LendingClub results are often higher because they use `int_rate`, `grade` or
post-issue columns. This model uses none of them (see [docs/decisions.md](docs/decisions.md)).

![Default rate by grade](docs/figures/grades.png)
![Drift by month](docs/figures/drift.png)

## Try it

**Live demo: [credit-risk-sangram.streamlit.app](https://credit-risk-sangram.streamlit.app/)** (free hosting: if it has been idle, click "wake up" and wait about 30 seconds)

Or run the app on your own machine. The trained models and monitoring reports are in the repo,
so no data download is needed for this:

```
git clone https://github.com/Sangram-More/credit-risk-model.git
cd credit-risk-model
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt -e .
streamlit run app/streamlit_app.py
```

## Reproduce it from the raw data

Python 3.11. Every number in this README can be rebuilt from the original LendingClub data.

1. Download `accepted_2007_to_2018Q4.csv.gz` from the Kaggle dataset
   [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
   (free Kaggle account needed, about 375 MB compressed). Unzip it to
   `data/accepted_2007_to_2018Q4.csv` (about 1.7 GB).
2. Run the steps below. Seeds are fixed in `config.yaml`, so you get the same models and results.

```
python -m credit_risk.pipeline                      # rebuild everything (about 10 minutes)
pytest                                              # tests (CI runs those that need no data)
streamlit run app/streamlit_app.py                  # the demo app
python -m credit_risk.monitor --months 1            # check one more month
python -m credit_risk.retrain --month 2018-12       # train a challenger after an alert
python -m credit_risk.retrain --promote             # approve the winner (your decision)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs and the model registry
```

The pipeline replays all 36 months. To watch monitoring one month at a time, delete
`monitoring/state.json`. After a promotion, rerun `python -m credit_risk.report` and restart the app.

What is in git and what is not:

| In the repo | Rebuilt by the pipeline, not in the repo |
|---|---|
| Code, tests, config, docs and figures | `data/` (raw CSV and processed parquet files) |
| `models/`: trained models, metrics, drift reference (about 9 MB) | `mlflow.db`, `mlruns/` (MLflow tracking store) |
| `monitoring/`: the 36 monthly reports, alerts and retraining notes | |

### Experiment tracking and model registry (MLflow)

Training, every Optuna trial and every retraining run are logged to MLflow (`mlflow.db` and
`mlruns/`, both local). Each trained model is registered as a version of `credit-risk-pd`, and
aliases mark its role:

| Alias | Set by | Meaning |
|---|---|---|
| `champion` | `train.py` | the model in production |
| `challenger` | `retrain.py`, only if it wins | waiting for human approval |
| `previous_champion` | `retrain --promote` | kept for a rollback |

Any version loads with `mlflow.pyfunc.load_model("models:/credit-risk-pd@champion")`: give it
the applicant features, get back calibrated PDs. To log models you trained before MLflow was
added, without retraining: `python -m credit_risk.tracking --backfill`. Set `CREDIT_RISK_MLFLOW=0`
to turn tracking off.

## How it fits together

```
CSV -> data.py -> features.py -> train.py -> calibrate.py -> champion.joblib
                                    |                          |         |
                       evaluate.py, MLflow              scoring.py   monitor.py -> report + alert
                                                        explain.py       |
                                                            |        retrain.py -> human promotes
                                                      Streamlit app
```

Suggested reading order:

| File | What it does |
|---|---|
| `config.yaml` | every constant |
| `src/credit_risk/data.py` | reads the CSV, defines the target, splits by time |
| `src/credit_risk/features.py` | features, leakage list, monotone directions, data checks |
| `src/credit_risk/evaluate.py` | AUC, Gini, KS, Brier, segments |
| `src/credit_risk/models.py` | the scorecard and LightGBM |
| `src/credit_risk/calibrate.py` | calibration, grades, points, expected loss |
| `src/credit_risk/train.py` | tunes, trains and picks the champion |
| `src/credit_risk/explain.py`, `scoring.py` | reason codes; score one applicant |
| `src/credit_risk/monitor.py`, `retrain.py` | drift checks; challenger vs. champion |
| `src/credit_risk/tracking.py` | MLflow runs, model registry and aliases |
| `src/credit_risk/report.py`, `pipeline.py` | figures and fairness tables; run everything |

More: [model card](docs/model_card.md), [business memo](docs/memo.md), [decisions](docs/decisions.md).

## Angles

- **Scorecards:** WoE binning, points-to-double-odds scaling, KS and Gini.
- **Model risk management:** the model card, challenger process, thresholds and human approval
  follow the ideas in the Fed's SR 11-7.
- **Fintech:** one `score_applicant()` function that returns PD, grade, points and reasons.
- **Lending:** approval rate vs. expected loss, and default rates by grade.
- **Lead scoring:** PD to grade bands is the same pattern as turning lead scores into tiers.
