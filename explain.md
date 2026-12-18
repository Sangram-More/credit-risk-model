# How the project works, end to end

This file follows one complete run of the project. It starts with the raw LendingClub CSV and
ends with a human deciding whether to promote a retrained model. For each stage it gives the
command, the code, what goes in, what comes out, and the numbers from the current run.

```
 raw CSV (1.7 GB)
     │  1. data.py ─ filter, label, split by time
     ▼
 data/processed/{fit,valid,calib,oot,replay}.parquet
     │  2. features.py ─ features, leakage list, schema check
     │  3. train.py + models.py ─ scorecard and LightGBM (Optuna)
     │  4. calibrate.py ─ PD calibration, grades, cutoff, points, LGD
     ▼
 models/champion.joblib  +  models/reference.json  +  models/metrics.json
     │
     ├── 5. scoring.py + explain.py ─ score_applicant(): PD, grade, points, decision, reasons
     │        └── app/ (Streamlit): score, portfolio, model comparison, monitoring
     │
     ├── 6. report.py ─ figures, fairness tables, app sample
     │
     └── 7. monitor.py ─ replay 2016-2018 month by month: PSI + delayed KS
              │  breach?
              ▼
          monitoring/alerts/YYYY-MM.md
              │  8. retrain.py --month ─ challenger on newly matured loans
              ▼
          monitoring/retrain/YYYY-MM.md  ──  human runs  retrain.py --promote
```

One command runs stages 1 to 7 (about 10 minutes):

```
python -m credit_risk.pipeline
```

`pipeline.py` calls `data.main()`, then `train.main()`, then deletes any old challenger, clears
the old monitoring reports and replays all 36 months, and finally calls `report.main()`.
Every constant (time windows, thresholds, grade shares, points scale) comes from `config.yaml`
through `src/credit_risk/config.py`.

---

## Stage 0: Setup

| | |
|---|---|
| Files | `pyproject.toml`, `requirements.txt`, `.pre-commit-config.yaml`, `config.yaml` |
| Command | `pip install -r requirements.txt -e .` |

The package lives in `src/credit_risk/` (src layout, editable install). Ruff and pytest are
configured in `pyproject.toml`. The pre-commit hooks run ruff, ruff-format and end-of-file fixes.

---

## Stage 1: Load, label and split the data (`data.py`)

**Input:** `data/accepted_2007_to_2018Q4.csv` (Kaggle `wordsforthewise/lending-club`).
The rejected-loans CSV is in `data/` but is not used.

1. **`prepare_raw()`** reads the CSV in 200k-row chunks. It keeps only three groups of columns:
   - `APPLICATION_COLS`: known at application time; these become features.
   - `META_COLS`: id, dates, status, state, zip; used for filters and fairness, never as features.
   - `OUTCOME_COLS`: last payment date, repaid principal, recoveries; used only for labels and LGD.

   It keeps **36-month, individual** loans only, parses dates, and saves
   `data/processed/loans.parquet` (1,539,983 loans). Later runs reuse this file and skip the CSV.

2. **`make_target()`** adds two labels:
   - `target`: `Charged Off`/`Default` = 1, `Fully Paid` = 0, anything else (Current, Late…) = missing.
   - `early_default`: defaulted **and** the last payment came within 6 months of issue. This label
     is known about a year after issue, so monitoring can use it long before loans mature.

3. **`time_split()`** splits by issue month (windows in `config.yaml`):

   | Split | Months | Loans | Default rate | Used for |
   |---|---|---|---|---|
   | fit | 2012-10 to 2013-12 | 115,603 | 12.4% | fitting the models |
   | valid | 2014-01 to 2014-06 | 71,955 | 13.2% | Optuna tuning, early stopping |
   | calib | 2014-07 to 2014-12 | 90,615 | 14.1% | calibration, grade cuts, cutoff, champion choice |
   | oot | 2015-01 to 2015-12 | 282,787 | 14.9% | final test; reported on, never tuned on |
   | replay | 2016-01 to 2018-12 | 919,053 | (42% resolved) | simulated production traffic |

   The first four keep only resolved loans. The replay keeps everything, because production
   traffic has no labels yet.

**Why these windows:** the data snapshot ends in early 2019, so 36-month loans issued after
2015 had not all matured. Testing on 2016 would mostly count early defaults and overstate the
default rate. Bureau columns are nearly empty before October 2012. See `docs/decisions.md` #1–4.

**Output:** `loans.parquet`, `features.parquet` (all loans with features) and one parquet per split.

---

## Stage 2: Features and leakage control (`features.py`)

`build_features()` turns raw columns into 25 model features (23 numeric + 2 categorical):

- **Engineered:** `fico` (middle of the FICO range), `credit_history_years` (issue date minus
  earliest credit line), `emp_length_years` ("10+ years" → 10, "< 1 year" → 0),
  `loan_to_income`, `revol_bal_to_income`.
- **Cleaned:** `dti` of -1 becomes missing; `revol_util` and `bc_util` are capped at 150%.
- **Categories:** `home_ownership` and `purpose` use a fixed list; unknown values become `OTHER`/`other`,
  so training and scoring always agree.

Three lists control what the models may see:

- **`LEAKAGE_COLS`**: every post-issue column (payments, recoveries, last FICO, hardship,
  settlement…) with a reason. LendingClub's own risk outputs (`int_rate`, `grade`, `sub_grade`,
  `installment`, `verification_status`) are also excluded, because using them would copy
  LendingClub's model. This costs AUC on purpose.
- **`MONOTONE`**: the direction each feature may push the PD (for example `dti` +1, `fico` −1),
  with a one-line reason for each. LightGBM must respect these directions.
- `addr_state` and `zip_code` are **never** features (possible proxies for protected groups); they
  are used only in the fairness check.

`check_schema()` runs a Pandera schema (ranges for amount, FICO, utilization, binary target,
`YYYY-MM` month format) and lists every bad value if the data looks wrong.

---

## Stage 3: Train two models (`models.py`, `train.py`)

Command on its own: `python -m credit_risk.train`

Both models are wrapped so they are used the same way: `model.predict(X)` returns a raw PD.

**Scorecard (baseline), `models.Scorecard`**
1. optbinning's `BinningProcess` bins every feature and drops those with IV < 0.02.
   The strongest are `fico` (IV 0.125), `annual_inc` (0.101) and `avg_cur_bal` (0.075);
   the full table is in `models/iv_table.csv`.
2. Each bin is replaced by its Weight of Evidence.
3. Logistic regression on the WoE values. Every coefficient should be negative. If one is
   positive, that feature only repeats others, so it is dropped and the model is refit.

**LightGBM (challenger), `models.Booster`**
1. `tune_booster()` runs 40 Optuna trials. Each trial trains on `fit`, stops early on `valid`
   AUC, and is scored on `valid`, so tuning always looks at later loans.
2. The best settings are refit on `fit + valid` with the monotone constraints from `MONOTONE`.

**Expected-loss inputs:** `estimate_lgd()` measures LGD on development-window defaults:
1 − (repaid principal + recoveries − collection fees) / loan amount = **0.507**.

---

## Stage 4: Calibrate, grade, choose a champion (`calibrate.py`, `train.package()`)

Each model gets the same packaging on the **calib** window (loans it never trained on):

1. **Calibration:** `choose_calibrator()` compares Platt and isotonic with 5-fold cross-fitting
   on Brier score. Isotonic must win clearly because it creates tied PDs. Platt won.
2. **Grades A–G:** `grade_cuts()` sets PD cut points so that 10%, 15%, 20%, 20%, 17%, 12% and 6% of
   calib applicants fall in grades A to G.
3. **Cutoff:** the PD at the 70th percentile, so the policy approves the safest 70%.
4. **Points:** `to_points()` uses 600 points = 50:1 good:bad odds, and +20 points doubles the odds
   (factor = 20 / ln 2, offset = 600 − factor · ln 50).
5. Everything is stored in one `CreditModel` object: model, calibrator, cuts, cutoff, LGD, and
   `train_end` (the last month used in training).

**Champion choice** uses calib AUC, so 2015 stays an honest test. LightGBM won.

**Out-of-time results (2015, 282,787 loans):**

| | Scorecard | LightGBM (champion) |
|---|---|---|
| AUC | 0.670 | **0.686** |
| Gini | 0.340 | **0.372** |
| KS | 0.247 | **0.272** |
| Brier | 0.1210 | **0.1198** |
| Mean PD vs. actual 14.9% | 13.7% | 14.0% |
| Approval rate at cutoff | 71.9% | 70.6% |
| Default rate of approved loans | 11.0% | 10.5% |

**Grades hold up on 2015 loans** (30k sample used by the app):

| Grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Predicted PD | 3.6% | 6.8% | 10.0% | 13.7% | 18.1% | 23.9% | 33.9% |
| Actual default rate | 3.4% | 7.0% | 9.7% | 14.8% | 19.9% | 27.0% | 33.7% |

**Output in `models/`:** `scorecard.joblib`, `lightgbm.joblib`, `champion.joblib`,
`metrics.json` (all results, tuned settings, scorecard coefficients, LGD), `iv_table.csv`, and
`reference.json`. The reference holds the bin edges and shares of the score and of every
feature on the calib window, plus the early-default KS. Monitoring compares new months against it.

---

## Stage 5: Score one applicant (`scoring.py`, `explain.py`)

`score_applicant(row)` is the one function the app calls (and an API could call):

```
row (dict of features)
  → add_ratios()                       loan_to_income, revol_bal_to_income
  → champion.pd()                      calibrated PD
  → champion.grade(), to_points()      grade A–G, points
  → PD < cutoff ?                      Approve / Decline
  → expected_loss()                    PD × LGD × loan amount
  → SHAP TreeExplainer + reason_codes  top 4 features that raised the risk, in plain English
```

Reason codes come from the `REASONS` dictionary in `explain.py`. Only features with a positive
SHAP value (ones that pushed the risk up) are cited, which is what an adverse-action notice needs.
The model and the SHAP explainer are loaded once and cached.

---

## Stage 6: Reports, figures, fairness (`report.py`)

Command on its own: `python -m credit_risk.report`

Using the 2015 loans it writes:
- `docs/figures/`: `roc.png`, `calibration.png`, `grades.png`, `approval_vs_loss.png`,
  `shap_beeswarm.png`, `shap_waterfall_example.png`, `drift.png`
- `docs/fairness/`: approval rate, default rate, mean PD vs. actual, and AUC by `addr_state`,
  `income_band` and `zip_code` (segments with fewer than 500 loans are skipped)
- `models/app_data.parquet`: 30,000 scored 2015 loans for the app

---

## Stage 7: The demo app (`app/`)

Command: `streamlit run app/streamlit_app.py`

| Page | What it shows |
|---|---|
| Score an applicant (`streamlit_app.py`) | Start from a real 2015 loan and edit 10 fields and 2 dropdowns. Shows PD, grade, points, expected loss, decision, reason codes and a SHAP waterfall |
| Portfolio (`pages/2_Portfolio.py`) | Loans and actual default rate per grade, and an approval-rate slider showing the PD cutoff, expected loss, loss per dollar and actual default rate |
| Model comparison (`pages/3_Model_comparison.py`) | Metrics table, ROC and calibration curves for scorecard vs. LightGBM |
| Monitoring (`pages/4_Monitoring.py`) | Score and feature PSI by month with watch/action lines, breaches in red |

`app/common.py` holds the cached loaders and stops with a message if nothing is trained yet.

---

## Stage 8: Monitoring the replay (`monitor.py`)

Command: `python -m credit_risk.monitor --months 1` (moves forward one month)

The replay pretends the champion went live in January 2016. `monitoring/state.json` holds the
next month to check. For each month, `run_monitoring()`:

1. Scores that month's loans.
2. Computes **PSI** for the score and for every feature against `reference.json`
   (hand-written: `sum((actual − expected) · ln(actual / expected))`, with missing values in their
   own bin and empty bins set to a tiny share). Below 0.10 is stable, 0.10–0.25 is watch, and
   above 0.25 is action.
3. Checks **performance with a 12-month delay:** it takes the loans issued a year earlier and
   computes KS and AUC on their `early_default` label. A KS drop of more than 0.05 below the
   reference is a breach.
4. Writes `monitoring/reports/YYYY-MM.json`. If anything breached, it also writes
   `monitoring/alerts/YYYY-MM.md`, which stands in for a GitHub issue.

**What the current run found (36 months, 2016-01 to 2018-12, 12 alert months):**
- 2017-10: early-default KS fell from 0.276 to 0.224.
- 2017-12 to 2018-06: `bc_util` and `percent_bc_gt_75` above 0.25 PSI. Bank-card utilisation in
  the applicant mix had shifted.
- 2018-08 to 2018-12: `percent_bc_gt_75` still above 0.25.
- The score PSI itself did not reach the action level (see `docs/figures/drift.png`).

The state pointer is now at `2019-01`, so the replay is finished.

---

## Stage 9: Retrain and human approval (`retrain.py`)

Commands:
```
python -m credit_risk.retrain --month 2018-12   # train a challenger after an alert
python -m credit_risk.retrain --promote          # a human approves the winner
```

1. **`retrain_windows(month)`** uses only loans whose 36 months had ended by the alert month:
   holdout = the 3 months ending 36 months before the alert, calib = the 6 months before that,
   and train = up to 36 months before that (never earlier than 2012-10). This avoids using
   outcomes that were not known yet.
2. If the holdout overlaps the champion's training data, the retrain is **skipped**, because the
   comparison would be unfair. This happened for the 2017-12 alert (`monitoring/retrain/2017-12.md`).
3. Otherwise it refits LightGBM with the same tuned settings on the newer data, packages it
   (Stage 4), and compares champion and challenger on the holdout.
4. **Win rule** (`challenger_wins`): AUC at least +0.002 better **and** Brier no worse.
5. A winner is saved as `models/challenger.joblib` with its own reference. Nothing changes until a
   human runs `--promote`, which keeps the old model as `previous_champion.joblib`.

**Current result for the 2018-12 alert** (`monitoring/retrain/2018-12.md`, holdout 2015-10 to 2015-12):

| Metric | Champion | Challenger |
|---|---|---|
| AUC | 0.6896 | 0.6940 |
| KS | 0.2757 | 0.2828 |
| Brier | 0.1190 | 0.1184 |
| Mean PD (actual 14.8%) | 13.7% | 14.6% |

The challenger wins and is waiting in `models/challenger.joblib`. **It has not been promoted.**
That is your decision. After promoting, rerun `python -m credit_risk.report` and restart the app.

---

## Stage 10: Tests and CI

`pytest` runs two files:
- **`tests/test_logic.py`** (no data needed): KS known answers, Gini = 2·AUC − 1, cutoff metrics,
  no leakage column is a feature, target definition, non-overlapping splits, points, grades,
  expected loss, calibration fixes bias, PSI, missing-value bins, drift status, retrain never uses
  immature loans, the challenger rule, reason codes only cite risk-raising features, unknown
  categories become "other".
- **`tests/test_trained_model.py`** (skips itself without data and models): schema on 2015 loans,
  AUC floors (scorecard 0.66, LightGBM 0.68), default rate rises with grade, scorecard
  coefficients are negative, monotonicity sweeps, declined applicants always get reasons,
  `score_applicant` matches batch scoring, missing features raise an error, every app page runs.

**GitHub Actions** (`.github/workflows/`):
- `ci.yml`: ruff, ruff format check and pytest on every push and pull request. It has not run yet.
- `drift_check.yml` and `retrain.yml`: drafts of the online loop (monthly monitor → commit report
  → open an issue → start a retrain → open a PR with the comparison table). They stop at a
  `TODO` download step because the models and data are not hosted anywhere yet.

---

## Documents

| File | Contents |
|---|---|
| `README.md` | Results, how to run, file reading order |
| `docs/decisions.md` | 16 judgement calls with reasons, and what is still simplified |
| `docs/model_card.md` | Purpose, data, target, leakage, metrics, fairness, limitations, SR 11-7 mapping |
| `docs/memo.md` | Non-technical memo on approval rate vs. loss |
| `notebooks/01_eda.ipynb` | Exploratory analysis behind the window and target choices |

## Not done yet

- Hosting the models and data so `drift_check.yml` and `retrain.yml` can run on GitHub.
- A Kaggle download function, a demo video, and stretch ideas: reject inference, a second
  dataset, a FastAPI scoring endpoint.
