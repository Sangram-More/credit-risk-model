# Decisions

Judgement calls made while building. Please challenge any of them.

| # | Decision | Why |
|---|---|---|
| 1 | Train on 2012-10 to 2014, test on 2015, replay 2016-2018 (not train 2013-15, test 2016) | The snapshot ends in March 2019. 2015 loans are over 99.6% resolved, but about 28% of 2016 loans and 88% of 2018 loans are not. Testing on resolved 2016 loans would be biased, because defaults resolve earlier than good loans. |
| 2 | Start in October 2012 | Several bureau columns are nearly empty before that. |
| 3 | 36-month, individual loans only | 60-month loans from 2014-15 had not matured. Joint applications barely exist in training. |
| 4 | Charged Off / Default = 1, Fully Paid = 0, everything else unlabelled | Current and Late loans have no final outcome. Old "does not meet credit policy" loans fall outside the window anyway. |
| 5 | Leave out `int_rate`, `grade`, `sub_grade`, `installment`, `verification_status` | Known at issue, but they come from LendingClub's own underwriting. We would be copying their model. This costs AUC. |
| 6 | Leave `addr_state` and `zip_code` out of the model | Possible proxies for protected groups. Used only in the fairness check. |
| 7 | Monotone directions in `features.MONOTONE` | Each follows ordinary credit logic; reasons are next to each entry. `loan_amnt`, `open_acc`, `total_acc`, `revol_bal`, `mort_acc` and `emp_length_years` have no clear direction. |
| 8 | Platt calibration | Isotonic was not better in cross-fitting (Brier 0.11519 vs. 0.11518) and creates tied PDs. |
| 9 | Grade cuts and cutoff come from 2014 H2; champion is also chosen there | Keeps 2015 a fair test. |
| 10 | LGD is 0.507 and EAD is the full loan amount | Measured on development-window defaults, net of repaid principal and recoveries. Measured on 2015 defaults it was 0.523. |
| 11 | Monitoring performance uses an early-default label, arriving 12 months late | Full outcomes take 36 months. Using only resolved recent loans would be biased. Early default = charged off with the last payment within 6 months of issue. |
| 12 | Retraining uses only loans that had matured by the alert month | No looking into the future. It is skipped when the holdout would overlap the champion's training data. |
| 13 | Challenger wins with AUC +0.002 or more and Brier no worse | Small gains are not worth a model change. |
| 14 | AUC floors: scorecard 0.66, LightGBM 0.68 | The plan guessed 0.68 for the scorecard; it reaches 0.670. The floor was lowered instead of adding the columns from decision 5. |
| 15 | pandas only: no Polars, DuckDB or Evidently. MLflow only for tracking and the model registry | Fewer tools to understand. PSI and KS are hand-written, so the drift logic is fully explainable. MLflow was added later: the champion/challenger promotion is a model registry problem, and MLflow aliases (`champion`, `challenger`, `previous_champion`) are the standard way to record it. The joblib files stay the source the app reads, so the project still runs if tracking is off. |
| 16 | Reason codes need LightGBM as champion | SHAP's tree explainer does not work on the scorecard. |

**Known simplification:** the replay pretends a model trained on 2014 loans was live in January 2016.
In reality the 2014 outcomes were only known by the end of 2017.

## Simplifications while the pipeline runs locally

- No Hugging Face upload, GitHub issues or pull requests. Alerts and retrain results are
  Markdown files in `monitoring/`, and promotion is a command.
- `drift_check.yml` and `retrain.yml` are drafts that stop at a missing download step. They have
  never run. `ci.yml` runs lint and the tests that need no data on every push.
- No Kaggle download function (it needs an account); the code says which file to download.
- The installment-to-income feature is out because of decision 5. No demo video.
