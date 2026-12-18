# Model card: LendingClub PD model

## Purpose
Estimates the probability that a 36-month individual personal loan is charged off. Built as a
portfolio project. **Not for real lending decisions.**

## Data and target
- LendingClub accepted loans, 2007-2018, snapshot March 2019.
- Bad = Charged Off or Default. Good = Fully Paid. Loans without a final status have no label.

| Split | Issue months | Loans | Default rate | Use |
|---|---|---|---|---|
| fit | 2012-10 to 2013-12 | 115,603 | 12.4% | train |
| valid | 2014-01 to 2014-06 | 71,955 | 13.2% | tuning, then added to training |
| calib | 2014-07 to 2014-12 | 90,615 | 14.1% | calibration, grades, champion choice |
| oot | 2015 | 282,787 | 14.9% | final test |
| replay | 2016-2018 | 919,053 | only 42% resolved | monitoring |

**Leakage:** `features.LEAKAGE_COLS` lists excluded columns with reasons. A test checks that none
is a feature. **Censoring:** see decisions 1 and 11 in [decisions.md](decisions.md).

## Models
- **Baseline:** WoE binning, features with IV of at least 0.02, logistic regression. All coefficients
  have the expected sign.
- **Champion:** LightGBM with 25 features and monotone constraints on 17, tuned with Optuna (40 trials).
- Both use Platt calibration.

## Performance (2015)

| | Scorecard | LightGBM |
|---|---|---|
| AUC / Gini / KS | 0.670 / 0.340 / 0.247 | 0.686 / 0.372 / 0.272 |
| Brier | 0.1210 | 0.1198 |
| Mean PD (actual 14.9%) | 13.7% | 14.0% |

At the LightGBM cutoff (PD 17.0%): 70.6% approved, 10.5% of approved loans default, and the declined
group contains 50% of all defaults (25% of declined loans default).

| Grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Mean PD | 3.6% | 6.8% | 10.0% | 13.7% | 18.1% | 24.0% | 34.0% |
| Observed | 3.3% | 7.0% | 10.4% | 15.4% | 19.9% | 26.1% | 33.7% |

PDs are somewhat too low in the middle grades, because the 2015 default rate rose.

![Calibration](figures/calibration.png)
![What drives risk](figures/shap_beeswarm.png)

## Explanations
SHAP values (in log-odds before calibration) give each applicant up to four plain-English reasons.
They resemble adverse-action reasons but have had no legal review.

## Fairness
No protected attribute is used or available, so a real disparate-impact test is not possible.
Income, home ownership and credit history can still act as proxies. Tables are in `docs/fairness/`
(2015 loans, segments of at least 500).

- **Income:** 38% approved under $35k vs. 90% over $100k. Observed default rates are 20.8% and 10.8%.
  PDs are accurate on average below $50k, and 1.2 to 1.7 points too low above it.
- **Ranking is weaker for low incomes:** AUC 0.640 under $35k vs. 0.706 over $100k.
- **State:** approval runs from 64% (MS) to 80% (DC). PD minus actual runs from -4.8 points (AR) to
  +4.1 points (VT), so some states' applicants look riskier than they are. Small states are noisy.
- **Zip prefix:** approval runs from 55% (482xx) to 82% (941xx), although zip is not a feature. Other
  features carry geographic information. 482xx is also under-predicted (22.1% actual vs. 17.1% PD).

A real lender would need protected-class proxies (such as BISG) and a search for less discriminatory
alternatives.

## Monitoring
- Monthly PSI on the score and all features: watch above 0.10, action above 0.25.
- KS on early defaults, 12 months late: action if it falls 0.05 below the reference (0.276).
- **Replay result:** score PSI stayed below 0.11. In late 2017 and 2018 bank card utilization
  (`bc_util`, `percent_bc_gt_75`) crossed 0.25. One KS breach (October 2017, 0.224) recovered the next
  month, so it may be noise: early defaults are rare.
- **Retrain test (2018-12):** the challenger won on October-December 2015 loans (AUC 0.694 vs. 0.690,
  Brier 0.1184 vs. 0.1190). It waits for human promotion.

## SR 11-7 mapping

| Idea | Here |
|---|---|
| Sound development | time splits, leakage list, data checks, decisions log |
| Independent challenge | scorecard benchmark, challenger process |
| Outcomes analysis | out-of-time metrics, calibration, grades |
| Ongoing monitoring | PSI, KS, alerts |
| Governance | human promotion, tests, this card |

One person built and reviewed this; real independent validation is missing.

## Limitations
- **Only accepted loans:** nothing is known about rejected applicants (no reject inference).
- One lender, one benign economic period.
- PDs need recalibration when the overall default rate moves.
- LGD is one average for all loans. Interest income is ignored, so EL is not profit.
- One test comparison per model; no confidence intervals.
