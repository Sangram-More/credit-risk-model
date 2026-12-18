"""SHAP explanations and plain-English reason codes (for the LightGBM model)."""

import numpy as np
import pandas as pd
import shap

from credit_risk.features import CATEGORIES, FEATURES, get_X

# What to tell an applicant when a feature raised their risk.
REASONS = {
    "loan_amnt": "Requested loan amount is associated with higher risk",
    "annual_inc": "Income is low for this type of loan",
    "dti": "Debt payments are high compared with income",
    "fico": "Credit score is low",
    "emp_length_years": "Length of employment is associated with higher risk",
    "credit_history_years": "Credit history is short",
    "loan_to_income": "Requested loan is large compared with income",
    "revol_bal_to_income": "Credit card balances are high compared with income",
    "inq_last_6mths": "Too many recent credit inquiries",
    "delinq_2yrs": "Late payments in the last two years",
    "open_acc": "Number of open credit accounts is associated with higher risk",
    "pub_rec": "Derogatory public records",
    "pub_rec_bankruptcies": "Past bankruptcy on record",
    "revol_bal": "Level of credit card balances is associated with higher risk",
    "revol_util": "Credit utilization is high",
    "total_acc": "Total number of credit accounts is associated with higher risk",
    "mort_acc": "Number of mortgage accounts is associated with higher risk",
    "bc_util": "Bank card utilization is high",
    "acc_open_past_24mths": "Many accounts opened in the last two years",
    "mo_sin_old_rev_tl_op": "Oldest credit card account is too new",
    "mths_since_recent_inq": "Very recent credit inquiry",
    "avg_cur_bal": "Average balance across accounts is low",
    "percent_bc_gt_75": "Many bank cards are close to their limits",
    "home_ownership": "Housing status is associated with higher risk",
    "purpose": "Loan purpose is associated with higher risk",
}


def make_explainer(credit_model):
    """Build once and reuse: creating a SHAP explainer is the slow part."""
    return shap.TreeExplainer(credit_model.model.model)


def explain(explainer, df):
    """SHAP values in log-odds. Positive = pushes the predicted risk up."""
    X = get_X(df)
    values = explainer.shap_values(X)
    if isinstance(values, list):  # some shap versions return [good, bad]
        values = values[1]
    base = float(np.ravel(explainer.expected_value)[-1])
    shown = X.copy()
    for col in CATEGORIES:  # plots need plain numbers or text
        shown[col] = shown[col].astype(str)
    return shap.Explanation(values, np.full(len(X), base), shown.to_numpy(), feature_names=FEATURES)


def reason_codes(shap_row, top=4):
    """The features that raised this applicant's risk the most, in plain English."""
    contributions = pd.Series(shap_row, index=FEATURES)
    raising = contributions[contributions > 0].sort_values(ascending=False).head(top)
    return [
        {"feature": name, "reason": REASONS[name], "impact": float(value)}
        for name, value in raising.items()
    ]
