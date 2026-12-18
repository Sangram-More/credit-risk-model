"""Model features, the leakage list, and the data checks."""

import numpy as np
import pandas as pd
import pandera.pandas as pa

# Columns that must never reach a model, and why.
LEAKAGE_COLS = {
    # Outcome: only exists after the loan is issued
    "loan_status": "the outcome itself",
    "total_pymnt": "money received after issue",
    "total_pymnt_inv": "money received after issue",
    "total_rec_prncp": "principal repaid after issue",
    "total_rec_int": "interest repaid after issue",
    "total_rec_late_fee": "late fees mean the loan already went late",
    "recoveries": "only positive after charge-off",
    "collection_recovery_fee": "only positive after charge-off",
    "out_prncp": "balance after issue; 0 once resolved",
    "out_prncp_inv": "balance after issue; 0 once resolved",
    "last_pymnt_d": "date of a payment after issue",
    "last_pymnt_amnt": "size of a payment after issue",
    "next_pymnt_d": "only set for loans still running",
    "last_credit_pull_d": "credit pull after issue",
    "last_fico_range_low": "FICO after issue; drops after default",
    "last_fico_range_high": "FICO after issue; drops after default",
    "pymnt_plan": "payment plan set up after trouble",
    "funded_amnt": "decided after the application",
    "funded_amnt_inv": "decided after the application",
    "hardship_flag": "hardship plan after issue (all hardship_* columns)",
    "debt_settlement_flag": "settlement after default (all settlement_* columns)",
    # Known at issue, but they are LendingClub's own risk decision
    "int_rate": "price set by LendingClub's own risk model",
    "grade": "LendingClub's own risk grade",
    "sub_grade": "LendingClub's own risk grade",
    "installment": "computed from int_rate",
    "verification_status": "LendingClub chooses who to verify",
}

NUMERIC_FEATURES = [
    "loan_amnt", "annual_inc", "dti", "fico", "emp_length_years", "credit_history_years",
    "loan_to_income", "revol_bal_to_income", "inq_last_6mths", "delinq_2yrs", "open_acc",
    "pub_rec", "pub_rec_bankruptcies", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "bc_util", "acc_open_past_24mths", "mo_sin_old_rev_tl_op", "mths_since_recent_inq",
    "avg_cur_bal", "percent_bc_gt_75",
]  # fmt: skip

# Every category is listed so that training and scoring always agree.
CATEGORIES = {
    "home_ownership": ["MORTGAGE", "OWN", "RENT", "OTHER"],
    "purpose": [
        "debt_consolidation", "credit_card", "home_improvement", "major_purchase",
        "small_business", "medical", "car", "moving", "vacation", "house", "other",
    ],
}  # fmt: skip

FEATURES = NUMERIC_FEATURES + list(CATEGORIES)

# Direction each feature may move the PD: +1 = higher value never lowers risk,
# -1 = higher value never raises risk. Features not listed are unconstrained.
MONOTONE = {
    "dti": 1,  # more debt per dollar of income
    "loan_to_income": 1,  # bigger loan per dollar of income
    "revol_bal_to_income": 1,  # more card debt per dollar of income
    "inq_last_6mths": 1,  # shopping for credit
    "acc_open_past_24mths": 1,  # opening many accounts
    "delinq_2yrs": 1,  # recent late payments
    "pub_rec": 1,  # derogatory public records
    "pub_rec_bankruptcies": 1,  # past bankruptcies
    "revol_util": 1,  # cards closer to their limits
    "bc_util": 1,  # bank cards closer to their limits
    "percent_bc_gt_75": 1,  # share of cards nearly maxed out
    "fico": -1,  # better credit score
    "annual_inc": -1,  # more income
    "credit_history_years": -1,  # longer track record
    "mo_sin_old_rev_tl_op": -1,  # older oldest card
    "avg_cur_bal": -1,  # lenders trusted them with larger balances (mostly mortgages)
    "mths_since_recent_inq": -1,  # longer since they asked for credit
}


def add_ratios(df):
    """Ratios used both in training and when scoring one applicant."""
    df = df.copy()
    income = df["annual_inc"].clip(lower=1)
    df["loan_to_income"] = df["loan_amnt"] / income
    df["revol_bal_to_income"] = df["revol_bal"] / income
    return df


def set_categories(df):
    """Turn text columns into categories; anything unknown becomes 'other'."""
    df = df.copy()
    for col, allowed in CATEGORIES.items():
        other = allowed[-1]
        values = df[col].astype(str)
        df[col] = pd.Categorical(values.where(values.isin(allowed), other), categories=allowed)
    return df


def build_features(loans):
    """Turn application columns into model features."""
    df = add_ratios(loans)
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df["credit_history_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25

    # "10+ years" -> 10, "< 1 year" -> 0, "3 years" -> 3
    years = df["emp_length"].str.extract(r"(\d+)")[0].astype(float)
    df["emp_length_years"] = years.mask(df["emp_length"] == "< 1 year", 0)

    df["dti"] = df["dti"].where(df["dti"] >= 0)  # -1 means unknown
    df["revol_util"] = df["revol_util"].clip(upper=150)  # a few values are near 900%
    df["bc_util"] = df["bc_util"].clip(upper=150)
    return set_categories(df)


def get_X(df):
    """Return only the model features, in a fixed order."""
    X = set_categories(df[FEATURES])
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(np.float64)
    return X


SCHEMA = pa.DataFrameSchema(
    {
        "loan_amnt": pa.Column(float, pa.Check.in_range(500, 40_000)),
        "annual_inc": pa.Column(float, pa.Check.ge(0), nullable=True),
        "dti": pa.Column(float, pa.Check.ge(0), nullable=True),
        "fico": pa.Column(float, pa.Check.in_range(300, 850)),
        "revol_util": pa.Column(float, pa.Check.in_range(0, 150), nullable=True),
        "credit_history_years": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
        "emp_length_years": pa.Column(float, pa.Check.in_range(0, 10), nullable=True),
        "target": pa.Column(float, pa.Check.isin([0, 1]), nullable=True),
        "early_default": pa.Column(int, pa.Check.isin([0, 1])),
        "issue_month": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}$")),
    },
    coerce=True,
)


def check_schema(df):
    """Raise an error that lists every bad value if the data looks wrong."""
    return SCHEMA.validate(df, lazy=True)
