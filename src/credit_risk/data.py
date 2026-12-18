"""Read the LendingClub CSV, define the target, and split loans by time."""

import pandas as pd

from credit_risk.config import CONFIG, path
from credit_risk.features import build_features, check_schema

# Known when the loan was applied for, so safe to turn into model features.
APPLICATION_COLS = [
    "loan_amnt", "annual_inc", "dti", "emp_length", "home_ownership", "purpose",
    "earliest_cr_line", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "delinq_2yrs", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "bc_util", "acc_open_past_24mths", "mo_sin_old_rev_tl_op",
    "mths_since_recent_inq", "avg_cur_bal", "percent_bc_gt_75", "pub_rec_bankruptcies",
]  # fmt: skip

# Used for filters, the fairness check and the portfolio view. Never model features.
META_COLS = ["id", "issue_d", "term", "application_type", "loan_status", "addr_state", "zip_code"]

# Only known after issue. Used for the labels and the LGD estimate, never as features.
OUTCOME_COLS = ["last_pymnt_d", "total_rec_prncp", "recoveries", "collection_recovery_fee"]


def prepare_raw():
    """Read the 1.7 GB CSV in chunks, keep 36-month individual loans, save parquet."""
    if not path("raw_csv").exists():
        raise FileNotFoundError(
            f"{path('raw_csv')} is missing. Download the Kaggle dataset "
            "'wordsforthewise/lending-club' and unzip the accepted-loans CSV there."
        )
    chunks = []
    reader = pd.read_csv(
        path("raw_csv"),
        usecols=APPLICATION_COLS + META_COLS + OUTCOME_COLS,
        dtype={"id": str, "emp_length": str, "zip_code": str},
        chunksize=200_000,
        low_memory=False,
    )
    for chunk in reader:
        is_36_months = chunk["term"].str.strip() == "36 months"
        is_individual = chunk["application_type"] == "Individual"
        chunks.append(chunk[is_36_months & is_individual])
    loans = pd.concat(chunks, ignore_index=True)

    for col in ["issue_d", "earliest_cr_line", "last_pymnt_d"]:
        loans[col] = pd.to_datetime(loans[col], format="%b-%Y")
    loans["issue_month"] = loans["issue_d"].dt.strftime("%Y-%m")

    path("processed").mkdir(parents=True, exist_ok=True)
    loans.to_parquet(path("processed") / "loans.parquet", index=False)
    return loans


def make_target(loans):
    """Add two labels.

    target: 1 = defaulted, 0 = fully paid, missing = not resolved yet (Current, Late...).
    early_default: 1 = defaulted and stopped paying within the first few months.
        Unlike `target` it is known soon after issue, so monitoring can use it.
    """
    loans = loans.copy()
    loans["target"] = float("nan")
    loans.loc[loans["loan_status"].isin(CONFIG["target"]["good"]), "target"] = 0.0
    loans.loc[loans["loan_status"].isin(CONFIG["target"]["bad"]), "target"] = 1.0

    issue, last = loans["issue_d"].dt, loans["last_pymnt_d"].dt
    months_paid = (last.year - issue.year) * 12 + (last.month - issue.month)
    months_paid = months_paid.fillna(0)  # no payment at all
    stopped_early = months_paid <= CONFIG["target"]["early_default_months"]
    loans["early_default"] = ((loans["target"] == 1) & stopped_early).astype(int)
    return loans


def in_window(loans, window):
    """Keep loans issued between two months, e.g. ["2012-01", "2013-12"]."""
    first, last = window
    return loans[loans["issue_month"].between(first, last)]


def time_split(loans):
    """Split loans into fit / valid / calib / oot / replay by issue month."""
    splits = {name: in_window(loans, window) for name, window in CONFIG["windows"].items()}
    for name in ["fit", "valid", "calib", "oot"]:  # replay keeps unresolved loans
        splits[name] = splits[name].dropna(subset=["target"])
    return splits


def load_split(name):
    return pd.read_parquet(path("processed") / f"{name}.parquet")


def main():
    raw_file = path("processed") / "loans.parquet"
    raw = pd.read_parquet(raw_file) if raw_file.exists() else prepare_raw()

    loans = build_features(make_target(raw))
    check_schema(loans)
    loans.to_parquet(path("processed") / "features.parquet", index=False)
    for name, split in time_split(loans).items():
        split.to_parquet(path("processed") / f"{name}.parquet", index=False)
        print(
            f"{name:7s} {len(split):>9,} loans | resolved {split['target'].notna().mean():6.1%} "
            f"| default rate of resolved loans {split['target'].mean():6.2%}"
        )


if __name__ == "__main__":
    main()
