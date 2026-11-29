"""Early-warning check for the cash flow risk model.

Splits the test-period risk days into two groups:
  1. the account is already below its safe balance today, and
  2. the account is still above it today but falls below within 7 days.

A one-line rule ("balance is below the threshold today") handles group 1.
Group 2 is where a model has to earn its place. Uses the same label, features,
time split and XGBoost settings as notebooks/03_cash_flow_risk_model.ipynb.

Run from the repo root after notebooks 01 and 02:
    python src/early_warning_check.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent.parent / "data"
HORIZON = 7
FEATURES = [
    "eod_balance", "gap_to_threshold", "eod_balance_3d_mean", "eod_balance_3d_std",
    "annual_revenue_usd", "employees", "business_type", "region", "state",
]


def future_min(group: pd.DataFrame) -> pd.DataFrame:
    """Minimum end-of-day balance over the next HORIZON days."""
    v = group["eod_balance"].values
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        j = min(len(v), i + HORIZON + 1)
        if i + 1 < j:
            out[i] = v[i + 1:j].min()
    group = group.copy()
    group["future_min"] = out
    return group


def rolling(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("date")
    group["eod_balance_3d_mean"] = group["eod_balance"].rolling(3, min_periods=1).mean()
    group["eod_balance_3d_std"] = group["eod_balance"].rolling(3, min_periods=1).std().fillna(0.0)
    return group


def main() -> None:
    pop = pd.read_csv(DATA / "smb_population_50.csv")
    txn = pd.read_csv(DATA / "smb_transactions_200k.csv", low_memory=False)
    thr = pd.read_csv(DATA / "account_alert_thresholds.csv")

    txn["booking_datetime"] = pd.to_datetime(txn["booking_datetime"])
    txn["date"] = txn["booking_datetime"].dt.normalize()
    txn = txn.sort_values(["account_id", "booking_datetime", "transaction_id"])
    eod = (
        txn.groupby(["account_id", "date"], as_index=False).tail(1)
        [["account_id", "business_id", "date", "balance_after_txn_amount"]]
        .rename(columns={"balance_after_txn_amount": "eod_balance"})
    )

    df = (
        eod.merge(thr[["account_id", "threshold_final"]], on="account_id")
        .merge(pop[["account_id", "business_id", "business_type", "region", "state",
                    "employees", "annual_revenue_usd"]], on=["account_id", "business_id"])
        .sort_values(["account_id", "date"])
    )
    df = df.groupby("account_id", group_keys=False).apply(future_min).dropna(subset=["future_min"])
    df["y"] = (df["future_min"] < df["threshold_final"]).astype(int)
    df["gap_to_threshold"] = df["eod_balance"] - df["threshold_final"]
    df = df.groupby("account_id", group_keys=False).apply(rolling)
    for col in ["business_type", "region", "state"]:
        df[col] = df[col].astype("category").cat.codes

    cutoff = df["date"].quantile(0.8)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]

    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, objective="binary:logistic",
        scale_pos_weight=(train["y"] == 0).sum() / (train["y"] == 1).sum(),
        random_state=42, eval_metric="logloss", n_jobs=-1,
    ).fit(train[FEATURES], train["y"])

    pred = (model.predict_proba(test[FEATURES])[:, 1] >= 0.5).astype(int)
    rule = (test["gap_to_threshold"] < 0).astype(int).values

    print(f"Test period: {test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}")
    print(f"Risk days in test: {test['y'].sum():,} of {len(test):,}")
    print("XGBoost   TN FP FN TP:", confusion_matrix(test["y"], pred).ravel())
    print("Rule      TN FP FN TP:", confusion_matrix(test["y"], rule).ravel())

    above = (test["gap_to_threshold"] >= 0).values
    y_above = test["y"].values[above]
    p_above = pred[above]
    print(f"Risk days where the balance is still above the threshold today: {y_above.sum()}")
    print(f"  caught by XGBoost: {((p_above == 1) & (y_above == 1)).sum()}")
    print(f"  false alarms on safe above-threshold days: {((p_above == 1) & (y_above == 0)).sum()}"
          f" of {(y_above == 0).sum():,}")


if __name__ == "__main__":
    main()
