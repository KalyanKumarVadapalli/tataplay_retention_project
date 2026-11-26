"""features.py -- Shared feature engineering for Part B and Part D (copilot.py)."""

from typing import List
import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES: List[str] = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_FEATURES: List[str] = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_feature_table(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    snapshot_date: pd.Timestamp = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Build modelling features by joining subscriber attributes with recharge history as of snapshot_date.

    Computes n_success_6m, n_failed_6m, and recency_days (days from snapshot_date to the most
    recent successful recharge, or NaN if none exists). Converts Python None values from SQLite
    into np.nan so downstream imputers and encoders behave identically across batch and single-row inputs.
    """
    subs = subscribers_df.copy()
    subs = subs.replace({None: np.nan})

    rech = recharges_df.copy()
    rech = rech.replace({None: np.nan})

    if not rech.empty:
        rech["recharge_dt"] = pd.to_datetime(rech["recharge_date"])
        rech = rech[rech["recharge_dt"] <= snapshot_date].copy()

        success_mask = rech["status"] == "success"
        failed_mask = rech["status"] == "failed"

        succ_counts = (
            rech[success_mask]
            .groupby("subscriber_id")["recharge_id"]
            .count()
            .rename("n_success_6m")
        )
        fail_counts = (
            rech[failed_mask]
            .groupby("subscriber_id")["recharge_id"]
            .count()
            .rename("n_failed_6m")
        )
        last_succ = (
            rech[success_mask]
            .groupby("subscriber_id")["recharge_dt"]
            .max()
            .rename("last_succ_dt")
        )

        subs = subs.merge(succ_counts, on="subscriber_id", how="left")
        subs = subs.merge(fail_counts, on="subscriber_id", how="left")
        subs = subs.merge(last_succ, on="subscriber_id", how="left")

        subs["n_success_6m"] = subs["n_success_6m"].fillna(0).astype(int)
        subs["n_failed_6m"] = subs["n_failed_6m"].fillna(0).astype(int)
        subs["recency_days"] = (snapshot_date - subs["last_succ_dt"]).dt.days.astype(float)
        subs = subs.drop(columns=["last_succ_dt"])
    else:
        subs["n_success_6m"] = 0
        subs["n_failed_6m"] = 0
        subs["recency_days"] = np.nan

    for col in NUMERIC_FEATURES:
        subs[col] = pd.to_numeric(subs[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        subs[col] = subs[col].where(subs[col].notna(), np.nan)

    return subs