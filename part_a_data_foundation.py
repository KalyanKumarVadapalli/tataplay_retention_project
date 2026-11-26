"""part_a_data_foundation.py -- Part A: Audit, Clean, Store, and Query."""

import os
import re
import shutil
import sqlite3
import numpy as np
import pandas as pd


RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def audit_dataframe(df: pd.DataFrame, name: str) -> None:
    """Print shape, dtypes, and missing counts/percentages for a raw DataFrame."""
    print(f"\n--- Audit: {name} ---")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def run_part_a() -> None:
    """Execute Part A pipeline: audit, clean, store in SQLite, and run SQL queries."""
    os.makedirs(CLEAN_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load raw data & Audit (Task 2)
    # ------------------------------------------------------------------
    raw_subs = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    raw_rech = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)
    raw_plans = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"), keep_default_na=True)

    audit_dataframe(raw_subs, "subscribers.csv")
    audit_dataframe(raw_rech, "recharges.csv")

    sub_dups = int(raw_subs.duplicated().sum())
    distinct_subs = int(raw_subs["subscriber_id"].nunique())
    blank_age = int(raw_subs["age"].isna().sum())
    out_of_range_age = int(((raw_subs["age"] < 10) | (raw_subs["age"] > 100)).sum())
    blank_pay = int(raw_subs["payment_mode"].isna().sum())
    raw_cities = int(raw_subs["city"].nunique(dropna=True))
    raw_auto = int(raw_subs["auto_renew"].nunique(dropna=True))
    blank_next_cycle = int(raw_subs["next_cycle_recharge_inr"].isna().sum())

    rech_dups = int(raw_rech.duplicated().sum())
    distinct_rech = int(raw_rech["recharge_id"].nunique())
    non_numeric_amt = int(pd.to_numeric(raw_rech["amount_inr"], errors="coerce").isna().sum())
    raw_statuses = int(raw_rech["status"].nunique(dropna=True))
    orphan_recharges = int((~raw_rech["subscriber_id"].isin(raw_subs["subscriber_id"])).sum())

    print("\n--- Specific Audit Checkpoints ---")
    print(
        f"subscribers: {len(raw_subs)} rows, {sub_dups} exact duplicates, "
        f"{distinct_subs} distinct subscriber_id, {blank_age} blank age, "
        f"{out_of_range_age} age outside 10-100, {blank_pay} blank payment_mode, "
        f"{raw_cities} raw city spellings, {raw_auto} raw auto_renew spellings, "
        f"{blank_next_cycle} blank next_cycle_recharge_inr"
    )
    print(
        f"recharges: {len(raw_rech)} rows, {rech_dups} exact duplicates, "
        f"{distinct_rech} distinct recharge_id, {non_numeric_amt} non-numeric amount_inr, "
        f"{raw_statuses} raw status spellings, {orphan_recharges} orphan subscriber_id rows"
    )

    # ------------------------------------------------------------------
    # 2. Clean subscribers (Task 3) - NO missing-value imputation
    # ------------------------------------------------------------------
    subs = raw_subs.drop_duplicates().copy()

    city_map = {
        "chennai": "Chennai",
        "madras": "Chennai",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata",
        "calcutta": "Kolkata",
    }
    raw_city_before = subs["city"].copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)
    city_changed = int((raw_city_before != subs["city"]).sum())

    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    raw_auto_before = subs["auto_renew"].copy()
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)
    auto_changed = int((raw_auto_before != subs["auto_renew"]).sum())

    invalid_age_mask = (subs["age"] < 10) | (subs["age"] > 100)
    age_nulled = int(invalid_age_mask.sum())
    subs.loc[invalid_age_mask, "age"] = np.nan

    print("\n--- Clean Subscribers Checkpoints ---")
    print(f"Rows remaining: {len(subs)} (dropped {sub_dups} duplicates)")
    print(f"City values standardized: {city_changed}; auto_renew standardized: {auto_changed}; impossible ages set to NaN: {age_nulled}")
    print("City counts:\n" + subs["city"].value_counts().to_string())
    print("auto_renew counts:\n" + subs["auto_renew"].value_counts().to_string())
    print(
        f"Remaining missing: age={int(subs['age'].isna().sum())}, "
        f"payment_mode={int(subs['payment_mode'].isna().sum())}"
    )
    churn_count = int(subs["churned"].sum())
    print(f"Churned subscribers: {churn_count} ({churn_count / len(subs) * 100:.2f}%)")

    # ------------------------------------------------------------------
    # 3. Clean recharges (Task 4)
    # ------------------------------------------------------------------
    rech = raw_rech.drop_duplicates().copy()
    before_orphan_drop = len(rech)
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    orphans_dropped = before_orphan_drop - len(rech)

    raw_status_before = rech["status"].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status_before != rech["status"]).sum())

    numeric_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = numeric_amt.isna()
    rebuilt_count = int(bad_amt_mask.sum())

    sub_monthly_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = numeric_amt
    rech.loc[bad_amt_mask, "amount_inr"] = rech.loc[bad_amt_mask, "subscriber_id"].map(sub_monthly_map)
    rech["amount_inr"] = rech["amount_inr"].astype(int)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n--- Clean Recharges Checkpoints ---")
    print(f"Rows remaining: {len(rech)} (dropped {rech_dups} duplicates and {orphans_dropped} orphan rows)")
    print(f"Status lower-cased rows: {status_changed}; amounts rebuilt from monthly_recharge_inr: {rebuilt_count}")
    print("Status counts:\n" + rech["status"].value_counts().to_string())
    total_success_amt = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"Total successful recharge amount: INR {total_success_amt:,}")

    # Save cleaned tables
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    # ------------------------------------------------------------------
    # 4. Store in SQLite & Run SQL Queries (Task 5)
    # ------------------------------------------------------------------
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, index=False, if_exists="replace")
        rech.to_sql("recharges", conn, index=False, if_exists="replace")
        raw_plans.to_sql("plans", conn, index=False, if_exists="replace")

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()

        # Split statements cleanly while stripping comment-only blocks
        statements = [
            stmt.strip()
            for stmt in raw_sql.split(";")
            if re.sub(r"--.*", "", stmt).strip()
        ]

        print("\n--- SQL Query Results ---")
        q1_df = pd.read_sql_query(statements[0], conn)
        print("\n[Q1] Revenue by plan:")
        print(q1_df.to_string(index=False))

        # Pandas verification of Q1
        merged_q1 = (
            rech[rech["status"] == "success"]
            .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
            .merge(raw_plans[["plan_id", "plan_name"]], on="plan_id")
        )
        pandas_q1 = (
            merged_q1.groupby("plan_name", as_index=False)
            .agg(
                total_revenue_inr=("amount_inr", "sum"),
                avg_recharge_inr=("amount_inr", "mean"),
                distinct_subscribers=("subscriber_id", "nunique"),
            )
            .sort_values("total_revenue_inr", ascending=False)
        )
        pandas_q1["avg_recharge_inr"] = pandas_q1["avg_recharge_inr"].round(2)
        print("\n[Q1 Pandas Verification - Top Row]:")
        print(pandas_q1.head(1).to_string(index=False))

        q2_df = pd.read_sql_query(statements[1], conn)
        zero_tenure_count = int((q2_df["tenure_months"] == 0).sum())
        print(f"\n[Q2] Subscribers who never successfully recharged: {len(q2_df)} (of whom {zero_tenure_count} have tenure_months = 0)")

        q3_df = pd.read_sql_query(statements[2], conn)
        rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count()
        rownum1_counts = q3_df[q3_df["row_num"] == 1].groupby("city")["subscriber_id"].count()
        print("\n[Q3] Subscribers with RANK() = 1 per city:")
        print(rank1_counts.to_string())
        print("[Q3] Subscribers with ROW_NUMBER() = 1 per city:")
        print(rownum1_counts.to_string())
        print("\n[Q3] Kolkata first four rows:")
        print(q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

        q4_df = pd.read_sql_query(statements[3], conn)
        print("\n[Q4] Running total for TP00010:")
        print(q4_df.to_string(index=False))


if __name__ == "__main__":
    run_part_a()