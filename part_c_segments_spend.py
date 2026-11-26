"""part_c_segments_spend.py -- Part C: Segments, Spend Model and Revenue at Risk."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUTPUT_DIR = "outputs"
TEST_SCORES_PATH = os.path.join(OUTPUT_DIR, "test_scores.csv")
SEGMENTS_PATH = os.path.join(OUTPUT_DIR, "segments.csv")
PRIORITY_PATH = os.path.join(OUTPUT_DIR, "retention_priority.csv")

CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CORR_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


def assign_segment_names(profile_df: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Assign deterministic business names and recommended actions based on cluster statistics.

    Marks the highest mean monthly_recharge_inr cluster as 'Premium' and the highest churn_rate
    cluster as 'At-Risk', then labels the remaining two clusters by tenure/engagement.
    """
    remaining = set(profile_df.index.tolist())

    premium_id = int(profile_df["mean_monthly_recharge_inr"].idxmax())
    remaining.remove(premium_id)

    at_risk_id = int(profile_df.loc[list(remaining), "churn_rate"].idxmax())
    remaining.remove(at_risk_id)

    # Between the remaining two clusters, separate higher-hours Loyal Family from Budget
    rem_list = sorted(remaining, key=lambda cid: profile_df.loc[cid, "mean_hours_per_week"], reverse=True)
    family_id = int(rem_list[0])
    budget_id = int(rem_list[1])

    return {
        premium_id: (
            "Premium",
            "Protect high-ARPU loyalty with priority 24-hour technician SLA and complimentary HD/add-on perks.",
        ),
        at_risk_id: (
            "At-Risk",
            "Trigger proactive onboarding check-ins, auto-renew setup nudges, and targeted retention offers.",
        ),
        family_id: (
            "Loyal Family",
            "Cross-sell regional or kids add-on packs at cycle renewal and encourage annual auto-renew.",
        ),
        budget_id: (
            "Budget",
            "Offer low-cost sachet add-ons and friction-free UPI auto-renew reminders to prevent silent lapse.",
        ),
    }


def run_part_c() -> None:
    """Execute Part C: K-means segmentation, Ridge/Lasso spend modeling, and Revenue at Risk."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))

    # ------------------------------------------------------------------
    # Task 1: Cluster with K-means (K = 2..8)
    # ------------------------------------------------------------------
    print("--- Task 1: K-Means Elbow & Silhouette Sweep (K = 2..8) ---")
    seg_scaler = StandardScaler()
    X_seg = seg_scaler.fit_transform(subs[CLUSTER_FEATURES])

    print(" K |   Inertia | Silhouette")
    models_by_k = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_seg)
        sil = silhouette_score(X_seg, labels)
        models_by_k[k] = km
        print(f"{k:2d} | {km.inertia_:9.1f} | {sil:10.3f}")

    # ------------------------------------------------------------------
    # Task 2: Profile, Name, and Assign (Chosen K = 4)
    # ------------------------------------------------------------------
    chosen_k = 4
    km_final = models_by_k[chosen_k]
    subs["segment_id"] = km_final.labels_

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .sort_index()
    )

    name_action_map = assign_segment_names(profile)
    profile["segment_name"] = [name_action_map[cid][0] for cid in profile.index]
    profile["recommended_action"] = [name_action_map[cid][1] for cid in profile.index]

    print(f"\n--- Task 2: Segment Profiles (K = {chosen_k}) ---")
    display_prof = profile.copy()
    display_prof["mean_tenure_months"] = display_prof["mean_tenure_months"].round(2)
    display_prof["mean_hours_per_week"] = display_prof["mean_hours_per_week"].round(2)
    display_prof["mean_monthly_recharge_inr"] = display_prof["mean_monthly_recharge_inr"].round(2)
    display_prof["churn_pct"] = (display_prof["churn_rate"] * 100).round(2)
    print(
        display_prof[
            [
                "segment_name",
                "size",
                "mean_tenure_months",
                "mean_hours_per_week",
                "mean_monthly_recharge_inr",
                "churn_pct",
            ]
        ].to_string()
    )

    # Hand assignment for new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_sub_raw = pd.DataFrame(
        [[4, 15.0, 520.0]],
        columns=CLUSTER_FEATURES,
    )
    new_sub_scaled = ((new_sub_raw.values[0] - seg_scaler.mean_) / seg_scaler.scale_)
    centroids = km_final.cluster_centers_
    distances = np.linalg.norm(centroids - new_sub_scaled, axis=1)

    hand_cluster = int(np.argmin(distances))
    pred_cluster = int(km_final.predict(new_sub_scaled.reshape(1, -1))[0])
    assert hand_cluster == pred_cluster, "Hand Euclidean assignment disagreed with kmeans.predict!"

    print("\nNew Subscriber Hand Assignment (tenure=4, hours=15, monthly_recharge=520):")
    print(f"  Scaled vector: {np.round(new_sub_scaled, 4).tolist()}")
    for cid in range(chosen_k):
        print(
            f"  Cluster {cid} ({name_action_map[cid][0]}): Euclidean distance = {distances[cid]:.4f}"
        )
    print(
        f"  Nearest cluster by hand: {hand_cluster} ({name_action_map[hand_cluster][0]}) "
        f"| kmeans.predict: {pred_cluster} (Match verified)"
    )

    subs["segment_name"] = subs["segment_id"].map(lambda cid: name_action_map[cid][0])
    segments_out = subs[["subscriber_id", "segment_id", "segment_name"]]
    segments_out.to_csv(SEGMENTS_PATH, index=False)
    print(f"Wrote {SEGMENTS_PATH} ({len(segments_out)} rows).")

    # ------------------------------------------------------------------
    # Task 3: Collinearity & Spend Model (Linear, Ridge, Lasso)
    # ------------------------------------------------------------------
    print("\n--- Task 3(a): Viewing Collinearity Matrix ---")
    corr_mat = subs[CORR_FEATURES].corr()
    print(corr_mat.round(3).to_string())

    print("\nFeature pairs with |r| > 0.90:")
    for i in range(len(CORR_FEATURES)):
        for j in range(i + 1, len(CORR_FEATURES)):
            f1, f2 = CORR_FEATURES[i], CORR_FEATURES[j]
            r_val = corr_mat.loc[f1, f2]
            if abs(r_val) > 0.90:
                print(f"  {f1} -- {f2}: {r_val:.3f}")

    # Filter to retained subscribers (churned == 0) for next-cycle spend regression
    active_df = subs[subs["churned"] == 0].copy()
    X_spend = active_df[SPEND_FEATURES]
    y_spend = active_df["next_cycle_recharge_inr"].astype(float)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_spend, y_spend, test_size=0.20, random_state=42
    )
    print(f"\n--- Task 3(b): Spend Regression Split (churned == 0) ---")
    print(f"Train rows: {len(X_tr)} | Test rows: {len(X_te)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", LinearRegression()),
    ])
    lr_cv_r2 = GridSearchCV(lr_pipe, param_grid={}, cv=5, scoring="r2").fit(X_tr, y_tr).best_score_
    lr_pipe.fit(X_tr, y_tr)

    ridge_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_gs.fit(X_tr, y_tr)
    best_ridge = ridge_gs.best_estimator_

    lasso_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_gs.fit(X_tr, y_tr)
    best_lasso = lasso_gs.best_estimator_

    print("\nModel Comparison (CV R2 and Held-Out Test Metrics):")
    for label, pipe, best_a, cv_score in [
        ("LinearRegression", lr_pipe, "N/A", lr_cv_r2),
        ("Ridge", best_ridge, ridge_gs.best_params_["reg__alpha"], ridge_gs.best_score_),
        ("Lasso", best_lasso, lasso_gs.best_params_["reg__alpha"], lasso_gs.best_score_),
    ]:
        preds = pipe.predict(X_te)
        te_r2 = r2_score(y_te, preds)
        te_mae = mean_absolute_error(y_te, preds)
        te_rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
        print(
            f"  {label:16s} | alpha={str(best_a):5s} | CV R2={cv_score:.4f} | "
            f"Test R2={te_r2:.4f} | MAE={te_mae:.2f} | RMSE={te_rmse:.2f}"
        )

    # Task 3(c): Zeroed Lasso coefficients
    lasso_coefs = pd.Series(best_lasso.named_steps["reg"].coef_, index=SPEND_FEATURES)
    zero_feats = lasso_coefs[lasso_coefs == 0.0].index.tolist()
    print("\n--- Task 3(c): Lasso Coefficients ---")
    for feat, coef in lasso_coefs.items():
        print(f"  {feat:24s}: {coef:+.4f}")
    print(f"Features with exact zero coefficient in Lasso: {zero_feats}")

    # Task 3(d): Coefficient Stability Across Five 80% Subsamples
    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")
    lr_hours_coefs = []
    ridge30_hours_coefs = []

    for seed in range(5):
        sub_X = X_tr.sample(frac=0.80, random_state=seed)
        sub_y = y_tr.loc[sub_X.index]

        m_lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(sub_X, sub_y)
        m_rg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(sub_X, sub_y)

        lr_hours_coefs.append(float(m_lr.named_steps["reg"].coef_[hours_idx]))
        ridge30_hours_coefs.append(float(m_rg.named_steps["reg"].coef_[hours_idx]))

    print("\n--- Task 3(d): Coefficient Stability (hours_watched_per_week across 5 subsamples) ---")
    print(f"  LinearRegression coefs: {[round(c, 3) for c in lr_hours_coefs]}")
    print(
        f"  LinearRegression std  -> ddof=0: {np.std(lr_hours_coefs, ddof=0):.3f} | "
        f"ddof=1: {np.std(lr_hours_coefs, ddof=1):.3f}"
    )
    print(f"  Ridge(alpha=30) coefs : {[round(c, 3) for c in ridge30_hours_coefs]}")
    print(
        f"  Ridge(alpha=30) std   -> ddof=0: {np.std(ridge30_hours_coefs, ddof=0):.3f} | "
        f"ddof=1: {np.std(ridge30_hours_coefs, ddof=1):.3f}"
    )

    # ------------------------------------------------------------------
    # Task 4: Revenue at Risk on Part B Test Subscribers
    # ------------------------------------------------------------------
    print("\n--- Task 4: Top 15 Subscribers by Revenue at Risk (Test Set) ---")
    test_scores = pd.read_csv(TEST_SCORES_PATH)
    test_merged = test_scores.merge(
        subs[["subscriber_id", "segment_name"] + SPEND_FEATURES],
        on="subscriber_id",
        how="left",
    )

    test_merged["predicted_next_recharge_inr"] = np.round(
        best_ridge.predict(test_merged[SPEND_FEATURES]), 2
    )
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[priority_cols]
        .reset_index(drop=True)
    )
    top15.to_csv(PRIORITY_PATH, index=False)

    total_rar = float(top15["revenue_at_risk_inr"].sum())
    actual_churned_in_top15 = int(top15["churned"].sum())
    assert actual_churned_in_top15 >= 9, f"Expected >= 9 churned in top 15, got {actual_churned_in_top15}"

    print(top15.to_string(index=False))
    print(f"\nTop 15 total revenue at risk: INR {total_rar:,.2f}")
    print(f"Actual churners among Top 15: {actual_churned_in_top15} of 15 ({actual_churned_in_top15 / 15 * 100:.1f}%)")
    print(f"Wrote {PRIORITY_PATH} ({len(top15)} rows).")


if __name__ == "__main__":
    run_part_c()