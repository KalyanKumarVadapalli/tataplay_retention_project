"""part_b_churn_model.py -- Part B: Churn Prediction You Can Trust."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_FEATURES,
    NUMERIC_FEATURES,
    build_feature_table,
)

CLEAN_DIR = os.path.join("data", "clean")
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "churn_model.joblib")
SCORES_PATH = os.path.join(OUTPUT_DIR, "test_scores.csv")

COST_FN = 1200  # Missed churner (lost revenue)
COST_FP = 300   # Needless retention offer


def make_preprocessor(
    num_cols: list[str] = NUMERIC_FEATURES,
    cat_cols: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create the leak-free ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute confusion matrix counts, classification metrics, and business cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = int(COST_FN * fn + COST_FP * fp)
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cost": cost,
    }


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, int, pd.DataFrame]:
    """Sweep thresholds from 0.10 to 0.90 in steps of 0.05 to minimize validation cost."""
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        metrics = evaluate_predictions(y_true, y_pred)
        rows.append({"threshold": float(thr), **metrics})
    curve_df = pd.DataFrame(rows)
    best_row = curve_df.sort_values(["cost", "threshold"], ascending=[True, True]).iloc[0]
    return float(best_row["threshold"]), int(best_row["cost"]), curve_df


def run_part_b() -> None:
    """Execute Part B pipeline: feature build, split, leakage check, tuning, thresholding, test eval."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    # ------------------------------------------------------------------
    # Task 1 & 2(a): Feature table & class balance
    # ------------------------------------------------------------------
    df = build_feature_table(subs, rech)
    y = df["churned"].astype(int).values
    n_total = len(df)
    n_churn = int(y.sum())
    print("--- Task 1 & 2(a): Target & Recharge Features ---")
    print(f"Class balance: {n_churn} of {n_total} churned ({n_churn / n_total * 100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())} subscribers")

    # ------------------------------------------------------------------
    # Task 2(b): Three-way stratified split (60% train / 20% val / 20% test)
    # ------------------------------------------------------------------
    idx_all = np.arange(n_total)
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.25, stratify=y[idx_trainval], random_state=42
    )

    train_df = df.iloc[idx_train].reset_index(drop=True)
    val_df = df.iloc[idx_val].reset_index(drop=True)
    test_df = df.iloc[idx_test].reset_index(drop=True)

    y_train = train_df["churned"].astype(int).values
    y_val = val_df["churned"].astype(int).values
    y_test = test_df["churned"].astype(int).values

    print("\n--- Task 2(b): Split Sizes ---")
    print(
        f"Train / Val / Test rows: {len(train_df)} / {len(val_df)} / {len(test_df)} "
        f"with churners: {int(y_train.sum())} / {int(y_val.sum())} / {int(y_test.sum())}"
    )

    # ------------------------------------------------------------------
    # Task 2(c): Data Leakage Experiment
    # ------------------------------------------------------------------
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_cols = leaky_num + leaky_cat

    leaky_rf = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_rf.fit(train_df[leaky_cols], y_train)
    leaky_val_pred = leaky_rf.predict(val_df[leaky_cols])

    clean_rf_baseline = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_baseline.fit(train_df[ALL_FEATURES], y_train)
    clean_val_pred = clean_rf_baseline.predict(val_df[ALL_FEATURES])

    print("\n--- Task 2(c): Leakage Proof (Validation Set) ---")
    print(f"Leakage columns excluded: {LEAKAGE_FEATURES}")
    print(
        f"With leakage    -> Accuracy: {accuracy_score(y_val, leaky_val_pred):.4f}, "
        f"Churn F1: {f1_score(y_val, leaky_val_pred):.4f}"
    )
    print(
        f"Without leakage -> Accuracy: {accuracy_score(y_val, clean_val_pred):.4f}, "
        f"Churn F1: {f1_score(y_val, clean_val_pred):.4f}"
    )

    # ------------------------------------------------------------------
    # Task 3: Leak-Free Preprocessing Check
    # ------------------------------------------------------------------
    prep_check = make_preprocessor()
    X_train_trans = prep_check.fit_transform(train_df[ALL_FEATURES])
    X_val_trans = prep_check.transform(val_df[ALL_FEATURES])

    assert not np.isnan(X_train_trans).any(), "NaNs remain in transformed train set!"
    assert not np.isnan(X_val_trans).any(), "NaNs remain in transformed val set!"

    num_imputer = prep_check.named_transformers_["num"].named_steps["imputer"]
    num_scaler = prep_check.named_transformers_["num"].named_steps["scaler"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")

    learned_median_age = float(num_imputer.statistics_[age_idx])
    scaler_mean_tenure = float(num_scaler.mean_[tenure_idx])
    full_mean_tenure = float(df["tenure_months"].mean())

    print("\n--- Task 3: Preprocessing Verification ---")
    print(f"Transformed output columns: {X_train_trans.shape[1]}")
    print(f"Learned median age (train only): {learned_median_age:.1f}")
    print(f"Scaler mean tenure (train only): {scaler_mean_tenure:.2f} vs full-data mean: {full_mean_tenure:.2f}")
    print("Verified zero NaNs after transform on train and validation sets.")

    # ------------------------------------------------------------------
    # Task 4: Baseline, Simple Models, and Overfitting Sweep
    # ------------------------------------------------------------------
    print("\n--- Task 4: Baseline & Simple Models (Validation Set) ---")
    maj_pred = np.zeros_like(y_val)
    print(
        f"Majority baseline ('stays') -> Accuracy: {accuracy_score(y_val, maj_pred):.3f}, "
        f"Churn F1: {f1_score(y_val, maj_pred, zero_division=0):.3f}"
    )

    lr_base = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(train_df[ALL_FEATURES], y_train)
    lr_val_pred = lr_base.predict(val_df[ALL_FEATURES])
    print(
        f"LogisticRegression(max_iter=1000) -> Accuracy: {accuracy_score(y_val, lr_val_pred):.3f}, "
        f"Precision: {precision_score(y_val, lr_val_pred):.3f}, "
        f"Recall: {recall_score(y_val, lr_val_pred):.3f}, "
        f"Churn F1: {f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(train_df[ALL_FEATURES], y_train)
    print(
        f"Unrestricted DecisionTree -> Train Acc: {accuracy_score(y_train, dt_unres.predict(train_df[ALL_FEATURES])):.3f}, "
        f"Val Churn F1: {f1_score(y_val, dt_unres.predict(val_df[ALL_FEATURES])):.3f}"
    )
    print(
        f"Default RandomForest      -> Train Acc: {accuracy_score(y_train, clean_rf_baseline.predict(train_df[ALL_FEATURES])):.3f}, "
        f"Val Churn F1: {f1_score(y_val, clean_val_pred):.3f}"
    )

    print("\nDecisionTree max_depth Sweep (1 to 10):")
    print("depth | train_acc | val_f1")
    for depth in range(1, 11):
        dt_d = Pipeline([
            ("prep", make_preprocessor()),
            ("clf", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ])
        dt_d.fit(train_df[ALL_FEATURES], y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(train_df[ALL_FEATURES]))
        va_f1 = f1_score(y_val, dt_d.predict(val_df[ALL_FEATURES]))
        print(f"{depth:5d} | {tr_acc:9.3f} | {va_f1:6.3f}")

    # ------------------------------------------------------------------
    # Task 5: Tune with Cross-Validation (Training Rows Only)
    # ------------------------------------------------------------------
    print("\n--- Task 5: Hyperparameter Tuning (5-Fold StratifiedKFold on Train) ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(train_df[ALL_FEATURES], y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"LogisticRegression (5 combos, 25 fits): best_params={lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor()),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(train_df[ALL_FEATURES], y_train)
    rf_best_idx = rf_grid.best_index_
    n_rf_combos = len(rf_grid.cv_results_["params"])
    print(
        f"RandomForest ({n_rf_combos} combos, {n_rf_combos * 5} fits): best_params={rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    # ------------------------------------------------------------------
    # Task 6: Cost-Based Threshold on Validation, Then Single Test Evaluation
    # ------------------------------------------------------------------
    print("\n--- Task 6: Validation Threshold Optimization & Test Evaluation ---")
    best_lr_pipe = lr_grid.best_estimator_
    best_rf_pipe = rf_grid.best_estimator_

    lr_val_probs = best_lr_pipe.predict_proba(val_df[ALL_FEATURES])[:, 1]
    rf_val_probs = best_rf_pipe.predict_proba(val_df[ALL_FEATURES])[:, 1]

    lr_thr, lr_val_cost, _ = find_optimal_threshold(y_val, lr_val_probs)
    rf_thr, rf_val_cost, _ = find_optimal_threshold(y_val, rf_val_probs)

    print(f"Validation optimal threshold -> RandomForest: {rf_thr:.2f} (cost INR {rf_val_cost:,})")
    print(f"Validation optimal threshold -> LogisticRegression: {lr_thr:.2f} (cost INR {lr_val_cost:,})")

    # Select model strictly by lowest validation cost
    if rf_val_cost <= lr_val_cost:
        selected_name = "RandomForest"
        selected_pipe = best_rf_pipe
        selected_thr = rf_thr
    else:
        selected_name = "LogisticRegression"
        selected_pipe = best_lr_pipe
        selected_thr = lr_thr

    print(f"Selected model (by validation cost): {selected_name} @ threshold={selected_thr:.2f}")

    # Evaluate once on held-out test set
    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))
    print(f"Test Reference Policies -> No action: INR {no_action_cost:,} | Offer everybody: INR {offer_all_cost:,}")

    for name, pipe, thr in [
        ("RandomForest", best_rf_pipe, rf_thr),
        ("LogisticRegression", best_lr_pipe, lr_thr),
    ]:
        test_probs = pipe.predict_proba(test_df[ALL_FEATURES])[:, 1]
        test_preds = (test_probs >= thr).astype(int)
        m = evaluate_predictions(y_test, test_preds)
        print(
            f"Test [{name} @ {thr:.2f}] -> TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']} | "
            f"Precision={m['precision']:.3f}, Recall={m['recall']:.3f}, F1={m['f1']:.3f}, "
            f"Cost=INR {m['cost']:,} ({m['cost'] / no_action_cost * 100:.1f}% of no-action)"
        )

    sel_test_probs = selected_pipe.predict_proba(test_df[ALL_FEATURES])[:, 1]
    sel_test_preds = (sel_test_probs >= selected_thr).astype(int)
    sel_metrics = evaluate_predictions(y_test, sel_test_preds)
    assert sel_metrics["cost"] <= 0.60 * no_action_cost, "Selected model failed cost bar!"
    assert sel_metrics["recall"] >= 0.55, "Selected model failed recall bar!"
    assert sel_metrics["f1"] >= 0.50, "Selected model failed F1 bar!"

    # ------------------------------------------------------------------
    # Task 7: Explainability, Model Persistence, and Test Scores Output
    # ------------------------------------------------------------------
    print("\n--- Task 7: Feature Importances, Coefficients & Persistence ---")
    feature_names = best_rf_pipe.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.Series(
        best_rf_pipe.named_steps["clf"].feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    print("Top 5 RandomForest feature importances:")
    for fname, imp in rf_importances.head(5).items():
        print(f"  {fname}: {imp:.4f}")

    lr_coefs = pd.Series(
        best_lr_pipe.named_steps["clf"].coef_[0], index=feature_names
    )
    print("Selected LogisticRegression standardized coefficients:")
    for feat in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "cat__auto_renew_No"]:
        if feat in lr_coefs.index:
            print(f"  {feat}: {lr_coefs[feat]:+.4f}")

    # Persist selected model and verify exact reload parity
    joblib.dump(selected_pipe, MODEL_PATH)
    reloaded_pipe = joblib.load(MODEL_PATH)
    reloaded_probs = reloaded_pipe.predict_proba(test_df[ALL_FEATURES])[:, 1]
    assert np.allclose(sel_test_probs, reloaded_probs, atol=1e-12), "Reloaded model predictions differ!"
    print(f"Saved {MODEL_PATH} and verified reloaded predictions match to 1e-12.")

    # Save test_scores.csv (480 rows)
    scores_out = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"],
        "churn_probability": sel_test_probs,
        "churned": y_test,
    })
    scores_out.to_csv(SCORES_PATH, index=False)
    print(f"Wrote {SCORES_PATH} ({len(scores_out)} rows).")


if __name__ == "__main__":
    run_part_b()