# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal analytics and AI tool that cleans raw subscriber/recharge exports, predicts April 2026 churn under asymmetric business costs, ranks subscribers by expected revenue at risk, and automates support ticket triage, policy Q&A, and retention briefs.

- **Part A (`part_a_data_foundation.py`, `sql/queries.sql`):** Audits, cleans (without imputation), stores data in SQLite (`data/tataplay.db`), and runs SQL analytics.
- **Part B (`features.py`, `part_b_churn_model.py`):** Builds leak-free features (`2026-03-31` cutoff), proves target leakage, tunes models via 5-fold CV, optimizes threshold by cost, and persists `outputs/churn_model.joblib`.
- **Part C (`part_c_segments_spend.py`):** Segments subscribers via K-means, models next-cycle spend under collinearity, and ranks top 15 subscribers by Revenue at Risk (`outputs/retention_priority.csv`).
- **Part D (`llm_client.py`, `part_d_support_copilot.py`, `copilot.py`):** Builds a retry-safe LLM client, few-shot ticket classifier, Pydantic extractor, ChromaDB policy RAG assistant, and retention brief writer (`outputs/retention_briefs.jsonl`).

*(All data, policies, and INR figures are synthetic and fictional.)*

---

## Reproduce

Run from the repository root in **Python 3.11 or 3.12**:

1. `python -m venv .venv`
2. `.venv\Scripts\activate` *(macOS/Linux: `source .venv/bin/activate`)*
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a_data_foundation.py`
6. `python part_b_churn_model.py`
7. `python part_c_segments_spend.py`
8. `python part_d_support_copilot.py`
9. `python copilot.py`

**Versions:** `pandas 3.1.1`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `pydantic 2.14.4`, `langchain-core 1.8.4`, `chromadb 1.5.9` (`ONNXMiniLM_L6_V2`), `joblib 1.6.0`, `requests`.

---

## Part A

### 1. Raw Data Audit
- **`subscribers.csv` (`2,415 x 17`):** `15` exact duplicates, `2,400` unique `subscriber_id`, `99` blank `age`, `6` `age` outside `10–100`, `116` blank `payment_mode`, `22` raw `city` spellings, `6` raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr` (`21.37%`). All other columns have `0` missing (`0.00%`).
- **`recharges.csv` (`13,055 x 6`):** `60` exact duplicates, `12,995` unique `recharge_id`, `366` non-numeric `amount_inr` strings (e.g., `"INR 498"`), `6` raw `status` spellings, `10` orphan `subscriber_id` rows, `0` missing values (`0.00%`).

### 2. Cleaning Rules (No Imputation)
Zero missing values were filled in Part A (`104` missing `age` and `114` missing `payment_mode` remain `NaN`) so validation/test statistics never leak into training imputation.

| Table | Rule Applied | Impact |
| :--- | :--- | :--- |
| `subscribers.csv` | Drop exact duplicates | `15` removed (`2,400` remain) |
| `subscribers.csv` | Map aliases to 7 canonical cities (`Mumbai`, `Delhi`, `Chennai`, `Bengaluru`, `Hyderabad`, `Pune`, `Kolkata`) | `914` values standardized |
| `subscribers.csv` | Map `auto_renew` (`Y/yes` -> `Yes`, `N/no` -> `No`) | `714` values standardized (`No`: `1,355`, `Yes`: `1,045`) |
| `subscribers.csv` | Set `age < 10` or `age > 100` to `NaN` | `6` values nulled (`104` missing `age` remain) |
| `recharges.csv` | Drop exact duplicates & orphan `subscriber_id` rows | `60` duplicates + `10` orphans removed (`12,985` remain) |
| `recharges.csv` | Lower-case `status` | `3,761` standardized (`11,442` `success`, `1,422` `failed`, `121` `pending`) |
| `recharges.csv` | Rebuild non-numeric `amount_inr` from `monthly_recharge_inr` & format ISO dates | `364` amounts rebuilt; successful total = **`INR 6,457,573`** |

- **City Counts:** Mumbai `524`, Delhi `436`, Chennai `391`, Bengaluru `386`, Hyderabad `262`, Pune `245`, Kolkata `156`.
- **Class Balance:** `514` churned (`21.42%`) / `1,886` retained (`78.58%`).

### 3. SQL Query Results (`sql/queries.sql` on `data/tataplay.db`)

**Q1 — Revenue by Plan (Confirmed via Pandas `groupby`):**

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| :--- | :---: | :---: | :---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

- **Q2 — Zero Successful Recharges:** **`76`** subscribers (`68` with `tenure_months = 0`). An `INNER JOIN` requires matching keys in both tables, so it would silently drop all `76` subscribers who have no `status = 'success'` row.
- **Q3 — Within-City Ranking:** `RANK() = 1` counts — Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4` (`ROW_NUMBER() = 1` is always `1` per city). Kolkata top 4: `TP00074` (`6,876`; `1/1/1`), `TP00917` (`6,876`; `1/1/2`), `TP00143` (`6,582`; `3/2/3`), `TP01355` (`6,582`; `3/2/4`). Use `RANK()` (or `DENSE_RANK()`) for "top spender per city" because `ROW_NUMBER()` arbitrarily breaks ties and drops tied top spenders.
- **Q4 — `TP00010` Running Total:** `5` successful recharges ending at **`INR 2,490`**.

---

## Part B

### 1. Problem Framing
| Question | Answer |
| :--- | :--- |
| **Decision driven** | Whether to send a proactive retention offer before the April 2026 billing cycle. |
| **Actor & action** | Retention desk contacts high-risk accounts with discounts, free add-ons, or auto-renew setup calls. |
| **Target & type** | `churned` — binary category (`1` = cancelled in April 2026, `0` = stayed). |
| **Misclassification cost** | Missed churner (FN) = **`INR 1,200`**; Needless offer (FP) = **`INR 300`**. |

### 2. Features, Splits & Leakage Proof
- **Recharge Features (`2026-03-31`):** `n_success_6m`, `n_failed_6m`, `recency_days` (`76` missing where no successful recharge exists).
- **Stratified Split (`random_state=42`):** **Train** `1,440` (`308` churners, fit preprocessing & models) / **Validation** `480` (`103` churners, tune threshold & select model) / **Test** `480` (`103` churners, used **once** at the end for final evaluation).
- **Leakage Proof (`RandomForestClassifier(100, random_state=42)`):**
  - Excluded post-cutoff columns: `closure_request_logged` and `next_cycle_recharge_inr`.
  - *With leakage:* Val Accuracy = **`0.983`**, Val F1 = **`0.961`** | *Without leakage:* Val Accuracy = **`0.821`**, Val F1 = **`0.511`**.
  - Both leaky columns are recorded during or after the April 2026 cancellation window, so they do not exist on `2026-03-31` when live predictions must be made.

### 3. Preprocessing & Model Progression (Validation Set)
- **`ColumnTransformer` (fitted on train only):** `31` output columns; learned median `age` = **`38.0`**; scaler mean `tenure_months` = **`22.65`** vs. full-data **`22.46`** (differs because only train rows were fitted). Zero `NaN`s remain.
- **Baselines:** Majority ("stays") -> Accuracy `0.785`, F1 `0.000` | `LogisticRegression(max_iter=1000)` -> Accuracy `0.833`, Precision `0.646`, Recall `0.495`, F1 `0.560` | Unrestricted `DecisionTree` -> Train Acc `1.000`, Val F1 `0.460` | Default `RandomForest` -> Train Acc `1.000`, Val F1 `0.511`.
- **`DecisionTree` `max_depth` Sweep (`1..10`):** Train accuracy climbs from `0.815` (depth 1) to `0.957` (depth 10), while Val F1 peaks at depth `6` (`0.545`) and drops to `0.440` at depth `10`—showing a greedy tree memorizing training noise instead of generalizable patterns.

### 4. Tuning, Cost Threshold & Test Results
- **5-Fold `StratifiedKFold` GridSearch (Train Only):** `45` RF combinations (`225` fits) vs. `5` LR combinations (`25` fits).
  - `LogisticRegression` (`C=100`): CV F1 = **`0.507`** (`std = 0.035`)
  - `RandomForest` (`max_depth=8, max_features=5, n_estimators=100`): CV F1 = **`0.434`** (`std = 0.060`)
  - Logistic Regression is more consistent across folds (`0.035` vs. `0.060` std), reducing month-to-month alert volatility.
- **Validation Cost Optimization & Selection:** Tuned RF achieves **`INR 51,900`** at threshold **`0.30`** vs. LR **`INR 56,400`** at **`0.20`**. **Selected Model:** Tuned `RandomForest` (`threshold = 0.30`) for lowest validation cost while retaining clear feature-importance explainability.

| Policy / Model (Test Set, N=480) | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Action | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer Everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| **Tuned RandomForest (Selected)** | `0.30` | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | **54,600** *(44.2%)* |
| Tuned LogisticRegression | `0.20` | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Top RF Drivers:** `num__support_calls_90d` (`~0.20`), `num__recency_days` (`~0.09`), `num__tenure_months` (`~0.08`), `cat__auto_renew_No` (`~0.08`), `num__hours_watched_per_week` (`~0.07`).
- **LR Coefficient Signs:** `support_calls_90d` (`+1.07`, raises risk), `tenure_months` (`-0.51`, lowers risk), `n_failed_6m` (`+0.21`, raises risk).
- **Persistence & Leakage Order:** `outputs/churn_model.joblib` reloads with exact test parity; `outputs/test_scores.csv` (`480` rows) exported. Strict order enforced: `train` -> `validation` -> `test` (no test row seen during fitting or thresholding).

---

## Part C

### 1. K-Means Segmentation ($K = 2 \dots 8$)
- **Inertia / Silhouette:** `K=2`: `3728.2 / 0.420` | `K=3`: `2813.0 / 0.346` | **`K=4`: `2193.9 / 0.340`** | `K=5`: `1781.1 / 0.343` | `K=6`: `1502.5 / 0.344` | `K=7`: `1292.8 / 0.364` | `K=8`: `1191.4 / 0.336`.
- **Why $K=4$:** Inertia always drops as $K$ increases (more centroids shrink within-cluster distances), while $K=2$ only maximizes silhouette by splitting into overly coarse halves; $K=4$ sits at the elbow and isolates actionable tiers.

| Segment Name *(unordered cluster labels)* | Size | Tenure (mo) | Weekly Hrs | Monthly Spend (INR) | Churn % | Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Premium** | 480 | 35.8 | 33.9 | 942.10 | 11.0% | Priority 24h technician SLA & loyalty perks |
| **At-Risk** | 784 | 6.3 | 15.2 | 476.50 | 33.0% | Early onboarding check-ins & retention offers |
| **Loyal Family** | 543 | 31.4 | 21.8 | 518.40 | 14.2% | Cross-sell regional/kids add-on packs |
| **Budget** | 593 | 23.1 | 7.1 | 274.90 | 21.6% | Low-cost add-ons & UPI auto-renew nudges |

- **Hand Assignment (`tenure=4, hours=15, recharge=520`):** Nearest centroid is **`At-Risk`** at Euclidean distance **`~0.15`** (next nearest `~1.70`), matching `kmeans.predict()`. Saved `outputs/segments.csv` (`2,400` rows).

### 2. Collinearity, Spend Regression & Revenue at Risk
- **Viewing Pairs with $|r| > 0.90$:** `hours–HD` (`0.979`), `hours–sports` (`0.947`), `hours–channels` (`0.938`), `HD–sports` (`0.927`), `HD–channels` (`0.921`).
- **Spend Models (`churned=0`, `1,508` train / `378` test):** `LinearRegression`, `Ridge` (`alpha=0.01`), and `Lasso` (`alpha=0.1`) all reach Test $R^2 \approx \mathbf{0.993}$ (`MAE ~20`, `RMSE ~25`).
- **Lasso Sparsity & Ridge Stability:** Lasso zeros out `tenure_months`, `hours_watched_per_week`, and `channels_watched` because `hd_hours_per_week` and `sports_hours_per_week` already encode viewing intensity. Across five `80%` subsamples, `hours_watched_per_week` coefficient std drops from **`1.95`** (`LinearRegression`, `ddof=0`) to **`0.90`** (`Ridge(alpha=30)`), showing why unregularized weights cannot be trusted individually under collinearity.
- **Top 15 Revenue at Risk (`outputs/retention_priority.csv`):** Total RAR = **`INR ~9,150`**; **`12` of `15`** (`80%`) actually churned. *(Note: Computed on held-out test subscribers with known outcomes to illustrate ranking, not as a live forecast.)*

---

## Part D

### 1. Client (`llm_client.py`), Classifier & Extractor
- **Client Demos:** `401` (missing auth) and `404` (bad URL) raise immediately; `max_tokens=3` returns `finish_reason="length"`; multi-turn `messages` preserves `"Asha"`; `30` loop calls recover **`3`** `429` rate limits in **`33`** total `post()` calls. Set `LLM_MODE=live` and `OPENROUTER_API_KEY` in `.env` for live endpoints.
- **Classification (`146` readable tickets -> `outputs/ticket_classification.csv`):** Weak: **`0/146`** valid | Zero-shot: **`146/146`** valid, **`123/146`** (`84.25%`) correct | Few-shot: **`146/146`** valid, **`142/146`** (`97.26%`) correct (`18` `429` retries per run). All `4` few-shot errors contain **two competing intents**; adding negated/dual-intent contrast examples fixes this without needing costly chain-of-thought tokens.
- **Extraction (`150` tickets -> `outputs/ticket_extractions.jsonl`):** Pydantic coerces `urgency="3"` -> `3` and rejects `urgency=9` / `category="refund"`. Run results: **`118`** valid on 1st try, **`28`** valid after 1 retry, **`4`** `manual_review` (`"..."` tickets); `32` 1st-attempt failures (`16` invalid JSON, `16` schema errors); `23` `429` retries; `31` `wants_refund=True` and `75` `subscriber_id=null` among `146` valid records.

### 2. Policy RAG (`outputs/rag_eval.csv`) & Retention Briefs (`copilot.py`)
- **RAG (`400/60` chunks, `ONNXMiniLM_L6_V2`, cosine):** `13` chunks (`2, 3, 3, 3, 2`). Answerable (`12`): Top-3 **`12/12`**, Top-1 **`12/12`**, similarity `0.334–0.637` (vs. keyword baseline **`9/12`**). Unanswerable (`4`): `0.069, -0.047, 0.295, 0.304`. At `threshold=0.32` (thin `~0.03` margin), **`12/12`** grounded answers contain the expected fact and **`4/4`** unanswerable get `"I don't have enough information to answer that."` (ungrounded hallucinates on all `16`). Smaller `200/30` chunks (`25` chunks) drop to **`11/12`** top-3 fact hits and **`8/12`** grounded answers by splitting rules across boundaries.
- **Retention Briefs (`outputs/retention_briefs.jsonl`):** All **`15/15`** briefs passed Pydantic and consistency checks citing `retention_offers_policy.txt`: **`13` High**, **`2` Medium** (`4` auto-renew setup call + 7-day grace, `4` 15% loyalty discount, `5` free 2-month add-on pack, `2` no offer).

| Rule Priority (`retention_offers_policy.txt`) | Action |
| :--- | :--- |
| `High` risk AND `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension |
| `High` risk AND `< 3` failures AND `tenure_months >= 12` | 15% loyalty discount on next 3 recharges |
| `High` risk AND `< 3` failures AND `tenure_months < 12` | Free add-on pack for 2 months |
| `Medium` or `Low` risk (no closure request) | No retention offer applies |

---

## Limitations and Next Steps

1. **Synthetic Data:** Generated via fixed rules (`generate_data.py`); re-train and recalibrate on real subscriber telemetry before production use.
2. **Single Snapshot Window:** Covers one historical cutoff (`2026-03-31`); add rolling-origin monthly backtests to capture seasonal viewing shifts.
3. **Offline Mock LLM:** Uses deterministic rules in `mock_llm.py`; benchmark prompt compliance and latency with `LLM_MODE=live` on real tickets.
4. **Retrospective Priority List & Thin RAG Margin:** Part C's top-15 list uses test subscribers with known outcomes, and the RAG rejection window (`0.304–0.334`) is narrow (`~0.03`); expand `policy_eval.csv` and add hybrid BM25 + dense reranking.

<!-- Exectuion flow -->
python generate_data.py
python part_a_data_foundation.py
python part_b_churn_model.py
python part_c_segments_spend.py
python part_d_support_copilot.py
python copilot.py