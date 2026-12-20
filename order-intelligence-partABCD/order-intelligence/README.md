# Order Intelligence Platform

End-to-end food-delivery Order Intelligence repository built across a 20-day engineering sprint (1 December 2026 to 20 December 2026). All datasets are synthetic and generated deterministically by `data/generate_data.py` (seed 2026).

## Environment and Stack

- **Runtime**: Python 3.11.2 (Linux CPU)
- **Pinned dependencies** (`requirements.txt`): `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `xgboost==3.2.0`, `imbalanced-learn==0.14.2`, `shap==0.51.0`, `torch==2.16.0` (CPU wheel), `chromadb==1.5.9`, `sentence-transformers==6.3.0`, `transformers==5.27.1`.

## Reproducing Parts A, B, C, and D

Run from the repository root in order:

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_support_assistant.py
```

- **Part A (`scripts/partA_clean_and_audit.py`)**: Cleans `data/orders.csv`, runs post-cleaning assertions, creates the stratified 80/20 split (`seed=42`), flags value outliers and imputes missing values using train-only statistics, verifies pandas vs. NumPy aggregations within `1e-6`, runs EDA and hypothesis tests, and writes `reports/partA_data_audit.md`.
- **Part B Stage 1 (`scripts/partB_eta.py`)**: Trains and tunes ETA regression models (`src/features.py`), verifies full linear design-matrix rank, logs 16 runs to `experiments/experiment_log.csv`, saves `models/eta_pipeline.joblib`, and writes `reports/partB_eta_model.md`.
- **Part B Stage 2 (`scripts/partB_cancel.py`)**: Runs the cancellation leakage audit, stratified 5-fold CV across 5 imbalance strategies (with `SMOTE` inside `imblearn.pipeline.Pipeline`), pruned decision tree + Gini verification, OOF business-cost threshold sweep (`models/cancel_threshold.json`), SHAP explanations, saves `models/cancel_pipeline.joblib`, and writes `reports/partB_cancel_risk.md`.
- **Part B Stage 3 (`scripts/partB_neural.py`)**: Trains the PyTorch `CancelMLP` challenger with `ReduceLROnPlateau` and early stopping, verifies parameter count and checkpoint reload (`models/cancel_mlp.pt`), compares against Stage 2 on the test set, and writes `reports/partB_neural_challenger.md`.
- **Part C (`scripts/partC_customer_intelligence.py`)**: Runs K-Means segmentation ($K=2..7$ with Dunn index) and PCA on `customers.csv`, evaluates Z-score, IQR, and Isolation Forest anomaly detection against `anomaly_truth.csv`, builds the item-based collaborative filter on `interactions.csv`, and writes `reports/partC_customer_intelligence.md`.
- **Part D (`scripts/partD_build_index.py`, `scripts/partD_support_assistant.py`)**: Builds the persisted cosine ChromaDB index (`chroma_store/`, gitignored) over `data/help_center.json` with `sentence-transformers/all-MiniLM-L6-v2`, evaluates zero-shot vs. few-shot ticket triage with `Qwen/Qwen2.5-0.5B-Instruct`, compares Dense, BM25, Hybrid RRF (`k=60`), and Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) retrieval, sweeps the OOS similarity threshold on `data/oos_questions.json`, verifies input/output guardrails (`guardrails/`), runs the 5-dimension QA judge plus human comparison, and writes `reports/partD_support_assistant.md`.
  - *Note*: Set `USE_LLM_STUB=1` to run with the deterministic stub if a machine lacks memory for `Qwen/Qwen2.5-0.5B-Instruct`.

## Data Dictionary

### `data/orders.csv` (12,400 raw rows: 12,000 unique orders + 400 exact duplicates)

| Column | Raw Type | Clean Type | Description |
| :--- | :--- | :--- | :--- |
| `order_id` | int | int | Unique order identifier (`100001` to `112000`). |
| `customer_id` | int | int | Foreign key referencing `customers.csv` (`1` to `1800`). |
| `restaurant_id` | int | int | Foreign key referencing `restaurants.csv` (`1` to `240`). |
| `order_ts` | string (mixed formats) | datetime | Order timestamp (`2026-01-01 00:00` to `2026-04-30 23:59`); 20% stored as `dd/mm/YYYY HH:MM` and 80% as `YYYY-mm-dd HH:MM`. |
| `city` | string | string | Delivery city; raw file contains case, whitespace, and `"Bangalore"` spelling variants of `Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, and `Pune`. |
| `items` | int | int | Number of items in the order; raw file contains 25 impossible rows with `items == 0` and 120 injected large-basket anomalies (`25` to `39`). |
| `order_value_inr` | object (numeric/text) | float | Order value in Indian Rupees; 10% stored as formatted text (e.g., `INR 1,240`) and 120 injected anomalies (`14,000` to `39,999`). |
| `distance_km` | float | float | Delivery distance in kilometres; ~4% missing and 15 impossible rows with `-1.0`. |
| `prep_time_min` | float | float | Restaurant preparation time in minutes; ~3% missing. |
| `rider_load` | float | float | Concurrent orders assigned to the rider; ~3% missing. |
| `weather` | string | string | Weather condition (`clear`, `rain`, `heavy_rain`); 240 rows encoded as literal string `"NA"`. |
| `payment_mode` | string | string | Payment method (`upi`, `card`, `cod`, `wallet`). |
| `promo_used` | int | int | Binary indicator (`1` if a promo code was applied, `0` otherwise). |
| `delivery_time_min` | float | float | Actual delivery time in minutes (ETA regression target). |
| `cancelled` | int | int | Binary cancellation outcome (`1` if cancelled, `0` otherwise; ~6.53% positive rate on clean data). |
| `refund_issued` | int | int | Binary post-outcome refund flag; intentionally leaky for cancellation modelling (excluded from all pre-delivery predictors). |

### Other Data Files

- `data/generate_data.py`: Deterministic synthetic data generator (seed 2026) producing all eight raw dataset files.
- `data/restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier`.
- `data/customers.csv`: 1,800 customers across three latent segments with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list for the 120 injected extreme-basket anomalous orders (for Part C evaluation).
- `data/interactions.csv`: 19,694 user-restaurant ratings (`user_id`, `restaurant_id`, `rating`) over 3,000 panel users (distinct from `customers.csv`) and 80 restaurants (~91.79% sparse).
- `data/tickets.csv`: 600 customer support tickets (`ticket_id`, `text`, `category`) balanced across six issue categories.
- `data/help_center.json`: 18 synthetic platform policy documents (`doc_id`, `text`) for Part D retrieval.
- `data/golden_set.json`: 16 evaluation questions paired with expected `expected_doc_id` values from `help_center.json`.
- `data/train.csv` and `data/test.csv`: Stratified 80/20 split (`seed=42`, stratified on `cancelled`) of cleaned orders with `is_value_outlier` added from training-set IQR fences; missing values preserved for cross-validation pipelines.
- `data/train_imputed.csv` and `data/test_imputed.csv`: Copies of `train.csv` and `test.csv` with missing values imputed using training-set medians (numeric) and mode (`weather`).
