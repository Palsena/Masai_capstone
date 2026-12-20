# Order Intelligence Platform

End-to-end food-delivery Order Intelligence repository built across a 20-day engineering sprint (1 December 2026 to 20 December 2026). All datasets are synthetic and generated deterministically by `data/generate_data.py` (seed 2026).

## Environment and Stack

- **Runtime**: Python 3.11.2 (Linux CPU)
- **Pinned Part A dependencies** (`requirements.txt`): `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`

## Reproducing Part A

Run from the repository root:

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```

`scripts/partA_clean_and_audit.py` cleans `data/orders.csv`, runs all post-cleaning assertions, creates the stratified 80/20 train/test split (`seed=42`) before any statistical estimation, flags value outliers and imputes missing values using training-set-only statistics, verifies pandas and NumPy aggregations within `1e-6`, executes exploratory and hypothesis tests, and writes `reports/partA_data_audit.md`.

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
| `refund_issued` | int | int | Binary post-outcome refund flag; intentionally leaky for cancellation modelling (must be excluded from pre-delivery predictors). |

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

## Repository Layout

- `data/`: Raw generator, generated datasets, and Part A train/test CSVs.
- `src/`: Importable modules (`cleaning.py`, and future feature/modelling modules).
- `scripts/`: Runnable stage scripts (`partA_clean_and_audit.py`, and future Part B-E scripts).
- `reports/`: Markdown analysis reports (`partA_data_audit.md`).
- `experiments/`, `models/`, `prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/`: Reserved project directories matching the required repository structure.
