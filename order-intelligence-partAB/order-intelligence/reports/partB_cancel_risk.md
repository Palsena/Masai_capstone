# Part B, Stage 2: Cancellation-Risk Classifier

## 1. Framing and Class-Imbalance Diagnostics

- **Positive class:** `cancelled == 1` (order cancelled before delivery).
- **Class counts (training set, $n = 9,568$):** `0` (completed) = `8,942`, `1` (cancelled) = `626` (`6.54%`).
- **Class counts (test set, $n = 2,392$):** `0` (completed) = `2,235`, `1` (cancelled) = `157` (`6.56%`).
- **Dummy ('never cancelled') accuracy:** `93.46%` on train, `93.44%` on test.
- **No-skill Precision-Recall AUC (positive rate):** `0.0654` on train, `0.0656` on test.
- **Why PR-AUC is preferred over accuracy and ROC-AUC:** Because ~93.5% of orders are completed, a trivial 'never cancelled' classifier achieves >93% accuracy while catching zero cancellations, and ROC-AUC can appear deceptively optimistic because its false-positive rate denominator is dominated by abundant true negatives. Precision-Recall AUC focuses directly on the rare positive class by measuring how much precision is preserved as recall increases, aligning with the operational cost of calling customers.

## 2. Leakage Audit with Evidence

- **Leaky logistic regression test ROC-AUC (with `refund_issued` and `delivery_time_min` included):** **`0.9986`** (reporting figure only).
- **Why these columns leak:** `refund_issued` is recorded only after a cancellation or post-delivery dispute occurs (in the data generator, 100% of cancelled orders receive a refund vs. 1% of completed orders), and `delivery_time_min` is realised only after delivery finishes; neither exists at order confirmation time. Both columns are removed from all models below.

### Updated Leakage Register for Order-Time Cancellation Classification

| Column | Disposition | Reason / Availability at Order Time |
| :--- | :--- | :--- |
| `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `is_value_outlier` | Excluded / Replaced | Same as Stage 1 (`restaurant_id` -> `restaurant_freq` + restaurant table; `order_ts` -> cyclical hour + peak flag). |
| `cancelled` | Excluded (target) | Classification target itself. |
| `refund_issued` | Excluded (leaky) | Post-outcome refund flag; unavailable at order time (causes ~0.99+ spurious ROC-AUC). |
| `delivery_time_min` | Excluded (leaky) | Actual realised delivery duration; unknown at order time. |
| `prep_time_min` | **Kept** | Treated as live restaurant kitchen prep estimate at order time (consistent with Stage 1 and Part E). |
| `rider_load` | **Kept** | Treated as live active-order rider load in the dispatch zone at order time (consistent with Stage 1 and Part E). |

## 3. Baseline Logistic Regression (Default vs. Class-Weighted)

Both models use `OneHotEncoder(drop='first', handle_unknown='ignore')` and are evaluated on `data/test.csv` at threshold `0.50`. Hand-computed precision, recall, and F1 from confusion-matrix cells matched `scikit-learn` library values to within `1e-12`.

| Model (Threshold = 0.50) | TN | FP | FN | TP | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (default) | 2,225 | 10 | 144 | 13 | 0.5652 | 0.0828 | 0.1444 |
| Logistic Regression (`class_weight='balanced'`) | 1,660 | 575 | 46 | 111 | 0.1618 | 0.7070 | 0.2633 |

### Predicted Probabilities vs. Hard Class Predictions (Five Test Orders, Default LR)

| `order_id` | Actual `cancelled` | Predicted Probability `P(y=1)` | Hard Prediction (`>= 0.50`) |
| ---: | :---: | ---: | :---: |
| 102179 | 1 | 0.9067 | 1 |
| 102996 | 1 | 0.8134 | 1 |
| 111889 | 0 | 0.5245 | 1 |
| 108129 | 1 | 0.0846 | 0 |
| 106147 | 0 | 0.0000 | 0 |

Even for elevated-risk orders (e.g., 25%–45% cancellation probability), the default 0.50 cutoff outputs class `0`, which hides substantial risk differentiation that predicted probabilities preserve for cost-aware thresholding.

## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison

All five approaches were evaluated on the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits of `data/train.csv`. For approach (c), `SMOTE` runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled.

| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Fold SD) | CV ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) Logistic Regression (default) **(selected)** | 0.5338 | 0.0528 | 0.0943 | 0.2679 | 0.0248 | 0.7794 |
| (b) Logistic Regression (class_weight='balanced') | 0.1525 | 0.6949 | 0.2501 | 0.2639 | 0.0276 | 0.7778 |
| (c) Logistic Regression + SMOTE (imblearn Pipeline) | 0.1536 | 0.6901 | 0.2513 | 0.2578 | 0.0188 | 0.7760 |
| (d) Random Forest (class_weight='balanced') | 0.2011 | 0.5431 | 0.2934 | 0.2520 | 0.0275 | 0.7662 |
| (e) XGBoost (scale_pos_weight) | 0.1757 | 0.5798 | 0.2696 | 0.2545 | 0.0206 | 0.7606 |

**Selection decision:** The top two approaches (`(a) Logistic Regression (default)` at `0.2679` and `(b) Logistic Regression (class_weight='balanced')` at `0.2639`) differ by `0.0040`, which is smaller than one fold standard deviation (`0.0248`) — a statistical near-tie. Following the pre-committed selection rule (highest mean CV PR-AUC), we select **`(a) Logistic Regression (default)`**.

## 5. Interpretable Decision Tree, Pruning, and Root Gini Check

- **Root Gini impurity verification:** Hand-computed $1 - (p_0^2 + p_1^2) = 0.122291610$ vs. `tree_.impurity[0] = 0.122291610` (abs diff `1.110e-16 < 1e-9`, assertion passed).

| Tree Configuration | Train PR-AUC | Test PR-AUC | Train - Test Gap |
| :--- | ---: | ---: | ---: |
| Unpruned Decision Tree (`max_depth=None`) | 1.0000 | 0.0754 | +0.9246 |
| Pruned Decision Tree (`max_depth=4, min_samples_leaf=50`) | 0.2255 | 0.1541 | +0.0714 |

Pruning reduced the train–test PR-AUC overfitting gap from `0.9246` to `0.0714` while raising test PR-AUC from `0.0754` to `0.1541`.

### Pruned Decision Tree Rules (Depth <= 4)

```text
|--- distance_km <= 1.41
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.10
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.10
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.07
|   |   |   |--- order_value_inr <= 0.03
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.03
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.07
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 0
|--- distance_km >  1.41
|   |--- rider_load <= 0.36
|   |   |--- order_value_inr <= -0.03
|   |   |   |--- payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.03
|   |   |   |--- rider_load <= -0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  -0.36
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.15
|   |   |   |--- hour_sin <= -0.48
|   |   |   |   |--- class: 0
|   |   |   |--- hour_sin >  -0.48
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.15
|   |   |   |--- hour <= -1.03
|   |   |   |   |--- class: 0
|   |   |   |--- hour >  -1.03
|   |   |   |   |--- class: 0
```

## 6. Cost-Sensitive Threshold Tuning (`FN = INR 120`, `FP = INR 15`)

Sweeping thresholds `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities of `(a) Logistic Regression (default)` selected **`threshold = 0.11`** (OOF expected cost `5711.22` INR per 1,000 orders), saved to `models/cancel_threshold.json`. Below is the test-set evaluation (`PR-AUC = 0.2812`, `ROC-AUC = 0.8056`):

| Threshold | Expected Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cost-optimal (`0.11`, chosen on OOF) | 5625.00 | 0.5159 | 0.2189 | 1,946 | 289 | 76 | 81 |
| Default (`0.50`) | 7286.79 | 0.0828 | 0.5652 | 2,225 | 10 | 144 | 13 |

## 7. SHAP Explanations (XGBoost TreeExplainer)

### Global Feature Importance (Top 5 by Mean Absolute SHAP Value)

| Rank | Feature | Mean `|SHAP|` (log-odds) |
| :---: | :--- | ---: |
| 1 | `rider_load` | 0.4691 |
| 2 | `distance_km` | 0.4244 |
| 3 | `order_value_inr` | 0.4238 |
| 4 | `payment_mode_cod` | 0.4206 |
| 5 | `promo_used` | 0.1894 |

### Local Explanations for Three Test Orders (Additivity Verified `< 1e-4`)

- **Highest risk (`order_id=111896`, actual `cancelled=0`, `P=0.9365`):**
  - Base value = `+0.1059`, Top 3 contributions: `distance_km` (+1.2703), `weather_heavy_rain` (+0.7919), `rider_load` (+0.3944).
  - Additivity check: `base + sum(SHAP) = +2.691237` vs. raw margin `+2.691237` (diff `7.153e-07 < 1e-4`).
  - *Operations summary:* For order `111896` (predicted cancellation probability `93.7%`), the primary driver `distance_km` (+1.270 log-odds) pushes cancellation risk sharply upward, signalling an immediate proactive confirmation call.

- **Median risk (`order_id=103187`, actual `cancelled=0`, `P=0.2726`):**
  - Base value = `+0.1059`, Top 3 contributions: `rider_load` (+0.5186), `distance_km` (-0.5167), `order_value_inr` (-0.4918).
  - Additivity check: `base + sum(SHAP) = -0.981519` vs. raw margin `-0.981519` (diff `2.980e-07 < 1e-4`).
  - *Operations summary:* For order `103187` (predicted cancellation probability `27.3%`), the primary driver `rider_load` (+0.519 log-odds) pushes cancellation risk sharply upward, signalling an immediate proactive confirmation call.

- **Lowest risk (`order_id=103706`, actual `cancelled=0`, `P=0.0299`):**
  - Base value = `+0.1059`, Top 3 contributions: `rider_load` (-1.0338), `avg_prep_min` (-0.5220), `promo_used` (-0.4356).
  - Additivity check: `base + sum(SHAP) = -3.478585` vs. raw margin `-3.478585` (diff `4.768e-07 < 1e-4`).
  - *Operations summary:* For order `103706` (predicted cancellation probability `3.0%`), the primary driver `rider_load` (-1.034 log-odds) pulls cancellation risk downward, signalling standard automated dispatch without intervention.

## 8. Saved Artefacts

- **`models/cancel_pipeline.joblib`:** `0.003` MB (under 25 MB limit; SHA-256 `a232f0c53b3e593d87d91c86b91ff18bba046adbaf990c535c89686476852fef`), starting with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` and verified on 5 test rows.
- **`models/cancel_threshold.json`:** Stores the OOF-tuned threshold and business cost parameters.
