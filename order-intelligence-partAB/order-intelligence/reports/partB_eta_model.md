# Part B, Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

To show customers a delivery time they can trust, we frame ETA prediction as a supervised regression task predicting `delivery_time_min` (in minutes) using information available at order confirmation. The primary success metric is **Root Mean Squared Error (RMSE)** in minutes, which penalises large ETA misses that trigger delay credits and erode customer trust.

- **Baseline model:** Predicts the training-set mean delivery time (`53.99` minutes) for every order.
- **Baseline test RMSE (reporting figure only, not in experiment log):** `14.4557` minutes.
- **Success criterion (>= 30% RMSE reduction vs. baseline):** Test RMSE `<= 10.1190` minutes.
- **Final model result (`FINAL` row of `experiments/experiment_log.csv`):** `Lasso` achieved test RMSE **`4.6308` minutes** (MAE `3.5318` min, $R^2 = 0.8973$), a **`67.97%` reduction** over baseline — **MEETS** the 30% target.

## 2. Feature Engineering, Rank Verification, and Leakage Register

`src/features.py` implements `build_features(df, freq_counts)` wrapped as the first step of every pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. It joins `data/restaurants.csv` (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), extracts `hour`, `is_peak_hour` (19 to 21 inclusive), `hour_sin`, and `hour_cos` from `order_ts`, frequency-encodes `restaurant_id` from training-set counts (unseen IDs map to `0`; computing frequency counts once on the training set uses no target information and is leak-free), and creates the interaction `dist_x_rain` (`distance_km * rain_or_heavy_rain_indicator`) plus the binned feature `distance_band` (`short <= 3 km`, `medium (3, 7] km`, `long > 7 km`).

- **Linear-family design matrix rank check (`OneHotEncoder(drop='first', handle_unknown='ignore')`):** Computed rank with intercept column = **`32`**, total columns including intercept = **`32`** (full column rank confirmed).
- **One-hot baseline categories (dropped first level for linear models):** `city` = `'Bengaluru'`, `weather` = `'clear'`, `payment_mode` = `'card'`, `cuisine` = `'Biryani'`, `distance_band` = `'long'`.

### Leakage Register (`orders.csv`)

| Column | Disposition | Reason / Availability at Estimate Time |
| :--- | :--- | :--- |
| `order_id` | Excluded | Surrogate primary key with no generalisable predictive signal. |
| `customer_id` | Excluded | High-cardinality identifier; not used directly to prevent memorisation. |
| `restaurant_id` | Excluded (replaced) | Raw ID replaced by training-set `restaurant_freq` and joined `restaurants.csv` attributes. |
| `order_ts` | Excluded (replaced) | Raw timestamp replaced by `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |
| `delivery_time_min` | Excluded (target) | Regression target itself. |
| `cancelled` | Excluded | Post-order outcome unknown when showing ETA before checkout. |
| `refund_issued` | Excluded | Post-outcome leakage column strongly tied to cancellations and complaints. |
| `is_value_outlier` | Excluded | Part A audit diagnostic flag; excluded so serving requires only live order fields. |
| `prep_time_min` | **Kept** | Treated as the restaurant's live kitchen prep-time estimate available at checkout/dispatch; retained in Part B and Part E serving schema. |
| `rider_load` | **Kept** | Treated as the live active-order load in the dispatch zone at order time; retained in Part B and Part E serving schema. |

## 3. Linear Regression and KNN Cross-Validation

- **LinearRegression (5-fold CV):** Mean RMSE = `4.8697` min (SD `0.1085`), ETA validation RMSE = `5.0060` min.

### Three Largest Linear Regression Coefficients (by Absolute Value)

| Feature | Coefficient (min) | Interpretation |
| :--- | ---: | :--- |
| `weather_heavy_rain` | +13.9352 | Difference in minutes relative to baseline category `weather = 'clear'`. |
| `distance_km` | +11.2675 | Change in predicted delivery time (minutes) per +1 standard deviation increase in this scaled numeric feature. |
| `weather_rain` | +5.9989 | Difference in minutes relative to baseline category `weather = 'clear'`. |

### KNN 5-Fold Cross-Validation RMSE Across Odd `k` (3 to 31)

| `k` | Mean 5-Fold CV RMSE (min) | Fold SD (min) |
| ---: | ---: | ---: |
| 3 | 7.8477 | 0.0785 |
| 5 | 7.4640 | 0.0936 |
| 7 | 7.2965 | 0.1028 |
| 9 | 7.2312 | 0.1109 |
| 11 | 7.1907 | 0.1209 |
| 13 **(best)** | 7.1675 | 0.1258 |
| 15 | 7.1795 | 0.1137 |
| 17 | 7.1958 | 0.1178 |
| 19 | 7.2094 | 0.1196 |
| 21 | 7.2263 | 0.1190 |
| 23 | 7.2495 | 0.1182 |
| 25 | 7.2686 | 0.1209 |
| 27 | 7.2852 | 0.1177 |
| 29 | 7.3010 | 0.1252 |
| 31 | 7.3126 | 0.1267 |

## 4. Regularisation (Ridge, Lasso, ElasticNet)

Each regularised linear model was tuned by 5-fold CV over a 10-point logarithmic grid from `1e-4` to `1e3`.

| Model | Best `alpha` | Mean 5-Fold CV RMSE (min) | Fold SD (min) | ETA Val RMSE (min) |
| :--- | ---: | ---: | ---: | ---: |
| Ridge | `0.774264` | 4.8697 | 0.1084 | 5.0057 |
| Lasso | `0.0215443` | 4.8677 | 0.1115 | 4.9980 |
| ElasticNet | `0.000599484` | 4.8695 | 0.1081 | 5.0048 |

- **Lasso exact-zero coefficients at chosen `alpha = 0.0215443`:** `14` feature(s) set exactly to zero: `items`, `order_value_inr`, `hour`, `hour_sin`, `restaurant_freq`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Desserts`, `cuisine_North Indian`, `cuisine_South Indian`, `distance_band_medium`. Any zeroed one-hot dummy indicates that category does not differ meaningfully from its dropped baseline category.
- **Why Lasso zeros coefficients while Ridge does not:** Lasso's $L_1$ penalty creates a diamond-shaped constraint region with sharp corners lying directly on the coordinate axes, so the elliptical residual-sum-of-squares contours frequently touch the boundary at exact zeros; Ridge's smooth spherical $L_2$ constraint has no corners on the axes and therefore shrinks coefficients continuously toward zero without reaching exact zero.

## 5. Tree Ensembles, Early Stopping, and Feature Importance

- **Random Forest (200 trees, `min_samples_leaf=5`, fit on 80% ETA sub-train):** Out-of-bag $R^2 = 0.8664$ vs. ETA validation-split $R^2 = 0.8629$ (test $R^2 = 0.8742$, reporting figure only). OOB and validation $R^2$ align closely, confirming that out-of-bag estimates faithfully track held-out generalisation.
- **XGBoost early stopping (on canonical 80/20 ETA validation split):** Stopped at **best iteration `174`** with ETA validation RMSE `5.1366` min (early stopping was never enabled inside any cross-validated estimator).

### Random Forest Top 5 Features: Impurity vs. Permutation Importance

| Rank | Impurity-Based Feature | Impurity Share | Permutation Feature (Val Split) | Mean RMSE Increase (min) |
| :---: | :--- | ---: | :--- | ---: |
| 1 | `distance_km` | 0.6549 | `distance_km` | 10.8257 |
| 2 | `prep_time_min` | 0.1464 | `prep_time_min` | 3.5718 |
| 3 | `dist_x_rain` | 0.0669 | `dist_x_rain` | 1.5460 |
| 4 | `rider_load` | 0.0288 | `is_peak_hour` | 0.7022 |
| 5 | `is_peak_hour` | 0.0237 | `rider_load` | 0.6981 |

Impurity-based and permutation importances can disagree because impurity importance is computed on training splits and favours high-cardinality continuous features, whereas permutation importance measures actual held-out error degradation and dilutes individual credit when correlated features (such as `distance_km`, `dist_x_rain`, and `distance_band`) act as partial substitutes.

## 6. Validation Protocol, Hyperparameter Tuning, and Experiment Tracking

All model selection used 5-fold cross-validation (`seed=42`) and the canonical 80/20 ETA validation split (`seed=42`). Exhaustive `GridSearchCV` tuned `RandomForestRegressor` across 6 configurations, and `RandomizedSearchCV` sampled 20 configurations for `XGBRegressor` (without `early_stopping_rounds`). All `16` runs are logged in `experiments/experiment_log.csv` with `data_version = c9e3e72434a020d9a46c7e63ed31fb031d48657fd3c07d44deae8f63267083b5` (SHA-256 of `data/train.csv`), and test metrics appear solely in the single `FINAL` row (`Lasso`, CV RMSE `4.8677` min, val RMSE `4.9980` min, test RMSE `4.6308` min, test MAE `3.5318` min, test $R^2 = 0.8973$).

## 7. Residual and Segment Analysis (Test Set)

- **Overall test residuals (`actual - predicted`):** Mean = `-0.0909` min, Standard Deviation = `4.6309` min.
- **Business translation:** A typical delivery-time estimate is off by roughly **`3.5` minutes** (MAE; RMSE `4.6` minutes), compared with `14.5` minutes for the mean baseline.

### Test RMSE by City

| City | Orders (`n`) | Test RMSE (min) | Residual SD (min) |
| :--- | ---: | ---: | ---: |
| Bengaluru | 475 | 4.9604 | 4.9645 |
| Delhi | 467 | 4.6080 | 4.5958 |
| Hyderabad | 441 | 4.2058 | 4.2061 |
| Mumbai | 535 | 4.5827 | 4.5824 |
| Pune | 474 | 4.7413 | 4.7408 |

### Test RMSE by Distance Band (and Missing Distance)

| Distance Band | Orders (`n`) | Test RMSE (min) | Residual SD (min) |
| :--- | ---: | ---: | ---: |
| short (<= 3 km) | 935 | 3.6992 | 3.6965 |
| medium (3 to 7 km) | 1,045 | 4.4099 | 4.4105 |
| long (> 7 km) | 312 | 5.3794 | 5.3855 |
| distance missing | 100 | 9.5655 | 9.5245 |

- **Error spread vs. distance:** Across known-distance orders, residual standard deviation **grows noticeably** with distance (from `3.70` min for short trips to `5.39` min for long trips), which means the customer-facing app should display a wider ETA confidence range (e.g., `+/-` band) on longer-distance orders rather than a single point minute.
- **Limitations:** The model is least reliable on the **`distance missing`** segment (RMSE `9.57` min, residual SD `9.52` min), because median imputation cannot recover true travel time when GPS distance is absent. In addition, ETA accuracy relies on `prep_time_min` and `rider_load` being accurately reported at checkout; stale kitchen estimates or sudden traffic spikes outside the feature set will increase tail errors.

## 8. Saved Artefact and Security Note

- **Path:** `models/eta_pipeline.joblib` (compressed with `compress=3`)
- **Size:** `0.003` MB (under the 25 MB limit)
- **SHA-256:** `70491de6b3a31dfb18e4c214c8e52d449fac21ed1cf1c72cbda7833564d1a4f2`
- **Reload verification:** Loaded `models/eta_pipeline.joblib` in a fresh object and verified predictions on the first 5 rows of `data/test.csv` match to within `1e-6`.
- **Security warning:** `joblib` uses Python's `pickle` serialisation format, which can execute arbitrary code during deserialisation; **never load a `.joblib` model file from an untrusted source.**
