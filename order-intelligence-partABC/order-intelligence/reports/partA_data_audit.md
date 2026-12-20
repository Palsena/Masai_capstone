# Part A: Data Foundation and Statistical Audit

All cleaning assertions, split boundaries, exploratory statistics, and hypothesis tests in this report were generated directly by `scripts/partA_clean_and_audit.py`. **Strict leakage discipline:** the 80/20 stratified split (`seed=42`, stratified on `cancelled`) was executed immediately after cleaning and before computing any outlier fences, imputation medians/modes, skewness values, correlations, or hypothesis-test statistics. Every exploratory statistic and test below uses the training set only (`data/train_imputed.csv`, $n = 9,568$); `data/test.csv` and `data/test_imputed.csv` ($n = 2,392$) were never used to estimate any parameter.

## 1. Cleaning Pipeline Log and Validation

Raw orders were loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""]).` Missing cells are summed across `distance_km`, `prep_time_min`, `rider_load`, and `weather`.

| Stage | Action | Row Count | Tracked Missing Cells | 
| ----- | ----- | ----- | ----- | 
| Raw load | Loaded with keep_default_na=False, na_values=\[''\] | 12,400 | 1,245 | 
| Cleaning step 1 | Remove exact duplicate rows (keep first) | 12,000 | 1,200 | 
| Cleaning step 2 | Standardise strings (city case/spaces/Bangalore->Bengaluru; weather 'NA'->NaN) | 12,000 | 1,440 | 
| Cleaning step 3 | Correct types (order_value_inr -> float; explicit two-format order_ts -> datetime) | 12,000 | 1,440 | 
| Cleaning step 4 | Remove impossible values (items == 0 or distance_km < 0) | 11,960 | 1,437 | 
| Outlier flagging (Task 4a) | Flag order_value_inr outside train IQR fences \[-584.38, 2048.62\] (train: 123, test: 34; rows kept) | 11,960 | 1,437 | 
| Imputation (Task 4b) | Train-only medians (distance_km=3.57, prep_time_min=18.20, rider_load=2.00) & weather mode ('clear') | 11,960 | 0 | 

* **Cleaned row count:** `11,960` rows (400 exact duplicates removed in step 1; missing cells rose by 240 in step 2 when literal `'NA'` became `NaN`; 40 impossible rows removed in step 4).

* **Post-cleaning assertions:** All assertions passed (0 duplicates; exactly 5 valid cities; `items >= 1`; all present `distance_km > 0`; all `order_ts` parsed within `2026-01-01 00:00` to `2026-04-30 23:59`; `order_value_inr` numeric and non-null).

* **Stratified split (`seed=42`):** `data/train.csv` has `9,568` rows (cancellation rate `0.0654`) and `data/test.csv` has `2,392` rows (cancellation rate `0.0656`). Both files retain their natural missing values for Part B cross-validation pipelines.

* **Outlier flagging (train-only IQR fences):** $Q_1 = 403.00$, $Q_3 = 1061.25$, $\text{IQR} = 658.25$, fences $[-584.38, 2048.62]$. Flagged `is_value_outlier = 1` on `123` training rows and `34` test rows; all flagged rows were kept intact for Part C anomaly detection.

* **Imputation (train-only statistics):** Filled missing numeric values with training medians (`distance_km = 3.57`, `prep_time_min = 18.20`, `rider_load = 2.00`) and missing `weather` with training mode (`'clear'`). Asserted `0` missing cells in `data/train_imputed.csv` and `data/test_imputed.csv`.

## 2. Relational Merge, Group Aggregations, and NumPy Verification

`data/train_imputed.csv` was left-joined with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (with `customers.city` dropped prior to merge; `indicator="_merge_customer"`). Assertions confirmed `0` `left_only` rows in both indicators.

### 2a. Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Training Set)

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate | 
| ----- | ----- | ----- | ----- | ----- | 
| Bengaluru | clear | 51.95 | 1,361 | 5.88% | 
| Bengaluru | rain | 58.11 | 421 | 5.94% | 
| Bengaluru | heavy_rain | 65.14 | 153 | 14.38% | 
| Delhi | clear | 51.42 | 1,292 | 5.50% | 
| Delhi | rain | 57.29 | 405 | 4.94% | 
| Delhi | heavy_rain | 64.35 | 148 | 13.51% | 
| Hyderabad | clear | 51.54 | 1,246 | 6.50% | 
| Hyderabad | rain | 56.57 | 354 | 4.24% | 
| Hyderabad | heavy_rain | 65.58 | 118 | 11.86% | 
| Mumbai | clear | 51.47 | 1,509 | 6.69% | 
| Mumbai | rain | 58.16 | 418 | 6.22% | 
| Mumbai | heavy_rain | 65.36 | 182 | 12.64% | 
| Pune | clear | 51.77 | 1,385 | 5.42% | 
| Pune | rain | 57.30 | 417 | 6.24% | 
| Pune | heavy_rain | 67.69 | 159 | 16.98% | 

### 2b. Share of Orders Exceeding 60 Minutes by City (Training Set)

| City | Orders > 60 min (%) — Pandas | Orders > 60 min (%) — NumPy | Abs Difference | 
| ----- | ----- | ----- | ----- | 
| Bengaluru | 30.9561% | 30.9561% | 0.000e+00 | 
| Delhi | 30.5149% | 30.5149% | 0.000e+00 | 
| Hyderabad | 28.4633% | 28.4633% | 0.000e+00 | 
| Mumbai | 30.1565% | 30.1565% | 3.553e-15 | 
| Pune | 30.3417% | 30.3417% | 3.553e-15 | 

### 2c. 5 x 3 City-by-Weather Mean Delivery Time Matrix (NumPy Verification)

| City | clear (min) | rain (min) | heavy_rain (min) | 
| ----- | ----- | ----- | ----- | 
| Bengaluru | 51.9470 | 58.1135 | 65.1392 | 
| Delhi | 51.4217 | 57.2938 | 64.3486 | 
| Hyderabad | 51.5437 | 56.5706 | 65.5797 | 
| Mumbai | 51.4719 | 58.1627 | 65.3615 | 
| Pune | 51.7741 | 57.3026 | 67.6937 | 

**NumPy vs. pandas agreement:** Maximum absolute difference across the per-city >60-minute percentages is `3.553e-15`, and across the 5 x 3 city-by-weather matrix is `1.137e-13` (overall max difference `1.137e-13`, well below the `1e-6` assertion threshold).

## 3. Exploratory Analysis (Training Set Only)

### 3a. Skewness Before and After Log Transform

| Feature | Skewness (Raw) | Skewness (`ln(x)`) | Interpretation | 
| ----- | ----- | ----- | ----- | 
| `delivery_time_min` | 0.7423 | \-0.0931 | Moderately right-skewed before transform; log transform pulls skewness close to symmetric (slightly left-skewed). | 
| `order_value_inr` | 10.4535 | 0.6946 | Strongly right-skewed due to injected high-value anomalies; log transform compresses the upper tail substantially. | 

### 3b. Top Three Features Most Correlated with `delivery_time_min`

| Rank | Feature | Pearson Correlation (`r`) | 
| ----- | ----- | ----- | 
| 1 | `distance_km` | 0.7853 | 
| 2 | `prep_time_min` | 0.3518 | 
| 3 | `rider_load` | 0.1876 | 

### 3c. Four-Dimension Data Quality Audit

| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step That Fixed It | 
| ----- | ----- | ----- | ----- | 
| **Accuracy** | Impossible order quantities (`items == 0`: 25 rows) and negative delivery distances (`distance_km == -1.0`: 15 rows) on deduplicated orders. | 40 rows | Cleaning step 4 (removed impossible rows while preserving `NaN` distances and extreme baskets). | 
| **Completeness** | Missing numeric values (`distance_km`: 480, `prep_time_min`: 360, `rider_load`: 360) plus literal `'NA'` strings in `weather` (240 rows) on deduplicated orders. | 1,440 missing cells (1,437 after step 4) | Cleaning step 2 (`'NA'` -> `NaN`) and Task 4b train-only imputation (0 missing cells in imputed sets). | 
| **Consistency** | Exact duplicate rows (400), mixed timestamp formats (2,400 rows in `dd/mm/YYYY HH:MM`), city casing/spacing/`'Bangalore'` variants (1,438 rows), and text-formatted `order_value_inr` (`INR x,xxx`: 1,200 rows). | 400 duplicate rows; 2,400 dates; 1,438 cities; 1,200 values | Cleaning steps 1, 2, and 3 (deduplication, string canonicalisation, explicit dual-format parsing, float conversion). | 
| **Timeliness** | Checked whether any parsed `order_ts` falls outside the stated window (`2026-01-01 00:00` to `2026-04-30 23:59`) or in the future. | None found (0 rows) | Verified by post-cleaning timestamp bounds assertion in Task 3. | 

## 4. Hypothesis Tests (Imputed Training Set, $\alpha = 0.05$)

### Test 1: Delivery Time in Clear vs. Rain Weather

* **Normality check (Shapiro-Wilk,** $n=500$ **random sample per group, `seed=42`):** `clear` $W = 0.9725$, $p = 4.432e-08$; `rain` $W = 0.9601$, $p = 2.162e-10$. Because both $p$-values are below $0.05$, both samples depart significantly from normality (right-skewed), so the non-parametric **Mann-Whitney U test** is used instead of a parametric two-sample $t$-test.

* $H_0$**:** The distribution of `delivery_time_min` is the same in `clear` and `rain` weather.

* $H_1$**:** The distribution of `delivery_time_min` differs between `clear` and `rain` weather.

* **Test:** Mann-Whitney U test (full imputed training groups: $n_{\text{clear}} = 6,793$, $n_{\text{rain}} = 2,015$).

* **Test statistic:** $U = 5,130,144.5$

* $p$**-value:** `1.561e-65` (significance level $\alpha = 0.05$)

* **Business decision:** Reject $H_0$ ($p = 1.561e-65 < 0.05$): rainy weather is associated with significantly longer delivery times (mean 57.52 min in rain vs. 51.63 min in clear weather), so ETA estimates and rider dispatch buffers must explicitly adjust upward during rain.

### Test 2: Delivery Time Across the Five Cities

* **Method justification:** Because the Shapiro-Wilk checks in Test 1 rejected normality, the non-parametric **Kruskal-Wallis H test** is used rather than one-way ANOVA.

* $H_0$**:** The distribution of `delivery_time_min` is identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.

* $H_1$**:** At least one city has a different `delivery_time_min` distribution.

* **Test statistic:** $H = 4.0088$

* $p$**-value:** `0.4048` (significance level $\alpha = 0.05$)

* **Business decision:** Fail to reject $H_0$ ($p = 0.4048 \ge 0.05$): delivery-time distributions do not differ significantly across the five cities, meaning a single cross-city ETA baseline is reasonable without requiring separate city-specific delay penalties.

### Test 3: Independence of `payment_mode` and `cancelled`

* $H_0$**:** `payment_mode` and `cancelled` are independent.

* $H_1$**:** `payment_mode` and `cancelled` are not independent.

* **Test:** Chi-square test of independence ($\text{df} = 3$).

* **Test statistic:** $\chi^2 = 181.8179$

* $p$**-value:** `3.572e-39` (significance level $\alpha = 0.05$)

* **Business decision:** Reject $H_0$ ($p = 3.572e-39 < 0.05$): cancellation rates are strongly associated with `payment_mode` (notably elevated for `cod`), making payment mode an informative risk signal for the Part B cancellation classifier.

* **Causation caveat:** A significant chi-square association does not prove that choosing a payment mode causes cancellation, because observational order data can reflect customer self-selection or unmeasured confounders (for example, less committed buyers selecting cash on delivery when they are unsure they will keep the order).

#### Observed Frequencies (`payment_mode` vs. `cancelled`)

| Payment Mode | Not Cancelled (`0`) | Cancelled (`1`) | Row Total | Cancellation Rate | 
| ----- | ----- | ----- | ----- | ----- | 
| `upi` | 4,682 | 247 | 4,929 | 5.01% | 
| `card` | 1,833 | 93 | 1,926 | 4.83% | 
| `cod` | 1,564 | 246 | 1,810 | 13.59% | 
| `wallet` | 863 | 40 | 903 | 4.43% | 

#### Expected Frequencies Under Independence

| Payment Mode | Expected Not Cancelled (`0`) | Expected Cancelled (`1`) | 
| ----- | ----- | ----- | 
| `upi` | 4,606.51 | 322.49 | 
| `card` | 1,799.99 | 126.01 | 
| `cod` | 1,691.58 | 118.42 | 
| `wallet` | 843.92 | 59.08 | 

### Test 4: 95% Confidence Interval for Mean `delivery_time_min` and Error Definitions

* **Sample statistics (imputed training set):** $n = 9,568$, $\bar{x} = 53.9850$ min, $s = 14.6314$ min, standard error $s / \sqrt{n} = 0.1496$ min.

* **95% Confidence Interval (**$\bar{x} \pm 1.96 \cdot s / \sqrt{n}$**):** **`[53.6918, 54.2782]` minutes** (margin of error $\pm 0.2932$ min).

* **Interpretation of a 95% confidence interval:** If we repeated the same sampling and interval-construction procedure across many independent order samples from the same underlying process, approximately 95% of the resulting intervals would contain the true population mean delivery time.

* **Type I and Type II errors for Test 1:** A Type I error (false positive) would conclude that rain changes delivery times when it actually does not—causing unnecessary ETA padding and overly conservative promises—whereas a Type II error (false negative) would fail to detect a real rain delay, leading to systematic late deliveries and missed delay-credit thresholds.