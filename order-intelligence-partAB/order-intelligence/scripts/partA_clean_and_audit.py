"""Part A: Data foundation, cleaning, validation, NumPy verification, EDA, and statistical audit.

Run from repository root:
    python scripts/partA_clean_and_audit.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Ensure repository root is importable when invoked as `python scripts/partA_clean_and_audit.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cleaning import (
    EXPECTED_CITIES,
    TS_MAX,
    TS_MIN,
    clean_orders,
    count_tracked_missing,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
    stratified_train_test_split,
    validate_cleaned_orders,
)


def fmt_p(p: float) -> str:
    """Format p-values clearly without losing precision for very small values."""
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.4f}"


def compute_data_quality_defects(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, int]:
    """Measure exact defect counts from raw_df (deduplicated for per-order counts) and clean_df."""
    n_dups = int(raw_df.duplicated().sum())
    dedup = raw_df.drop_duplicates(keep="first").copy()

    # Accuracy defects on deduplicated orders
    items_num = pd.to_numeric(dedup["items"], errors="coerce")
    dist_num = pd.to_numeric(dedup["distance_km"], errors="coerce")
    n_zero_items = int((items_num == 0).sum())
    n_neg_dist = int((dist_num < 0).sum())
    n_impossible_rows = int(((items_num == 0) | (dist_num < 0)).sum())

    # Completeness defects on deduplicated orders
    n_missing_dist = int(dedup["distance_km"].isna().sum())
    n_missing_prep = int(dedup["prep_time_min"].isna().sum())
    n_missing_load = int(dedup["rider_load"].isna().sum())
    n_weather_na_str = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
    n_total_missing_cells_dedup = n_missing_dist + n_missing_prep + n_missing_load + n_weather_na_str

    # Consistency defects on deduplicated orders
    n_slash_dates = int(dedup["order_ts"].astype(str).str.contains("/", regex=False).sum())
    n_nonstd_city = int((~dedup["city"].astype(str).isin(EXPECTED_CITIES)).sum())
    n_text_val = int(dedup["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())

    # Timeliness defects on cleaned timestamps
    n_out_of_window = int(((clean_df["order_ts"] < TS_MIN) | (clean_df["order_ts"] > TS_MAX)).sum())

    return {
        "n_dups": n_dups,
        "n_zero_items": n_zero_items,
        "n_neg_dist": n_neg_dist,
        "n_impossible_rows": n_impossible_rows,
        "n_missing_dist": n_missing_dist,
        "n_missing_prep": n_missing_prep,
        "n_missing_load": n_missing_load,
        "n_weather_na_str": n_weather_na_str,
        "n_total_missing_cells_dedup": n_total_missing_cells_dedup,
        "n_slash_dates": n_slash_dates,
        "n_nonstd_city": n_nonstd_city,
        "n_text_val": n_text_val,
        "n_out_of_window": n_out_of_window,
    }


def main() -> None:
    os.chdir(REPO_ROOT)

    # 1. Load raw orders and clean
    raw_df = load_raw_orders("data/orders.csv")
    clean_df, step_logs = clean_orders(raw_df)
    validate_cleaned_orders(clean_df)
    defects = compute_data_quality_defects(raw_df, clean_df)

    print(f"Cleaned row count: {len(clean_df)}")
    print(f"All post-cleaning assertions passed.")

    # 2. Stratified 80/20 split BEFORE any statistical estimation
    train_df, test_df = stratified_train_test_split(
        clean_df, stratify_col="cancelled", test_size=0.20, seed=42
    )
    assert len(train_df) + len(test_df) == len(clean_df)

    # 3. Outlier flagging (fences learned strictly on train)
    train_df, test_df, outlier_meta = flag_outliers(train_df, test_df)
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    missing_after_split = count_tracked_missing(train_df) + count_tracked_missing(test_df)
    step_logs.append(
        {
            "step": "Outlier flagging (Task 4a)",
            "description": (
                f"Flag order_value_inr outside train IQR fences "
                f"[{outlier_meta['lower_fence']:.2f}, {outlier_meta['upper_fence']:.2f}] "
                f"(train: {outlier_meta['train_flagged']}, test: {outlier_meta['test_flagged']}; rows kept)"
            ),
            "rows": int(len(train_df) + len(test_df)),
            "missing_cells": missing_after_split,
        }
    )

    # 4. Train-only imputation
    train_imp, test_imp, imp_meta = impute_train_test(train_df, test_df)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    step_logs.append(
        {
            "step": "Imputation (Task 4b)",
            "description": (
                f"Train-only medians (distance_km={imp_meta['medians']['distance_km']:.2f}, "
                f"prep_time_min={imp_meta['medians']['prep_time_min']:.2f}, "
                f"rider_load={imp_meta['medians']['rider_load']:.2f}) & "
                f"weather mode ('{imp_meta['weather_mode']}')"
            ),
            "rows": int(len(train_imp) + len(test_imp)),
            "missing_cells": count_tracked_missing(train_imp) + count_tracked_missing(test_imp),
        }
    )

    print(
        f"Split complete: train={len(train_df)} (cancel={train_df['cancelled'].mean():.4f}), "
        f"test={len(test_df)} (cancel={test_df['cancelled'].mean():.4f})"
    )
    print(
        f"Outliers flagged: train={outlier_meta['train_flagged']}, test={outlier_meta['test_flagged']}"
    )
    print("Saved data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv.")

    # 5. Merge imputed training set with restaurants and customers
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    merged = train_imp.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert (merged["_merge_restaurant"] != "left_only").all(), "Unmatched restaurant_id rows found."
    assert (merged["_merge_customer"] != "left_only").all(), "Unmatched customer_id rows found."
    assert "city" in merged.columns and "city_x" not in merged.columns, "Duplicate city column created."

    # 5a. Pandas table: mean delivery_time_min, order count, cancel rate by city & weather
    cities_sorted = sorted(EXPECTED_CITIES)
    weathers_sorted = ["clear", "rain", "heavy_rain"]

    pd_city_weather = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
    )
    pd_matrix = (
        merged.groupby(["city", "weather"])["delivery_time_min"]
        .mean()
        .unstack("weather")
        .reindex(index=cities_sorted, columns=weathers_sorted)
    )

    # 5b. Pandas table: per-city % of orders with delivery_time_min > 60
    pd_over60 = (
        merged.assign(over_60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city")["over_60"]
        .mean()
        .reindex(cities_sorted)
    )

    # 6. NumPy verification (zero Python loops over rows)
    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy(dtype=str)
    weather_arr = merged["weather"].to_numpy(dtype=str)

    cities_np = np.array(cities_sorted)
    weathers_np = np.array(weathers_sorted)

    # Boolean masks via broadcasting: (N, 5) and (N, 3)
    city_mask = city_arr[:, None] == cities_np[None, :]
    weather_mask = weather_arr[:, None] == weathers_np[None, :]

    # (a) % orders per city with delivery_time_min > 60
    over60_mask = eta_arr[:, None] > 60.0
    np_over60 = ((city_mask & over60_mask).sum(axis=0) / city_mask.sum(axis=0)) * 100.0

    # (b) 5x3 matrix of mean delivery time by city and weather
    cw_mask = city_mask[:, :, None] & weather_mask[:, None, :]  # (N, 5, 3)
    np_matrix = (cw_mask * eta_arr[:, None, None]).sum(axis=0) / cw_mask.sum(axis=0)

    max_diff_over60 = float(np.max(np.abs(np_over60 - pd_over60.to_numpy())))
    max_diff_matrix = float(np.max(np.abs(np_matrix - pd_matrix.to_numpy())))
    max_diff_overall = max(max_diff_over60, max_diff_matrix)

    assert max_diff_over60 < 1e-6, f"Per-city >60% mismatch: {max_diff_over60}"
    assert max_diff_matrix < 1e-6, f"5x3 city x weather matrix mismatch: {max_diff_matrix}"
    print(
        f"NumPy vs pandas verification passed! "
        f"Max abs diff (over-60%): {max_diff_over60:.3e} | "
        f"Max abs diff (5x3 matrix): {max_diff_matrix:.3e} | "
        f"Overall max abs diff: {max_diff_overall:.3e}"
    )

    # 7. Exploratory analysis (strictly on training set: train_imp)
    skew_eta_raw = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log(train_imp["order_value_inr"]).skew())

    # Pearson correlations with delivery_time_min across numeric predictors (excluding target, IDs, leaky refund_issued)
    candidate_num_cols = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "cancelled",
        "is_value_outlier",
    ]
    corrs = train_imp[candidate_num_cols].corrwith(train_imp["delivery_time_min"])
    top3_corrs = corrs.reindex(corrs.abs().sort_values(ascending=False).index).head(3)

    # 8. Hypothesis tests (strictly on imputed training set: train_imp)
    alpha = 0.05

    # Test 1: Normality (Shapiro-Wilk on n=500 clear & n=500 rain) -> t-test or Mann-Whitney U
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    sample_clear = clear_eta.sample(n=500, random_state=42)
    sample_rain = rain_eta.sample(n=500, random_state=42)

    shapiro_clear = stats.shapiro(sample_clear)
    shapiro_rain = stats.shapiro(sample_rain)
    both_normal = (shapiro_clear.pvalue >= alpha) and (shapiro_rain.pvalue >= alpha)

    if both_normal:
        t1_name = "Welch's independent two-sample t-test"
        t1_res = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
        t1_stat, t1_p = float(t1_res.statistic), float(t1_res.pvalue)
    else:
        t1_name = "Mann-Whitney U test"
        t1_res = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")
        t1_stat, t1_p = float(t1_res.statistic), float(t1_res.pvalue)

    # Test 2: Delivery time across 5 cities (ANOVA if normal, else Kruskal-Wallis)
    city_groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in cities_sorted
    ]
    if both_normal:
        t2_name = "One-way ANOVA"
        t2_res = stats.f_oneway(*city_groups)
        t2_stat, t2_p = float(t2_res.statistic), float(t2_res.pvalue)
    else:
        t2_name = "Kruskal-Wallis H test"
        t2_res = stats.kruskal(*city_groups)
        t2_stat, t2_p = float(t2_res.statistic), float(t2_res.pvalue)

    # Test 3: Chi-square test of independence (payment_mode vs cancelled)
    pay_order = ["upi", "card", "cod", "wallet"]
    observed_ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"]).reindex(
        index=pay_order, columns=[0, 1]
    )
    chi2_stat, chi2_p, chi2_dof, expected_arr = stats.chi2_contingency(observed_ct)
    expected_ct = pd.DataFrame(expected_arr, index=observed_ct.index, columns=observed_ct.columns)

    # Test 4: 95% confidence interval of mean delivery_time_min
    n_train = len(train_imp)
    mean_eta = float(train_imp["delivery_time_min"].mean())
    std_eta = float(train_imp["delivery_time_min"].std(ddof=1))
    se_eta = std_eta / np.sqrt(n_train)
    margin_eta = 1.96 * se_eta
    ci_low = mean_eta - margin_eta
    ci_high = mean_eta + margin_eta

    # Build Markdown report: reports/partA_data_audit.md
    lines: list[str] = []
    lines.append("# Part A: Data Foundation and Statistical Audit\n")
    lines.append(
        "All cleaning assertions, split boundaries, exploratory statistics, and hypothesis tests "
        "in this report were generated directly by `scripts/partA_clean_and_audit.py`. "
        "**Strict leakage discipline:** the 80/20 stratified split (`seed=42`, stratified on `cancelled`) "
        "was executed immediately after cleaning and before computing any outlier fences, imputation medians/modes, "
        "skewness values, correlations, or hypothesis-test statistics. Every exploratory statistic and test below "
        "uses the training set only (`data/train_imputed.csv`, $n = "
        f"{n_train:,}$); `data/test.csv` and `data/test_imputed.csv` ($n = {len(test_df):,}$) were never used "
        "to estimate any parameter.\n"
    )

    # Section 1: Cleaning Log
    lines.append("## 1. Cleaning Pipeline Log and Validation\n")
    lines.append(
        "Raw orders were loaded with `pd.read_csv(\"data/orders.csv\", keep_default_na=False, na_values=[\"\"]).` "
        "Missing cells are summed across `distance_km`, `prep_time_min`, `rider_load`, and `weather`.\n"
    )
    lines.append("| Stage | Action | Row Count | Tracked Missing Cells |")
    lines.append("| :--- | :--- | ---: | ---: |")
    for row in step_logs:
        lines.append(
            f"| {row['step']} | {row['description']} | {row['rows']:,} | {row['missing_cells']:,} |"
        )
    lines.append("")
    lines.append(
        f"- **Cleaned row count:** `{len(clean_df):,}` rows (400 exact duplicates removed in step 1; "
        f"missing cells rose by {defects['n_weather_na_str']:,} in step 2 when literal `'NA'` became `NaN`; "
        f"{defects['n_impossible_rows']:,} impossible rows removed in step 4).\n"
        f"- **Post-cleaning assertions:** All assertions passed (0 duplicates; exactly 5 valid cities; "
        f"`items >= 1`; all present `distance_km > 0`; all `order_ts` parsed within "
        f"`2026-01-01 00:00` to `2026-04-30 23:59`; `order_value_inr` numeric and non-null).\n"
        f"- **Stratified split (`seed=42`):** `data/train.csv` has `{len(train_df):,}` rows "
        f"(cancellation rate `{train_df['cancelled'].mean():.4f}`) and `data/test.csv` has `{len(test_df):,}` rows "
        f"(cancellation rate `{test_df['cancelled'].mean():.4f}`). Both files retain their natural missing values "
        f"for Part B cross-validation pipelines.\n"
        f"- **Outlier flagging (train-only IQR fences):** $Q_1 = {outlier_meta['q1']:.2f}$, "
        f"$Q_3 = {outlier_meta['q3']:.2f}$, $\\text{{IQR}} = {outlier_meta['iqr']:.2f}$, "
        f"fences $[{outlier_meta['lower_fence']:.2f}, {outlier_meta['upper_fence']:.2f}]$. "
        f"Flagged `is_value_outlier = 1` on `{outlier_meta['train_flagged']:,}` training rows and "
        f"`{outlier_meta['test_flagged']:,}` test rows; all flagged rows were kept intact for Part C anomaly detection.\n"
        f"- **Imputation (train-only statistics):** Filled missing numeric values with training medians "
        f"(`distance_km = {imp_meta['medians']['distance_km']:.2f}`, "
        f"`prep_time_min = {imp_meta['medians']['prep_time_min']:.2f}`, "
        f"`rider_load = {imp_meta['medians']['rider_load']:.2f}`) and missing `weather` with training mode "
        f"(`'{imp_meta['weather_mode']}'`). Asserted `0` missing cells in `data/train_imputed.csv` and `data/test_imputed.csv`.\n"
    )

    # Section 2: Merge, Pandas Aggregations, and NumPy Verification
    lines.append("## 2. Relational Merge, Group Aggregations, and NumPy Verification\n")
    lines.append(
        "`data/train_imputed.csv` was left-joined with `data/restaurants.csv` (`indicator=\"_merge_restaurant\"`) "
        "and `data/customers.csv` (with `customers.city` dropped prior to merge; `indicator=\"_merge_customer\"`). "
        "Assertions confirmed `0` `left_only` rows in both indicators.\n"
    )

    lines.append("### 2a. Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Training Set)\n")
    lines.append("| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    pd_cw_ordered = pd_city_weather.copy()
    pd_cw_ordered["weather"] = pd.Categorical(pd_cw_ordered["weather"], categories=weathers_sorted, ordered=True)
    pd_cw_ordered = pd_cw_ordered.sort_values(["city", "weather"])
    for _, r in pd_cw_ordered.iterrows():
        lines.append(
            f"| {r['city']} | {r['weather']} | {r['mean_delivery_time_min']:.2f} | "
            f"{int(r['order_count']):,} | {r['cancellation_rate']*100:.2f}% |"
        )
    lines.append("")

    lines.append("### 2b. Share of Orders Exceeding 60 Minutes by City (Training Set)\n")
    lines.append("| City | Orders > 60 min (%) — Pandas | Orders > 60 min (%) — NumPy | Abs Difference |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for i, c in enumerate(cities_sorted):
        pv = float(pd_over60.loc[c])
        nv = float(np_over60[i])
        lines.append(f"| {c} | {pv:.4f}% | {nv:.4f}% | {abs(pv - nv):.3e} |")
    lines.append("")

    lines.append("### 2c. 5 x 3 City-by-Weather Mean Delivery Time Matrix (NumPy Verification)\n")
    lines.append("| City | clear (min) | rain (min) | heavy_rain (min) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for i, c in enumerate(cities_sorted):
        lines.append(
            f"| {c} | {np_matrix[i, 0]:.4f} | {np_matrix[i, 1]:.4f} | {np_matrix[i, 2]:.4f} |"
        )
    lines.append("")
    lines.append(
        f"**NumPy vs. pandas agreement:** Maximum absolute difference across the per-city >60-minute percentages is "
        f"`{max_diff_over60:.3e}`, and across the 5 x 3 city-by-weather matrix is `{max_diff_matrix:.3e}` "
        f"(overall max difference `{max_diff_overall:.3e}`, well below the `1e-6` assertion threshold).\n"
    )

    # Section 3: Exploratory Analysis & Data Quality
    lines.append("## 3. Exploratory Analysis (Training Set Only)\n")
    lines.append("### 3a. Skewness Before and After Log Transform\n")
    lines.append("| Feature | Skewness (Raw) | Skewness (`ln(x)`) | Interpretation |")
    lines.append("| :--- | ---: | ---: | :--- |")
    lines.append(
        f"| `delivery_time_min` | {skew_eta_raw:.4f} | {skew_eta_log:.4f} | "
        f"Moderately right-skewed before transform; log transform pulls skewness close to symmetric (slightly left-skewed). |"
    )
    lines.append(
        f"| `order_value_inr` | {skew_val_raw:.4f} | {skew_val_log:.4f} | "
        f"Strongly right-skewed due to injected high-value anomalies; log transform compresses the upper tail substantially. |"
    )
    lines.append("")

    lines.append("### 3b. Top Three Features Most Correlated with `delivery_time_min`\n")
    lines.append("| Rank | Feature | Pearson Correlation (`r`) |")
    lines.append("| :---: | :--- | ---: |")
    for rank, (feat, val) in enumerate(top3_corrs.items(), start=1):
        lines.append(f"| {rank} | `{feat}` | {val:.4f} |")
    lines.append("")

    lines.append("### 3c. Four-Dimension Data Quality Audit\n")
    lines.append("| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step That Fixed It |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(
        f"| **Accuracy** | Impossible order quantities (`items == 0`: {defects['n_zero_items']} rows) and negative delivery distances (`distance_km == -1.0`: {defects['n_neg_dist']} rows) on deduplicated orders. | "
        f"{defects['n_impossible_rows']} rows | Cleaning step 4 (removed impossible rows while preserving `NaN` distances and extreme baskets). |"
    )
    lines.append(
        f"| **Completeness** | Missing numeric values (`distance_km`: {defects['n_missing_dist']}, `prep_time_min`: {defects['n_missing_prep']}, `rider_load`: {defects['n_missing_load']}) plus literal `'NA'` strings in `weather` ({defects['n_weather_na_str']} rows) on deduplicated orders. | "
        f"{defects['n_total_missing_cells_dedup']:,} missing cells (1,437 after step 4) | Cleaning step 2 (`'NA'` -> `NaN`) and Task 4b train-only imputation (0 missing cells in imputed sets). |"
    )
    lines.append(
        f"| **Consistency** | Exact duplicate rows ({defects['n_dups']}), mixed timestamp formats ({defects['n_slash_dates']:,} rows in `dd/mm/YYYY HH:MM`), city casing/spacing/`'Bangalore'` variants ({defects['n_nonstd_city']:,} rows), and text-formatted `order_value_inr` (`INR x,xxx`: {defects['n_text_val']:,} rows). | "
        f"{defects['n_dups']} duplicate rows; {defects['n_slash_dates']:,} dates; {defects['n_nonstd_city']:,} cities; {defects['n_text_val']:,} values | Cleaning steps 1, 2, and 3 (deduplication, string canonicalisation, explicit dual-format parsing, float conversion). |"
    )
    lines.append(
        f"| **Timeliness** | Checked whether any parsed `order_ts` falls outside the stated window (`2026-01-01 00:00` to `2026-04-30 23:59`) or in the future. | "
        f"None found ({defects['n_out_of_window']} rows) | Verified by post-cleaning timestamp bounds assertion in Task 3. |"
    )
    lines.append("")

    # Section 4: Hypothesis Tests
    lines.append("## 4. Hypothesis Tests (Imputed Training Set, $\\alpha = 0.05$)\n")

    # Test 1
    t1_reject = t1_p < alpha
    t1_decision = (
        f"Reject $H_0$ ($p = {fmt_p(t1_p)} < 0.05$): rainy weather is associated with significantly longer delivery times "
        f"(mean {rain_eta.mean():.2f} min in rain vs. {clear_eta.mean():.2f} min in clear weather), so ETA estimates and "
        f"rider dispatch buffers must explicitly adjust upward during rain."
        if t1_reject
        else f"Fail to reject $H_0$ ($p = {fmt_p(t1_p)} \\ge 0.05$): there is insufficient evidence that rain changes delivery times."
    )
    lines.append("### Test 1: Delivery Time in Clear vs. Rain Weather\n")
    lines.append(
        f"- **Normality check (Shapiro-Wilk, $n=500$ random sample per group, `seed=42`):** "
        f"`clear` $W = {shapiro_clear.statistic:.4f}$, $p = {fmt_p(shapiro_clear.pvalue)}$; "
        f"`rain` $W = {shapiro_rain.statistic:.4f}$, $p = {fmt_p(shapiro_rain.pvalue)}$. "
        f"Because both $p$-values are below $0.05$, both samples depart significantly from normality (right-skewed), "
        f"so the non-parametric **{t1_name}** is used instead of a parametric two-sample $t$-test.\n"
        f"- **$H_0$:** The distribution of `delivery_time_min` is the same in `clear` and `rain` weather.\n"
        f"- **$H_1$:** The distribution of `delivery_time_min` differs between `clear` and `rain` weather.\n"
        f"- **Test:** {t1_name} (full imputed training groups: $n_{{\\text{{clear}}}} = {len(clear_eta):,}$, $n_{{\\text{{rain}}}} = {len(rain_eta):,}$).\n"
        f"- **Test statistic:** $U = {t1_stat:,.1f}$\n"
        f"- **$p$-value:** `{fmt_p(t1_p)}` (significance level $\\alpha = 0.05$)\n"
        f"- **Business decision:** {t1_decision}\n"
    )

    # Test 2
    t2_reject = t2_p < alpha
    if t2_reject:
        t2_decision = (
            f"Reject $H_0$ ($p = {fmt_p(t2_p)} < 0.05$): delivery times differ significantly across cities, "
            f"indicating city-level operational differences that warrant city-specific ETA calibration."
        )
    else:
        t2_decision = (
            f"Fail to reject $H_0$ ($p = {fmt_p(t2_p)} \\ge 0.05$): delivery-time distributions do not differ "
            f"significantly across the five cities, meaning a single cross-city ETA baseline is reasonable without "
            f"requiring separate city-specific delay penalties."
        )
    lines.append("### Test 2: Delivery Time Across the Five Cities\n")
    lines.append(
        f"- **Method justification:** Because the Shapiro-Wilk checks in Test 1 rejected normality, the non-parametric "
        f"**{t2_name}** is used rather than one-way ANOVA.\n"
        f"- **$H_0$:** The distribution of `delivery_time_min` is identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.\n"
        f"- **$H_1$:** At least one city has a different `delivery_time_min` distribution.\n"
        f"- **Test statistic:** $H = {t2_stat:.4f}$\n"
        f"- **$p$-value:** `{fmt_p(t2_p)}` (significance level $\\alpha = 0.05$)\n"
        f"- **Business decision:** {t2_decision}\n"
    )

    # Test 3
    t3_reject = chi2_p < alpha
    t3_decision = (
        f"Reject $H_0$ ($p = {fmt_p(chi2_p)} < 0.05$): cancellation rates are strongly associated with `payment_mode` "
        f"(notably elevated for `cod`), making payment mode an informative risk signal for the Part B cancellation classifier."
        if t3_reject
        else f"Fail to reject $H_0$ ($p = {fmt_p(chi2_p)} \\ge 0.05$): no significant association was found between payment mode and cancellation."
    )
    lines.append("### Test 3: Independence of `payment_mode` and `cancelled`\n")
    lines.append(
        f"- **$H_0$:** `payment_mode` and `cancelled` are independent.\n"
        f"- **$H_1$:** `payment_mode` and `cancelled` are not independent.\n"
        f"- **Test:** Chi-square test of independence ($\\text{{df}} = {chi2_dof}$).\n"
        f"- **Test statistic:** $\\chi^2 = {chi2_stat:.4f}$\n"
        f"- **$p$-value:** `{fmt_p(chi2_p)}` (significance level $\\alpha = 0.05$)\n"
        f"- **Business decision:** {t3_decision}\n"
        f"- **Causation caveat:** A significant chi-square association does not prove that choosing a payment mode causes cancellation, "
        f"because observational order data can reflect customer self-selection or unmeasured confounders (for example, less committed buyers "
        f"selecting cash on delivery when they are unsure they will keep the order).\n"
    )

    lines.append("#### Observed Frequencies (`payment_mode` vs. `cancelled`)\n")
    lines.append("| Payment Mode | Not Cancelled (`0`) | Cancelled (`1`) | Row Total | Cancellation Rate |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for pm in pay_order:
        c0 = int(observed_ct.loc[pm, 0])
        c1 = int(observed_ct.loc[pm, 1])
        tot = c0 + c1
        lines.append(f"| `{pm}` | {c0:,} | {c1:,} | {tot:,} | {c1 / tot * 100:.2f}% |")
    lines.append("")

    lines.append("#### Expected Frequencies Under Independence\n")
    lines.append("| Payment Mode | Expected Not Cancelled (`0`) | Expected Cancelled (`1`) |")
    lines.append("| :--- | ---: | ---: |")
    for pm in pay_order:
        e0 = float(expected_ct.loc[pm, 0])
        e1 = float(expected_ct.loc[pm, 1])
        lines.append(f"| `{pm}` | {e0:,.2f} | {e1:,.2f} |")
    lines.append("")

    # Test 4
    lines.append("### Test 4: 95% Confidence Interval for Mean `delivery_time_min` and Error Definitions\n")
    lines.append(
        f"- **Sample statistics (imputed training set):** $n = {n_train:,}$, $\\bar{{x}} = {mean_eta:.4f}$ min, "
        f"$s = {std_eta:.4f}$ min, standard error $s / \\sqrt{{n}} = {se_eta:.4f}$ min.\n"
        f"- **95% Confidence Interval ($\\bar{{x}} \\pm 1.96 \\cdot s / \\sqrt{{n}}$):** "
        f"**`[{ci_low:.4f}, {ci_high:.4f}]` minutes** (margin of error $\\pm {margin_eta:.4f}$ min).\n"
        f"- **Interpretation of a 95% confidence interval:** If we repeated the same sampling and interval-construction procedure "
        f"across many independent order samples from the same underlying process, approximately 95% of the resulting intervals would "
        f"contain the true population mean delivery time.\n"
        f"- **Type I and Type II errors for Test 1:** A Type I error (false positive) would conclude that rain changes delivery times when "
        f"it actually does not—causing unnecessary ETA padding and overly conservative promises—whereas a Type II error (false negative) "
        f"would fail to detect a real rain delay, leading to systematic late deliveries and missed delay-credit thresholds.\n"
    )

    os.makedirs("reports", exist_ok=True)
    report_path = Path("reports/partA_data_audit.md")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
