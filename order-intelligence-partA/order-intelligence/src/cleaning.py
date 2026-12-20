"""Data cleaning, validation, stratified splitting, outlier flagging, and imputation for Part A."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MISSING_TRACKED_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def count_tracked_missing(df: pd.DataFrame) -> int:
    """Count total missing cells across the four tracked columns."""
    return int(df[MISSING_TRACKED_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders keeping literal 'NA' as text until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _parse_mixed_order_ts(series: pd.Series) -> pd.Series:
    """Parse both explicit timestamp formats without day/month swapping."""
    s = series.astype(str).str.strip()
    is_slash = s.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[~is_slash] = pd.to_datetime(
        s.loc[~is_slash], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[is_slash] = pd.to_datetime(
        s.loc[is_slash], format="%d/%m/%Y %H:%M", errors="raise"
    )
    return parsed


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the four Part A cleaning steps in order and return (cleaned_df, step_logs).

    Step 1: Remove exact duplicate rows, keeping the first occurrence.
    Step 2: Standardise strings (strip whitespace, city title case, Bangalore -> Bengaluru,
            replace literal 'NA' in weather with NaN).
    Step 3: Correct types (order_value_inr to float, explicit two-format datetime parsing).
    Step 4: Remove impossible values (items == 0 and distance_km < 0).
    """
    out = df.copy()
    logs: list[dict[str, Any]] = [
        {
            "step": "Raw load",
            "description": "Loaded with keep_default_na=False, na_values=['']",
            "rows": int(len(out)),
            "missing_cells": count_tracked_missing(out),
        }
    ]

    # Step 1: remove exact duplicates
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    logs.append(
        {
            "step": "Cleaning step 1",
            "description": "Remove exact duplicate rows (keep first)",
            "rows": int(len(out)),
            "missing_cells": count_tracked_missing(out),
        }
    )

    # Step 2: standardise strings and convert literal "NA" in weather to true missing
    out["city"] = (
        out["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    out["weather"] = out["weather"].astype(str).str.strip().replace({"NA": np.nan})
    out["payment_mode"] = out["payment_mode"].astype(str).str.strip().str.lower()
    logs.append(
        {
            "step": "Cleaning step 2",
            "description": "Standardise strings (city case/spaces/Bangalore->Bengaluru; weather 'NA'->NaN)",
            "rows": int(len(out)),
            "missing_cells": count_tracked_missing(out),
        }
    )

    # Step 3: correct types
    val_str = (
        out["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    out["order_value_inr"] = val_str.astype(float)
    out["order_ts"] = _parse_mixed_order_ts(out["order_ts"])
    for num_col in ["distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")
    for int_col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        out[int_col] = pd.to_numeric(out[int_col], errors="raise").astype(int)

    logs.append(
        {
            "step": "Cleaning step 3",
            "description": "Correct types (order_value_inr -> float; explicit two-format order_ts -> datetime)",
            "rows": int(len(out)),
            "missing_cells": count_tracked_missing(out),
        }
    )

    # Step 4: remove impossible values (items == 0 or distance_km < 0), preserving NaNs
    valid_mask = (out["items"] != 0) & ~(out["distance_km"] < 0)
    out = out.loc[valid_mask].reset_index(drop=True)
    logs.append(
        {
            "step": "Cleaning step 4",
            "description": "Remove impossible values (items == 0 or distance_km < 0)",
            "rows": int(len(out)),
            "missing_cells": count_tracked_missing(out),
        }
    )

    return out, logs


def validate_cleaned_orders(df: pd.DataFrame) -> None:
    """Run loud post-cleaning assertions required by Part A task 3."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows remain after cleaning."
    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        f"Unexpected city values: {set(df['city'].unique())}"
    )
    assert (df["items"] >= 1).all(), "Found orders with items < 1."
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km values."
    assert df["order_ts"].notna().all(), "Found unparsed order_ts values."
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts is not datetime."
    assert (df["order_ts"] >= TS_MIN).all() and (df["order_ts"] <= TS_MAX).all(), (
        "Found order_ts outside [2026-01-01 00:00, 2026-04-30 23:59]."
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric."
    assert df["order_value_inr"].notna().all(), "order_value_inr contains missing values."


def stratified_train_test_split(
    df: pd.DataFrame,
    stratify_col: str = "cancelled",
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic stratified train/test split using NumPy only."""
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    test_idx: list[np.ndarray] = []

    for label in sorted(df[stratify_col].unique()):
        idx = df.index[df[stratify_col] == label].to_numpy().copy()
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])

    train_all = np.concatenate(train_idx)
    test_all = np.concatenate(test_idx)
    rng.shuffle(train_all)
    rng.shuffle(test_all)

    train_df = df.loc[train_all].reset_index(drop=True)
    test_df = df.loc[test_all].reset_index(drop=True)
    return train_df, test_df


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Flag order_value_inr outliers using IQR fences computed strictly on train."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence)
        | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence)
        | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    meta = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, meta


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute missing values using medians (numeric) and mode (weather) learned strictly on train."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians: dict[str, float] = {}
    for col in numeric_cols:
        med = float(train_imp[col].median())
        medians[col] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed."
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed."

    meta = {"medians": medians, "weather_mode": weather_mode}
    return train_imp, test_imp, meta
