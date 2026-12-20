"""Shared feature engineering, preprocessing builders, and validation splits for Part B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
RESTAURANTS_PATH = REPO_ROOT / "data" / "restaurants.csv"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def compute_restaurant_freq(train_df: pd.DataFrame) -> dict[int, int]:
    """Compute restaurant_id order frequency counts strictly from training data."""
    return {int(k): int(v) for k, v in train_df["restaurant_id"].value_counts().to_dict().items()}


def get_eta_val_split(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single canonical 80/20 ETA validation split (seed 42) reused across Stage 1."""
    tr_sub, val_sub = train_test_split(train_df, test_size=0.20, random_state=42)
    return tr_sub.reset_index(drop=True), val_sub.reset_index(drop=True)


def build_features(
    df: pd.DataFrame,
    freq_counts: dict[int, int] | None = None,
) -> pd.DataFrame:
    """Build leak-free features for ETA and cancellation models.

    Steps:
      (a) Left-join restaurants.csv on restaurant_id (cuisine, rating, avg_prep_min, price_tier).
      (b) Extract hour and peak-hour flag (19..21 inclusive) from order_ts.
      (c) Cyclical hour encoding (hour_sin, hour_cos).
      (d) Frequency-encode restaurant_id using training-set freq_counts (unseen -> 0).
      (e) Interaction feature dist_x_rain and binned feature distance_band.
    """
    out = df.copy()
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    rest_cols = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    # Avoid duplicate columns if already joined
    drop_existing = [c for c in rest_cols[1:] if c in out.columns]
    if drop_existing:
        out = out.drop(columns=drop_existing)
    out = out.merge(restaurants[rest_cols], on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"], errors="raise")
    out["hour"] = ts.dt.hour.astype(float)
    out["is_peak_hour"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)

    counts = freq_counts or {}
    out["restaurant_freq"] = (
        out["restaurant_id"]
        .map(lambda rid: counts.get(int(rid), 0) if pd.notna(rid) else 0)
        .astype(float)
    )

    # Interaction: distance_km * rain_indicator (NaN preserved if either input is missing)
    weather_s = out["weather"].astype("object")
    rain_ind = np.where(
        weather_s.isna(),
        np.nan,
        np.where(weather_s.isin(["rain", "heavy_rain"]), 1.0, 0.0),
    )
    out["dist_x_rain"] = out["distance_km"].astype(float) * rain_ind

    # Binned distance feature (short <= 3 km, medium 3-7 km, long > 7 km; NaN preserved)
    dist_vals = out["distance_km"].astype(float)
    out["distance_band"] = pd.cut(
        dist_vals,
        bins=[0.0, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    ).astype("object")
    out.loc[dist_vals.isna(), "distance_band"] = np.nan

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(linear_family: bool = True) -> ColumnTransformer:
    """Create ColumnTransformer with train-only imputation, scaling, and one-hot encoding."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    if linear_family:
        ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    else:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_feature_pipeline(
    freq_counts: dict[int, int],
    estimator: Any,
    linear_family: bool = True,
) -> Pipeline:
    """Build full end-to-end Pipeline starting with FunctionTransformer(build_features)."""
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(linear_family=linear_family)),
            ("model", estimator),
        ]
    )


def get_transformed_feature_names(prep: ColumnTransformer) -> list[str]:
    """Extract readable feature names after fitting ColumnTransformer."""
    num_names = list(NUMERIC_FEATURES)
    ohe = prep.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return num_names + cat_names
