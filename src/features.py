"""Reusable, split-safe feature engineering for Part B model pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RESTAURANTS_PATH = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"


def _parse_order_timestamps(values: pd.Series) -> pd.Series:
    """Parse supported source timestamps explicitly, without ambiguous inference."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce")

    text = values.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    formats = (
        (text.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}"), "%Y-%m-%d %H:%M"),
        (text.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"), "%Y-%m-%d %H:%M:%S"),
        (text.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}"), "%d/%m/%Y %H:%M"),
    )
    matched = pd.Series(False, index=values.index)
    for mask, fmt in formats:
        mask = mask.fillna(False) & ~matched
        if mask.any():
            parsed.loc[mask] = pd.to_datetime(text.loc[mask], format=fmt, errors="coerce")
            matched |= mask
    if (~matched).any():
        # The Part A CSV contains normalized timestamps. This explicit ISO
        # fallback allows serving callers to pass datetime-like values too.
        fallback = pd.to_datetime(text.loc[~matched], format="ISO8601", errors="coerce")
        parsed.loc[~matched] = fallback
    return parsed


def build_features(df: pd.DataFrame, freq_counts: dict[object, int]) -> pd.DataFrame:
    """Add restaurant, calendar, interaction, and binned features.

    The restaurant frequency map is learned from the Part A training orders
    and travels with saved pipelines as FunctionTransformer.kw_args.
    Row order, length, and index are preserved.
    """
    required = {"restaurant_id", "order_ts", "distance_km", "weather", "items", "order_value_inr"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"build_features is missing required order columns: {sorted(missing)}")

    original_index = df.index.copy()
    out = df.copy()
    position_column = "__partb_row_position__"
    if position_column in out.columns:
        raise ValueError(f"Reserved feature-engineering column present: {position_column}")
    out[position_column] = np.arange(len(out), dtype=np.int64)

    restaurants = pd.read_csv(RESTAURANTS_PATH)
    restaurant_columns = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    restaurants = restaurants.loc[:, restaurant_columns].rename(
        columns={
            "cuisine": "cuisine",
            "rating": "restaurant_rating",
            "avg_prep_min": "restaurant_avg_prep_min",
            "price_tier": "restaurant_price_tier",
        }
    )
    if out["restaurant_id"].dtype != restaurants["restaurant_id"].dtype:
        # Numeric IDs commonly arrive as strings at serving boundaries.
        out["restaurant_id"] = pd.to_numeric(out["restaurant_id"], errors="coerce").astype("Int64")
        restaurants["restaurant_id"] = restaurants["restaurant_id"].astype("Int64")
    out = out.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        sort=False,
        validate="many_to_one",
    ).sort_values(position_column, kind="stable")
    out = out.drop(columns=position_column)
    out.index = original_index

    timestamp = _parse_order_timestamps(out["order_ts"])
    out["hour"] = timestamp.dt.hour.astype("float64")
    out["is_peak_hour"] = timestamp.dt.hour.between(19, 21, inclusive="both").astype("int8")
    radians = (2.0 * np.pi * out["hour"]) / 24.0
    out["hour_sin"] = np.sin(radians)
    out["hour_cos"] = np.cos(radians)

    # Keep the raw restaurant ID only as a join key; the model receives this
    # training-derived frequency feature and restaurant attributes instead.
    out["restaurant_order_frequency"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype("float64")
    )
    out["distance_x_rain"] = out["distance_km"] * out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["items_x_distance"] = out["items"] * out["distance_km"]
    out["log_order_value"] = np.log1p(pd.to_numeric(out["order_value_inr"], errors="coerce").clip(lower=0))
    out["distance_band"] = pd.cut(
        out["distance_km"],
        bins=[-np.inf, 2.0, 5.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype("string")
    out["item_count_band"] = pd.cut(
        out["items"],
        bins=[0, 1, 3, np.inf],
        labels=["single", "small", "large"],
        include_lowest=True,
    ).astype("string")
    out["restaurant_price_tier"] = out["restaurant_price_tier"].astype("string")

    # sklearn's SimpleImputer expects NumPy/Python missing values for object
    # categories; normalize pandas 3 StringDtype's pd.NA to np.nan.
    for column in ["city", "weather", "payment_mode", "cuisine", "restaurant_price_tier",
                   "distance_band", "item_count_band"]:
        values = out[column].astype(object)
        out[column] = values.where(pd.notna(values), np.nan)

    if len(out) != len(df) or not out.index.equals(original_index):
        raise AssertionError("Feature engineering changed row count, order, or index")
    return out
