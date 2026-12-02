"""Cleaning, split-safe outlier flagging, and training-only imputation for Part A."""

from __future__ import annotations

import numpy as np
import pandas as pd


MISSING_AUDIT_COLUMNS = ("distance_km", "prep_time_min", "rider_load", "weather")


def _audit_snapshot(label: str, frame: pd.DataFrame) -> dict[str, object]:
    """Return actual row and missing-cell counts for the cleaning audit."""
    missing = int(frame.loc[:, MISSING_AUDIT_COLUMNS].isna().sum().sum())
    return {"stage": label, "rows": int(len(frame)), "missing_cells": missing}


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the four official cleaning steps in order and retain audit counts."""
    cleaned = df.copy()
    audit = [_audit_snapshot("Raw input", cleaned)]

    # Step 1: exact duplicates only; keep the first occurrence.
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    audit.append(_audit_snapshot("After step 1: exact duplicates removed", cleaned))

    # Step 2: trim every text field, normalize city names, and make the
    # deliberately text-coded weather missing values genuine missing values.
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    cleaned["city"] = cleaned["city"].astype("string").str.title()
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})
    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    audit.append(_audit_snapshot("After step 2: strings standardized", cleaned))

    # Step 3: explicitly clean currency text and parse each known timestamp
    # representation with its own format; no mixed-format inference is used.
    values = cleaned["order_value_inr"].astype("string")
    values = values.str.replace(r"^INR\s*", "", regex=True).str.replace(",", "", regex=False)
    cleaned["order_value_inr"] = pd.to_numeric(values, errors="raise").astype(float)

    timestamp_text = cleaned["order_ts"].astype("string")
    year_first = timestamp_text.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")
    day_first = timestamp_text.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}")
    assert bool((year_first | day_first).all()), "Unexpected order_ts format found"
    parsed = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[day_first] = pd.to_datetime(
        timestamp_text.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    cleaned["order_ts"] = parsed
    audit.append(_audit_snapshot("After step 3: types corrected", cleaned))

    # Step 4: remove only impossible rows. Extreme baskets are kept for Part C.
    impossible = cleaned["items"].eq(0) | cleaned["distance_km"].lt(0)
    cleaned = cleaned.loc[~impossible].copy()
    audit.append(_audit_snapshot("After step 4: impossible rows removed", cleaned))

    cleaned.attrs["cleaning_log"] = audit
    return cleaned


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag value outliers using IQR fences learned from training data only."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75]).tolist()
    iqr = q3 - q1
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)

    train_flagged = train.copy()
    test_flagged = test.copy()
    train_flagged["is_value_outlier"] = (
        train_flagged["order_value_inr"].lt(lower_fence)
        | train_flagged["order_value_inr"].gt(upper_fence)
    ).astype("int8")
    test_flagged["is_value_outlier"] = (
        test_flagged["order_value_inr"].lt(lower_fence)
        | test_flagged["order_value_inr"].gt(upper_fence)
    ).astype("int8")

    fences = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
              "lower_fence": lower_fence, "upper_fence": upper_fence}
    train_flagged.attrs["outlier_fences"] = fences
    test_flagged.attrs["outlier_fences"] = fences
    return train_flagged, test_flagged


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute both partitions with numeric medians and weather mode from train."""
    numeric_columns = train.select_dtypes(include=[np.number]).columns.tolist()
    medians = train.loc[:, numeric_columns].median()
    weather_modes = train["weather"].mode(dropna=True)
    assert not weather_modes.empty, "Training weather has no observed values"
    weather_mode = str(weather_modes.iloc[0])

    train_imputed = train.copy()
    test_imputed = test.copy()
    train_imputed.loc[:, numeric_columns] = train_imputed.loc[:, numeric_columns].fillna(medians)
    test_imputed.loc[:, numeric_columns] = test_imputed.loc[:, numeric_columns].fillna(medians)
    train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
    test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

    assert int(train_imputed.isna().sum().sum()) == 0, "Training data still has missing values"
    assert int(test_imputed.isna().sum().sum()) == 0, "Test data still has missing values"
    values = {column: float(value) for column, value in medians.items()}
    values["weather_mode"] = weather_mode
    train_imputed.attrs["imputation_values"] = values
    test_imputed.attrs["imputation_values"] = values
    return train_imputed, test_imputed