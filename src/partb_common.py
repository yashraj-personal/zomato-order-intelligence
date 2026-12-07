"""Shared feature, preprocessing, data, and metric helpers for Part B."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "items",
    "log_order_value",
    "distance_km",
    "promo_used",
    "restaurant_order_frequency",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "distance_x_rain",
    "items_x_distance",
    "restaurant_rating",
    "restaurant_avg_prep_min",
]
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "restaurant_price_tier",
    "distance_band",
    "item_count_band",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ETA_EXCLUDED = {
    "order_id": "Row identifier; it has no prediction-time meaning.",
    "customer_id": "Direct customer identifier; excluded to avoid memorizing identities.",
    "restaurant_id": "Raw identifier excluded; it is used only for the training frequency map and restaurant metadata join.",
    "order_ts": "Raw timestamp excluded; only hour and cyclical/peak-hour features are retained.",
    "prep_time_min": "Excluded: this is realized preparation time, unavailable when the initial ETA is shown.",
    "rider_load": "Excluded: the assigned rider's live load is not guaranteed at initial order confirmation.",
    "delivery_time_min": "ETA target; never an input to the ETA model.",
    "cancelled": "Post-order outcome and Stage 2 target; not available for an ETA shown at order time.",
    "refund_issued": "Post-outcome information; unavailable at order time.",
}


def read_part_a() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the committed Part A split without regenerating or imputing it."""
    train = pd.read_csv(ROOT / "data" / "train.csv", keep_default_na=False, na_values=[""])
    test = pd.read_csv(ROOT / "data" / "test.csv", keep_default_na=False, na_values=[""])
    return train, test


def frequency_counts(train: pd.DataFrame) -> dict[object, int]:
    """Compute the required restaurant frequency dictionary on training orders."""
    return train["restaurant_id"].value_counts().to_dict()


def make_preprocessor(*, linear: bool) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if linear else None,
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )


def make_pipeline(
    estimator: Any, counts: dict[object, int], *, linear: bool, memory=None
) -> Pipeline:
    """Build a model pipeline whose first step embeds training frequency counts."""
    return Pipeline(
        [
            (
                "feature_builder",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(linear=linear)),
            ("model", estimator),
        ],
        memory=memory,
    )


def transform_features(pipeline: Pipeline, orders: pd.DataFrame):
    """Run the saved feature and preprocessing steps, excluding the estimator."""
    engineered = pipeline.named_steps["feature_builder"].transform(orders)
    return pipeline.named_steps["preprocess"].transform(engineered)


def rmse(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lf_text_bytes(path: Path) -> bytes:
    """Return text bytes with CRLF normalized, matching the repository LF attributes."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256_lf_text_file(path: Path) -> str:
    """Hash a text file in its canonical LF form on every operating system."""
    return hashlib.sha256(lf_text_bytes(path)).hexdigest()


def feature_name_map(names: list[str]) -> dict[str, str]:
    return {
        name: name.replace("numeric__", "").replace("categorical__", "")
        for name in names
    }
