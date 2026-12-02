"""Unsupervised order-anomaly detection for Part C."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


ANOMALY_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
)
CONTAMINATION_LEVELS = (0.005, 0.01, 0.02)


def zscore_flags(values: np.ndarray, threshold: float = 3.0) -> tuple[np.ndarray, float, float]:
    """Return population-standard-deviation Z-score flags and the fitted mean/scale."""
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Z-score input must be a non-empty finite vector")
    if threshold <= 0.0:
        raise ValueError("Z-score threshold must be positive")
    mean = float(vector.mean())
    standard_deviation = float(vector.std(ddof=0))
    if standard_deviation == 0.0:
        return np.zeros(vector.shape, dtype=bool), mean, standard_deviation
    return np.abs((vector - mean) / standard_deviation) > threshold, mean, standard_deviation


def iqr_flags(values: np.ndarray) -> tuple[np.ndarray, float, float, float, float, float]:
    """Return strict Tukey-fence flags, quartiles, IQR and fences."""
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("IQR input must be a non-empty finite vector")
    q1, q3 = (float(value) for value in np.quantile(vector, [0.25, 0.75], method="linear"))
    spread = q3 - q1
    lower = q1 - 1.5 * spread
    upper = q3 + 1.5 * spread
    return (vector < lower) | (vector > upper), q1, q3, spread, float(lower), float(upper)


def prepare_combined_orders(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Combine Part A cleaned splits and median-impute only the five required inputs."""
    required = {"order_id", *ANOMALY_FEATURES}
    for label, frame in (("train.csv", train), ("test.csv", test)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing anomaly-analysis columns: {sorted(missing)}")

    train_rows = train.loc[:, ["order_id", *ANOMALY_FEATURES]].copy()
    test_rows = test.loc[:, ["order_id", *ANOMALY_FEATURES]].copy()
    if set(train_rows["order_id"]).intersection(set(test_rows["order_id"])):
        raise ValueError("Part A train and test contain overlapping order IDs")
    combined = pd.concat([train_rows, test_rows], ignore_index=True)
    if combined["order_id"].isna().any() or combined["order_id"].duplicated().any():
        raise ValueError("Combined anomaly data must have non-missing, unique order IDs")

    numeric = combined.loc[:, list(ANOMALY_FEATURES)].apply(pd.to_numeric, errors="raise")
    medians = numeric.median(axis=0, skipna=True)
    if medians.isna().any() or not np.isfinite(medians.to_numpy(dtype=float)).all():
        raise ValueError("A required anomaly feature has no finite median")
    imputed = numeric.fillna(medians)
    values = imputed.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Median imputation did not produce finite anomaly features")
    combined.loc[:, list(ANOMALY_FEATURES)] = values
    median_values = {feature: float(medians[feature]) for feature in ANOMALY_FEATURES}
    return combined, median_values


def _binary_metrics(
    order_ids: pd.Series, predictions: np.ndarray, truth_ids: set[Any]
) -> dict[str, int | float]:
    predicted_ids = set(order_ids.loc[np.asarray(predictions, dtype=bool)].tolist())
    true_positive = len(predicted_ids.intersection(truth_ids))
    false_positive = len(predicted_ids.difference(truth_ids))
    false_negative = len(truth_ids.difference(predicted_ids))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "flagged_count": int(len(predicted_ids)),
        "true_positives": int(true_positive),
        "false_positives": int(false_positive),
        "false_negatives": int(false_negative),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def analyze_anomalies(
    train: pd.DataFrame, test: pd.DataFrame, anomaly_truth: pd.DataFrame
) -> dict[str, Any]:
    """Fit all detectors without labels, then score them against anomaly_truth.csv."""
    combined, medians = prepare_combined_orders(train, test)
    values = combined.loc[:, list(ANOMALY_FEATURES)].to_numpy(dtype=float)
    order_values = combined["order_value_inr"].to_numpy(dtype=float)

    zscore_predictions, value_mean, value_std = zscore_flags(order_values, threshold=3.0)
    (
        iqr_predictions,
        q1,
        q3,
        iqr,
        lower_fence,
        upper_fence,
    ) = iqr_flags(order_values)

    isolation_predictions: dict[float, np.ndarray] = {}
    for contamination in CONTAMINATION_LEVELS:
        detector = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_jobs=1,
        )
        raw_predictions = detector.fit_predict(values)
        if not set(np.unique(raw_predictions)).issubset({-1, 1}):
            raise AssertionError("IsolationForest returned an unexpected class label")
        isolation_predictions[contamination] = raw_predictions == -1

    if "order_id" not in anomaly_truth:
        raise ValueError("anomaly_truth.csv must contain order_id")
    if anomaly_truth["order_id"].isna().any() or anomaly_truth["order_id"].duplicated().any():
        raise ValueError("anomaly_truth.csv must contain unique, non-missing order IDs")
    truth_ids = set(anomaly_truth["order_id"].tolist())
    available_ids = set(combined["order_id"].tolist())
    if len(truth_ids) != 120:
        raise AssertionError(f"Expected 120 labelled anomalous IDs, found {len(truth_ids)}")
    if not truth_ids.issubset(available_ids):
        raise AssertionError("Some anomaly_truth order IDs are absent from the combined Part A split")

    method_predictions = {
        "Z-score": zscore_predictions,
        "IQR": iqr_predictions,
        "Isolation Forest (0.01)": isolation_predictions[0.01],
    }
    method_metrics = [
        {"method": method, **_binary_metrics(combined["order_id"], predictions, truth_ids)}
        for method, predictions in method_predictions.items()
    ]
    sensitivity_metrics = [
        {
            "contamination": contamination,
            **_binary_metrics(combined["order_id"], isolation_predictions[contamination], truth_ids),
        }
        for contamination in CONTAMINATION_LEVELS
    ]

    best = max(
        method_metrics,
        key=lambda row: (float(row["f1"]), float(row["precision"]), -int(row["flagged_count"])),
    )
    part_a_skewness = float(pd.to_numeric(train["order_value_inr"], errors="raise").skew())
    zscore_result = method_metrics[0]
    if int(zscore_result["true_positives"]) == len(truth_ids):
        zscore_coverage = "the Z-score found all 120 labelled injected orders"
    else:
        zscore_coverage = (
            f"the Z-score found {zscore_result['true_positives']} of the 120 labelled injected orders"
        )
    recommendation = (
        f"Deploy {best['method']}: it flags {best['flagged_count']:,} of {len(combined):,} orders "
        f"and has precision {best['precision']:.3f}, recall {best['recall']:.3f} and F1 {best['f1']:.3f}, "
        f"the strongest F1 in this comparison. This defines a review queue of "
        f"{100.0 * int(best['flagged_count']) / len(combined):.2f}% of orders. "
        f"Part A's training-set order_value_inr skewness is {part_a_skewness:.3f}, so strong right-skew "
        f"is present and a mean/standard-deviation threshold can be unreliable. Here {zscore_coverage}; "
        f"masking of the labelled injected baskets is not observed at this threshold, "
        f"but a larger or less extreme tail could inflate both statistics and hide subtler anomalies."
    )
    if len(recommendation.split()) > 120:
        raise AssertionError("Anomaly deployment recommendation exceeds 120 words")

    return {
        "dataset_rows": int(len(combined)),
        "dataset_columns": int(combined.shape[1]),
        "feature_names": list(ANOMALY_FEATURES),
        "medians": medians,
        "value_mean": value_mean,
        "value_population_std": value_std,
        "zscore_threshold": 3.0,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "iqr_lower_fence": float(lower_fence),
        "iqr_upper_fence": float(upper_fence),
        "ground_truth_count": int(len(truth_ids)),
        "method_metrics": method_metrics,
        "sensitivity_metrics": sensitivity_metrics,
        "part_a_training_order_value_skewness": part_a_skewness,
        "recommendation": recommendation,
    }
