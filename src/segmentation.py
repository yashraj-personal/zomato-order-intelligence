"""Customer segmentation and PCA analysis for Part C."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


SEGMENT_FEATURES = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)
K_VALUES = tuple(range(2, 8))


def dunn_index(points: np.ndarray, labels: np.ndarray) -> float:
    """Compute Dunn's index from minimum cross-cluster and maximum within-cluster point distances."""
    values = np.asarray(points, dtype=float)
    assignments = np.asarray(labels)
    clusters = np.unique(assignments)
    if values.ndim != 2 or len(values) != len(assignments) or len(clusters) < 2:
        raise ValueError("Dunn index requires a 2-D point matrix and at least two assigned clusters")
    if not np.isfinite(values).all():
        raise ValueError("Dunn index points must be finite")

    groups = [values[assignments == cluster] for cluster in clusters]
    largest_diameter = 0.0
    for group in groups:
        if len(group) > 1:
            distances = pdist(group, metric="euclidean")
            if distances.size:
                largest_diameter = max(largest_diameter, float(distances.max()))

    smallest_separation = float("inf")
    for left, right in combinations(groups, 2):
        separation = float(cdist(left, right, metric="euclidean").min())
        smallest_separation = min(smallest_separation, separation)

    if largest_diameter == 0.0:
        return float("inf") if smallest_separation > 0.0 else 0.0
    result = smallest_separation / largest_diameter
    if not np.isfinite(result) or result < 0.0:
        raise ArithmeticError("Dunn index calculation produced an invalid value")
    return float(result)


def _elbow_k(metrics: list[dict[str, float | int]]) -> int:
    """Find the WCSS elbow as the largest distance from the endpoint chord."""
    ordered = sorted(metrics, key=lambda row: int(row["k"]))
    x = np.asarray([int(row["k"]) for row in ordered], dtype=float)
    y = np.asarray([float(row["wcss"]) for row in ordered], dtype=float)
    y_span = float(y[0] - y[-1])
    if y_span <= 0.0:
        return int(x[0])
    x_norm = (x - x[0]) / (x[-1] - x[0])
    y_norm = (y - y[-1]) / y_span
    start = np.asarray([x_norm[0], y_norm[0]])
    end = np.asarray([x_norm[-1], y_norm[-1]])
    chord = end - start
    distances = np.abs(chord[0] * (start[1] - y_norm) - (start[0] - x_norm) * chord[1])
    distances /= np.linalg.norm(chord)
    interior = slice(1, -1)
    return int(x[1 + int(np.argmax(distances[interior]))])


def select_cluster_count(metrics: list[dict[str, float | int]]) -> tuple[int, int]:
    """Use the WCSS elbow to define a local candidate set and Dunn to choose within it."""
    ordered = sorted(metrics, key=lambda row: int(row["k"]))
    if [int(row["k"]) for row in ordered] != list(K_VALUES):
        raise ValueError("Cluster selection requires one metric row for every K from 2 through 7")
    elbow = _elbow_k(metrics)
    local_candidates = {k for k in K_VALUES if abs(k - elbow) <= 1}
    candidate_rows = [row for row in metrics if int(row["k"]) in local_candidates]
    chosen = max(candidate_rows, key=lambda row: (float(row["dunn_index"]), -int(row["k"])))
    return elbow, int(chosen["k"])


def _segment_label_and_action(
    profile: pd.Series, overall_mean: pd.Series, overall_scale: pd.Series
) -> tuple[str, str, str]:
    """Describe an observed profile relative to the customer-wide feature means."""
    directions = {
        "monthly_orders": "more frequent" if profile["monthly_orders"] >= overall_mean["monthly_orders"] else "less frequent",
        "avg_order_value_inr": "higher-spending" if profile["avg_order_value_inr"] >= overall_mean["avg_order_value_inr"] else "lower-spending",
        "promo_share": "more promotion-oriented" if profile["promo_share"] >= overall_mean["promo_share"] else "less promotion-oriented",
        "late_night_share": "more late-night" if profile["late_night_share"] >= overall_mean["late_night_share"] else "less late-night",
    }
    name = (
        f"{directions['monthly_orders']}, {directions['avg_order_value_inr']}, "
        f"{directions['promo_share']} and {directions['late_night_share']} customers"
    )

    standardized_deviations = (profile.loc[list(SEGMENT_FEATURES)] - overall_mean) / overall_scale
    dominant = str(standardized_deviations.abs().idxmax())
    high = bool(profile[dominant] >= overall_mean[dominant])
    actions = {
        "monthly_orders": (
            "Test a retention benefit tied to repeat orders and measure incremental frequency."
            if high
            else "Test a controlled reactivation offer to increase repeat ordering and measure lift."
        ),
        "avg_order_value_inr": (
            "Prioritize premium or basket-completion offers while monitoring margin."
            if high
            else "Test value bundles at modest spend levels and monitor contribution margin."
        ),
        "promo_share": (
            "Use targeted, capped promotions instead of blanket discounts and track incremental orders."
            if high
            else "Test an occasion-based offer against a no-offer holdout before scaling discounts."
        ),
        "late_night_share": (
            "Align late-night availability and staffing with this segment's observed ordering pattern."
            if high
            else "Schedule engagement around earlier ordering periods and validate timing in a campaign test."
        ),
    }
    return name, actions[dominant], dominant


def analyze_customer_segments(customers: pd.DataFrame) -> dict[str, Any]:
    """Fit K-Means for K=2..7, select K using WCSS and Dunn, and summarize PCA."""
    missing = set(SEGMENT_FEATURES).difference(customers.columns)
    if missing:
        raise ValueError(f"customers.csv is missing required features: {sorted(missing)}")
    if customers.empty:
        raise ValueError("customers.csv contains no customer rows")
    if "customer_id" in customers and customers["customer_id"].duplicated().any():
        raise ValueError("customers.csv contains duplicate customer_id values")

    original = customers.loc[:, list(SEGMENT_FEATURES)].copy()
    for feature in SEGMENT_FEATURES:
        original[feature] = pd.to_numeric(original[feature], errors="raise")
    raw_values = original.to_numpy(dtype=float)
    if not np.isfinite(raw_values).all():
        raise ValueError("Customer segmentation features must be present and finite")
    if any(original[feature].nunique() < 2 for feature in SEGMENT_FEATURES):
        raise ValueError("Each prescribed segmentation feature must vary across customers")
    if len(original) <= max(K_VALUES):
        raise ValueError("Not enough customer rows for all required K-Means configurations")

    scaler = StandardScaler()
    standardized = scaler.fit_transform(raw_values)
    if not np.isfinite(standardized).all():
        raise ArithmeticError("StandardScaler produced non-finite customer features")

    models: dict[int, KMeans] = {}
    metrics: list[dict[str, float | int]] = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(standardized)
        counts = np.bincount(labels, minlength=k)
        if len(np.unique(labels)) != k or np.any(counts == 0):
            raise AssertionError(f"K-Means produced an empty cluster for K={k}")
        metrics.append(
            {
                "k": k,
                "wcss": float(model.inertia_),
                "dunn_index": dunn_index(standardized, labels),
            }
        )
        models[k] = model

    elbow_k, selected_k = select_cluster_count(metrics)
    selected_model = models[selected_k]
    selected_labels = selected_model.labels_

    overall_mean = original.mean(axis=0)
    overall_scale = original.std(axis=0, ddof=0)
    if (overall_scale <= 0.0).any():
        raise ValueError("Customer feature scales must be positive for segment interpretation")

    profiles: list[dict[str, Any]] = []
    for cluster_id in range(selected_k):
        mask = selected_labels == cluster_id
        profile = original.loc[mask].mean(axis=0)
        business_name, action, dominant_feature = _segment_label_and_action(
            profile, overall_mean, overall_scale
        )
        row: dict[str, Any] = {
            "cluster": cluster_id,
            "customer_count": int(mask.sum()),
            "business_name": business_name,
            "recommendation": action,
            "dominant_feature": dominant_feature,
        }
        row.update({feature: float(profile[feature]) for feature in SEGMENT_FEATURES})
        profiles.append(row)

    pca = PCA(n_components=len(SEGMENT_FEATURES), svd_solver="full")
    pca_scores = pca.fit_transform(standardized)
    ratios = pca.explained_variance_ratio_.astype(float)
    if len(ratios) != 4 or not np.isclose(ratios.sum(), 1.0, atol=1e-6, rtol=0.0):
        raise AssertionError(f"PCA explained variance ratios do not sum to one: {ratios.sum()}")
    cumulative = np.cumsum(ratios)
    components_95 = int(np.searchsorted(cumulative, 0.95, side="left") + 1)
    centroid_coordinates = pca.transform(selected_model.cluster_centers_)[:, :2]
    centroid_rows = [
        {
            "cluster": cluster_id,
            "business_name": profiles[cluster_id]["business_name"],
            "pc1": float(centroid_coordinates[cluster_id, 0]),
            "pc2": float(centroid_coordinates[cluster_id, 1]),
        }
        for cluster_id in range(selected_k)
    ]

    assert pca_scores.shape == (len(original), 4)
    assert sum(profile["customer_count"] for profile in profiles) == len(original)
    return {
        "dataset_rows": int(customers.shape[0]),
        "dataset_columns": int(customers.shape[1]),
        "features": list(SEGMENT_FEATURES),
        "standardization": "StandardScaler (feature means 0 and population standard deviations 1)",
        "k_metrics": metrics,
        "elbow_k": elbow_k,
        "selected_k": selected_k,
        "profiles": profiles,
        "pca_ratios": [float(value) for value in ratios],
        "pca_cumulative": [float(value) for value in cumulative],
        "pca_components_95": components_95,
        "pca_ratio_sum": float(ratios.sum()),
        "centroid_coordinates": centroid_rows,
        "pca_limitation_sentences": [
            "PCA is a linear projection, so it can hide curved or otherwise nonlinear structure in customer behaviour.",
            "Each component mixes the four standardized measures, which makes the axes less direct to interpret as business behaviours.",
        ],
    }
