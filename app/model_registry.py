"""Load and describe the trusted, repository-local Part B artefacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features


@dataclass(frozen=True)
class ModelBundle:
    eta: Any
    cancel: Any
    threshold: float
    eta_name: str
    cancel_name: str
    eta_version: str
    cancel_version: str
    eta_features: tuple[str, ...]
    cancel_features: tuple[str, ...]
    request_features: tuple[str, ...]
    eta_interval_half_width: float
    eta_interval_coverage: float
    eta_observed_oof_coverage: float
    cancel_calibration_x: tuple[float, ...]
    cancel_calibration_y: tuple[float, ...]
    cancel_calibration_metrics: dict[str, float]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _normalized_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _feature_columns(pipeline: Any) -> tuple[str, ...]:
    preprocessor = pipeline.named_steps["preprocess"]
    columns: list[str] = []
    for _, transformer, selected in preprocessor.transformers_:
        if transformer == "drop" or selected == "drop":
            continue
        if isinstance(selected, (list, tuple)):
            columns.extend(str(name) for name in selected)
    return tuple(columns)


def _verify_training_transformer(pipeline: Any, label: str) -> None:
    if not getattr(pipeline, "steps", None):
        raise RuntimeError(f"{label} pipeline has no steps")
    step_name, transformer = pipeline.steps[0]
    if not isinstance(transformer, FunctionTransformer) or transformer.func is not build_features:
        raise RuntimeError(f"{label} pipeline must start with the saved build_features function")
    frequency_counts = (transformer.kw_args or {}).get("freq_counts")
    if not isinstance(frequency_counts, dict) or not frequency_counts:
        raise RuntimeError(f"{label} pipeline does not embed training restaurant frequencies")
    if step_name != "feature_builder":
        raise RuntimeError(f"{label} pipeline first step has unexpected name {step_name!r}")


def load_models(root: Path) -> ModelBundle:
    """Load the existing Part B pipelines and saved threshold exactly once."""
    eta_path = root / "models" / "eta_pipeline.joblib"
    cancel_path = root / "models" / "cancel_pipeline.joblib"
    threshold_path = root / "models" / "cancel_threshold.json"
    eta_calibration_path = root / "models" / "eta_calibration.json"
    cancel_calibration_path = root / "models" / "cancel_calibration.json"
    for path in (eta_path, cancel_path, threshold_path, eta_calibration_path, cancel_calibration_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required trusted project artefact is missing: {path.name}")
    eta = joblib.load(eta_path)
    cancel = joblib.load(cancel_path)
    _verify_training_transformer(eta, "ETA")
    _verify_training_transformer(cancel, "Cancellation")
    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_data["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Saved cancellation threshold must be between 0 and 1")
    eta_calibration = json.loads(eta_calibration_path.read_text(encoding="utf-8"))
    cancel_calibration = json.loads(cancel_calibration_path.read_text(encoding="utf-8"))
    train_hash = _normalized_sha256(root / "data" / "train.csv")
    if eta_calibration.get("train_data_sha256") != train_hash or cancel_calibration.get("train_data_sha256") != train_hash:
        raise RuntimeError("Prediction calibration files do not match the normalized data/train.csv hash")
    eta_half_width = float(eta_calibration["interval_half_width_minutes"])
    eta_coverage = float(eta_calibration["target_coverage"])
    eta_observed_coverage = float(eta_calibration["observed_oof_coverage"])
    if (
        not np.isfinite(eta_half_width)
        or eta_half_width < 0.0
        or not 0.0 < eta_coverage < 1.0
        or not 0.0 <= eta_observed_coverage <= 1.0
    ):
        raise ValueError("ETA prediction-interval calibration is invalid")
    calibration_x = tuple(float(value) for value in cancel_calibration["x_thresholds"])
    calibration_y = tuple(float(value) for value in cancel_calibration["y_thresholds"])
    if len(calibration_x) < 2 or len(calibration_x) != len(calibration_y):
        raise ValueError("Cancellation isotonic calibration thresholds are invalid")
    if any(not 0.0 <= value <= 1.0 for value in calibration_x + calibration_y):
        raise ValueError("Cancellation isotonic calibration values must be in [0, 1]")
    if any(right < left for left, right in zip(calibration_x, calibration_x[1:])) or any(
        right < left for left, right in zip(calibration_y, calibration_y[1:])
    ):
        raise ValueError("Cancellation isotonic calibration thresholds must be monotonic")
    calibration_metrics = {
        key: float(cancel_calibration[key])
        for key in (
            "raw_brier_score", "cross_fitted_calibrated_brier_score",
            "raw_expected_calibration_error", "cross_fitted_calibrated_expected_calibration_error",
        )
    }
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in calibration_metrics.values()):
        raise ValueError("Cancellation calibration diagnostics are invalid")
    eta_name = type(eta.steps[-1][1]).__name__
    cancel_name = type(cancel.steps[-1][1]).__name__
    return ModelBundle(
        eta=eta,
        cancel=cancel,
        threshold=threshold,
        eta_name=eta_name,
        cancel_name=cancel_name,
        eta_version=_sha256(eta_path),
        cancel_version=_sha256(cancel_path),
        eta_features=_feature_columns(eta),
        cancel_features=_feature_columns(cancel),
        request_features=(
            "restaurant_id", "order_ts", "city", "items", "order_value_inr",
            "distance_km", "weather", "payment_mode", "promo_used",
        ),
        eta_interval_half_width=eta_half_width,
        eta_interval_coverage=eta_coverage,
        eta_observed_oof_coverage=eta_observed_coverage,
        cancel_calibration_x=calibration_x,
        cancel_calibration_y=calibration_y,
        cancel_calibration_metrics=calibration_metrics,
    )
