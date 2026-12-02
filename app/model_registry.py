"""Load and describe the trusted, repository-local Part B artefacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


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
    for path in (eta_path, cancel_path, threshold_path):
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
    )
