"""Validation-only calibration helpers for prediction uncertainty."""
from __future__ import annotations

import math

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold


def oof_absolute_error_interval_summary(errors, coverage: float = 0.90) -> dict:
    """Summarize an empirical OOF residual interval; this is not formal split conformal."""
    values = np.asarray(errors, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("calibration errors must be a non-empty finite non-negative vector")
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between zero and one")
    rank = min(values.size, int(math.ceil((values.size + 1) * coverage)))
    quantile = float(np.partition(values, rank - 1)[rank - 1])
    return {
        "method": "five-fold out-of-fold absolute-residual empirical interval",
        "target_coverage": float(coverage),
        "interval_half_width_minutes": quantile,
        "calibration_rows": int(values.size),
        "finite_sample_rank": rank,
        "observed_oof_coverage": float(np.mean(values <= quantile)),
    }


def _expected_calibration_error(y_true, probabilities, bins: int = 10) -> float:
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    probability = np.asarray(probabilities, dtype=float).reshape(-1)
    if truth.size != probability.size or truth.size == 0:
        raise ValueError("calibration vectors must have the same non-zero length")
    if not np.isfinite(probability).all() or np.any((probability < 0.0) | (probability > 1.0)):
        raise ValueError("calibration probabilities must be finite and in [0, 1]")
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(probability, edges[1:-1], right=False), 0, bins - 1)
    value = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            value += float(mask.mean()) * abs(float(probability[mask].mean()) - float(truth[mask].mean()))
    return float(value)


def fit_oof_isotonic_calibration(y_true, probabilities, *, folds: int = 5, seed: int = 42) -> dict:
    """Fit a deployable isotonic map and cross-fit it over OOF scores for honest diagnostics."""
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    raw = np.asarray(probabilities, dtype=float).reshape(-1)
    if truth.size != raw.size or truth.size < folds or len(np.unique(truth)) != 2:
        raise ValueError("calibration needs matching binary labels and probabilities across all folds")
    if not np.isfinite(raw).all() or np.any((raw < 0.0) | (raw > 1.0)):
        raise ValueError("calibration probabilities must be finite and in [0, 1]")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cross_fitted = np.empty_like(raw)
    for fit_indices, validation_indices in splitter.split(raw, truth):
        fold_calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        fold_calibrator.fit(raw[fit_indices], truth[fit_indices])
        cross_fitted[validation_indices] = fold_calibrator.predict(raw[validation_indices])
    fitted = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    fitted.fit(raw, truth)
    calibrated = np.asarray(fitted.predict(raw), dtype=float)
    return {
        "method": "isotonic regression fit to five-fold out-of-fold training probabilities",
        "calibration_rows": int(truth.size),
        "folds": int(folds),
        "random_state": int(seed),
        "raw_brier_score": float(np.mean(np.square(raw - truth))),
        "cross_fitted_calibrated_brier_score": float(np.mean(np.square(cross_fitted - truth))),
        "raw_expected_calibration_error": _expected_calibration_error(truth, raw),
        "cross_fitted_calibrated_expected_calibration_error": _expected_calibration_error(truth, cross_fitted),
        "x_thresholds": [float(value) for value in fitted.X_thresholds_],
        "y_thresholds": [float(value) for value in fitted.y_thresholds_],
    }


def apply_isotonic_calibration(probabilities, x_thresholds, y_thresholds) -> np.ndarray:
    """Apply a serialized isotonic calibration map to probabilities."""
    raw = np.asarray(probabilities, dtype=float)
    x = np.asarray(x_thresholds, dtype=float)
    y = np.asarray(y_thresholds, dtype=float)
    if raw.size and (not np.isfinite(raw).all() or np.any((raw < 0.0) | (raw > 1.0))):
        raise ValueError("prediction probabilities must be finite and in [0, 1]")
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("serialized isotonic thresholds must be matching one-dimensional arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) < 0) or np.any(np.diff(y) < 0):
        raise ValueError("serialized isotonic thresholds must be finite and monotonic")
    return np.interp(raw, x, y, left=y[0], right=y[-1])
