"""Regression checks for empirical uncertainty and binary drift calculations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import unittest

from mlops.drift import numeric_psi
from src.calibration import apply_isotonic_calibration, fit_oof_isotonic_calibration, oof_absolute_error_interval_summary


class CalibrationAndDriftTests(unittest.TestCase):
    def test_binary_numeric_psi_uses_reference_quantiles_for_two_categories(self):
        reference = pd.Series([0] * 80 + [1] * 20)
        same = pd.Series([0] * 80 + [1] * 20)
        shifted = pd.Series([0] * 50 + [1] * 50)
        same_psi, same_bins, _, _ = numeric_psi(reference, same)
        shifted_psi, shifted_bins, _, _ = numeric_psi(reference, shifted)
        self.assertEqual(same_bins, 2)
        self.assertEqual(shifted_bins, 2)
        self.assertEqual(same_psi, 0.0)
        self.assertGreater(shifted_psi, 0.0)

    def test_single_value_numeric_feature_has_one_zero_psi_bin(self):
        psi, n_bins, _, _ = numeric_psi(pd.Series([0] * 12), pd.Series([0] * 5))
        self.assertEqual(n_bins, 1)
        self.assertEqual(psi, 0.0)


    def test_empirical_oof_interval_uses_requested_finite_sample_rank(self):
        summary = oof_absolute_error_interval_summary(np.arange(1.0, 101.0), coverage=0.90)
        self.assertEqual(summary["finite_sample_rank"], 91)
        self.assertEqual(summary["interval_half_width_minutes"], 91.0)
        self.assertEqual(summary["observed_oof_coverage"], 0.91)
        self.assertIn("not formal split conformal", oof_absolute_error_interval_summary.__doc__)


    def test_isotonic_calibration_is_monotonic_and_bounded(self):
        labels = np.asarray([0, 0, 1, 0, 1, 1, 0, 1, 0, 1] * 5)
        scores = np.linspace(0.05, 0.95, labels.size)
        result = fit_oof_isotonic_calibration(labels, scores, folds=5, seed=42)
        calibrated = apply_isotonic_calibration(scores, result["x_thresholds"], result["y_thresholds"])
        self.assertTrue(np.isfinite(calibrated).all())
        self.assertTrue(np.all((calibrated >= 0.0) & (calibrated <= 1.0)))
        self.assertTrue(np.all(np.diff(calibrated) >= -1e-12))
