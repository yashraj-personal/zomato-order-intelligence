"""KS and PSI drift checks for the preserved Part A train/test split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]
NUMERIC_INPUTS = ("items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used")
WEATHER_CATEGORIES = ("clear", "rain", "heavy_rain", "missing")
MODEL_FEATURES = frozenset({"items", "order_value_inr", "distance_km", "promo_used", "weather"})
EMPTY_BIN_EPSILON = 1e-4


def _nonempty(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)


def _shares_with_empty_bin_floor(counts: np.ndarray) -> np.ndarray:
    shares = counts.astype(float) / max(1, int(counts.sum()))
    # The assignment specifies a 1e-4 share for empty bins. Existing shares
    # remain empirical; no post-hoc renormalisation changes the formula.
    shares[shares == 0.0] = EMPTY_BIN_EPSILON
    return shares


def numeric_psi(reference: pd.Series, comparison: pd.Series, bins: int = 10) -> tuple[float, int, int, int]:
    """Compute numeric PSI, using two explicit categories for binary inputs."""
    ref = _nonempty(reference)
    comp = _nonempty(comparison)
    if not len(ref) or not len(comp):
        raise ValueError("Numeric PSI needs at least one non-missing value in both samples")
    if set(np.unique(ref)).issubset({0.0, 1.0}) and set(np.unique(comp)).issubset({0.0, 1.0}):
        # Quantile edges collapse to one bin for a 0/1 feature, masking every
        # prevalence shift. Keep both semantic categories even when one side
        # has no observations in a category.
        ref_counts = np.asarray([np.count_nonzero(ref == 0.0), np.count_nonzero(ref == 1.0)])
        comp_counts = np.asarray([np.count_nonzero(comp == 0.0), np.count_nonzero(comp == 1.0)])
        expected = _shares_with_empty_bin_floor(ref_counts)
        actual = _shares_with_empty_bin_floor(comp_counts)
        value = float(np.sum((actual - expected) * np.log(actual / expected)))
        return value, 2, len(ref), len(comp)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        # A single-valued reference has one meaningful bin by definition.
        return 0.0, 1, len(ref), len(comp)
    n_bins = len(edges) - 1
    internal_edges = edges[1:-1]
    ref_index = np.clip(np.searchsorted(internal_edges, ref, side="right"), 0, n_bins - 1)
    comp_index = np.clip(np.searchsorted(internal_edges, comp, side="right"), 0, n_bins - 1)
    expected = _shares_with_empty_bin_floor(np.bincount(ref_index, minlength=n_bins))
    actual = _shares_with_empty_bin_floor(np.bincount(comp_index, minlength=n_bins))
    value = float(np.sum((actual - expected) * np.log(actual / expected)))
    return value, n_bins, len(ref), len(comp)


def categorical_psi(
    reference: pd.Series,
    comparison: pd.Series,
    categories: tuple[str, ...] = WEATHER_CATEGORIES,
) -> tuple[float, int, int, int]:
    """Compute categorical PSI, treating missing as an explicit category."""
    ref = reference.astype(object).where(reference.notna(), "missing").astype(str)
    comp = comparison.astype(object).where(comparison.notna(), "missing").astype(str)
    unexpected = (set(ref.unique()) | set(comp.unique())) - set(categories)
    if unexpected:
        raise ValueError(f"Unexpected weather categories: {sorted(unexpected)}")
    ref_counts = np.asarray([(ref == category).sum() for category in categories], dtype=int)
    comp_counts = np.asarray([(comp == category).sum() for category in categories], dtype=int)
    expected = _shares_with_empty_bin_floor(ref_counts)
    actual = _shares_with_empty_bin_floor(comp_counts)
    value = float(np.sum((actual - expected) * np.log(actual / expected)))
    return value, len(categories), len(ref), len(comp)


def drift_interpretation(psi: float) -> str:
    if psi < 0.1:
        return "No drift"
    if psi <= 0.2:
        return "Monitor"
    return "Significant drift"


def make_controlled_shift(test: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Copy test data, add 4 km to observed distance and target 25% heavy rain."""
    shifted = test.copy(deep=True)
    shifted["distance_km"] = pd.to_numeric(shifted["distance_km"], errors="coerce") + 4.0
    original_missing = shifted["weather"].isna()
    original_heavy = int(shifted["weather"].eq("heavy_rain").sum())
    target_heavy = int(round(0.25 * len(shifted)))
    needed = target_heavy - original_heavy
    if needed < 0:
        raise ValueError(f"Already have {original_heavy} heavy_rain rows, above target {target_heavy}")
    candidates = np.flatnonzero(~shifted["weather"].eq("heavy_rain").to_numpy())
    if needed > len(candidates):
        raise ValueError("Not enough non-heavy-rain rows to create the requested controlled shift")
    rng = np.random.RandomState(seed)
    selected = rng.choice(candidates, size=needed, replace=False) if needed else np.asarray([], dtype=int)
    shifted.iloc[selected, shifted.columns.get_loc("weather")] = "heavy_rain"
    missing_relabelled = int(original_missing.iloc[selected].sum()) if len(selected) else 0
    final_heavy = int(shifted["weather"].eq("heavy_rain").sum())
    if final_heavy != target_heavy:
        raise AssertionError(f"Controlled shift produced {final_heavy} heavy-rain rows, expected {target_heavy}")
    return shifted, {
        "seed": seed,
        "rows": len(shifted),
        "original_heavy_rain_rows": original_heavy,
        "target_heavy_rain_rows": target_heavy,
        "relabelled_rows": needed,
        "relabelled_originally_missing_weather": missing_relabelled,
        "final_heavy_rain_share": final_heavy / len(shifted),
        "distance_shift_km": 4.0,
    }


def compare_datasets(reference: pd.DataFrame, comparison: pd.DataFrame, comparison_name: str) -> list[dict]:
    rows = []
    for name in NUMERIC_INPUTS:
        psi, n_bins, n_ref, n_comp = numeric_psi(reference[name], comparison[name])
        result = ks_2samp(_nonempty(reference[name]), _nonempty(comparison[name]), alternative="two-sided", method="auto")
        reference_values = set(np.unique(_nonempty(reference[name])))
        comparison_values = set(np.unique(_nonempty(comparison[name])))
        psi_method = "two-category binary PSI" if reference_values.issubset({0.0, 1.0}) and comparison_values.issubset({0.0, 1.0}) else "reference quantile bins"
        rows.append({
            "feature": name,
            "feature_role": "model feature" if name in MODEL_FEATURES else "monitored input only; excluded by Part B leakage register",
            "psi_method": psi_method,
            "reference_n": n_ref,
            "comparison_n": n_comp,
            "bins": n_bins,
            "ks_statistic": float(result.statistic),
            "ks_p_value": float(result.pvalue),
            "psi": psi,
            "interpretation": drift_interpretation(psi),
        })
    psi, n_bins, n_ref, n_comp = categorical_psi(reference["weather"], comparison["weather"])
    rows.append({
        "feature": "weather",
        "feature_role": "model feature",
        "psi_method": "four-category PSI, including missing",
        "reference_n": n_ref,
        "comparison_n": n_comp,
        "bins": n_bins,
        "ks_statistic": None,
        "ks_p_value": None,
        "psi": psi,
        "interpretation": drift_interpretation(psi),
    })
    return rows


def run_drift(root: Path = ROOT, output_path: Path | None = None) -> dict:
    reference = pd.read_csv(root / "data" / "train.csv")
    test = pd.read_csv(root / "data" / "test.csv")
    shifted, shift_metadata = make_controlled_shift(test, seed=42)
    result = {
        "reference": "data/train.csv",
        "normal_comparison": "data/test.csv",
        "shifted_comparison": "copy of data/test.csv, shifted in memory; source file unchanged",
        "part_a_reference_count_note": {
            "official_brief_train_weather_missing": 193,
            "official_brief_test_weather_missing": 46,
            "repository_train_weather_missing": int(reference["weather"].isna().sum()),
            "repository_test_weather_missing": int(test["weather"].isna().sum()),
            "official_brief_test_heavy_rain_rows": 184,
            "repository_test_heavy_rain_rows": int(test["weather"].eq("heavy_rain").sum()),
            "handling": "preserved Part A CSVs are used unchanged; shift counts are based on the actual repository test split",
        },
        "controlled_shift": shift_metadata,
        "normal": compare_datasets(reference, test, "test"),
        "shifted": compare_datasets(reference, shifted, "shifted test"),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _table(rows: list[dict]) -> str:
    lines = [
        "| Feature | Role | PSI method | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        ks = "N/A" if row["ks_statistic"] is None else f"{row['ks_statistic']:.6f}"
        pvalue = "N/A" if row["ks_p_value"] is None else f"{row['ks_p_value']:.6g}"
        role = "Model feature" if row["feature_role"] == "model feature" else "Monitored only (leakage-excluded)"
        lines.append(
            f"| {row['feature']} | {role} | {row['psi_method']} | {row['reference_n']} | {row['comparison_n']} | {row['bins']} | {ks} | {pvalue} | {row['psi']:.6f} | {row['interpretation']} |"
        )
    return "\n".join(lines)


def main() -> int:
    result = run_drift(output_path=ROOT / "reports" / "partE_drift_results.json")
    print("Normal train-versus-test drift (binary inputs use category shares; continuous numeric inputs use reference quantiles):")
    print(_table(result["normal"]))
    print("\nControlled shifted-test drift:")
    print(_table(result["shifted"]))
    print("\nControlled shift: " + json.dumps(result["controlled_shift"], sort_keys=True))
    print("Reference-count note: " + json.dumps(result["part_a_reference_count_note"], sort_keys=True))
    normal_max = max(row["psi"] for row in result["normal"])
    distance = next(row for row in result["shifted"] if row["feature"] == "distance_km")
    print(f"Drift result: normal_max_psi={normal_max:.6f}; shifted_distance_psi={distance['psi']:.6f} ({distance['interpretation']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
