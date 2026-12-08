"""Reproducible data, model, fairness, and output release gates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, mean_squared_error

from app.model_registry import load_models
from mlops.responsible_ai import CITIES, _fairness_rows


ROOT = Path(__file__).resolve().parents[1]
# Independent schema contract transcribed from the Part A data dictionary and
# its documented `is_value_outlier` split field (16 source columns + 1 flag).
EXPECTED_TRAIN_COLUMNS = (
    "order_id", "customer_id", "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used", "delivery_time_min", "cancelled", "refund_issued",
    "is_value_outlier",
)
RAW_MODEL_PREDICTORS = (
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "weather", "payment_mode", "promo_used",
)


def _check(name: str, passed: bool, detail: str, **values: Any) -> dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail, **values}


def _gate(name: str, checks: list[dict[str, Any]], **values: Any) -> dict[str, Any]:
    passed = all(check["passed"] for check in checks)
    return {"gate": name, "status": "PASS" if passed else "FAIL", "passed": passed,
            "checks": checks, **values}


def _finite_transformed(pipeline: Any, frame: pd.DataFrame) -> tuple[bool, str]:
    transformed = pipeline[:-1].transform(frame)
    values = transformed.data if sparse.issparse(transformed) else np.asarray(transformed)
    finite = bool(np.isfinite(values).all())
    return finite, f"transformed shape={transformed.shape}; finite={finite}"


def evaluate_data_gate(train_path: Path, min_minority_share: float = 0.05) -> dict[str, Any]:
    """Check the source schema, target, predictors, prevalence, and fitted imputation."""
    frame = pd.read_csv(train_path)
    bundle = load_models(ROOT)
    columns_match = tuple(frame.columns) == EXPECTED_TRAIN_COLUMNS
    target_values = set(frame.get("cancelled", pd.Series(dtype=float)).dropna().unique().tolist())
    target_binary = target_values == {0, 1} and frame["cancelled"].notna().all()
    missing_predictors = sorted(set(RAW_MODEL_PREDICTORS).difference(frame.columns))
    constant_fields = [
        name for name in RAW_MODEL_PREDICTORS
        if name in frame and frame[name].nunique(dropna=False) <= 1
    ]
    counts = frame["cancelled"].value_counts(dropna=False) if "cancelled" in frame else pd.Series(dtype=int)
    minority_share = float(counts.min() / len(frame)) if len(counts) == 2 and len(frame) else 0.0
    try:
        eta_finite, eta_detail = _finite_transformed(bundle.eta, frame)
        cancel_finite, cancel_detail = _finite_transformed(bundle.cancel, frame)
        imputation_ok = eta_finite and cancel_finite
        imputation_detail = f"ETA {eta_detail}; cancellation {cancel_detail}"
    except Exception as exc:
        imputation_ok = False
        imputation_detail = f"saved preprocessing failed on raw train data: {type(exc).__name__}: {exc}"
    checks = [
        _check("expected schema and column count", columns_match,
               f"expected {len(EXPECTED_TRAIN_COLUMNS)} documented columns; observed {len(frame.columns)}; exact_order_match={columns_match}"),
        _check("binary cancelled target", target_binary, f"observed target values={sorted(map(str, target_values))}"),
        _check("no constant model predictor", not missing_predictors and not constant_fields,
               f"constant={constant_fields}; missing={missing_predictors}"),
        _check("minority-class share threshold", minority_share >= min_minority_share,
               f"observed={minority_share:.6f}; configured_minimum={min_minority_share:.6f}",
               minority_share=minority_share, configured_minimum=min_minority_share),
        _check("saved-pipeline imputation removes missing transformed values", imputation_ok,
               imputation_detail),
    ]
    return _gate("data", checks)


def evaluate_eta_gate(test_path: Path | None = None) -> dict[str, Any]:
    """Check the held-out ETA model against its training-mean baseline."""
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(test_path or ROOT / "data" / "test.csv")
    bundle = load_models(ROOT)
    eta_truth = test["delivery_time_min"].to_numpy(dtype=float)
    eta_prediction = np.asarray(bundle.eta.predict(test), dtype=float).reshape(-1)
    baseline = np.full(len(test), float(train["delivery_time_min"].mean()), dtype=float)
    eta_rmse = float(mean_squared_error(eta_truth, eta_prediction) ** 0.5)
    baseline_rmse = float(mean_squared_error(eta_truth, baseline) ** 0.5)
    eta_improvement = 1.0 - eta_rmse / baseline_rmse if baseline_rmse else float("nan")
    finite_eta = bool(np.isfinite(eta_prediction).all() and np.isfinite(eta_rmse))
    checks = [
        _check("ETA test RMSE is at least 30% below training-mean baseline", eta_improvement >= 0.30,
               f"baseline_rmse={baseline_rmse:.6f}; model_rmse={eta_rmse:.6f}; improvement={eta_improvement:.2%}",
               baseline_rmse=baseline_rmse, eta_rmse=eta_rmse, improvement=eta_improvement),
        _check("ETA predictions and metric are finite", finite_eta,
               f"finite={finite_eta}; rows={len(eta_prediction)}"),
    ]
    return _gate("eta", checks)


def evaluate_cancel_gate(test_path: Path | None = None) -> dict[str, Any]:
    """Check the held-out cancellation classifier and probability outputs."""
    test = pd.read_csv(test_path or ROOT / "data" / "test.csv")
    bundle = load_models(ROOT)
    y_true = test["cancelled"].to_numpy(dtype=int)
    probability = np.asarray(bundle.cancel.predict_proba(test)[:, 1], dtype=float)
    positive_rate = float(y_true.mean())
    pr_auc = float(average_precision_score(y_true, probability))
    finite_probabilities = bool(np.isfinite(probability).all())
    checks = [
        _check("cancellation AP is at least twice positive-class rate", pr_auc >= 2 * positive_rate,
               f"average_precision={pr_auc:.6f}; positive_rate={positive_rate:.6f}; required={2*positive_rate:.6f}",
               average_precision=pr_auc, positive_rate=positive_rate),
        _check("cancellation probabilities are finite", finite_probabilities,
               f"finite={finite_probabilities}; rows={len(probability)}"),
    ]
    return _gate("cancel", checks)


def evaluate_model_gate(test_path: Path | None = None) -> dict[str, Any]:
    """Backward-compatible combined view of the ETA and cancellation gates."""
    eta = evaluate_eta_gate(test_path)
    cancel = evaluate_cancel_gate(test_path)
    checks = eta["checks"] + cancel["checks"]
    return _gate("model", checks)


def evaluate_fairness_gate(test_path: Path | None = None) -> dict[str, Any]:
    """Require complete five-city fairness measurements and disclose disparities."""
    try:
        test = pd.read_csv(test_path or ROOT / "data" / "test.csv")
        bundle = load_models(ROOT)
        probability = np.asarray(bundle.cancel.predict_proba(test)[:, 1], dtype=float)
        rows, fairness = _fairness_rows(test, probability, bundle.threshold)
        expected_cities = set(CITIES)
        observed_cities = {row["city"] for row in rows}
        metrics = ("selection_rate", "true_positive_rate", "false_positive_rate", "precision")
        complete = observed_cities == expected_cities and len(rows) == len(CITIES) and all(
            row["positive_cases"] > 0 and all(
                row[name] is not None and np.isfinite(float(row[name])) for name in metrics
            )
            for row in rows
        )
        minimum_positive_cases = min((int(row["positive_cases"]) for row in rows), default=0)
        ratio = fairness["selection_rate_ratio"]
        ratio_finite = ratio is not None and np.isfinite(float(ratio))
        detail = (
            f"cities={len(observed_cities)}/{len(CITIES)}; min_positive_cases={minimum_positive_cases}; "
            f"selection_rate_ratio={float(ratio):.6f}" if ratio_finite
            else f"cities={len(observed_cities)}/{len(CITIES)}; min_positive_cases={minimum_positive_cases}; selection_rate_ratio=undefined"
        )
        checks = [
            _check("all five city fairness rates are computable", complete, detail,
                   minimum_positive_cases=minimum_positive_cases),
            _check("selection-rate disparity status is explicit", isinstance(
                fairness["selection_rate_ratio_flagged_below_0_80"], bool
            ), f"below_0_80={fairness['selection_rate_ratio_flagged_below_0_80']}; human_review_required={fairness['selection_rate_ratio_flagged_below_0_80']}"),
        ]
        return _gate("fairness", checks,
                    review_required=bool(fairness["selection_rate_ratio_flagged_below_0_80"]))
    except Exception as exc:
        checks = [_check("five-city fairness inputs and calculations are valid", False,
                         f"{type(exc).__name__}: {exc}")]
        return _gate("fairness", checks, review_required=True)


def evaluate_output_gate(test_path: Path | None = None) -> dict[str, Any]:
    """Validate actual held-out output domains before a release."""
    test = pd.read_csv(test_path or ROOT / "data" / "test.csv")
    bundle = load_models(ROOT)
    eta = np.asarray(bundle.eta.predict(test), dtype=float).reshape(-1)
    probability = np.asarray(bundle.cancel.predict_proba(test)[:, 1], dtype=float)
    labels = (probability >= bundle.threshold).astype(int)
    valid_labels = set(np.unique(labels).tolist()).issubset({0, 1})
    finite = bool(np.isfinite(eta).all() and np.isfinite(probability).all())
    positive_eta = bool(np.all(eta > 0))
    checks = [
        _check("cancellation labels are binary", valid_labels, f"observed={sorted(set(labels.tolist()))}"),
        _check("ETA outputs are positive", positive_eta,
               f"rows={len(eta)}; minimum_eta={float(np.min(eta)):.6f}"),
        _check("no non-finite model outputs", finite,
               f"ETA finite={bool(np.isfinite(eta).all())}; probability finite={bool(np.isfinite(probability).all())}"),
    ]
    return _gate("output", checks)


def run_gates(
    gates: tuple[str, ...] = ("data", "eta", "cancel", "fairness", "output"),
    train_path: Path | None = None,
    min_minority_share: float = 0.05,
    test_path: Path | None = None,
) -> list[dict[str, Any]]:
    results = []
    for gate in gates:
        if gate == "data":
            results.append(evaluate_data_gate(train_path or ROOT / "data" / "train.csv", min_minority_share))
        elif gate == "model":
            results.append(evaluate_model_gate(test_path))
        elif gate == "eta":
            results.append(evaluate_eta_gate(test_path))
        elif gate == "cancel":
            results.append(evaluate_cancel_gate(test_path))
        elif gate == "fairness":
            results.append(evaluate_fairness_gate(test_path))
        elif gate == "output":
            results.append(evaluate_output_gate(test_path))
        else:
            raise ValueError(f"Unknown gate: {gate}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates", default="data,eta,cancel,fairness,output",
                        help="comma-separated subset: data,eta,cancel,fairness,output (model remains a combined alias)")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data" / "train.csv",
                        help="training CSV used by the data gate")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "data" / "test.csv",
                        help="held-out CSV used by model, fairness, and output gates")
    parser.add_argument("--min-minority-share", type=float,
                        default=float(os.environ.get("PART_E_MINORITY_SHARE", "0.05")))
    args = parser.parse_args()
    selected = tuple(item.strip() for item in args.gates.split(",") if item.strip())
    if not 0.0 <= args.min_minority_share < 0.5:
        parser.error("--min-minority-share must be at least 0 and below 0.5")
    try:
        results = run_gates(selected, args.train_csv, args.min_minority_share, args.test_csv)
    except Exception as exc:
        print(json.dumps({"gate_run": "ERROR", "type": type(exc).__name__, "reason": str(exc)}, indent=2))
        return 1
    for result in results:
        print(f"[{result['gate'].upper()} GATE] {'PASS' if result['passed'] else 'FAIL'}")
        if result.get("review_required"):
            print("  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.")
        for check in result["checks"]:
            print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['check']}: {check['detail']}")
    passed = all(result["passed"] for result in results)
    print(f"Release gates: {'PASS' if passed else 'FAIL'} ({sum(r['passed'] for r in results)}/{len(results)} gates passed).")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
