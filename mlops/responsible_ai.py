"""Reproducible fairness, privacy inventory, model metrics, and oversight bands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from app.model_registry import load_models


ROOT = Path(__file__).resolve().parents[1]
CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")
PRIVACY_FIELDS: dict[str, dict[str, tuple[str, str, str]]] = {
    # (privacy class, reason, re-identification risk)
    "orders.csv": {
        "order_id": ("Direct identifier", "Unique transaction key; links to anomaly_truth.csv.", "High when joined to other order files"),
        "customer_id": ("Direct identifier", "Stable customer join key, not a name.", "High when combined with customer profiles"),
        "restaurant_id": ("Direct identifier", "Stable restaurant business join key.", "Low for a person; identifies a business"),
        "order_ts": ("Quasi-identifier", "Timestamp can narrow an order when combined with other fields.", "Moderate in combination"),
        "city": ("Quasi-identifier", "Geographic attribute narrows a population.", "Moderate in combination"),
        "items": ("Non-identifying", "Basket count alone does not identify a customer.", "Low alone"),
        "order_value_inr": ("Quasi-identifier", "Distinctive transaction value can link a known purchase.", "Moderate in combination"),
        "distance_km": ("Quasi-identifier", "Location-derived distance can narrow a transaction.", "Moderate in combination"),
        "prep_time_min": ("Non-identifying", "Operational duration, not a person identifier.", "Low alone"),
        "rider_load": ("Non-identifying", "Operational count, not a customer identifier.", "Low alone"),
        "weather": ("Non-identifying", "Coarse contextual category.", "Low alone"),
        "payment_mode": ("Non-identifying", "Payment type, with no account number or token.", "Low alone"),
        "promo_used": ("Non-identifying", "Binary promotion indicator.", "Low alone"),
        "delivery_time_min": ("Non-identifying", "Outcome duration.", "Low alone"),
        "cancelled": ("Non-identifying", "Binary order outcome.", "Low alone"),
        "refund_issued": ("Non-identifying", "Binary post-order outcome.", "Low alone"),
    },
    "restaurants.csv": {
        "restaurant_id": ("Direct identifier", "Stable business entity key, not a person's identity.", "Low for a person; identifies a business"),
        "cuisine": ("Non-identifying", "Business category.", "Low alone"),
        "rating": ("Non-identifying", "Aggregate business rating.", "Low alone"),
        "avg_prep_min": ("Non-identifying", "Aggregate operational duration.", "Low alone"),
        "price_tier": ("Non-identifying", "Coarse business category.", "Low alone"),
    },
    "customers.csv": {
        "customer_id": ("Direct identifier", "Stable customer join key, though pseudonymous.", "High when joined to orders"),
        "city": ("Quasi-identifier", "Geographic attribute.", "Moderate in combination"),
        "monthly_orders": ("Quasi-identifier", "Behavioral profile attribute.", "Moderate in combination"),
        "avg_order_value_inr": ("Quasi-identifier", "Behavioral profile attribute.", "Moderate in combination"),
        "promo_share": ("Quasi-identifier", "Behavioral profile attribute.", "Moderate in combination"),
        "late_night_share": ("Quasi-identifier", "Behavioral profile attribute.", "Moderate in combination"),
    },
    "anomaly_truth.csv": {
        "order_id": ("Direct identifier", "Links the label to a specific order.", "High when joined to orders"),
    },
    "interactions.csv": {
        "user_id": ("Direct identifier", "Stable pseudonymous user key.", "High when joined to other activity"),
        "restaurant_id": ("Direct identifier", "Stable restaurant business key.", "Low for a person; identifies a business"),
        "rating": ("Non-identifying", "Interaction value without a user identity by itself.", "Low alone"),
    },
    "tickets.csv": {
        "ticket_id": ("Direct identifier", "Stable ticket record key.", "Moderate when joined to ticket systems"),
        "text": ("Quasi-identifier", "Free text can contain identifying details in real support use.", "High if real free text is logged"),
        "category": ("Non-identifying", "Coarse ticket topic.", "Low alone"),
    },
    "help_center.json": {
        "doc_id": ("Direct identifier", "Policy-document record key; not a person key.", "None for individuals"),
        "text": ("Non-identifying", "Published policy content.", "None for individuals"),
    },
    "golden_set.json": {
        "question": ("Quasi-identifier", "Free text may reveal identity if based on real queries.", "High if real free text is included"),
        "expected_doc_id": ("Direct identifier", "Policy-document record key.", "None for individuals"),
    },
    "oos_questions.json": {
        "question": ("Quasi-identifier", "Free text can be identifying in live data.", "High if real free text is included"),
        "scope": ("Non-identifying", "Coarse evaluation label.", "Low alone"),
    },
    "partD_human_review.json": {
        "methodology": ("Non-identifying", "Review procedure description.", "Low alone"),
        "scores.golden_index": ("Direct identifier", "Index links the score to an evaluation row, not a person.", "None for individuals"),
        "scores.score": ("Non-identifying", "Evaluation grade.", "Low alone"),
        "scores.reason": ("Non-identifying", "Generated review note without a personal identifier.", "Low alone"),
    },
    "partD_human_review_template.json": {
        "methodology": ("Non-identifying", "Human review procedure and scoring method.", "Low alone"),
        "rubric.1": ("Non-identifying", "Definition of the lowest human review score.", "Low alone"),
        "rubric.3": ("Non-identifying", "Definition of the midpoint human review score.", "Low alone"),
        "rubric.5": ("Non-identifying", "Definition of the highest human review score.", "Low alone"),
        "scores.golden_index": ("Direct identifier", "Index links the review to an evaluation row, not a person.", "None for individuals"),
        "scores.question": ("Quasi-identifier", "Fixed evaluation prompt, not a live customer query.", "Low alone"),
        "scores.expected_doc_id": ("Direct identifier", "Policy-document key, not a person key.", "None for individuals"),
        "scores.expected_policy_text": ("Non-identifying", "Fixed policy text used as a human grading reference.", "None for individuals"),
        "scores.assistant_answer": ("Non-identifying", "Fixed evaluation answer, not a live customer response.", "Low alone"),
        "scores.assistant_sources": ("Direct identifier", "Policy-document keys supporting the evaluation answer.", "None for individuals"),
        "scores.score": ("Non-identifying", "User-assigned evaluation grade tied to the exact answer snapshot.", "Low alone"),
        "scores.reason": ("Non-identifying", "User review note tied to the exact answer snapshot.", "Low alone"),
    },
    "train.csv": {},
    "test.csv": {},
    "train_imputed.csv": {},
    "test_imputed.csv": {},
}


def _json_leaf_paths(value: Any, prefix: str = "") -> set[str]:
    if isinstance(value, dict):
        result: set[str] = set()
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, dict):
                result.update(_json_leaf_paths(item, path))
            elif isinstance(item, list) and item and isinstance(item[0], dict):
                nested = set().union(*(_json_leaf_paths(row, path) for row in item))
                result.update(nested)
            else:
                result.add(path)
        return result
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return set().union(*(_json_leaf_paths(item, prefix) for item in value))
    return {prefix} if prefix else set()


def privacy_inventory(root: Path = ROOT) -> list[dict[str, str]]:
    """Classify every persisted CSV column and JSON leaf key under data/."""
    rows: list[dict[str, str]] = []
    for path in sorted((root / "data").iterdir()):
        if path.suffix.lower() not in {".csv", ".json"}:
            continue
        if path.suffix.lower() == ".csv":
            fields = set(pd.read_csv(path, nrows=0).columns)
        else:
            fields = _json_leaf_paths(json.loads(path.read_text(encoding="utf-8")))
        classification = PRIVACY_FIELDS.get(path.name)
        if classification is None:
            raise ValueError(f"No privacy classification was authored for {path.name}")
        if path.name in {"train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"}:
            classification = dict(PRIVACY_FIELDS["orders.csv"])
            classification["is_value_outlier"] = (
                "Non-identifying", "Derived quality flag.", "Low alone"
            )
        expected = set(classification)
        if fields != expected:
            raise ValueError(
                f"Privacy schema mismatch for {path.name}: missing={sorted(fields-expected)}, extra={sorted(expected-fields)}"
            )
        for field in sorted(fields):
            privacy_class, reason, risk = classification[field]
            rows.append({
                "file": path.name,
                "field": field,
                "classification": privacy_class,
                "privacy_decision_and_reason": reason,
                "api_logging": "Do not log; prediction logs omit all source fields.",
                "reidentification_risk": risk,
            })
    return rows


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _city_join(test: pd.DataFrame, customers_path: Path) -> tuple[pd.DataFrame, int]:
    customers = pd.read_csv(customers_path, usecols=["customer_id", "city"])
    joined = test[["customer_id", "city"]].merge(
        customers.rename(columns={"city": "customer_city"}),
        on="customer_id", how="left", validate="many_to_one", indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some test orders have no customer-city match")
    mismatch_count = int(joined["city"].ne(joined["customer_city"]).sum())
    # The serving model's actual group field is the cleaned order city; this
    # checked join confirms it is consistent with the customer relationship.
    return joined, mismatch_count


def _fairness_rows(test: pd.DataFrame, probability: np.ndarray, threshold: float) -> tuple[list[dict], dict]:
    observed_cities = set(test["city"].dropna().unique())
    if observed_cities != set(CITIES) or test["city"].isna().any():
        raise ValueError(f"Unexpected or missing test cities: {sorted(map(str, observed_cities))}")
    y = test["cancelled"].to_numpy(dtype=int)
    selected = probability >= threshold
    rows = []
    for city in CITIES:
        mask = test["city"].eq(city).to_numpy()
        actual = y[mask]
        predicted = selected[mask]
        tp = int(np.sum(predicted & (actual == 1)))
        fp = int(np.sum(predicted & (actual == 0)))
        tn = int(np.sum(~predicted & (actual == 0)))
        fn = int(np.sum(~predicted & (actual == 1)))
        rows.append({
            "city": city,
            "orders": int(mask.sum()),
            "positive_cases": int(np.sum(actual == 1)),
            "selection_rate": _safe_rate(tp + fp, len(actual)),
            "true_positive_rate": _safe_rate(tp, tp + fn),
            "false_positive_rate": _safe_rate(fp, fp + tn),
            "precision": _safe_rate(tp, tp + fp),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    selections = [r["selection_rate"] for r in rows if r["selection_rate"] is not None]
    tprs = [r["true_positive_rate"] for r in rows if r["true_positive_rate"] is not None]
    min_selection, max_selection = min(selections), max(selections)
    fairness = {
        "demographic_parity_difference": max_selection - min_selection,
        "equal_opportunity_difference": max(tprs) - min(tprs) if tprs else None,
        "selection_rate_ratio": min_selection / max_selection if max_selection > 0 else None,
        "selection_rate_ratio_flagged_below_0_80": bool(max_selection > 0 and min_selection / max_selection < 0.80),
    }
    return rows, fairness


def _oversight_bands(test: pd.DataFrame, probability: np.ndarray, threshold: float) -> list[dict]:
    y = test["cancelled"].to_numpy(dtype=int)
    bands = [
        ("Low", 0.0, threshold, "No action"),
        ("Medium", threshold, 0.50, "Proactive confirmation message"),
        ("High", 0.50, 1.0 + np.finfo(float).eps, "Human support call"),
    ]
    results = []
    for name, lower, upper, action in bands:
        mask = (probability >= lower) & (probability < upper)
        count = int(mask.sum())
        if name == "Low":
            false_negative = int(np.sum(mask & (y == 1)))
            false_positive = 0
        else:
            false_negative = 0
            false_positive = int(np.sum(mask & (y == 0)))
        results.append({
            "risk_band": name,
            "lower_probability": lower,
            "upper_probability_exclusive": upper,
            "orders": count,
            "orders_per_1000": float(1000.0 * count / len(test)),
            "actual_cancellations": int(np.sum(mask & (y == 1))),
            "false_negatives_at_saved_threshold": false_negative,
            "false_positives_at_saved_threshold": false_positive,
            "assigned_confusion_cost_inr_test": float(false_negative * 120 + false_positive * 15),
            "assigned_confusion_cost_inr_per_1000": float((false_negative * 120 + false_positive * 15) * 1000 / len(test)),
            "action": action,
            "excluded_action_costs": "Message and human-call operating costs are not supplied and are not monetised.",
        })
    return results


def compute_responsible_ai(root: Path = ROOT) -> dict:
    """Measure fairness, model-card metrics, oversight, and schema privacy."""
    train = pd.read_csv(root / "data" / "train.csv")
    test = pd.read_csv(root / "data" / "test.csv")
    models = load_models(root)
    _city_data, city_mismatches = _city_join(test, root / "data" / "customers.csv")
    eta_prediction = np.asarray(models.eta.predict(test), dtype=float).reshape(-1)
    eta_truth = test["delivery_time_min"].to_numpy(dtype=float)
    eta_baseline = np.full(len(test), float(train["delivery_time_min"].mean()))
    probability = np.asarray(models.cancel.predict_proba(test)[:, 1], dtype=float)
    y = test["cancelled"].to_numpy(dtype=int)
    flag = (probability >= models.threshold).astype(int)
    cm = confusion_matrix(y, flag, labels=[0, 1])
    eta_segments = []
    cancel_segments = []
    for city in CITIES:
        mask = test["city"].eq(city).to_numpy()
        eta_segments.append({
            "city": city,
            "orders": int(mask.sum()),
            "rmse_min": float(mean_squared_error(eta_truth[mask], eta_prediction[mask]) ** 0.5),
            "mae_min": float(mean_absolute_error(eta_truth[mask], eta_prediction[mask])),
            "r2": float(r2_score(eta_truth[mask], eta_prediction[mask])) if mask.sum() > 1 else None,
        })
        # Use the same saved threshold and confusion-count definitions as the
        # fairness table; AP is meaningful only if both target classes exist.
        subset_y = y[mask]
        subset_probability = probability[mask]
        subset_flag = flag[mask]
        tp = int(np.sum((subset_flag == 1) & (subset_y == 1)))
        fp = int(np.sum((subset_flag == 1) & (subset_y == 0)))
        tn = int(np.sum((subset_flag == 0) & (subset_y == 0)))
        fn = int(np.sum((subset_flag == 0) & (subset_y == 1)))
        cancel_segments.append({
            "city": city,
            "orders": int(mask.sum()),
            "positive_cases": int(np.sum(subset_y == 1)),
            "average_precision": float(average_precision_score(subset_y, subset_probability)) if len(np.unique(subset_y)) > 1 else None,
            "selection_rate": _safe_rate(tp + fp, len(subset_y)),
            "true_positive_rate": _safe_rate(tp, tp + fn),
            "false_positive_rate": _safe_rate(fp, fp + tn),
            "precision": _safe_rate(tp, tp + fp),
        })
    fairness_rows, fairness = _fairness_rows(test, probability, models.threshold)
    false_negative = int(cm[1, 0])
    false_positive = int(cm[0, 1])
    eta_rmse = float(mean_squared_error(eta_truth, eta_prediction) ** 0.5)
    baseline_rmse = float(mean_squared_error(eta_truth, eta_baseline) ** 0.5)
    model_metrics = {
        "eta": {
            "name": models.eta_name,
            "version": models.eta_version,
            "training_rows": int(len(train)),
            "test_rows": int(len(test)),
            "baseline_rmse_min": baseline_rmse,
            "rmse_min": eta_rmse,
            "mae_min": float(mean_absolute_error(eta_truth, eta_prediction)),
            "r2": float(r2_score(eta_truth, eta_prediction)),
            "improvement_over_baseline": 1.0 - eta_rmse / baseline_rmse,
            "features": list(models.eta_features),
            "request_fields": list(models.request_features),
        },
        "cancellation": {
            "name": models.cancel_name,
            "version": models.cancel_version,
            "training_rows": int(len(train)),
            "test_rows": int(len(test)),
            "positive_rate": float(y.mean()),
            "average_precision": float(average_precision_score(y, probability)),
            "threshold": models.threshold,
            "precision": float(precision_score(y, flag, zero_division=0)),
            "recall": float(recall_score(y, flag, zero_division=0)),
            "f1": float(f1_score(y, flag, zero_division=0)),
            "confusion_matrix_tn_fp_fn_tp": cm.tolist(),
            "test_cost_inr_per_1000": float((false_negative * 120 + false_positive * 15) * 1000 / len(test)),
            "features": list(models.cancel_features),
            "request_fields": list(models.request_features),
        },
    }
    return {
        "dataset": {"train_rows": int(len(train)), "test_rows": int(len(test)), "city_customer_mismatches": city_mismatches},
        "models": model_metrics,
        "eta_city_segments": eta_segments,
        "cancellation_city_segments": cancel_segments,
        "fairness": {**fairness, "by_city": fairness_rows},
        "oversight": {
            "low_medium_boundary_saved_cost_threshold": models.threshold,
            "medium_high_boundary_evaluated_default_threshold": 0.50,
            "band_evidence": "Part B Stage 2 cost table evaluated the saved 0.15 threshold and default 0.50 threshold; bands use those two observed anchors.",
            "false_negative_cost_inr": 120.0,
            "false_positive_cost_inr": 15.0,
            "bands": _oversight_bands(test, probability, models.threshold),
        },
        "privacy_inventory": privacy_inventory(root),
    }


def main() -> int:
    results = compute_responsible_ai()
    output = ROOT / "reports" / "partE_responsible_ai_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Fairness: customer/order city mismatches={results['dataset']['city_customer_mismatches']}; {json.dumps({k:v for k,v in results['fairness'].items() if k!='by_city'},sort_keys=True)}")
    print("Cancellation fairness by city:")
    print("| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in results["fairness"]["by_city"]:
        vals = ["N/A" if row[key] is None else f"{row[key]:.6f}" for key in ("selection_rate", "true_positive_rate", "false_positive_rate", "precision")]
        print(f"| {row['city']} | {row['orders']} | {row['positive_cases']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")
    print("Cancellation oversight bands:")
    for row in results["oversight"]["bands"]:
        print(f"  {row['risk_band']}: orders={row['orders']}; per_1000={row['orders_per_1000']:.3f}; actual_cancel={row['actual_cancellations']}; confusion_cost_inr_per_1000={row['assigned_confusion_cost_inr_per_1000']:.3f}; action={row['action']}")
    print(f"Privacy audit: {len(results['privacy_inventory'])} file-field rows across {len({r['file'] for r in results['privacy_inventory']})} data files; every observed schema matched its classification.")
    print(f"Responsible-AI results written to {output.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
