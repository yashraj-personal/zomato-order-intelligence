"""Export immutable JSON model parameters and deterministic parity examples."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUEST_FIELDS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "weather", "payment_mode", "promo_used",
]
ARTIFACTS = ROOT / "web" / "src" / "server" / "artifacts"
FIXTURE_PATH = ROOT / "web" / "tests" / "fixtures" / "parity.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonable(values):
    if isinstance(values, dict):
        return {str(key): jsonable(value) for key, value in values.items()}
    if isinstance(values, (list, tuple)):
        return [jsonable(value) for value in values]
    if isinstance(values, np.ndarray):
        return [jsonable(value) for value in values.tolist()]
    if isinstance(values, (np.integer,)):
        return int(values)
    if isinstance(values, (np.floating,)):
        return float(values)
    if isinstance(values, (np.bool_,)):
        return bool(values)
    try:
        if pd.isna(values):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(values, "item"):
        return jsonable(values.item())
    return values


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def export_shared_features(pipeline, cancel_threshold: dict) -> dict:
    preprocess = pipeline.named_steps["preprocess"]
    numeric_columns = list(preprocess.transformers_[0][2])
    category_columns = list(preprocess.transformers_[1][2])
    numeric_pipe = preprocess.named_transformers_["numeric"]
    category_pipe = preprocess.named_transformers_["categorical"]
    numeric_imputer = numeric_pipe.named_steps["imputer"]
    scaler = numeric_pipe.named_steps["scaler"]
    category_imputer = category_pipe.named_steps["imputer"]
    encoder = category_pipe.named_steps["onehot"]
    dropped = [int(value) for value in encoder.drop_idx_.tolist()]
    categories = [[str(value) for value in row.tolist()] for row in encoder.categories_]
    one_hot_order = []
    for name, values, drop_index in zip(category_columns, categories, dropped):
        one_hot_order.extend(f"{name}={value}" for index, value in enumerate(values) if index != drop_index)
    restaurants = pd.read_csv(ROOT / "data" / "restaurants.csv")
    restaurant_rows = restaurants.to_dict(orient="records")
    feature_builder = pipeline.named_steps["feature_builder"]
    frequency_counts = {str(key): int(value) for key, value in feature_builder.kw_args["freq_counts"].items()}
    return {
        "request_fields": REQUEST_FIELDS,
        "numeric_columns": numeric_columns,
        "categorical_columns": category_columns,
        "feature_order": numeric_columns + one_hot_order,
        "numeric_imputer_statistics": [jsonable(value) for value in numeric_imputer.statistics_],
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
        "categorical_imputer_statistics": [str(value) for value in category_imputer.statistics_],
        "one_hot_categories": categories,
        "one_hot_dropped_first_indices": dropped,
        "restaurant_frequency_counts": frequency_counts,
        "restaurants": restaurant_rows,
        "threshold": cancel_threshold,
    }


def export_model(pipeline, path: Path, version: str, output_kind: str) -> dict:
    preprocess = pipeline.named_steps["preprocess"]
    numeric_columns = list(preprocess.transformers_[0][2])
    category_columns = list(preprocess.transformers_[1][2])
    encoder = preprocess.named_transformers_["categorical"].named_steps["onehot"]
    feature_order = numeric_columns + [
        f"{name}={value}"
        for name, values, drop_index in zip(category_columns, encoder.categories_, encoder.drop_idx_)
        for index, value in enumerate(values)
        if index != int(drop_index)
    ]
    model = pipeline.named_steps["model"]
    return {
        "name": type(model).__name__,
        "version": version,
        "feature_order": feature_order,
        "coefficients": [float(value) for value in np.asarray(model.coef_).reshape(-1)],
        "intercept": float(np.asarray(model.intercept_).reshape(-1)[0]),
        "output_kind": output_kind,
    }


def request_value(value):
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def main() -> None:
    eta_path = ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = ROOT / "models" / "cancel_pipeline.joblib"
    threshold_path = ROOT / "models" / "cancel_threshold.json"
    eta = joblib.load(eta_path)
    cancel = joblib.load(cancel_path)
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    shared = export_shared_features(eta, threshold)
    dump(ARTIFACTS / "shared_features.json", shared)
    dump(ARTIFACTS / "eta_model.json", export_model(eta, eta_path, "sha256:" + sha256(eta_path), "regression"))
    dump(ARTIFACTS / "cancel_model.json", export_model(cancel, cancel_path, "sha256:" + sha256(cancel_path), "logistic_probability"))
    dump(ARTIFACTS / "policies.json", json.loads((ROOT / "data" / "help_center.json").read_text(encoding="utf-8")))

    test = pd.read_csv(ROOT / "data" / "test.csv")
    complete = test.dropna(subset=REQUEST_FIELDS).head(200)
    if len(complete) != 200:
        raise RuntimeError(f"Expected at least 200 complete test rows, found {len(complete)}")
    rows = []
    for _, row in complete.iterrows():
        payload = {field: request_value(row[field]) for field in REQUEST_FIELDS}
        single = pd.DataFrame([{**payload, "order_ts": pd.to_datetime(payload["order_ts"]) }])
        rows.append({
            "input": payload,
            "eta_minutes": float(np.asarray(eta.predict(single), dtype=float).reshape(-1)[0]),
            "cancellation_probability": float(np.asarray(cancel.predict_proba(single), dtype=float)[0, 1]),
            "flag": bool(np.asarray(cancel.predict_proba(single), dtype=float)[0, 1] >= float(threshold["threshold"])),
        })
    dump(FIXTURE_PATH, {"threshold": float(threshold["threshold"]), "rows": rows})
    print(f"Exported model JSON to {ARTIFACTS.relative_to(ROOT)} and 200 parity rows to {FIXTURE_PATH.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
