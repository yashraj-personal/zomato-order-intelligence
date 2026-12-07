"""Verify the canonical LF hashes recorded for the training data and threshold."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = (
    "orders.csv", "restaurants.csv", "customers.csv", "anomaly_truth.csv",
    "interactions.csv", "tickets.csv", "help_center.json", "golden_set.json",
)


def canonical_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify() -> None:
    import json
    reconciliation = json.loads((ROOT / "reports" / "partA_generator_reconciliation.json").read_text(encoding="utf-8"))
    if set(reconciliation.get("generated_source_file_sha256", {})) != set(GENERATED_FILES):
        raise SystemExit("Part A reconciliation report has an unexpected generated-file inventory")
    for name in GENERATED_FILES:
        actual = hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()
        if reconciliation["generated_source_file_sha256"][name] != actual:
            raise SystemExit(f"Generated source hash mismatch: data/{name}")

    train_bytes = canonical_bytes(ROOT / "data" / "train.csv")
    train_hash = sha256(train_bytes)
    with io.StringIO(train_bytes.decode("utf-8"), newline="") as stream:
        rows = list(csv.DictReader(stream))
    log_bytes = canonical_bytes(ROOT / "experiments" / "experiment_log.csv")
    with io.StringIO(log_bytes.decode("utf-8"), newline="") as stream:
        log_rows = list(csv.DictReader(stream))
    if not log_rows or any(row.get("data_version") != train_hash for row in log_rows):
        raise SystemExit("experiment_log.csv data_version does not match train.csv")

    for name in ("eta_calibration.json", "cancel_calibration.json"):
        payload = __import__("json").loads((ROOT / "models" / name).read_text(encoding="utf-8"))
        if payload.get("train_data_sha256") != train_hash:
            raise SystemExit(f"{name} was not generated from the current train.csv")
    threshold_data = json.loads((ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))
    if threshold_data.get("train_data_sha256") != train_hash:
        raise SystemExit("cancel_threshold.json was not generated from the current train.csv")

    threshold_bytes = canonical_bytes(ROOT / "models" / "cancel_threshold.json")
    threshold_hash = sha256(threshold_bytes)
    report = canonical_bytes(ROOT / "reports" / "partB_cancel_risk.md").decode("utf-8")
    expected = f"The threshold JSON is {len(threshold_bytes)} bytes; SHA-256 `{threshold_hash}`."
    if expected not in report:
        raise SystemExit("Part B report threshold JSON size/hash does not match the LF file")

    print(f"Generated files: {len(GENERATED_FILES)} reconciliation hashes verified")
    print(f"train.csv: {len(rows):,} rows; LF SHA-256 {train_hash}; experiment rows {len(log_rows)} and calibration hashes verified")
    print(f"cancel_threshold.json: {len(threshold_bytes)} LF bytes; SHA-256 {threshold_hash}; report verified")


if __name__ == "__main__":
    verify()
