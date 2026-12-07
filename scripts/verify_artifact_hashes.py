"""Verify the canonical LF hashes recorded for the training data and threshold."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TRAIN_SHA256 = "56a07fd8772f1115c4d067f31472875764d6137af4b5bdd7b3799a68b473d158"


def canonical_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify() -> None:
    train_bytes = canonical_bytes(ROOT / "data" / "train.csv")
    train_hash = sha256(train_bytes)
    if train_hash != EXPECTED_TRAIN_SHA256:
        raise SystemExit(f"train.csv LF SHA-256 mismatch: {train_hash}")

    with io.StringIO(train_bytes.decode("utf-8"), newline="") as stream:
        rows = list(csv.DictReader(stream))
    log_bytes = canonical_bytes(ROOT / "experiments" / "experiment_log.csv")
    with io.StringIO(log_bytes.decode("utf-8"), newline="") as stream:
        log_rows = list(csv.DictReader(stream))
    if not log_rows or any(row.get("data_version") != train_hash for row in log_rows):
        raise SystemExit("experiment_log.csv data_version does not match train.csv")

    threshold_bytes = canonical_bytes(ROOT / "models" / "cancel_threshold.json")
    threshold_hash = sha256(threshold_bytes)
    report = canonical_bytes(ROOT / "reports" / "partB_cancel_risk.md").decode("utf-8")
    expected = f"The threshold JSON is {len(threshold_bytes)} bytes; SHA-256 `{threshold_hash}`."
    if expected not in report:
        raise SystemExit("Part B report threshold JSON size/hash does not match the LF file")

    print(f"train.csv: {len(rows):,} rows; LF SHA-256 {train_hash}; experiment rows {len(log_rows)} verified")
    print(f"cancel_threshold.json: {len(threshold_bytes)} LF bytes; SHA-256 {threshold_hash}; report verified")


if __name__ == "__main__":
    verify()
