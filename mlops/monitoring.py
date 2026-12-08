"""Thread-safe request counters, rolling cancellation gauge, and JSONL audit."""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np


class Monitoring:
    """In-process metrics and append-only, input-free inference records."""

    def __init__(self, log_path: Path, latency_capacity: int = 10_000):
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_predictions = 0
        self._total_errors = 0
        self._prediction_counts_by_endpoint: Counter[str] = Counter()
        self._error_counts_by_endpoint: Counter[str] = Counter()
        self._cancel_flags: deque[bool] = deque(maxlen=100)
        self._latencies: deque[float] = deque(maxlen=latency_capacity)

    @staticmethod
    def _json_value(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, bool)):
            return value
        if isinstance(value, float):
            return value if np.isfinite(value) else None
        if isinstance(value, dict):
            return {str(k): Monitoring._json_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Monitoring._json_value(v) for v in value]
        if hasattr(value, "item"):
            return Monitoring._json_value(value.item())
        return str(value)

    def record(
        self,
        *,
        endpoint: str,
        request_id: str,
        model_version: str | None,
        feature_hash: str | None,
        prediction: Any,
        confidence: float | None,
        confidence_basis: str | None,
        latency_ms: float,
        status_code: int,
        flagged: bool | None = None,
        runtime_error: bool = False,
    ) -> dict[str, Any]:
        """Record one inference request without retaining its request payload."""
        latency = max(0.0, float(latency_ms))
        successful_prediction = (
            endpoint in {"/predict/eta", "/predict/cancel-risk"}
            and status_code < 400
            and not runtime_error
        )
        if not request_id:
            raise ValueError("Every inference record requires a generated request ID")
        if successful_prediction:
            if not model_version or not feature_hash or prediction is None:
                raise ValueError("Successful predictions require model, feature-hash, and output values")
            if confidence is None or not np.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
                raise ValueError("Successful predictions require a finite confidence value in [0, 1]")
            if not confidence_basis:
                raise ValueError("Successful predictions require documented confidence semantics")
        record_type = (
            "prediction" if successful_prediction
            else "request_error" if status_code >= 400 or runtime_error
            else "support_response"
        )
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "request_id": request_id,
            "record_type": record_type,
            "model_version": model_version,
            "endpoint": endpoint,
            "feature_hash": feature_hash,
            "prediction": self._json_value(prediction),
            "confidence": self._json_value(confidence),
            "confidence_basis": confidence_basis,
            "latency_ms": latency,
        }
        encoded = json.dumps(line, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        with self._lock:
            self._total_requests += 1
            self._total_errors += int(status_code >= 400 or runtime_error)
            if successful_prediction:
                self._total_predictions += 1
                self._prediction_counts_by_endpoint[endpoint] += 1
            if status_code >= 400 or runtime_error:
                self._error_counts_by_endpoint[endpoint] += 1
            self._latencies.append(latency)
            if endpoint == "/predict/cancel-risk" and flagged is not None and status_code < 400 and not runtime_error:
                self._cancel_flags.append(bool(flagged))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded + "\n")
        return line

    def snapshot(self) -> dict[str, Any]:
        """Return live counters, last-100 gauge, and measured latency percentiles."""
        with self._lock:
            values = np.asarray(tuple(self._latencies), dtype=float)
            cancel_flags = tuple(self._cancel_flags)
            percentiles = (
                {f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)}
                if values.size else {"p50_ms": None, "p95_ms": None, "p99_ms": None}
            )
            return {
                "total_requests": self._total_requests,
                "total_predictions": self._total_predictions,
                "total_errors": self._total_errors,
                "prediction_counts_by_endpoint": dict(sorted(self._prediction_counts_by_endpoint.items())),
                "error_counts_by_endpoint": dict(sorted(self._error_counts_by_endpoint.items())),
                "cancellation_flag_share_last_100": (
                    float(np.mean(cancel_flags)) if cancel_flags else None
                ),
                "cancellation_window_size": len(cancel_flags),
                "latency_sample_count": int(values.size),
                **percentiles,
            }
