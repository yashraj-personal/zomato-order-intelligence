"""Thread-safe request counters, rolling cancellation gauge, and JSONL audit."""

from __future__ import annotations

from collections import deque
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
        self._total_predictions = 0
        self._total_errors = 0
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
        model_version: str | None,
        prediction: Any,
        confidence: float | None,
        latency_ms: float,
        status_code: int,
        flagged: bool | None = None,
        runtime_error: bool = False,
    ) -> dict[str, Any]:
        """Record one inference request without retaining its request payload."""
        latency = max(0.0, float(latency_ms))
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": self._json_value(prediction),
            "confidence": self._json_value(confidence),
            "latency_ms": latency,
        }
        encoded = json.dumps(line, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        with self._lock:
            self._total_predictions += 1
            self._total_errors += int(status_code >= 400 or runtime_error)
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
                "total_predictions": self._total_predictions,
                "total_errors": self._total_errors,
                "cancellation_flag_share_last_100": (
                    float(np.mean(cancel_flags)) if cancel_flags else None
                ),
                "cancellation_window_size": len(cancel_flags),
                "latency_sample_count": int(values.size),
                **percentiles,
            }
