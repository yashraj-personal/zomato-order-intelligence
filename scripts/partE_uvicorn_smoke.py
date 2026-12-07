"""Verify the built API over loopback using a short-lived local Uvicorn server."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def get_json(url: str, timeout: float = 3.0) -> dict:
    with urlopen(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"GET {url} returned HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    environment["ZOI_OFFLINE"] = "1"
    stdout_path = reports / "partE_uvicorn_stdout.txt"
    stderr_path = reports / "partE_uvicorn_stderr.txt"
    result_path = reports / "partE_uvicorn_smoke.json"
    result: dict = {"status": "FAIL", "url": base_url}
    process = None
    try:
        with stdout_path.open("w", encoding="utf-8", newline="\n") as stdout, \
                stderr_path.open("w", encoding="utf-8", newline="\n") as stderr:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT, env=environment, stdout=stdout, stderr=stderr,
            )
            deadline = time.monotonic() + 45
            last_error: Exception | None = None
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    health = get_json(f"{base_url}/health")
                    break
                except (URLError, TimeoutError, json.JSONDecodeError) as error:
                    last_error = error
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"Uvicorn failed to start: {last_error}")
            info = get_json(f"{base_url}/info", timeout=10)
            if health != {"status": "ok"}:
                raise AssertionError(f"Unexpected health body: {health}")
            if not info.get("eta_model", {}).get("name") or not info.get("cancellation_model", {}).get("name"):
                raise AssertionError("Model information missing from live /info response")
            result = {
                "status": "PASS", "url": base_url, "health": health, "info_status": "PASS",
                "eta_model": info["eta_model"]["name"],
                "cancellation_model": info["cancellation_model"]["name"],
                "cancellation_threshold": info["cancellation_model"]["threshold"],
                "support_assistant_status": info.get("support_assistant_status"),
            }
            print(json.dumps(result, indent=2))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        print(result["error"], file=sys.stderr)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process is not None:
            result["server_stopped_after_check"] = process.poll() is not None
            result["shutdown_method"] = "short-lived smoke process terminated after successful HTTP checks"
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
