"""Run and capture real passing and deliberately failing release-gate runs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "."
    return subprocess.run(args, cwd=ROOT, env=environment, text=True, capture_output=True, check=False)


def main() -> int:
    interpreter = sys.executable
    passing = _run([interpreter, "-m", "mlops.pipeline_gates"])
    print("=== Passing run: all three gates on the preserved project data ===")
    print(passing.stdout.rstrip())
    if passing.stderr:
        print(passing.stderr.rstrip())
    print(f"PASS_RUN_EXIT_STATUS={passing.returncode}")
    if passing.returncode != 0:
        return 1

    training = pd.read_csv(ROOT / "data" / "train.csv")
    training["items"] = 1
    with tempfile.TemporaryDirectory(prefix="partE_gate_failure_") as temporary:
        corrupted = Path(temporary) / "train_constant_items.csv"
        training.to_csv(corrupted, index=False)
        failing = _run([
            interpreter, "-m", "mlops.pipeline_gates", "--gates", "data",
            "--train-csv", str(corrupted),
        ])
        print("\n=== Deliberately failing run: temporary copy with constant items ===")
        print(failing.stdout.rstrip())
        if failing.stderr:
            print(failing.stderr.rstrip())
        print(f"FAIL_RUN_EXIT_STATUS={failing.returncode}")
        if failing.returncode == 0 or "no constant model predictor" not in failing.stdout or "items" not in failing.stdout:
            return 1
        evidence = {
            "passing": {"exit_status": passing.returncode, "stdout": passing.stdout, "stderr": passing.stderr},
            "deliberately_failing": {"exit_status": failing.returncode, "stdout": failing.stdout, "stderr": failing.stderr,
                                     "corruption": "temporary copy only; items set to constant 1"},
        }
        output = ROOT / "reports" / "partE_gate_runs.json"
        output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("Gate verification: PASS; normal gates pass and the isolated constant-feature case fails with a named reason.")
    print("Gate run evidence written to reports/partE_gate_runs.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
