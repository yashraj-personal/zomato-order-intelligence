"""Verify seeded source-data generation by running two isolated regenerations."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "data" / "generate_data.py"
GENERATED_FILES = (
    "orders.csv", "restaurants.csv", "customers.csv", "anomaly_truth.csv",
    "interactions.csv", "tickets.csv", "help_center.json", "golden_set.json",
)


class GeneratorReproducibilityTests(unittest.TestCase):
    def test_generator_is_deterministic_in_clean_directories(self):
        results = []
        with tempfile.TemporaryDirectory() as temporary:
            for name in ("first", "second"):
                directory = Path(temporary) / name
                directory.mkdir()
                subprocess.run([sys.executable, str(GENERATOR)], cwd=directory, check=True,
                               capture_output=True, text=True)
                generated = {file: (directory / "data" / file).read_bytes() for file in GENERATED_FILES}
                for file, content in generated.items():
                    self.assertNotIn(b"\r\n", content, f"{file} must use platform-independent LF endings")
                observed = {file: hashlib.sha256(content).hexdigest() for file, content in generated.items()}
                results.append(observed)
        self.assertEqual(results[0], results[1])
