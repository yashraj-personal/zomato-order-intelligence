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
                observed = {file: hashlib.sha256((directory / "data" / file).read_bytes()).hexdigest()
                            for file in GENERATED_FILES}
                results.append(observed)
        self.assertEqual(results[0], results[1])
