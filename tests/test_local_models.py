"""Model-free fallback checks for local embeddings and provider loading."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.embeddings import TfidfEmbeddingProvider, create_embedding_provider


class LocalModelFallbackTests(unittest.TestCase):
    def test_incomplete_qwen_folder_is_not_reported_as_present(self):
        from tempfile import TemporaryDirectory
        from src.llm.local_qwen import model_is_present

        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            model_path = Path(temporary)
            missing_default = model_path / "missing-default-model"
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            with patch("src.llm.local_qwen.DEFAULT_LOCAL_PATH", missing_default), patch.dict(os.environ, {"LOCAL_QWEN_MODEL": temporary}, clear=True):
                self.assertFalse(model_is_present())
                (model_path / "model.safetensors").write_bytes(b"weights")
                self.assertTrue(model_is_present())

    def test_offline_missing_models_select_normalized_tfidf(self):
        missing_root = Path(__file__).resolve().parent / "no-local-models-test-fixture"
        with patch.dict(os.environ, {"ZOI_OFFLINE": "1"}, clear=True):
            provider = create_embedding_provider(["ZPOL-DL-01: delivery delay policy", "ZPOL-RF-01: refund policy"], missing_root)
        self.assertIsInstance(provider, TfidfEmbeddingProvider)
        self.assertEqual(provider.validate(provider.document_vectors, expected_rows=2)["rows"], 2)
        self.assertTrue(provider.name.startswith("scikit-learn TF-IDF"))

    def test_qwen_uses_memory_gate_and_falls_back_when_memory_is_low(self):
        from src.llm.local_qwen import generate, memory_is_sufficient, runtime_available

        with patch("src.llm.local_qwen.available_memory_bytes", return_value=3 * 1024**3):
            self.assertFalse(memory_is_sufficient())
            self.assertFalse(runtime_available())
            with patch.dict(os.environ, {"LOCAL_QWEN_ENABLED": "1"}, clear=True):
                result = generate([{"role": "user", "content": "hello"}])
        self.assertEqual(result.error, "insufficient_memory")

    def test_qwen_runs_memory_gate_at_four_gibibytes(self):
        from src.llm.local_qwen import memory_is_sufficient, MIN_AVAILABLE_MEMORY_BYTES

        with patch("src.llm.local_qwen.available_memory_bytes", return_value=MIN_AVAILABLE_MEMORY_BYTES):
            self.assertTrue(memory_is_sufficient())


if __name__ == "__main__":
    unittest.main()
