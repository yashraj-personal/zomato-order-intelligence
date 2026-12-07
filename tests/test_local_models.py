"""Model-free fallback checks for local embeddings and provider loading."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.embeddings import TfidfEmbeddingProvider, create_embedding_provider


class LocalModelFallbackTests(unittest.TestCase):
    def test_offline_missing_models_select_normalized_tfidf(self):
        missing_root = Path(__file__).resolve().parent / "no-local-models-test-fixture"
        with patch.dict(os.environ, {"ZOI_OFFLINE": "1"}, clear=True):
            provider = create_embedding_provider(["ZPOL-DL-01: delivery delay policy", "ZPOL-RF-01: refund policy"], missing_root)
        self.assertIsInstance(provider, TfidfEmbeddingProvider)
        self.assertEqual(provider.validate(provider.document_vectors, expected_rows=2)["rows"], 2)
        self.assertTrue(provider.name.startswith("scikit-learn TF-IDF"))


if __name__ == "__main__":
    unittest.main()
