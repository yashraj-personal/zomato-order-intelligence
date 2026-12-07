"""Offline safety checks for the optional provider chain."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.llm import generate, provider_status


class ProviderChainTests(unittest.TestCase):
    def test_offline_auto_uses_extract_fallback_without_cloud_status(self):
        with patch.dict(os.environ, {"ZOI_OFFLINE": "1", "LOCAL_QWEN_ENABLED": "0"}, clear=True):
            status = provider_status()
            result = generate([], provider="auto", stub_text="policy text")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(result.text, "policy text")
        self.assertEqual(result.provider, "stub")
        self.assertEqual(status["providers"]["gemini"], {"available": False, "reason": "offline"})
        self.assertEqual(status["providers"]["cloudflare"], {"available": False, "reason": "offline"})

    def test_explicit_stub_is_deterministic(self):
        result = generate([], provider="stub", stub_text="extractive answer")
        self.assertEqual(result.text, "extractive answer")
        self.assertEqual(result.provider, "stub")
        self.assertIsNone(result.error)


if __name__ == "__main__":
    unittest.main()
