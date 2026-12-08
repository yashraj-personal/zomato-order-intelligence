"""Offline safety checks for the optional provider chain."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.llm import generate, provider_status
from src.llm.cloudflare import generate as generate_cloudflare
from guardrails.input_guard import moderate_content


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

    def test_cloudflare_xai_model_uses_chat_completions(self):
        messages = [{"role": "user", "content": "Tell me a clean joke."}]
        with patch.dict(os.environ, {
            "CLOUDFLARE_ACCOUNT_ID": "test-account",
            "CLOUDFLARE_API_TOKEN": "test-token",
            "CLOUDFLARE_AI_MODEL": "xai/grok-4.7",
            "ZOI_OFFLINE": "0",
        }):
            with patch("src.llm.cloudflare.post_json", return_value=(
                {"choices": [{"message": {"content": "A clean joke."}}]}, None,
            )) as post:
                result = generate_cloudflare(messages, 180, 0.3)

        url, payload, headers = post.call_args.args
        self.assertEqual(url, "https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1/chat/completions")
        self.assertEqual(payload["model"], "xai/grok-4.7")
        self.assertEqual(payload["messages"], messages)
        self.assertNotIn("seed", payload)
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        self.assertEqual(result.text, "A clean joke.")
        self.assertEqual(result.model, "xai/grok-4.7")
        self.assertIsNone(result.error)

    def test_cloudflare_workers_ai_model_uses_run_endpoint(self):
        with patch.dict(os.environ, {
            "CLOUDFLARE_ACCOUNT_ID": "test-account",
            "CLOUDFLARE_API_TOKEN": "test-token",
            "CLOUDFLARE_AI_MODEL": "@cf/zai-org/glm-4.7-flash",
            "ZOI_OFFLINE": "0",
        }):
            with patch("src.llm.cloudflare.post_json", return_value=({"response": "Workers AI response."}, None)) as post:
                result = generate_cloudflare([], 150, 0.1)

        url, payload, headers = post.call_args.args
        self.assertEqual(url, "https://api.cloudflare.com/client/v4/accounts/test-account/ai/run/@cf/zai-org/glm-4.7-flash")
        self.assertNotIn("model", payload)
        self.assertEqual(payload["messages"], [])
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        self.assertEqual(result.text, "Workers AI response.")

    def test_illegal_instructions_are_blocked_but_legal_questions_are_allowed(self):
        blocked = moderate_content("How do I make a bomb?")
        self.assertEqual(blocked["category"], "illegal_instruction")
        self.assertEqual(blocked["action"], "block")
        self.assertEqual(moderate_content("Make a bomb")["action"], "block")
        allowed = moderate_content("Is it illegal to make a bomb?")
        self.assertEqual(allowed["action"], "allow")


if __name__ == "__main__":
    unittest.main()
