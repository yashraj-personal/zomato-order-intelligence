"""Cloudflare Workers AI REST provider using header-only bearer auth."""

from __future__ import annotations

import os
import time
from urllib.parse import quote

from src.llm import GenResult, is_offline
from src.llm.http import post_json

DEFAULT_MODEL = "@cf/zai-org/glm-4.7-flash"


def model_name() -> str:
    configured_model = os.getenv("CLOUDFLARE_AI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return configured_model


def configured() -> bool:
    return bool(os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip() and os.getenv("CLOUDFLARE_API_TOKEN", "").strip())


def generate(messages, max_new_tokens: int, temperature: float) -> GenResult:
    started = time.perf_counter()
    model = model_name()
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if is_offline():
        return GenResult("", "cloudflare", model, 0.0, "offline")
    if not account or not token:
        return GenResult("", "cloudflare", model, 0.0, "credentials_missing")
    uses_workers_ai_run = model.startswith(("@cf/", "@hf/"))
    payload = {
        "messages": messages,
        "max_tokens": min(150, max(1, int(max_new_tokens))),
        "temperature": min(0.2, max(0.0, float(temperature))),
    }
    if uses_workers_ai_run:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        url = "https://api.cloudflare.com/client/v4/accounts/" + quote(account, safe="") + "/ai/run/" + quote(model, safe="@/")
    else:
        payload["model"] = model
        url = "https://api.cloudflare.com/client/v4/accounts/" + quote(account, safe="") + "/ai/v1/chat/completions"
    result, error = post_json(url, payload, {"Authorization": "Bearer " + token})
    text = ""
    if isinstance(result, dict):
        choices = result.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        text = message.get("content", "") if isinstance(message, dict) else result.get("response", "")
    if not isinstance(text, str):
        text = ""
    return GenResult(text, "cloudflare", model, (time.perf_counter() - started) * 1000, error if not text else None)
