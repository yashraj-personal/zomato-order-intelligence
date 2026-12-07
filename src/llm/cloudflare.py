"""Cloudflare Workers AI REST provider using header-only bearer auth."""

from __future__ import annotations

import os
import time
from urllib.parse import quote

from src.llm import GenResult, is_offline
from src.llm.http import post_json

DEFAULT_MODEL = "@cf/zai-org/glm-4.7-flash"


def model_name() -> str:
    return os.getenv("CLOUDFLARE_AI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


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
    payload = {
        "messages": messages,
        "max_tokens": min(150, max(1, int(max_new_tokens))),
        "temperature": min(0.2, max(0.0, float(temperature))),
        "seed": 42,
    }
    url = "https://api.cloudflare.com/client/v4/accounts/" + quote(account, safe="") + "/ai/run/" + quote(model, safe="@/")
    result, error = post_json(url, payload, {"Authorization": "Bearer " + token})
    text = result.get("response", "") if isinstance(result, dict) else ""
    if not isinstance(text, str):
        text = ""
    return GenResult(text, "cloudflare", model, (time.perf_counter() - started) * 1000, error if not text else None)
