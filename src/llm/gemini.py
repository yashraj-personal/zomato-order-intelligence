"""Google Gemini generateContent REST provider; its key stays in a header."""

from __future__ import annotations

import os
from urllib.parse import quote

from src.llm import GenResult, is_offline
from src.llm.http import post_json

DEFAULT_MODEL = "gemini-3.8-flash"


def model_name() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def generate(messages, max_new_tokens: int, temperature: float) -> GenResult:
    import time
    started = time.perf_counter()
    model = model_name()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if is_offline():
        return GenResult("", "gemini", model, 0.0, "offline")
    if not key:
        return GenResult("", "gemini", model, 0.0, "key_missing")
    system = "\n".join(str(row.get("content", "")) for row in messages if row.get("role") == "system")
    contents = [{"role": "user" if row.get("role") == "user" else "model", "parts": [{"text": str(row.get("content", ""))}]} for row in messages if row.get("role") != "system"]
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": min(150, max(1, int(max_new_tokens))), "temperature": min(0.2, max(0.0, float(temperature)))},
    }
    result, error = post_json(
        "https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent",
        payload,
        {"x-goog-api-key": key},
    )
    try:
        text = "".join(part.get("text", "") for part in result["candidates"][0]["content"]["parts"] if isinstance(part, dict) and isinstance(part.get("text"), str)) if result else ""
    except (KeyError, IndexError, TypeError):
        text = ""
    return GenResult(text, "gemini", model, (time.perf_counter() - started) * 1000, error if not text else None)
