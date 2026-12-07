"""Ordered fail-fast provider selection and runtime availability reporting."""

from __future__ import annotations

from typing import Any

from src.llm import GenResult, apply_offline_environment, is_offline
from src.llm import cloudflare, gemini, local_qwen, stub


def _provider_status() -> dict[str, Any]:
    offline = is_offline()
    cloud_status = {"available": False, "reason": "offline"} if offline else None
    try:
        import transformers  # noqa: F401
        has_transformers = True
    except ImportError:
        has_transformers = False
    local_available = local_qwen.enabled() and local_qwen.model_is_present() and has_transformers
    if offline and not local_qwen.model_is_present():
        local_reason = "model not found"
    elif not local_qwen.enabled():
        local_reason = "disabled"
    elif not local_qwen.model_is_present():
        local_reason = "model not found"
    elif not has_transformers:
        local_reason = "transformers not installed"
    else:
        local_reason = "ready"
    gemini_status = cloud_status or {"available": gemini.configured(), "reason": "key not set" if not gemini.configured() else "configured; response unverified"}
    cloudflare_status = cloud_status or {"available": cloudflare.configured(), "reason": "key not set" if not cloudflare.configured() else "configured; response unverified"}
    return {
        "offline": offline,
        "providers": {
            "auto": {"available": True, "reason": "provider chain enabled"},
            "gemini": gemini_status,
            "cloudflare": cloudflare_status,
            "local_qwen": {"available": local_available, "reason": local_reason},
            "stub": {"available": True, "reason": "deterministic extractive fallback"},
        },
    }


def provider_status() -> dict[str, Any]:
    apply_offline_environment()
    return _provider_status()


def _attempt(name: str, messages, max_new_tokens: int, temperature: float) -> GenResult:
    if name == "gemini":
        return gemini.generate(messages, max_new_tokens, temperature)
    if name == "cloudflare":
        return cloudflare.generate(messages, max_new_tokens, temperature)
    if name == "local_qwen":
        return local_qwen.generate(messages, max_new_tokens, temperature)
    return GenResult("", name, name, 0.0, "unknown_provider")


def generate_with_chain(messages, max_new_tokens: int = 150, temperature: float = 0.1,
                        provider: str = "auto", stub_text: str = "") -> GenResult:
    apply_offline_environment()
    selected = "stub" if provider not in {"auto", "local_qwen", "gemini", "cloudflare", "stub"} else provider
    if selected == "stub":
        return stub.generate(stub_text)
    if selected == "auto":
        order = ["gemini", "cloudflare", "local_qwen"] if not is_offline() else ["local_qwen"]
    else:
        order = [selected]
        if selected in {"gemini", "cloudflare"}:
            order.append("local_qwen")
    last_error = "provider_unavailable"
    for name in order:
        result = _attempt(name, messages, max_new_tokens, temperature)
        if result.text.strip() and not result.error:
            return result
        last_error = result.error or "empty_response"
    return stub.generate(stub_text, error=last_error)
