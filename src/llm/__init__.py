"""Optional, offline-aware generation providers for the support assistant."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GenResult:
    text: str
    provider: str
    model: str
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_offline() -> bool:
    import os
    return os.getenv("ZOI_OFFLINE", "").strip() == "1"


def apply_offline_environment() -> None:
    """Make Hugging Face libraries refuse every network lookup in offline mode."""
    if is_offline():
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def generate(messages, max_new_tokens: int = 150, temperature: float = 0.1,
             provider: str = "auto", stub_text: str = "") -> GenResult:
    """Run the chosen provider chain; a safe extractive fallback never raises."""
    from src.llm.chain import generate_with_chain
    return generate_with_chain(messages, max_new_tokens, temperature, provider, stub_text)


def provider_status() -> dict[str, Any]:
    from src.llm.chain import provider_status as _provider_status
    return _provider_status()


__all__ = ["GenResult", "generate", "provider_status", "is_offline", "apply_offline_environment"]
