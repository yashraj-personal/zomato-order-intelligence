"""Existing deterministic extractive policy response fallback."""

from __future__ import annotations

from src.llm import GenResult


def generate(text: str, model: str = "deterministic-extractive-stub", error: str | None = None) -> GenResult:
    return GenResult(text, "stub", model, 0.0, error)
