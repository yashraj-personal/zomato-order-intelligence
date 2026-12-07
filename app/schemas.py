"""Strict request and response schemas for the local inference API."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator


City = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
PaymentMode = Literal["upi", "card", "cod", "wallet"]


class OrderPredictionRequest(BaseModel):
    """Raw prediction-time fields consumed by the saved feature builder."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: City
    items: int = Field(ge=1, le=100)
    order_value_inr: FiniteFloat = Field(gt=0, le=1_000_000)
    distance_km: FiniteFloat = Field(gt=0, le=200)
    weather: Weather
    payment_mode: PaymentMode
    promo_used: int = Field(ge=0, le=1)

    @field_validator("restaurant_id", "items", "promo_used", mode="before")
    @classmethod
    def require_integer_json_number(cls, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("must be an integer JSON number")
        return value

    @field_validator("order_value_inr", "distance_km", mode="before")
    @classmethod
    def require_finite_numeric_json_number(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a numeric JSON number")
        if not math.isfinite(float(value)):
            raise ValueError("must be finite")
        return value


class SupportQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=1200)
    provider: Literal["auto", "local_qwen", "gemini", "cloudflare", "stub"] | None = None


class ETAResponse(BaseModel):
    eta_minutes: float
    interval_lower_minutes: float
    interval_upper_minutes: float
    interval_coverage: float
    model_version: str


class CancellationResponse(BaseModel):
    cancellation_probability: float
    calibrated_probability: float
    decision_confidence: float
    flag: bool
    threshold: float
    model_version: str


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrail_decisions: dict
    provider_used: str = "stub"
    model: str = "deterministic-extractive-stub"
    fallback_used: bool = False
    latency_ms: float = 0.0
