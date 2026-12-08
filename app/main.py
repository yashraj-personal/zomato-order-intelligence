"""FastAPI serving layer for the saved Part B models and Part D assistant."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import time
from typing import AsyncIterator
import uuid

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.model_registry import ModelBundle, load_models
from app.schemas import (
    CancellationResponse,
    ETAResponse,
    OrderPredictionRequest,
    SupportQuestionRequest,
    SupportResponse,
)
from guardrails.input_guard import validate_input
from guardrails.output_guard import REFUSAL, guard_output
from mlops.monitoring import Monitoring
from src.rag_pipeline import SupportAssistant
from src.retrieval import RetrievalStack
from src.llm import apply_offline_environment, provider_status


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_ENDPOINTS = frozenset({"/predict/eta", "/predict/cancel-risk", "/support/ask"})
logger = logging.getLogger("zomato_order_intelligence.api")


def _load_support_assistant(root: Path) -> SupportAssistant:
    """Load the real persisted Part D corpus/index and its measured settings."""
    settings_path = root / "reports" / "partD_evaluation_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    return SupportAssistant(
        RetrievalStack(root),
        threshold=float(settings.get("selected_threshold", 0.35)),
        best_method=str(settings.get("best_retriever", "hybrid")),
    )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load essential models once; allow the documented safe Part D fallback."""
    apply_offline_environment()
    application.state.models = load_models(ROOT)
    application.state.monitor = Monitoring(ROOT / "logs" / "predictions.jsonl")
    application.state.support_assistant = None
    application.state.support_load_error = None
    try:
        application.state.support_assistant = _load_support_assistant(ROOT)
    except Exception as exc:
        # Chroma is gitignored and may be absent in a clean/container checkout.
        # The API remains honest about this component and returns the exact
        # Part D refusal instead of pretending a retrieval took place.
        application.state.support_load_error = type(exc).__name__
        logger.warning("Part D support assistant unavailable (%s); refusal fallback enabled.", type(exc).__name__)
    yield
    application.state.support_assistant = None


app = FastAPI(
    title="Zomato Order Intelligence API",
    description="Local serving for the capstone's saved Part B pipelines and Part D support assistant.",
    version="1.0.0",
    lifespan=lifespan,
)

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
allowed_origins = list(dict.fromkeys(DEFAULT_ALLOWED_ORIGINS + [
    origin.strip().rstrip("/")
    for origin in os.getenv("ZOI_CORS_ORIGINS", "").split(",")
    if origin.strip()
]))
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def record_inference_requests(request: Request, call_next):
    """Measure and log one input-free JSONL record for each inference request."""
    if request.method != "POST" or request.url.path not in PREDICTION_ENDPOINTS:
        return await call_next(request)
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    started = time.perf_counter_ns()
    status_code = 500
    runtime_error = False
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        runtime_error = True
        raise
    finally:
        monitor = getattr(request.app.state, "monitor", None)
        if monitor is not None:
            event = getattr(request.state, "inference_event", {})
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            monitor.record(
                endpoint=request.url.path,
                request_id=request_id,
                model_version=event.get("model_version"),
                feature_hash=event.get("feature_hash"),
                prediction=event.get("prediction"),
                confidence=event.get("confidence"),
                confidence_basis=event.get("confidence_basis"),
                latency_ms=elapsed_ms,
                status_code=status_code,
                flagged=event.get("flagged"),
                runtime_error=runtime_error or bool(event.get("runtime_error", False)),
            )


def _bundle(request: Request) -> ModelBundle:
    bundle = getattr(request.app.state, "models", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Prediction models are not ready")
    return bundle


def _feature_hash(pipeline, raw: pd.DataFrame) -> str:
    """Hash the transformed model vector without persisting request features."""
    transformed = pipeline[:-1].transform(raw)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    values = np.asarray(transformed, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 1 or not np.isfinite(values).all():
        raise ValueError("Pipeline feature transform did not produce one finite feature row")
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes(order="C"))
    return f"sha256:{digest.hexdigest()}"


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Zomato Order Intelligence API."}


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    # Startup fails if either required predictive model cannot be loaded.
    if getattr(request.app.state, "models", None) is None:
        raise HTTPException(status_code=503, detail="Required prediction models are unavailable")
    return {"status": "ok"}


@app.get("/support/providers")
def support_providers() -> dict:
    """Report provider configuration only; never return credential values."""
    return provider_status()


@app.get("/info")
def info(request: Request) -> dict:
    bundle = _bundle(request)
    support_available = getattr(request.app.state, "support_assistant", None) is not None
    components = ["eta_model", "cancellation_risk_model"]
    if support_available:
        components.append("part_d_support_assistant")
    return {
        "api_name": "Zomato Order Intelligence API",
        "eta_model": {"name": bundle.eta_name, "version": bundle.eta_version, "features": list(bundle.eta_features)},
        "eta_uncertainty": {
            "method": "five-fold out-of-fold empirical absolute-error interval",
            "target_coverage": bundle.eta_interval_coverage,
            "observed_oof_coverage": bundle.eta_observed_oof_coverage,
            "confidence_semantics": "global empirical interval coverage, not per-order correctness probability",
            "half_width_minutes": bundle.eta_interval_half_width,
        },
        "cancellation_model": {
            "name": bundle.cancel_name,
            "version": bundle.cancel_version,
            "threshold": bundle.threshold,
            "features": list(bundle.cancel_features),
            "calibration": bundle.cancel_calibration_metrics,
        },
        "request_fields": list(bundle.request_features),
        "support_assistant_status": "available" if support_available else "unavailable_safe_refusal",
        "available_components": components,
    }


@app.post("/predict/eta", response_model=ETAResponse)
def predict_eta(payload: OrderPredictionRequest, request: Request) -> ETAResponse:
    bundle = _bundle(request)
    feature_hash: str | None = None
    try:
        raw = pd.DataFrame([payload.model_dump()])
        feature_hash = _feature_hash(bundle.eta, raw)
        prediction = float(np.asarray(bundle.eta.predict(raw), dtype=float).reshape(-1)[0])
        if not np.isfinite(prediction) or prediction <= 0:
            raise ValueError("ETA pipeline produced a non-finite or non-positive value")
    except Exception:
        request.state.inference_event = {
            "model_version": bundle.eta_version,
            "feature_hash": feature_hash,
            "runtime_error": True,
        }
        raise HTTPException(status_code=500, detail="ETA prediction failed") from None
    request.state.inference_event = {
        "model_version": bundle.eta_version,
        "feature_hash": feature_hash,
        "prediction": prediction,
        # A global OOF coverage estimate, not a per-order correctness probability.
        "confidence": bundle.eta_observed_oof_coverage,
        "confidence_basis": "observed_training_oof_empirical_interval_coverage",
    }
    return ETAResponse(
        eta_minutes=prediction,
        interval_lower_minutes=max(0.0, prediction - bundle.eta_interval_half_width),
        interval_upper_minutes=prediction + bundle.eta_interval_half_width,
        interval_coverage=bundle.eta_interval_coverage,
        model_version=bundle.eta_version,
    )


@app.post("/predict/cancel-risk", response_model=CancellationResponse)
def predict_cancel_risk(payload: OrderPredictionRequest, request: Request) -> CancellationResponse:
    bundle = _bundle(request)
    feature_hash: str | None = None
    try:
        raw = pd.DataFrame([payload.model_dump()])
        feature_hash = _feature_hash(bundle.cancel, raw)
        probabilities = np.asarray(bundle.cancel.predict_proba(raw), dtype=float)
        probability = float(probabilities[0, 1])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("Cancellation pipeline produced an invalid probability")
        flagged = bool(probability >= bundle.threshold)
        calibrated_probability = float(np.interp(
            probability, bundle.cancel_calibration_x, bundle.cancel_calibration_y,
            left=bundle.cancel_calibration_y[0], right=bundle.cancel_calibration_y[-1],
        ))
        decision_confidence = calibrated_probability if flagged else 1.0 - calibrated_probability
    except Exception:
        request.state.inference_event = {
            "model_version": bundle.cancel_version,
            "feature_hash": feature_hash,
            "runtime_error": True,
        }
        raise HTTPException(status_code=500, detail="Cancellation prediction failed") from None
    request.state.inference_event = {
        "model_version": bundle.cancel_version,
        "feature_hash": feature_hash,
        "prediction": {"cancellation_probability": probability, "flag": flagged, "threshold": bundle.threshold},
        # Confidence in the assigned positive/negative label uses the OOF-calibrated risk.
        "confidence": decision_confidence,
        "confidence_basis": "oof_isotonic_probability_of_selected_class",
        "flagged": flagged,
    }
    return CancellationResponse(
        cancellation_probability=probability,
        calibrated_probability=calibrated_probability,
        decision_confidence=decision_confidence,
        flag=flagged,
        threshold=bundle.threshold,
        model_version=bundle.cancel_version,
    )


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(payload: SupportQuestionRequest, request: Request) -> SupportResponse:
    assistant = getattr(request.app.state, "support_assistant", None)
    support_version = "part-d-deterministic-extractive-stub" if assistant is not None else "unavailable"
    requested_provider = payload.provider or "stub"
    guard = validate_input(payload.question)
    try:
        if assistant is not None:
            result = assistant.answer(payload.question, provider=requested_provider)
        else:
            output = guard_output(REFUSAL, [], [], allowed_source_ids=set())
            result = {
                "answer": output["answer"],
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input": guard.to_dict(),
                    "threshold": {"score": None, "minimum": None, "passed": False,
                                  "reason": "retrieval_unavailable"},
                    "output_grounded": output["grounded"],
                },
                "provider_used": "stub",
                "model": "unavailable-safe-refusal",
                "fallback_used": requested_provider != "stub",
                "latency_ms": 0.0,
            }
    except Exception:
        output = guard_output(REFUSAL, [], [], allowed_source_ids=set())
        result = {
            "answer": output["answer"],
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input": guard.to_dict(),
                "threshold": {"score": None, "minimum": None, "passed": False,
                              "reason": "retrieval_runtime_error"},
                "output_grounded": output["grounded"],
            },
            "provider_used": "stub",
            "model": "safe-refusal",
            "fallback_used": requested_provider != "stub",
            "latency_ms": 0.0,
        }
        request.state.inference_event = {
            "model_version": support_version,
            "prediction": {"refused": True, "source_count": 0},
            "confidence": None,
            "confidence_basis": "not_applicable_non_prediction",
            "runtime_error": True,
        }
        return SupportResponse(**result)
    request.state.inference_event = {
        "model_version": support_version,
        "prediction": {"refused": bool(result["refused"]), "source_count": len(result["sources"])},
        "confidence": None,
        "confidence_basis": "not_applicable_non_prediction",
    }
    return SupportResponse(**result)
