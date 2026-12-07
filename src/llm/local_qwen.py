"""Lazy, process-wide CPU loader for the optional Qwen local generation model."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

from src.llm import GenResult, is_offline

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_PATH = ROOT / "models_local" / "qwen2.5-0.5b-instruct"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_lock = threading.Lock()
_model = None
_tokenizer = None
_loaded_name: str | None = None


def configured_model() -> str:
    return os.getenv("LOCAL_QWEN_MODEL", str(DEFAULT_LOCAL_PATH)).strip() or str(DEFAULT_LOCAL_PATH)


def model_is_present() -> bool:
    configured = Path(configured_model())
    return configured.is_dir() or DEFAULT_LOCAL_PATH.is_dir()


def enabled() -> bool:
    return os.getenv("LOCAL_QWEN_ENABLED", "0").strip() == "1"


def _load():
    global _model, _tokenizer, _loaded_name
    with _lock:
        if _model is not None and _tokenizer is not None:
            return _tokenizer, _model, _loaded_name
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            configured = configured_model()
            local_path = Path(configured)
            local_only = is_offline()
            if local_path.is_dir():
                load_name = str(local_path)
                local_only = True
            elif DEFAULT_LOCAL_PATH.is_dir():
                load_name = str(DEFAULT_LOCAL_PATH)
                local_only = True
            elif local_only:
                raise FileNotFoundError("local model is missing")
            else:
                load_name = configured if "/" in configured else MODEL_NAME
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            tokenizer = AutoTokenizer.from_pretrained(load_name, local_files_only=local_only)
            model = AutoModelForCausalLM.from_pretrained(load_name, local_files_only=local_only)
            model.to("cpu")
            model.eval()
            _tokenizer, _model, _loaded_name = tokenizer, model, load_name
            return tokenizer, model, load_name
        except Exception:
            return None


def generate(messages, max_new_tokens: int = 150, temperature: float = 0.1) -> GenResult:
    started = time.perf_counter()
    if not enabled():
        return GenResult("", "local_qwen", configured_model(), 0.0, "disabled")
    if not model_is_present() and is_offline():
        return GenResult("", "local_qwen", configured_model(), 0.0, "model_missing")
    loaded = _load()
    if loaded is None:
        return GenResult("", "local_qwen", configured_model(), (time.perf_counter() - started) * 1000, "model_unavailable")
    tokenizer, model, model_name = loaded
    try:
        import torch
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=min(150, max(1, int(max_new_tokens))))
        prompt_length = inputs["input_ids"].shape[-1]
        text = tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True).strip()
        return GenResult(text, "local_qwen", str(model_name), (time.perf_counter() - started) * 1000)
    except Exception:
        return GenResult("", "local_qwen", str(model_name), (time.perf_counter() - started) * 1000, "generation_failed")
