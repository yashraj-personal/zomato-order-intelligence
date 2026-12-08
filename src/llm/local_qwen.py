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
MIN_AVAILABLE_MEMORY_BYTES = 4 * 1024**3


def configured_model() -> str:
    return os.getenv("LOCAL_QWEN_MODEL", str(DEFAULT_LOCAL_PATH)).strip() or str(DEFAULT_LOCAL_PATH)


def model_is_present() -> bool:
    return any(_model_weights_present(path) for path in _local_candidates())


def available_memory_bytes() -> int | None:
    """Return currently available physical memory without adding a dependency."""
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except (AttributeError, OSError):
            pass
        return None
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="ascii") as memory_info:
                for line in memory_info:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        return int(page_size * available_pages)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def memory_is_sufficient() -> bool:
    available = available_memory_bytes()
    # Unknown platforms still get a load attempt; a real allocation failure falls
    # through the existing provider chain to the deterministic fallback.
    return available is None or available >= MIN_AVAILABLE_MEMORY_BYTES


def runtime_available() -> bool:
    """Whether both model weights and the minimum CPU memory are available."""
    return model_is_present() and memory_is_sufficient()


def _model_weights_present(path: Path) -> bool:
    """Ignore tokenizer-only/incomplete folders left by interrupted downloads."""
    if not path.is_dir():
        return False
    if any(file.is_file() and file.stat().st_size > 0 for pattern in ("model*.safetensors", "pytorch_model*.bin") for file in path.glob(pattern)):
        return True
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = path / index_name
        if not index_path.is_file():
            continue
        try:
            import json
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = {path / str(name) for name in weight_map.values()}
            if shards and all(shard.is_file() and shard.stat().st_size > 0 for shard in shards):
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def _local_candidates() -> list[Path]:
    configured = Path(configured_model())
    candidates = [configured]
    if configured != DEFAULT_LOCAL_PATH:
        candidates.append(DEFAULT_LOCAL_PATH)
    return candidates


def enabled() -> bool:
    return os.getenv("LOCAL_QWEN_ENABLED", "0").strip() == "1"


def _load():
    global _model, _tokenizer, _loaded_name
    with _lock:
        if _model is not None and _tokenizer is not None:
            return _tokenizer, _model, _loaded_name
        try:
            os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "5")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.manual_seed(42)
            configured = configured_model()
            local_path = Path(configured)
            local_only = is_offline()
            if _model_weights_present(local_path):
                load_name = str(local_path)
                local_only = True
            elif _model_weights_present(DEFAULT_LOCAL_PATH):
                load_name = str(DEFAULT_LOCAL_PATH)
                local_only = True
            elif local_only:
                raise FileNotFoundError("local model is missing")
            else:
                load_name = configured if "/" in configured and not local_path.exists() else MODEL_NAME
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
    if not memory_is_sufficient():
        return GenResult("", "local_qwen", configured_model(), (time.perf_counter() - started) * 1000, "insufficient_memory")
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
