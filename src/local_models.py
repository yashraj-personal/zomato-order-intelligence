"""Lazy cross-encoder loader shared by retrieval and local model setup."""

from __future__ import annotations

import os
from pathlib import Path


class CrossEncoderReranker:
    name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str, local_files_only: bool | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        use_local_only = os.getenv("ZOI_OFFLINE") == "1" if local_files_only is None else local_files_only
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=use_local_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=use_local_only).to("cpu")
        self.model.eval()
        self.model_name = model_name

    def score(self, query: str, documents: list[str]) -> list[float]:
        import torch
        inputs = self.tokenizer([query] * len(documents), documents, padding=True,
                                truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            values = logits[:, -1] if logits.ndim == 2 and logits.shape[-1] > 1 else logits.reshape(-1)
        return [float(value) for value in values.cpu().tolist()]


def create_cross_encoder(root: Path) -> CrossEncoderReranker | None:
    if os.getenv("ZOI_OFFLINE") == "1":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "5")
    configured = os.getenv("LOCAL_RERANK_MODEL", "").strip()
    candidates: list[tuple[str, bool]] = []
    if configured and Path(configured).is_dir():
        candidates.append((configured, True))
    local = root / "models_local" / "cross-encoder"
    if local.is_dir() and str(local) not in {name for name, _ in candidates}:
        candidates.append((str(local), True))
    if os.getenv("ZOI_OFFLINE") != "1":
        configured_path = Path(configured) if configured else None
        hub = configured if configured and configured_path and not configured_path.is_dir() and ("/" in configured or configured.startswith("@")) else CrossEncoderReranker.name
        if hub not in {name for name, _ in candidates}:
            candidates.append((hub, False))
    for model_name, local_only in candidates:
        try:
            return CrossEncoderReranker(model_name, local_files_only=local_only)
        except Exception:
            if local_only and os.getenv("ZOI_OFFLINE") == "1":
                return None
    return None
