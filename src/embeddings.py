"""Document preparation and normalized TF-IDF fallback embeddings for Part D."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

OOV_TOKEN = "partdoovfallbacktoken"


def recursive_character_split(text: str, chunk_size: int = 300,
                              separators: Sequence[str] = ("\n\n", "\n", " ")) -> list[str]:
    """Recursively split on natural boundaries while respecting a hard char limit."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    for separator in separators:
        if separator and separator in text:
            parts = text.split(separator)
            chunks: list[str] = []
            current = ""
            for part in parts:
                candidate = part if not current else current + separator + part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > chunk_size:
                        chunks.extend(recursive_character_split(part, chunk_size, separators[1:]))
                        current = ""
                    else:
                        current = part
            if current:
                chunks.append(current)
            return chunks
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def load_official_documents(root: Path) -> list[dict]:
    path = root / "data" / "help_center.json"
    if not path.is_file():
        raise FileNotFoundError(f"Required help-centre file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 18:
        raise ValueError(f"Expected 18 help-centre records, found {len(raw) if isinstance(raw, list) else 'non-list'}")
    prepared = []
    for record in raw:
        if not isinstance(record, dict) or not isinstance(record.get("doc_id"), str) or not isinstance(record.get("text"), str):
            raise ValueError("Every help-centre record must contain string doc_id and text fields")
        doc_id, text = record["doc_id"], record["text"]
        parts = doc_id.split("-")
        if len(parts) < 3 or parts[0] != "ZPOL":
            raise ValueError(f"Unexpected policy identifier: {doc_id}")
        indexed_text = f"{doc_id}: {text}"
        chunks = recursive_character_split(indexed_text, chunk_size=300)
        prepared.append({
            "doc_id": doc_id,
            "text": text,
            "indexed_text": indexed_text,
            "category": parts[1],
            "chunks": chunks,
        })
    if len({d["doc_id"] for d in prepared}) != len(prepared):
        raise ValueError("Duplicate help-centre document IDs found")
    return prepared


class TfidfEmbeddingProvider:
    """One fitted TF-IDF vectorizer for documents and queries; deterministic OOV bucket."""
    name = "scikit-learn TF-IDF (permitted dense-retrieval fallback)"

    def __init__(self, documents: Iterable[str]):
        self.documents = list(documents)
        if not self.documents or any(not isinstance(x, str) or not x.strip() for x in self.documents):
            raise ValueError("TF-IDF requires a non-empty collection of non-empty documents")
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z0-9]+\b",
            norm=None,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.vectorizer.fit(self.documents + [OOV_TOKEN])
        self.dimension = len(self.vectorizer.vocabulary_)
        self.oov_index = self.vectorizer.vocabulary_[OOV_TOKEN]
        self.document_vectors = self.encode(self.documents)
        self.validate(self.document_vectors, expected_rows=len(self.documents), label="documents")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        rows = list(texts)
        if any(not isinstance(x, str) for x in rows):
            raise TypeError("embedding inputs must be strings")
        sparse = self.vectorizer.transform(rows)
        vectors = sparse.toarray().astype(np.float32, copy=False)
        zero_rows = np.flatnonzero(np.linalg.norm(vectors, axis=1) <= 1e-12)
        # OOV questions get a reserved unit vector orthogonal to every policy document.
        if len(zero_rows):
            vectors[zero_rows, self.oov_index] = 1.0
        return normalize(vectors, norm="l2", axis=1).astype(np.float32, copy=False)

    def validate(self, vectors: np.ndarray, expected_rows: int | None = None,
                 label: str = "vectors", tolerance: float = 1e-6) -> dict:
        array = np.asarray(vectors)
        if array.ndim != 2 or array.shape[1] != self.dimension:
            raise ValueError(f"{label} have shape {array.shape}; expected (*, {self.dimension})")
        if expected_rows is not None and array.shape[0] != expected_rows:
            raise ValueError(f"{label} row count is {array.shape[0]}; expected {expected_rows}")
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contain non-finite values")
        norms = np.linalg.norm(array, axis=1)
        if not np.allclose(norms, 1.0, atol=tolerance, rtol=0):
            raise ValueError(f"{label} are not unit-normalized within {tolerance}: {norms.tolist()}")
        return {"rows": int(array.shape[0]), "dimension": int(array.shape[1]),
                "min_norm": float(norms.min()), "max_norm": float(norms.max()),
                "all_finite": True}


class MiniLMEmbeddingProvider:
    """CPU-only all-MiniLM-L6-v2 embeddings, loaded from cache or local folder."""
    name = "sentence-transformers/all-MiniLM-L6-v2"
    dimension = 384

    def __init__(self, model_name: str, local_files_only: bool | None = None):
        import os
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        use_local_only = _offline() if local_files_only is None else local_files_only
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=use_local_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=use_local_only).to("cpu")
        self.model.eval()
        self.model_name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        rows = [texts] if isinstance(texts, str) else list(texts)
        if any(not isinstance(row, str) for row in rows):
            raise TypeError("embedding inputs must be strings")
        batch = self.tokenizer(rows, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32, copy=False)

    def validate(self, vectors: np.ndarray, expected_rows: int | None = None,
                 label: str = "vectors", tolerance: float = 1e-6) -> dict:
        array = np.asarray(vectors)
        if array.ndim != 2 or array.shape[1] != 384:
            raise ValueError(f"{label} have shape {array.shape}; expected (*, 384)")
        if expected_rows is not None and array.shape[0] != expected_rows:
            raise ValueError(f"{label} row count is {array.shape[0]}; expected {expected_rows}")
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contain non-finite values")
        norms = np.linalg.norm(array, axis=1)
        if not np.allclose(norms, 1.0, atol=tolerance, rtol=0):
            raise ValueError(f"{label} are not unit-normalized within {tolerance}: {norms.tolist()}")
        return {"rows": int(array.shape[0]), "dimension": 384,
                "min_norm": float(norms.min()), "max_norm": float(norms.max()), "all_finite": True}


def _offline() -> bool:
    import os
    offline = os.getenv("ZOI_OFFLINE", "").strip() == "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return offline


def _model_candidates(root: Path, env_name: str, local_folder: str, hub_name: str) -> list[tuple[str, bool]]:
    """Return the prescribed local folder first, then an allowed hub fallback."""
    import os
    configured = os.getenv(env_name, "").strip()
    candidates: list[tuple[str, bool]] = []
    configured_path = Path(configured) if configured else None
    if configured_path and configured_path.is_dir():
        candidates.append((str(configured_path), True))
    default_local = root / "models_local" / local_folder
    if default_local.is_dir() and str(default_local) not in {name for name, _ in candidates}:
        candidates.append((str(default_local), True))
    if not _offline():
        hub_candidate = configured if configured and not configured_path.is_dir() and ("/" in configured or configured.startswith("@")) else hub_name
        if hub_candidate not in {name for name, _ in candidates}:
            candidates.append((hub_candidate, False))
    return candidates


def create_embedding_provider(documents: Iterable[str], root: Path):
    """Prefer local MiniLM, then its hub id online, then the existing TF-IDF path."""
    import os
    texts = list(documents)
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "5")
    for model_name, local_only in _model_candidates(root, "LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            provider = MiniLMEmbeddingProvider(model_name, local_files_only=local_only)
            provider.document_vectors = provider.encode(texts)
            provider.validate(provider.document_vectors, expected_rows=len(texts), label="MiniLM documents")
            return provider
        except Exception:
            if local_only and not _offline():
                continue
    return TfidfEmbeddingProvider(texts)


def tokenizer(text: str) -> list[str]:
    """Required consistent letter-and-digit tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())
