"""Dense Chroma, BM25, RRF hybrid, and the permitted cross-encoder fallback."""
from __future__ import annotations

import math
import json
from collections import Counter
from pathlib import Path
from typing import Optional

import chromadb
import numpy as np

from src.embeddings import MiniLMEmbeddingProvider, TfidfEmbeddingProvider, load_official_documents, tokenizer
from src.local_models import create_cross_encoder

COLLECTION_NAME = "zomato_help_center"
RRF_K = 60
TOP_N = 10
ANSWER_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "for", "in", "on",
    "and", "or", "i", "you", "my", "it", "can", "do", "how", "what", "when", "does",
    "this", "that", "with", "if", "your", "me", "be", "from", "about", "have", "has",
    "had", "get", "give", "please", "tell", "say", "does", "after", "before", "within",
    "order", "orders", "restaurant", "customer", "customers", "app", "food", "delivery",
})


def open_collection(root: Path):
    store_path = root / "chroma_store"
    store_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(store_path))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception as exc:
        if "does not exist" not in str(exc).lower() and "not found" not in str(exc).lower():
            raise
        raise RuntimeError("Chroma collection is missing; run scripts/partD_build_index.py first") from exc
    metadata = collection.metadata or {}
    space = metadata.get("hnsw:space", metadata.get("distance_space"))
    if space != "cosine":
        raise RuntimeError(f"Chroma collection must use cosine distance; found {space!r}")
    return client, collection


class BM25Retriever:
    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokens = [tokenizer(doc["indexed_text"]) for doc in documents]
        self.lengths = [len(x) for x in self.tokens]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter(term for row in self.tokens for term in set(row))

    def search(self, query: str, top_k: int = TOP_N) -> list[dict]:
        query_terms = tokenizer(query)
        results = []
        n_docs = len(self.documents)
        for index, doc in enumerate(self.documents):
            counts = Counter(self.tokens[index])
            score = 0.0
            dl = self.lengths[index]
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = self.df[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denominator = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-12))
                score += idf * tf * (self.k1 + 1.0) / denominator
            if score > 0.0:
                results.append({**doc, "score": float(score)})
        results.sort(key=lambda row: (-row["score"], row["doc_id"]))
        return [dict(row, rank=i + 1) for i, row in enumerate(results[:top_k])]


class RetrievalStack:
    def __init__(self, root: Path, collection=None):
        self.root = root
        self.documents = load_official_documents(root)
        glossary_path = root / "prompts" / "rag_query_expansion.json"
        glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
        aliases = glossary.get("aliases")
        if not isinstance(aliases, dict) or any(
            not isinstance(phrase, str) or not phrase.strip()
            or not isinstance(values, list) or not values
            or any(not isinstance(value, str) or not value.strip() for value in values)
            for phrase, values in aliases.items()
        ):
            raise ValueError("rag_query_expansion.json must contain non-empty phrase-to-term aliases")
        self.query_aliases = {phrase.casefold(): tuple(values) for phrase, values in aliases.items()}
        if collection is None:
            self.client, self.collection = open_collection(root)
        else:
            self.client, self.collection = None, collection
        embedding_model = (self.collection.metadata or {}).get("embedding_model", "tfidf")
        if embedding_model == MiniLMEmbeddingProvider.name:
            from src.embeddings import create_embedding_provider
            self.embedding_provider = create_embedding_provider([d["indexed_text"] for d in self.documents], root)
            if not isinstance(self.embedding_provider, MiniLMEmbeddingProvider):
                # A persisted MiniLM index cannot be queried with TF-IDF vectors.
                # Rebuild only the ignored local Chroma cache using the documented fallback.
                self.embedding_provider = TfidfEmbeddingProvider([d["indexed_text"] for d in self.documents])
                updated_metadata = {key: value for key, value in (self.collection.metadata or {}).items()
                                    if key != "hnsw:space"}
                updated_metadata.update({"distance_space": "cosine",
                                         "embedding_model": self.embedding_provider.name})
                self.collection.modify(metadata=updated_metadata)
                self.collection.upsert(
                    ids=[doc["doc_id"] for doc in self.documents],
                    documents=[doc["indexed_text"] for doc in self.documents],
                    embeddings=self.embedding_provider.document_vectors.tolist(),
                    metadatas=[{"doc_id": doc["doc_id"], "category": doc["category"]} for doc in self.documents],
                )
        else:
            self.embedding_provider = TfidfEmbeddingProvider([d["indexed_text"] for d in self.documents])
        if self.collection.count() != len(self.documents):
            raise RuntimeError(f"Expected {len(self.documents)} indexed policies, found {self.collection.count()}")
        indexed_ids = set(self.collection.get(include=[])["ids"])
        expected_ids = {doc["doc_id"] for doc in self.documents}
        if indexed_ids != expected_ids:
            raise RuntimeError("Chroma index IDs do not match the official help-centre corpus")
        self.doc_by_id = {d["doc_id"]: d for d in self.documents}
        self.bm25 = BM25Retriever(self.documents)
        self.cross_encoder = create_cross_encoder(root)
        self.cross_encoder_available = self.cross_encoder is not None

    def expand_dense_query(self, query: str) -> str:
        """Append canonical policy terms for colloquial phrases in the query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        folded = query.casefold()
        additions: list[str] = []
        for phrase in sorted(self.query_aliases, key=lambda value: (-len(value), value)):
            if phrase in folded:
                additions.extend(self.query_aliases[phrase])
        unique: list[str] = []
        seen = set(tokenizer(query))
        for value in additions:
            for token in tokenizer(value):
                if token not in seen:
                    unique.append(token)
                    seen.add(token)
        return query if not unique else query + " " + " ".join(unique)

    def supporting_term_overlap(self, query: str, indexed_text: str) -> set[str]:
        """Return non-generic question terms supported by a candidate policy."""
        query_terms = set(tokenizer(self.expand_dense_query(query))) - ANSWER_STOPWORDS
        policy_terms = set(tokenizer(indexed_text)) - ANSWER_STOPWORDS
        return query_terms & policy_terms

    def dense_search(self, query: str, top_k: int = TOP_N, where: Optional[dict] = None) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        vector = self.embedding_provider.encode([self.expand_dense_query(query)])
        self.embedding_provider.validate(vector, expected_rows=1, label="query embedding")
        response = self.collection.query(
            query_embeddings=vector.tolist(),
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        results = []
        ids = response["ids"][0]
        for rank, doc_id in enumerate(ids, start=1):
            distance = float(response["distances"][0][rank - 1])
            metadata = response["metadatas"][0][rank - 1]
            results.append({
                **self.doc_by_id[doc_id],
                "rank": rank,
                "distance": distance,
                "similarity": 1.0 - distance,
                "score": 1.0 - distance,
                "metadata": metadata,
            })
        return results

    def top_dense_similarity(self, query: str) -> float:
        result = self.dense_search(query, top_k=1)
        return result[0]["similarity"] if result else 0.0

    def bm25_search(self, query: str, top_k: int = TOP_N) -> list[dict]:
        return self.bm25.search(query, top_k=top_k)

    def hybrid_search(self, query: str, top_k: int = TOP_N) -> list[dict]:
        dense = self.dense_search(query, top_k=TOP_N)
        bm25 = self.bm25_search(query, top_k=TOP_N)
        scores: dict[str, float] = {}
        ranks: dict[str, dict[str, int]] = {}
        for method, rows in (("dense", dense), ("bm25", bm25)):
            for row in rows:
                doc_id = row["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + row["rank"])
                ranks.setdefault(doc_id, {})[method] = row["rank"]
        ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
        return [
            {**self.doc_by_id[doc_id], "rank": i + 1, "score": scores[doc_id],
             "dense_rank": ranks[doc_id].get("dense"), "bm25_rank": ranks[doc_id].get("bm25")}
            for i, doc_id in enumerate(ordered[:top_k])
        ]

    def cross_encoder_search(self, query: str, top_k: int = TOP_N) -> list[dict]:
        """Rerank RRF candidates with MiniLM; keep the documented RRF fallback."""
        candidates = self.hybrid_search(query, top_k=max(TOP_N, top_k))
        if self.cross_encoder is None or not candidates:
            return candidates[:top_k]
        scores = self.cross_encoder.score(query, [row["text"] for row in candidates])
        reranked = sorted(zip(candidates, scores), key=lambda item: (-item[1], item[0]["doc_id"]))
        return [dict(row, rank=index + 1, score=float(score), rrf_score=row["score"])
                for index, (row, score) in enumerate(reranked[:top_k])]

    def search(self, method: str, query: str, top_k: int = TOP_N) -> list[dict]:
        methods = {
            "dense": self.dense_search,
            "bm25": self.bm25_search,
            "hybrid": self.hybrid_search,
            "cross_encoder": self.cross_encoder_search,
        }
        if method not in methods:
            raise ValueError(f"Unknown retrieval method: {method}")
        return methods[method](query, top_k=top_k)


def retrieval_metrics(rank_rows: list[dict], method: str) -> dict:
    ranks = [row[method] for row in rank_rows]
    n = len(ranks)
    if n == 0:
        raise ValueError("Cannot evaluate an empty golden set")
    hits3 = sum(isinstance(rank, int) and rank <= 3 for rank in ranks)
    reciprocal = sum((1.0 / rank) if isinstance(rank, int) and rank > 0 else 0.0 for rank in ranks)
    return {"method": method, "hit_rate_at_3": hits3 / n, "mrr": reciprocal / n,
            "hits_at_3": hits3, "n": n}
