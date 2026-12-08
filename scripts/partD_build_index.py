"""Build or refresh the persistent Part D Chroma index without duplicating IDs."""
from __future__ import annotations

import json
from pathlib import Path

import chromadb

from src.embeddings import create_embedding_provider, load_official_documents
from src.retrieval import RetrievalStack

ROOT = Path(__file__).resolve().parents[1]
COLLECTION_NAME = "zomato_help_center"


def main() -> None:
    documents = load_official_documents(ROOT)
    flattened = []
    for doc in documents:
        if len(doc["chunks"]) != 1:
            raise AssertionError(f"Policy {doc['doc_id']} split into {len(doc['chunks'])} chunks")
        flattened.append(doc)
    provider = create_embedding_provider([doc["indexed_text"] for doc in flattened], ROOT)
    embeddings = provider.document_vectors
    embedding_check = provider.validate(embeddings, expected_rows=len(flattened), label="document embeddings")
    store = ROOT / "chroma_store"
    store.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(store))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine", "distance_space": "cosine", "embedding_model": provider.name})
    metadata = collection.metadata or {}
    if metadata.get("hnsw:space", metadata.get("distance_space")) != "cosine":
        raise RuntimeError("Existing Chroma collection is not configured for cosine distance; left it untouched")
    stored_dimension = None
    if collection.count():
        stored_vectors = collection.get(include=["embeddings"], limit=1)["embeddings"]
        if stored_vectors is not None and len(stored_vectors):
            stored_dimension = int(stored_vectors[0].shape[0])
    if metadata.get("embedding_model") != provider.name or stored_dimension not in (None, provider.dimension):
        # The ignored local cache is a rebuildable index. Recreate it when its
        # embedding model changes because Chroma cannot upsert a new vector size.
        client.delete_collection(COLLECTION_NAME)
        collection = client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "distance_space": "cosine", "embedding_model": provider.name},
        )
        metadata = collection.metadata or {}
    updated_metadata = {key: value for key, value in metadata.items() if key != "hnsw:space"}
    updated_metadata.update({"embedding_model": provider.name, "distance_space": "cosine"})
    collection.modify(metadata=updated_metadata)
    collection.upsert(
        ids=[doc["doc_id"] for doc in flattened],
        documents=[doc["indexed_text"] for doc in flattened],
        embeddings=embeddings.tolist(),
        metadatas=[{"doc_id": doc["doc_id"], "category": doc["category"]} for doc in flattened],
    )
    expected_ids = {doc["doc_id"] for doc in flattened}
    stored = collection.get(include=["metadatas", "documents"])
    if collection.count() != len(flattened):
        raise AssertionError(f"Expected exactly {len(flattened)} unique policies, found {collection.count()}")
    if set(stored["ids"]) != expected_ids:
        raise AssertionError("Indexed IDs do not match all official help-centre documents")
    for doc_id, metadata, indexed_text in zip(stored["ids"], stored["metadatas"], stored["documents"]):
        source = next(doc for doc in flattened if doc["doc_id"] == doc_id)
        if metadata != {"doc_id": doc_id, "category": source["category"]} or indexed_text != source["indexed_text"]:
            raise AssertionError(f"Stored content or metadata mismatch for {doc_id}")

    # Demonstrate persisted cosine retrieval with the required category metadata filter.
    query = "How do I get a refund for an order cancelled before acceptance?"
    retrieval = RetrievalStack(ROOT, collection=collection)
    filtered = retrieval.dense_search(query, top_k=3, where={"category": "RF"})
    filtered_rows = []
    for row in filtered:
        filtered_rows.append({
            "doc_id": row["doc_id"],
            "category": row["category"],
            "distance": round(float(row["distance"]), 6),
            "similarity_1_minus_distance": round(float(row["similarity"]), 6),
            "indexed_text": row["indexed_text"],
        })
    if not filtered_rows or any(row["category"] != "RF" for row in filtered_rows):
        raise AssertionError("Metadata-filtered RF query returned invalid results")
    if filtered_rows[0]["doc_id"] != "ZPOL-RF-02":
        raise AssertionError("Expanded refund query did not rank the before-acceptance policy first")

    # Reopen the persisted store and verify idempotent count/content.
    reloaded = chromadb.PersistentClient(path=str(store)).get_collection(COLLECTION_NAME)
    if reloaded.count() != 18:
        raise AssertionError(f"Persistent reload has {reloaded.count()} rows instead of 18")
    result = {
        "collection": COLLECTION_NAME,
        "distance_space": (collection.metadata or {}).get("hnsw:space", (collection.metadata or {}).get("distance_space")),
        "count": collection.count(),
        "indexed_chunks": sum(len(doc["chunks"]) for doc in flattened),
        "embedding_backend": provider.name,
        "embedding_dimension": provider.dimension,
        "embedding_validation": embedding_check,
        "longest_policy_text_chars": max(len(doc["text"]) for doc in flattened),
        "longest_indexed_text_chars": max(len(doc["indexed_text"]) for doc in flattened),
        "chunk_size": 300,
        "chunk_counts": {"policy_text": sum(len(__import__('src.embeddings', fromlist=['recursive_character_split']).recursive_character_split(d['text'], 300)) for d in flattened),
                         "indexed_text": sum(len(d["chunks"]) for d in flattened)},
        "metadata_filtered_query": {"question": query, "where": {"category": "RF"}, "results": filtered_rows},
        "persistent_reload_count": reloaded.count(),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
