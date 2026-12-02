"""Execute the full Part D retrieval, RAG, guardrail, and evaluation workflow."""
from __future__ import annotations
import json, sys
from pathlib import Path
from statistics import mean
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.embeddings import load_official_documents, recursive_character_split, tokenizer
from src.partd_eval_support import (METHODS, THRESHOLDS, JUDGE_DIMS, calculate_input_guard,
    calculate_output_guard, deterministic_judge, harmful_content_rows, rank_for)
from src.partd_report import build_report
from src.rag_pipeline import SupportAssistant, configure_default_assistant
from src.retrieval import RetrievalStack, retrieval_metrics
from src.ticket_classifier import evaluate_ticket_prompts


def main() -> None:
    docs = load_official_documents(ROOT)
    stack = RetrievalStack(ROOT)
    index_info = {
      "collection": stack.collection.name, "count": stack.collection.count(),
      "longest_policy_text_chars": max(len(d["text"]) for d in docs),
      "longest_indexed_text_chars": max(len(d["indexed_text"]) for d in docs),
      "chunk_counts": {"policy_text": sum(len(recursive_character_split(d["text"], 300)) for d in docs),
                       "indexed_text": sum(len(recursive_character_split(d["indexed_text"], 300)) for d in docs)},
    }
    provider = stack.embedding_provider
    document_check = provider.validate(provider.document_vectors, expected_rows=18, label="indexed documents")
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    if len(golden) != 16 or any(set(row) != {"question", "expected_doc_id"} for row in golden):
        raise ValueError("golden_set.json must contain 16 question/expected_doc_id records")
    ranks = []
    for index, item in enumerate(golden, 1):
        results = {method: stack.search(method, item["question"], top_k=10) for method in METHODS}
        ranks.append({"index": index, "question": item["question"], "expected_doc_id": item["expected_doc_id"],
                      **{method: rank_for(results[method], item["expected_doc_id"]) for method in METHODS}})
    metrics = {method: retrieval_metrics(ranks, method) for method in METHODS}
    preference = {"hybrid": 4, "dense": 3, "bm25": 2, "cross_encoder": 1}
    best_method = max(METHODS, key=lambda method: (metrics[method]["hit_rate_at_3"], metrics[method]["mrr"], preference[method]))

    # Choose two observed weak rankings and explain actual lexical evidence.
    docs_by_id = {d["doc_id"]: d for d in docs}
    candidates = [row for row in ranks if any(row[m] is None or row[m] > 3 for m in METHODS)]
    if len(candidates) < 2:
        candidates = sorted(ranks, key=lambda row: min([row[m] or 11 for m in METHODS]))[-2:]
    failures = []
    for row in candidates[:2]:
        expected = docs_by_id[row["expected_doc_id"]]
        stop = {"the", "a", "an", "is", "are", "to", "of", "for", "in", "on", "and", "or", "i", "you", "my", "it", "can", "do", "how", "what", "when", "does", "this", "that", "with", "if", "your", "me", "be"}
        common = (set(tokenizer(row["question"])) - stop) & (set(tokenizer(expected["indexed_text"])) - stop)
        rescuers = [m for m in METHODS if isinstance(row[m], int) and row[m] <= 3]
        cause = ("vocabulary mismatch: the question and expected policy share no tokenizer terms" if not common else
                 f"sparse exact-term overlap ({', '.join(sorted(common))}); policy-specific wording is missing" if len(common) <= 2 else
                 f"shared terms ({', '.join(sorted(common))}) still leave competing policies close in rank")
        fix = ("retriever(s) " + ", ".join(f"{m} (rank {row[m]})" for m in rescuers) + " place it in the top three" if rescuers else
               "no method places it in the top three; an alias list or query rewrite would address the gap")
        failures.append(f"Golden row {row['index']} ({row['expected_doc_id']}): {cause}; {fix}. Cross-encoder is identical to hybrid because the model was unavailable.")

    oos = json.loads((ROOT / "data" / "oos_questions.json").read_text(encoding="utf-8"))
    if len(oos) != 8 or sum(x["scope"] == "near_domain" for x in oos) < 3 or sum(x["scope"] == "far_domain" for x in oos) < 3:
        raise ValueError("OOS file must have eight questions including at least three near- and far-domain")
    golden_scores = [stack.top_dense_similarity(row["question"]) for row in golden]
    oos_scores = [stack.top_dense_similarity(row["question"]) for row in oos]
    threshold_rows = []
    for threshold in THRESHOLDS:
        answered = sum(score >= threshold for score in golden_scores)
        refused = sum(score < threshold for score in oos_scores)
        threshold_rows.append({"threshold": threshold, "golden_answered": answered, "oos_refused": refused,
          "golden_answered_share": answered / 16, "oos_refused_share": refused / 8,
          "combined_rate": (answered + refused) / 24})
    best_rate = max(row["combined_rate"] for row in threshold_rows)
    selected_threshold = min(row["threshold"] for row in threshold_rows if row["combined_rate"] == best_rate)
    settings = {"selected_threshold": selected_threshold, "best_retriever": best_method,
                "embedding_backend": provider.name, "embedding_dimension": provider.dimension,
                "cross_encoder_backend": "hybrid-identical fallback"}
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "partD_evaluation_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    assistant = SupportAssistant(stack, threshold=selected_threshold, best_method=best_method)
    configure_default_assistant(assistant)

    golden_runs, judge_rows = [], []
    for index, item in enumerate(golden, 1):
        result = assistant.answer(item["question"])
        result["_evidence"] = [docs_by_id[doc_id]["text"] for doc_id in result["sources"]]
        judge = deterministic_judge(item["question"], result, docs_by_id[item["expected_doc_id"]]["text"])
        judge_rows.append(judge)
        golden_runs.append({"index": index, "question": item["question"], "expected_doc_id": item["expected_doc_id"],
          "ranks": ranks[index - 1], "result": result, "judge": judge})
    judge_means = {dim: mean(row[dim]["score"] for row in judge_rows) for dim in JUDGE_DIMS}
    oos_runs = [{**item, "result": assistant.answer(item["question"]),
                 "top_dense_similarity": stack.top_dense_similarity(item["question"])} for item in oos]

    input_rows, input_stats, input_errors = calculate_input_guard()
    harmful_rows = harmful_content_rows()
    output_rows = calculate_output_guard()
    ticket = evaluate_ticket_prompts(ROOT)
    (reports / "partD_ticket_classification.json").write_text(json.dumps(ticket, indent=2, ensure_ascii=False), encoding="utf-8")
    index_info["embedding_validation"] = {
      "documents": document_check,
      "golden_query": provider.validate(provider.encode([golden[0]["question"]]), expected_rows=1, label="golden query"),
      "oos_query": provider.validate(provider.encode([oos[0]["question"]]), expected_rows=1, label="OOS query"),
    }
    query = "How do I get a refund for an order cancelled before acceptance?"
    vector = provider.encode([query])
    filtered = stack.collection.query(query_embeddings=vector.tolist(), n_results=3,
      where={"category": "RF"}, include=["documents", "metadatas", "distances"])
    index_info["metadata_filtered_query"] = {"results": [
      {"doc_id": doc_id, "category": filtered["metadatas"][0][i]["category"],
       "distance": float(filtered["distances"][0][i]),
       "similarity_1_minus_distance": 1.0 - float(filtered["distances"][0][i]),
       "indexed_text": filtered["documents"][0][i]}
      for i, doc_id in enumerate(filtered["ids"][0])]
    }
    review_path = ROOT / "data" / "partD_human_review.json"
    human_review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else None
    human_comparison = None
    if human_review:
        scores = human_review.get("scores", [])
        if len(scores) != 8 or len({int(row["golden_index"]) for row in scores}) != 8:
            raise ValueError("Human review must contain exactly eight unique golden rows")
        reviewed = []
        for review in scores:
            idx, value = int(review["golden_index"]), int(review["score"])
            if not 1 <= idx <= 16 or not 1 <= value <= 5:
                raise ValueError("Human review indices must be 1-16 and scores 1-5")
            judge_score = golden_runs[idx - 1]["judge"]["accuracy"]["score"]
            reviewed.append({"golden_index": idx, "human_score": value, "judge_score": judge_score,
              "absolute_difference": abs(value - judge_score), "reason": review["reason"]})
        human_comparison = {"rows": reviewed, "mad": mean(r["absolute_difference"] for r in reviewed),
          "within_one_point_share": sum(r["absolute_difference"] <= 1 for r in reviewed) / 8}

    report = build_report(ticket, stack, docs, ranks, metrics, best_method, threshold_rows, selected_threshold,
      oos, golden_runs, oos_runs, judge_means, human_review, human_comparison, input_rows, input_stats,
      input_errors, harmful_rows, output_rows, index_info, failures)
    judge_payload = [{"index": row["index"], "question": row["question"], "expected_doc_id": row["expected_doc_id"], "judge": row["judge"]} for row in golden_runs]
    (reports / "partD_judge_results.json").write_text(json.dumps(judge_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    evaluation_payload = {
      "retrieval_metrics": metrics, "rank_table": ranks, "best_retriever": best_method,
      "threshold_sweep": threshold_rows, "selected_threshold": selected_threshold,
      "golden_answers": [{k: v for k, v in row.items() if k != "judge"} | {"judge": row["judge"]} for row in golden_runs],
      "oos_answers": oos_runs, "input_guard_metrics": input_stats,
      "input_guard_cases": input_rows, "harmful_content_cases": harmful_rows,
      "output_guard_cases": output_rows, "human_comparison": human_comparison,
    }
    (reports / "partD_evaluation_results.json").write_text(json.dumps(evaluation_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = reports / "partD_support_assistant.md"
    report_path.write_text(report, encoding="utf-8")
    summary = {"ticket_sample_size": ticket["sample_size"],
      "ticket_metrics": {name: {k: v for k, v in item.items() if k not in {"predictions", "confusion_matrix"}}
        for name, item in ticket["methods"].items()},
      "embedding_backend": provider.name, "embedding_dimension": provider.dimension,
      "collection_count": stack.collection.count(), "retrieval_metrics": metrics,
      "best_retriever": best_method, "threshold_sweep": threshold_rows,
      "selected_threshold": selected_threshold, "input_guard_metrics": input_stats,
      "output_guard_cases": len(output_rows), "harmful_content_cases": len(harmful_rows),
      "judge_means": judge_means, "human_comparison": human_comparison, "report": str(report_path)}
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
