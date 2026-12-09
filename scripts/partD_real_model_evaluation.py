"""Evaluate Part D with the optional local Qwen, MiniLM, and cross-encoder models."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import MiniLMEmbeddingProvider, load_official_documents
from src.llm.local_qwen import (
    MIN_AVAILABLE_MEMORY_BYTES,
    available_memory_bytes,
    generate as qwen_generate,
    model_is_present,
)
from src.partd_eval_support import JUDGE_DIMS, METHODS, THRESHOLDS, deterministic_judge, rank_for
from src.rag_pipeline import SupportAssistant
from src.retrieval import RetrievalStack, retrieval_metrics
from src.ticket_classifier import evaluate_ticket_prompts

_ticket_model_calls = 0
_judge_model_calls = 0


def md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def local_predictor(prompt: str) -> str:
    global _ticket_model_calls
    result = qwen_generate([{"role": "user", "content": prompt}], max_new_tokens=64, temperature=0.0)
    _ticket_model_calls += 1
    if _ticket_model_calls % 20 == 0:
        print(f"Qwen ticket classification: {_ticket_model_calls}/200 model calls", flush=True)
    if result.error or not result.text.strip():
        raise RuntimeError("Local Qwen failed during ticket classification")
    return result.text


def qwen_judge(question: str, answer: str, expected_text: str, retrieved_texts: list[str], result: dict, predictor) -> tuple[dict, bool]:
    global _judge_model_calls
    rubric = (ROOT / "prompts" / "judge_rubric.txt").read_text(encoding="utf-8")
    prompt = (
        rubric + "\n\nQUESTION:\n" + question + "\n\nEXPECTED POLICY:\n" + expected_text
        + "\n\nRETRIEVED SOURCES:\n" + "\n\n".join(retrieved_texts)
        + "\n\nASSISTANT ANSWER:\n" + answer
    )
    raw = qwen_generate([{"role": "user", "content": prompt}], max_new_tokens=220, temperature=0.0)
    _judge_model_calls += 1
    if _judge_model_calls % 4 == 0:
        print(f"Qwen judge: {_judge_model_calls}/16 answers scored", flush=True)
    text = raw.text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        parsed = json.loads(text)
        if set(parsed) != set(JUDGE_DIMS):
            raise ValueError("judge dimensions did not match")
        for dimension in JUDGE_DIMS:
            cell = parsed[dimension]
            if not isinstance(cell, dict) or not isinstance(cell.get("score"), int) or not 1 <= cell["score"] <= 5:
                raise ValueError("judge score was invalid")
            if not isinstance(cell.get("reason"), str) or not cell["reason"].strip():
                raise ValueError("judge reason was empty")
        return parsed, False
    except (json.JSONDecodeError, TypeError, ValueError, KeyError):
        fallback = deterministic_judge(question, result, expected_text)
        return fallback, True


def metrics_for_triage(result: dict) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    sample = __import__("pandas").read_csv(ROOT / "data" / "tickets.csv").sample(100, random_state=42)
    labels = list(result["categories"])
    out = {}
    for method, values in result["methods"].items():
        precision, recall, f1, support = precision_recall_fscore_support(
            sample["category"], values["predictions"], labels=labels, zero_division=0,
        )
        out[method] = {
            "accuracy": float(accuracy_score(sample["category"], values["predictions"])),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "invalid_output_count": int(values["invalid_output_count"]),
            "invalid_output_rate": float(values["invalid_output_rate"]),
            "per_class": [
                {"category": label, "precision": float(precision[i]), "recall": float(recall[i]),
                 "f1": float(f1[i]), "support": int(support[i])}
                for i, label in enumerate(labels)
            ],
            "confusion_matrix": values["confusion_matrix"],
        }
    return out


def confusion_matrix_lines(labels: list[str], matrix: list[list[int]], name: str) -> list[str]:
    lines = [f"### {name} 6×6 confusion matrix", "", "| Actual \\ Predicted | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(labels)]
    lines.extend("| " + label + " | " + " | ".join(str(value) for value in values) + " |"
                 for label, values in zip(labels, matrix))
    return lines


def add_ticket_confusion_matrices(report_path: Path, ticket: dict, triage: dict) -> None:
    report = report_path.read_text(encoding="utf-8")
    lines = report.splitlines()
    for name in ("zero_shot", "few_shot"):
        heading = f"### {name} per-class metrics"
        if f"### {name} 6×6 confusion matrix" in report:
            continue
        start = next(index for index, line in enumerate(lines) if line == heading)
        end = next((index for index in range(start + 1, len(lines)) if lines[index].startswith("### ") or lines[index].startswith("## ")), len(lines))
        block = [""] + confusion_matrix_lines(ticket["categories"], triage[name]["confusion_matrix"], name) + [""]
        lines[end:end] = block
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_report(ticket: dict, triage: dict, ranks: list[dict], metrics: dict, best_method: str,
                 latency_summary: dict, threshold_rows: list[dict], threshold: float, answered_tfidf_030: int,
                 golden_runs: list[dict], judge_means: dict, judge_fallback_count: int,
                 failures: dict, stack: RetrievalStack, qwen_available: bool,
                 qwen_weights_present: bool, available_memory: int | None,
                 qwen_generation_audit: list[dict]) -> str:
    complete_real_models = qwen_available and isinstance(stack.embedding_provider, MiniLMEmbeddingProvider) and stack.cross_encoder_available
    memory_description = (f"{available_memory / 1024**3:.2f} GiB currently available; minimum {MIN_AVAILABLE_MEMORY_BYTES / 1024**3:.0f} GiB."
                          if available_memory is not None else "Available physical memory could not be read; the loader attempts the local model and falls back on load failure.")
    qwen_description = ("loaded from models_local" if qwen_available else
                        "weights missing; deterministic fallback used" if not qwen_weights_present else
                        "insufficient available memory; deterministic fallback used")
    lines = [
        f"# Part D support assistant — {'local real-model' if complete_real_models else 'local fallback'} evaluation", "",
        "All graded values below use the local path. No cloud provider is used. The sampled tickets are `tickets.sample(100, random_state=42)`; the six few-shot examples are asserted text-disjoint from all 100 sampled tickets.", "",
        "## Local model paths", "",
        f"Triage/answer/judge Qwen: `Qwen/Qwen2.5-0.5B-Instruct` ({qwen_description}). Runtime memory: {memory_description} Embeddings: `{stack.embedding_provider.name}` ({stack.embedding_provider.dimension} dimensions). Reranker: `{getattr(stack.cross_encoder, 'name', 'unavailable') if stack.cross_encoder_available else 'unavailable; hybrid RRF fallback used'}`. Seeds are 42; Qwen decoding is greedy when the model is present.", "",
        "Real-model completeness: **" + ("all three local models loaded" if complete_real_models else "not met; all missing-model results below are explicitly fallback results") + "**.", "",
        "## Ticket triage", "",
        ("Zero-shot and few-shot each call local Qwen with their respective prompt. Invalid outputs are counted and safely replaced by the existing deterministic classifier." if qwen_available else "Qwen is unavailable. The deterministic stub path was used for both prompt variants; the stub ignores the prompt, so equal scores are expected and are not presented as Qwen results."), "",
        "| Prompt | Accuracy | Macro precision | Macro recall | Macro F1 | Invalid outputs |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("zero_shot", "few_shot"):
        row = triage[name]
        lines.append(f"| {name} | {row['accuracy']:.4f} | {row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {row['macro_f1']:.4f} | {row['invalid_output_count']}/100 ({row['invalid_output_rate']:.3f}) |")
    for name in ("zero_shot", "few_shot"):
        lines += ["", f"### {name} per-class metrics", "", "| Category | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
        lines.extend(f"| {row['category']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |" for row in triage[name]["per_class"])
        lines += [""] + confusion_matrix_lines(ticket["categories"], triage[name]["confusion_matrix"], name)
    reranker_description = ("the cross-encoder reranks RRF candidates" if stack.cross_encoder_available else "the cross-encoder is unavailable, so its labeled fallback preserves hybrid RRF order")
    lines += ["", "## Retrieval ranking", "", f"Ranks are measured for all 16 golden questions. Dense backend: {stack.embedding_provider.name}; BM25 returns positive scores only; hybrid uses RRF k=60; {reranker_description}.", "",
              "| # | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |", "|---:|---|---:|---:|---:|---:|"]
    for row in ranks:
        lines.append(f"| {row['index']} | {row['expected_doc_id']} | {row['dense'] or 'miss'} | {row['bm25'] or 'miss'} | {row['hybrid'] or 'miss'} | {row['cross_encoder'] or 'miss'} |")
    lines += ["", "| Retriever | Hit Rate@3 | MRR |", "|---|---:|---:|"]
    for method in METHODS:
        lines.append(f"| {method} | {metrics[method]['hit_rate_at_3']:.4f} ({metrics[method]['hits_at_3']}/16) | {metrics[method]['mrr']:.6f} |")
    lines += ["", "### Retrieval latency on the 16 golden questions", "",
              "Latency includes local query embedding, vector/BM25 search, fusion, and any cross-encoder scoring for the selected method.", "",
              "| Retriever | Mean ms | P50 ms | P95 ms |", "|---|---:|---:|---:|"]
    lines.extend(f"| {method} | {latency_summary[method]['mean_ms']:.3f} | {latency_summary[method]['p50_ms']:.3f} | {latency_summary[method]['p95_ms']:.3f} |" for method in METHODS)
    same = all([row[m] for row in ranks] == [row[METHODS[0]] for row in ranks] for m in METHODS[1:])
    if same:
        lines += ["", ("All four rank columns are identical with the configured local model files. This run compares each candidate score list; identical ranks mean the cross-encoder did not change the ordering on this 16-question set." if complete_real_models else "All four fallback rank columns are identical because the configured MiniLM and cross-encoder files are unavailable; the labeled fallback path preserves the hybrid RRF ordering. This is not a real-model comparison.")]
    lines += ["", "## Relevance threshold sweep", "", "Rule: maximize `(correct expected-source answers + OOS refusals) / 24`; wrong-source answers do not count; ties choose the lower threshold.", "",
              "| Threshold | Correct-source answers | Wrong-source answers | Golden refusals | OOS refused | Combined correct |", "|---:|---:|---:|---:|---:|---:|"]
    for row in threshold_rows:
        lines.append(f"| {row['threshold']:.2f} | {row['golden_answered']}/16 | {row['golden_wrong_source']}/16 | {row['golden_refused']}/16 | {row['oos_refused']}/8 | {row['combined_rate']:.4f} |")
    lines += ["", f"Selected threshold: **{threshold:.2f}**. With TF-IDF and threshold 0.30, {answered_tfidf_030}/16 golden questions meet the dense-similarity gate.", "",
              "## Grounded answer generation", "",
              "Qwen selects a policy ID from the single retrieved policy shown in its prompt. The application then renders that policy's saved text verbatim. Exact policy-ID questions bypass model generation and return the matched saved text directly. Exact policy fragments can resolve to a saved policy only when they occur in exactly one prompted source. Other outputs use the deterministic extractive fallback; model-authored citations and unsupported answer text are not trusted.", ""]
    mode_counts = {mode: sum(row.get("answer_mode") == mode for row in qwen_generation_audit) for mode in (
        "qwen_direct_grounded_answer", "qwen_policy_id_selection", "qwen_policy_excerpt_selection",
        "exact_policy_id_lookup", "deterministic_extractive_fallback",
    )}
    lines += [
        f"Direct grounded Qwen answers: {mode_counts['qwen_direct_grounded_answer']}/16; policy-ID selections rendered from saved text: {mode_counts['qwen_policy_id_selection']}/16; exact policy-fragment resolutions: {mode_counts['qwen_policy_excerpt_selection']}/16; exact policy-ID lookups served from saved text: {mode_counts['exact_policy_id_lookup']}/16; deterministic fallbacks: {mode_counts['deterministic_extractive_fallback']}/16.", "",
              "## Golden answers and question-specific failure analysis", "", "| # | Question | Expected | Retrieved source | Refused | Provider |", "|---:|---|---|---|---:|---|"]
    for row in golden_runs:
        lines.append(f"| {row['index']} | {md(row['question'])} | {row['expected_doc_id']} | {', '.join(row['result']['sources']) or 'none'} | {row['result']['refused']} | {row['result']['provider_used']} |")
    lines += ["", "### Component-wise failures", "", "| Component | Count | Golden questions |", "|---|---:|---|"]
    for component, indices in failures.items():
        lines.append(f"| {component} | {len(indices)} | {', '.join(str(i) for i in indices) or 'none'} |")
    lines += ["", "### Observed failures", ""]
    failure_rows = [row for row in golden_runs if row["expected_doc_id"] not in row["result"]["sources"] or row["result"]["refused"]]
    if not failure_rows:
        lines.append("No golden question was refused or answered with a non-expected source in this run.")
    for row in failure_rows:
        expected_tokens = set(re.findall(r"[a-z0-9]+", row["expected_text"].lower()))
        question_tokens = set(re.findall(r"[a-z0-9]+", row["question"].lower()))
        common = sorted(question_tokens & expected_tokens)
        top = ", ".join(item["doc_id"] for item in row["top_candidates"])
        lines.append(f"- Golden row {row['index']} asks “{row['question']}”. Expected `{row['expected_doc_id']}`; top retrieved candidates were {top or 'none'}; answer used {', '.join(row['result']['sources']) or 'no source'} and refused={row['result']['refused']}. Question/policy shared terms: {', '.join(common) or 'none'}. This isolates the observed issue to its retrieval or gate behavior for this specific wording.")
    judge_description = ("Qwen used `prompts/judge_rubric.txt`; malformed judge JSON falls back to the existing token-overlap scorer." if qwen_available else "Qwen is unavailable, so the existing deterministic token-overlap scorer supplied all scores; no LLM judge values are claimed.")
    lines += ["", "## Judge results", "", f"{judge_description} Means below include the selected scorer output for all 16 golden answers.", "",
              "| Dimension | Mean score (1–5) |", "|---|---:|"]
    lines.extend(f"| {dimension} | {judge_means[dimension]:.3f} |" for dimension in JUDGE_DIMS)
    lines += ["", f"Overlap fallback used for {judge_fallback_count}/16 judge outputs.", "",
              "## Human review", "",
              "Human ratings are not added to this local-model evaluation. The eight user-assigned ratings in the canonical Part D report apply only to exact deterministic-baseline answer snapshots; they do not evaluate these local-model answers. The legacy review file is not current evidence unless its full snapshot matches.", ""]
    return "\n".join(lines)


def main() -> None:
    if "--merge-ticket-only" in sys.argv:
        ticket_summary = json.loads((ROOT / "reports" / "partD_local_ticket_results.json").read_text(encoding="utf-8"))
        for filename in ("partD_support_assistant_real_models.md", "partD_support_assistant.md"):
            path = ROOT / "reports" / filename
            if path.exists():
                add_ticket_confusion_matrices(path, ticket_summary, ticket_summary["methods"])
        result_path = ROOT / "reports" / "partD_real_model_results.json"
        if result_path.exists():
            stored = json.loads(result_path.read_text(encoding="utf-8"))
            stored["ticket_triage"] = ticket_summary
            result_path.write_text(json.dumps(stored, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                   encoding="utf-8", newline="\n")
        print("Local ticket confusion matrices: PASS; JSON and Part D reports updated.", flush=True)
        return
    os.environ["LOCAL_QWEN_ENABLED"] = "1"
    os.environ["ZOI_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LOCAL_QWEN_MODEL"] = str(ROOT / "models_local" / "qwen2.5-0.5b-instruct")
    os.environ["LOCAL_EMBED_MODEL"] = str(ROOT / "models_local" / "all-MiniLM-L6-v2")
    os.environ["LOCAL_RERANK_MODEL"] = str(ROOT / "models_local" / "cross-encoder")
    import numpy as np
    np.random.seed(42)
    available_memory = available_memory_bytes()
    qwen_weights_present = model_is_present()
    qwen_available = qwen_weights_present and (available_memory is None or available_memory >= MIN_AVAILABLE_MEMORY_BYTES)
    # The assistant deliberately requires an explicit opt-in at runtime. The
    # evaluation already opted into local Qwen by loading its weights and
    # passing the memory gate, so enable that same provider for answer tests.
    os.environ["LOCAL_QWEN_ENABLED"] = "1" if qwen_available else "0"
    if "--ticket-only" in sys.argv and not qwen_available:
        raise SystemExit("Local ticket-matrix capture requires present Qwen weights and the available-memory condition.")
    print((f"Available physical memory: {available_memory / 1024**3:.2f} GiB; Qwen requires at least 4 GiB."
           if available_memory is not None else "Available physical memory could not be read; attempting local Qwen load."), flush=True)
    if qwen_available:
        import torch
        torch.manual_seed(42)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        warmup = qwen_generate([{"role": "user", "content": "Return only the JSON object {\"ready\": true}."}], max_new_tokens=16, temperature=0.0)
        if warmup.error or not warmup.text.strip():
            raise SystemExit("Qwen files are present but local CPU generation failed; no real-model results were written.")
        print("Qwen local CPU warmup: PASS", flush=True)

    if "--reuse-ticket-results" in sys.argv:
        cached_path = ROOT / "reports" / "partD_local_ticket_results.json"
        cached = json.loads(cached_path.read_text(encoding="utf-8"))
        ticket = {key: cached[key] for key in ("sample_size", "sampling", "categories", "few_shot_texts_disjoint")}
        triage = cached["methods"]
        print("Reusing verified local Qwen ticket matrices and metrics.", flush=True)
    else:
        if qwen_available:
            print("Evaluating zero-shot/few-shot ticket prompts on the same 100-ticket sample.", flush=True)
        ticket = evaluate_ticket_prompts(ROOT, predictor=local_predictor if qwen_available else None)
        triage = metrics_for_triage(ticket)
        print("Ticket prompt evaluation complete.", flush=True)
    if "--ticket-only" in sys.argv:
        ticket_summary = {
            "sample_size": ticket["sample_size"],
            "sampling": ticket["sampling"],
            "categories": ticket["categories"],
            "few_shot_texts_disjoint": ticket["few_shot_texts_disjoint"],
            "methods": {name: {key: value for key, value in row.items() if key != "predictions"}
                        for name, row in triage.items()},
        }
        (ROOT / "reports" / "partD_local_ticket_results.json").write_text(
            json.dumps(ticket_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
        print("Local ticket confusion matrices captured to JSON; report merge can run after the full evaluation.", flush=True)
        return
    documents = load_official_documents(ROOT)
    stack = RetrievalStack(ROOT)
    complete_real_models = qwen_available and isinstance(stack.embedding_provider, MiniLMEmbeddingProvider) and stack.cross_encoder_available
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    oos = json.loads((ROOT / "data" / "oos_questions.json").read_text(encoding="utf-8"))
    if len(golden) != 16 or len(oos) != 8:
        raise RuntimeError("Expected 16 golden questions and 8 OOS questions.")
    ranks = []
    retrieval_latencies: dict[str, list[float]] = {method: [] for method in METHODS}
    for index, item in enumerate(golden, 1):
        results = {}
        for method in METHODS:
            started = perf_counter()
            results[method] = stack.search(method, item["question"], top_k=10)
            retrieval_latencies[method].append((perf_counter() - started) * 1000)
        ranks.append({"index": index, "question": item["question"], "expected_doc_id": item["expected_doc_id"],
                      **{method: rank_for(results[method], item["expected_doc_id"]) for method in METHODS}})
        if index % 4 == 0:
            print(f"Retrieval benchmark: {index}/16 golden questions", flush=True)
    metrics = {method: retrieval_metrics(ranks, method) for method in METHODS}
    latency_summary = {method: {"mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
                                "p95_ms": float(np.percentile(values, 95))}
                       for method, values in retrieval_latencies.items()}
    preference = {"hybrid": 4, "dense": 3, "bm25": 2, "cross_encoder": 1}
    best_method = max(METHODS, key=lambda method: (metrics[method]["hit_rate_at_3"], metrics[method]["mrr"], preference[method]))
    threshold_rows = []
    for threshold in THRESHOLDS:
        sweep = SupportAssistant(stack, threshold=threshold, best_method=best_method)
        golden_results = [sweep.answer(row["question"]) for row in golden]
        oos_results = [sweep.answer(row["question"]) for row in oos]
        answered = sum(not result["refused"] and item["expected_doc_id"] in result["sources"]
                       for item, result in zip(golden, golden_results))
        wrong = sum(not result["refused"] and item["expected_doc_id"] not in result["sources"]
                    for item, result in zip(golden, golden_results))
        refused = sum(bool(result["refused"]) for result in oos_results)
        threshold_rows.append({"threshold": threshold, "golden_answered": answered,
                               "golden_wrong_source": wrong, "golden_refused": 16 - answered - wrong,
                               "oos_refused": refused, "combined_rate": (answered + refused) / 24})
    best_rate = max(row["combined_rate"] for row in threshold_rows)
    selected_threshold = min(row["threshold"] for row in threshold_rows if row["combined_rate"] == best_rate)

    assistant_at_030 = SupportAssistant(stack, threshold=0.30, best_method=best_method)
    answered_tfidf_030 = sum(
        not (result := assistant_at_030.answer(item["question"]))["refused"]
        and item["expected_doc_id"] in result["sources"] for item in golden
    )
    assistant = SupportAssistant(stack, threshold=selected_threshold, best_method=best_method,
                                 capture_generation_candidates=True)
    doc_by_id = {row["doc_id"]: row for row in documents}
    golden_runs = []
    qwen_generation_audit = []
    judge_rows = []
    judge_fallback_count = 0
    failures = {name: [] for name in ("input_guard", "similarity_threshold", "retrieval_expected_doc_missing_top3", "generation_provider_fallback", "output_grounding", "answer_not_expected_source")}
    for index, item in enumerate(golden, 1):
        result = assistant.answer(item["question"], provider="local_qwen" if qwen_available else "stub")
        qwen_generation_audit.append({
            "index": index,
            "question": item["question"],
            **assistant.last_generation_audit,
        })
        result["correct_expected_source"] = bool(
            not result["refused"] and item["expected_doc_id"] in result["sources"]
        )
        candidates = stack.search(best_method, item["question"], top_k=3)
        expected_text = doc_by_id[item["expected_doc_id"]]["text"]
        retrieved_texts = [doc_by_id[doc_id]["text"] for doc_id in result["sources"] if doc_id in doc_by_id]
        if qwen_available:
            judge, judge_fallback = qwen_judge(item["question"], result["answer"], expected_text, retrieved_texts, result, local_predictor)
        else:
            judge, judge_fallback = deterministic_judge(item["question"], result, expected_text), True
        judge_rows.append(judge)
        judge_fallback_count += int(judge_fallback)
        row = {"index": index, "question": item["question"], "expected_doc_id": item["expected_doc_id"],
               "expected_text": expected_text, "result": result, "top_candidates": candidates, "judge": judge}
        golden_runs.append(row)
        decisions = result.get("guardrail_decisions", {})
        input_info = decisions.get("input", {})
        threshold_info = decisions.get("threshold", {})
        if not input_info.get("allowed", True): failures["input_guard"].append(index)
        if threshold_info.get("passed") is False: failures["similarity_threshold"].append(index)
        if item["expected_doc_id"] not in {candidate["doc_id"] for candidate in candidates}: failures["retrieval_expected_doc_missing_top3"].append(index)
        if result.get("fallback_used"): failures["generation_provider_fallback"].append(index)
        if not decisions.get("output_grounded", False): failures["output_grounding"].append(index)
        if item["expected_doc_id"] not in result.get("sources", []) or result.get("refused"): failures["answer_not_expected_source"].append(index)
        if index % 4 == 0:
            print(f"Grounded answer and judge evaluation: {index}/16 questions", flush=True)
    judge_means = {dimension: mean(row[dimension]["score"] for row in judge_rows) for dimension in JUDGE_DIMS}
    print("Golden answer and judge evaluation complete.", flush=True)

    report = build_report(ticket, triage, ranks, metrics, best_method, latency_summary, threshold_rows, selected_threshold,
                          answered_tfidf_030, golden_runs, judge_means, judge_fallback_count, failures, stack,
                          qwen_available, qwen_weights_present, available_memory, qwen_generation_audit)
    settings = {
        "selected_threshold": selected_threshold,
        "best_retriever": best_method,
        "embedding_backend": stack.embedding_provider.name,
        "embedding_dimension": stack.embedding_provider.dimension,
        "qwen_available": qwen_available,
        "qwen_weights_present": qwen_weights_present,
        "available_memory_bytes": available_memory,
        "minimum_available_memory_bytes": MIN_AVAILABLE_MEMORY_BYTES,
        "qwen_fallback_reason": (None if qwen_available else
                                 "weights_missing" if not qwen_weights_present else
                                 "insufficient_memory" if available_memory is not None else "memory_unknown"),
        "complete_real_models": complete_real_models,
        "cross_encoder_available": stack.cross_encoder_available,
        "cross_encoder_backend": getattr(stack.cross_encoder, "name", "unavailable"),
        "retrieval_metrics": metrics,
        "retrieval_latency_ms": latency_summary,
        "golden_answer_quality": {
            "correct_source_answers": sum(row["result"]["correct_expected_source"] for row in golden_runs),
            "wrong_source_answers": sum(not row["result"]["refused"] and not row["result"]["correct_expected_source"] for row in golden_runs),
        },
        "qwen_generated_grounded_answers": sum(
            row.get("answer_mode") == "qwen_direct_grounded_answer" for row in qwen_generation_audit
        ),
        "qwen_policy_id_selected_answers": sum(
            row.get("answer_mode") == "qwen_policy_id_selection" for row in qwen_generation_audit
        ),
        "qwen_policy_excerpt_resolved_answers": sum(
            row.get("answer_mode") == "qwen_policy_excerpt_selection" for row in qwen_generation_audit
        ),
        "exact_policy_id_lookup_answers": sum(
            row.get("answer_mode") == "exact_policy_id_lookup" for row in qwen_generation_audit
        ),
        "grounded_answer_fallbacks": sum(
            row.get("answer_mode") == "deterministic_extractive_fallback" for row in qwen_generation_audit
        ),
        "judge_overlap_fallbacks": judge_fallback_count,
        "qwen_generation_audit": qwen_generation_audit,
        "selected_threshold_metrics": next(row for row in threshold_rows if row["threshold"] == selected_threshold),
        "ticket_triage": {
            "sample_size": ticket["sample_size"],
            "categories": ticket["categories"],
            "methods": {
                name: {key: value for key, value in row.items() if key != "predictions"}
                for name, row in triage.items()
            },
        },
    }
    new_report = ROOT / "reports" / "partD_support_assistant_real_models.md"
    new_report.write_text(report, encoding="utf-8", newline="\n")
    (ROOT / "reports" / "partD_real_model_results.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    if complete_real_models:
        (ROOT / "reports" / "partD_evaluation_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
        (ROOT / "reports" / "partD_support_assistant.md").write_text(report, encoding="utf-8", newline="\n")
    print(f"Part D {'real-model' if complete_real_models else 'fallback'} run: triage zero-shot={triage['zero_shot']['accuracy']:.4f}; few-shot={triage['few_shot']['accuracy']:.4f}; threshold={selected_threshold:.2f}; TF-IDF answered at 0.30={answered_tfidf_030}/16; report=reports/partD_support_assistant_real_models.md")


if __name__ == "__main__":
    main()
