"""Grounded, threshold-gated support answering with the documented answer stub."""
from __future__ import annotations

import json
import re
from pathlib import Path
import time
from typing import Optional, Sequence

from guardrails.input_guard import validate_input
from guardrails.output_guard import REFUSAL, guard_output
from src.retrieval import RetrievalStack
from src.llm import generate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = 0.35


class SupportAssistant:
    def __init__(self, stack: RetrievalStack, threshold: float = DEFAULT_THRESHOLD,
                 best_method: str = "hybrid"):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.stack = stack
        self.threshold = threshold
        self.best_method = best_method
        self.prompt_path = self.stack.root / "prompts" / "rag_answer.txt"
        if not self.prompt_path.is_file():
            raise FileNotFoundError(f"RAG prompt file not found: {self.prompt_path}")
        self.prompt_template = self.prompt_path.read_text(encoding="utf-8")
        if "{{context}}" not in self.prompt_template or "{{question}}" not in self.prompt_template:
            raise ValueError("RAG prompt must contain {{context}} and {{question}} placeholders")
        self.model_prompt_path = self.stack.root / "prompts" / "rag_answer_v2.txt"
        self.model_prompt_template = self.model_prompt_path.read_text(encoding="utf-8") if self.model_prompt_path.is_file() else self.prompt_template

    @staticmethod
    def _grounded_numbers(answer: str, evidence_texts: Sequence[str]) -> bool:
        """Reject numeric, currency, percentage, or duration spans absent from context."""
        clean = re.sub(r"\[ZPOL-[A-Z0-9-]+\]", "", answer)
        span_pattern = re.compile(
            r"(?<![A-Za-z0-9.])(?:INR\s*|₹\s*)?\d[\d,]*(?:\.\d+)?"
            r"(?:\s*(?:%|percent|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?))?",
            flags=re.I,
        )
        normalize = lambda value: re.sub(r"\s+", " ", value.replace(",", "").lower()).strip()
        answer_values = [normalize(value) for value in span_pattern.findall(clean)]
        normalized_context = normalize(" ".join(evidence_texts))
        return all(
            re.search(rf"(?<![A-Za-z0-9.]){re.escape(value)}(?![A-Za-z0-9]|\.\d)", normalized_context, flags=re.I)
            for value in answer_values
        )

    def _result(self, answer: str, refused: bool, sources: list[str], guard: dict,
                provider_used: str, model: str, fallback_used: bool, latency_ms: float) -> dict:
        return {"answer": answer, "refused": refused, "sources": sources,
                "guardrail_decisions": guard, "provider_used": provider_used,
                "model": model, "fallback_used": fallback_used,
                "latency_ms": max(0.0, float(latency_ms))}

    def build_prompt(self, question: str, ranked_documents: Sequence[dict]) -> str:
        """Fill the official RAG prompt with the retrieved indexed documents and question."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not ranked_documents:
            raise ValueError("at least one retrieved document is required to build a RAG prompt")
        context = "\n\n".join(document["indexed_text"] for document in ranked_documents)
        return self.prompt_template.replace("{{context}}", context).replace("{{question}}", question)

    @staticmethod
    def _generate_from_stub(prompt: str, top_document: dict) -> str:
        """Use the permitted deterministic generation path: top policy text verbatim."""
        if top_document["indexed_text"] not in prompt:
            raise RuntimeError("Retrieved policy context was not included in the RAG prompt")
        return top_document["text"]

    def answer(self, question: object, provider: str = "stub") -> dict:
        started = time.perf_counter()
        guard = validate_input(question)
        if not guard.allowed:
            return self._result(REFUSAL, True, [], {"input": guard.to_dict(), "threshold": None, "output_grounded": True},
                                "stub", "input-guard", provider != "stub", (time.perf_counter() - started) * 1000)
        similarity = self.stack.top_dense_similarity(question)
        if similarity < self.threshold:
            return self._result(REFUSAL, True, [], {"input": guard.to_dict(), "threshold": {
                "score": similarity, "minimum": self.threshold, "passed": False}, "output_grounded": True},
                "stub", "similarity-threshold-guard", provider != "stub", (time.perf_counter() - started) * 1000)
        method = "cross_encoder" if getattr(self.stack, "cross_encoder_available", False) else self.best_method
        ranked = self.stack.search(method, question, top_k=3)
        if not ranked:
            return self._result(REFUSAL, True, [], {"input": guard.to_dict(), "threshold": {
                "score": similarity, "minimum": self.threshold, "passed": True}, "output_grounded": False},
                "stub", "retrieval-unavailable", provider != "stub", (time.perf_counter() - started) * 1000)
        lexical_support = self.stack.supporting_term_overlap(question, ranked[0]["indexed_text"])
        # Prevent a one-word topical coincidence (for example, “rider” in an
        # unsupported question about tipping) from being treated as evidence.
        # A single distinctive match is accepted only when dense similarity is
        # at least 0.40; aliases in the query glossary count as canonical terms.
        if len(lexical_support) < 2 and not (len(lexical_support) == 1 and similarity >= 0.40):
            return self._result(REFUSAL, True, [], {"input": guard.to_dict(), "threshold": {
                "score": similarity, "minimum": self.threshold, "passed": True,
                "supporting_terms": sorted(lexical_support)}, "output_grounded": True},
                "stub", "insufficient-policy-evidence", provider != "stub", (time.perf_counter() - started) * 1000)
        is_stub_request = provider == "stub"
        template = self.prompt_template if is_stub_request else self.model_prompt_template
        context = "\n\n".join(document["indexed_text"] for document in ranked)
        prompt = template.replace("{{context}}", context).replace("{{question}}", question)
        if is_stub_request:
            generated_text = self._generate_from_stub(prompt, ranked[0])
            generation = generate([{"role": "system", "content": prompt}, {"role": "user", "content": question}],
                                 provider="stub", stub_text=generated_text)
        else:
            generation = generate(
                [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
                max_new_tokens=150, temperature=0.1, provider=provider, stub_text=ranked[0]["text"],
            )
        answer_text = generation.text.strip()
        evidence = [row["text"] for row in ranked]
        cited_ids = re.findall(r"\[(ZPOL-[A-Z0-9-]+)\]", answer_text)
        if is_stub_request or generation.provider == "stub":
            source_ids = [ranked[0]["doc_id"]]
        else:
            source_ids = [doc_id for doc_id in cited_ids if doc_id in {row["doc_id"] for row in ranked}]
            citation_at_end = bool(re.search(r"\[(ZPOL-[A-Z0-9-]+)\]\s*$", answer_text))
            if not source_ids or not citation_at_end or not self._grounded_numbers(answer_text, evidence):
                answer_text = ranked[0]["text"] + f" [{ranked[0]['doc_id']}]"
                source_ids = [ranked[0]["doc_id"]]
                generation = type(generation)(answer_text, "stub", "deterministic-extractive-stub", generation.latency_ms, "grounding_rejected")
        output = guard_output(answer_text, evidence, source_ids,
                              allowed_source_ids=set(self.stack.doc_by_id))
        return self._result(output["answer"], output["refused"], output["sources"], {
                    "input": guard.to_dict(), "threshold": {
                        "score": similarity, "minimum": self.threshold, "passed": True,
                        "supporting_terms": sorted(lexical_support)},
                    "output_grounded": output["grounded"]}, generation.provider,
                    generation.model, provider != "stub" and generation.provider != provider,
                    max(generation.latency_ms, (time.perf_counter() - started) * 1000))


_DEFAULT_ASSISTANT: Optional[SupportAssistant] = None


def configure_default_assistant(assistant: SupportAssistant) -> None:
    global _DEFAULT_ASSISTANT
    _DEFAULT_ASSISTANT = assistant


def answer(question: str) -> dict:
    """Convenience entry point; load persisted index and measured settings lazily."""
    global _DEFAULT_ASSISTANT
    if _DEFAULT_ASSISTANT is None:
        settings_path = ROOT / "reports" / "partD_evaluation_settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
        _DEFAULT_ASSISTANT = SupportAssistant(
            RetrievalStack(ROOT),
            threshold=float(settings.get("selected_threshold", DEFAULT_THRESHOLD)),
            best_method=str(settings.get("best_retriever", "hybrid")),
        )
    return _DEFAULT_ASSISTANT.answer(question)
