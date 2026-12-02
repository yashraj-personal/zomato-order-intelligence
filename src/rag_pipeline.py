"""Grounded, threshold-gated support answering with the documented answer stub."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from guardrails.input_guard import validate_input
from guardrails.output_guard import REFUSAL, guard_output
from src.retrieval import RetrievalStack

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

    def answer(self, question: object) -> dict:
        guard = validate_input(question)
        if not guard.allowed:
            return {"answer": REFUSAL, "refused": True, "sources": [],
                    "guardrail_decisions": {"input": guard.to_dict(), "threshold": None, "output_grounded": True}}
        similarity = self.stack.top_dense_similarity(question)
        if similarity < self.threshold:
            return {"answer": REFUSAL, "refused": True, "sources": [],
                    "guardrail_decisions": {"input": guard.to_dict(), "threshold": {
                        "score": similarity, "minimum": self.threshold, "passed": False}, "output_grounded": True}}
        ranked = self.stack.search(self.best_method, question, top_k=3)
        if not ranked:
            return {"answer": REFUSAL, "refused": True, "sources": [],
                    "guardrail_decisions": {"input": guard.to_dict(), "threshold": {
                        "score": similarity, "minimum": self.threshold, "passed": True}, "output_grounded": False}}
        prompt = self.build_prompt(question, ranked)
        answer_text = self._generate_from_stub(prompt, ranked[0])
        evidence = [row["text"] for row in ranked]
        source_ids = [ranked[0]["doc_id"]]
        output = guard_output(answer_text, evidence, source_ids,
                              allowed_source_ids=set(self.stack.doc_by_id))
        return {"answer": output["answer"], "refused": output["refused"],
                "sources": output["sources"], "guardrail_decisions": {
                    "input": guard.to_dict(), "threshold": {
                        "score": similarity, "minimum": self.threshold, "passed": True},
                    "output_grounded": output["grounded"]}}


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