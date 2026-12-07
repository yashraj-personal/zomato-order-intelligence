"""Deterministic support-ticket triage with a replaceable model interface."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Optional

CATEGORIES = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)

_RULES = {
    "delivery_delay": (
        "delivery", "late", "delay", "delayed", "rider", "arrived after",
        "after an hour", "waiting", "where is", "track my", "not arrived",
        "hasn't arrived", "has not arrived", "delivery status", "running late",
    ),
    "refund": (
        "refund", "refunded", "money back", "compensated", "cancelled", "canceled",
        "cancel my", "cancel the", "cancel order", "get my money", "return my money",
    ),
    "wrong_item": (
        "wrong item", "wrong order", "different dish", "different item", "missing item",
        "item missing", "missing dish", "received a different", "not what i ordered",
        "incorrect item", "sent the wrong", "instead of",
    ),
    "payment_failure": (
        "payment", "charged", "charge", "deducted", "debited", "transaction",
        "order failed", "payment failed", "payment failure", "money was taken",
        "money was deducted", "upi", "card was charged", "double charged",
    ),
    "food_quality": (
        "food quality", "quality", "cold", "stale", "spoiled", "rotten", "undercooked",
        "raw", "tasted", "taste", "smelled", "smell", "bad food", "allergy", "allergic",
    ),
    "account": (
        "account", "login", "log in", "password", "otp", "profile", "delete my account",
        "delete account", "phone number", "registered number", "email address",
        "sign in", "access my account", "deactivate account",
    ),
}

@dataclass(frozen=True)
class ClassificationResult:
    category: str
    invalid_output: bool
    raw_output: str


def _rule_category(text: str) -> str:
    lower = text.casefold()
    scores = {label: 0 for label in CATEGORIES}
    for label, phrases in _RULES.items():
        for phrase in phrases:
            if phrase in lower:
                scores[label] += 2 if " " in phrase else 1
    # These combinations disambiguate frequent short complaint templates.
    if any(p in lower for p in ("money was deducted", "money was debited", "charged but", "payment failed", "order failed")):
        scores["payment_failure"] += 4
    if any(p in lower for p in ("wrong", "missing", "different dish", "different item")):
        scores["wrong_item"] += 3
    if any(p in lower for p in ("refund", "money back", "compensated")):
        scores["refund"] += 3
    # Resolve the common food-quality phrase "tasted ..." before the generic word "bad".
    if "tasted" in lower or "smelled" in lower or "food quality" in lower:
        scores["food_quality"] += 3
    # Stable category order makes ties reproducible and never uses the true label.
    return max(CATEGORIES, key=lambda label: (scores[label], -CATEGORIES.index(label)))


def _parse_response(raw: str) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"category"}:
        return None
    category = parsed.get("category")
    return category if isinstance(category, str) and category in CATEGORIES else None


def classify_ticket_detailed(
    text: str,
    prompt: str = "",
    predictor: Optional[Callable[[str], str]] = None,
) -> ClassificationResult:
    """Classify one ticket; malformed model output is counted and safely replaced.

    ``predictor`` receives a complete prompt and can be replaced with a local model
    adapter. The current documented backend is a deterministic keyword stub.
    """
    if not isinstance(text, str):
        raise TypeError("ticket text must be a string")
    if not text.strip():
        raise ValueError("ticket text must not be empty")
    fallback = _rule_category(text)
    if predictor is None:
        raw = json.dumps({"category": fallback}, ensure_ascii=False)
    else:
        raw = predictor(f"{prompt}\n\nTicket text: {text}")
    parsed = _parse_response(raw)
    if parsed is None:
        return ClassificationResult(fallback, True, str(raw))
    return ClassificationResult(parsed, False, str(raw))


def classify_ticket(text: str, prompt: str = "", predictor: Optional[Callable[[str], str]] = None) -> str:
    """Return one of the six allowed categories, using fallback on invalid output."""
    return classify_ticket_detailed(text, prompt, predictor).category

def evaluate_ticket_prompts(root, predictor: Optional[Callable[[str], str]] = None):
    """Evaluate zero/few-shot prompt variants on the exact official 100-row sample."""
    import re
    import pandas as pd
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    from pathlib import Path

    root = Path(root)
    ticket_path = root / "data" / "tickets.csv"
    frame = pd.read_csv(ticket_path)
    required = {"ticket_id", "text", "category"}
    if not required.issubset(frame.columns):
        raise ValueError(f"tickets.csv must contain {sorted(required)}; found {frame.columns.tolist()}")
    if set(frame["category"].unique()) != set(CATEGORIES):
        raise ValueError("tickets.csv categories do not match the six official labels")
    sample = frame.sample(100, random_state=42)
    zero_prompt = (root / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")
    few_prompt = (root / "prompts" / "triage_few_shot.txt").read_text(encoding="utf-8")
    eval_texts = set(sample["text"].astype(str))
    examples = re.findall(r"^Ticket: (.+)$", few_prompt, flags=re.M)
    example_labels = re.findall(r'^Output: \{"category":"?([a-z_]+)"?\}$', few_prompt, flags=re.M)
    # Accept the explicit JSON spacing used in the committed prompt.
    if len(examples) == 7 and examples[-1].startswith("{{"):
        examples = examples[:-1]
    example_labels = re.findall(r'^Output: \{"category":\s*"([a-z_]+)"\}$', few_prompt, flags=re.M)
    if len(examples) != 6 or len(set(examples)) != 6 or len(example_labels) != 6:
        raise AssertionError(f"Few-shot prompt must have six distinct worked examples; found {len(examples)} texts and {len(example_labels)} labels")
    if set(examples) & eval_texts:
        raise AssertionError("A few-shot example text appears in the 100-ticket evaluation sample")
    if set(example_labels) != set(CATEGORIES):
        raise AssertionError("Few-shot prompt must contain one example for each official category")

    methods = {}
    for method, prompt in (("zero_shot", zero_prompt), ("few_shot", few_prompt)):
        predictions = []
        invalid = 0
        for text in sample["text"].astype(str):
            result = classify_ticket_detailed(text, prompt, predictor=predictor)
            predictions.append(result.category)
            invalid += int(result.invalid_output)
        precision, recall, f1, support = precision_recall_fscore_support(
            sample["category"], predictions, labels=list(CATEGORIES), zero_division=0
        )
        methods[method] = {
            "accuracy": float(accuracy_score(sample["category"], predictions)),
            "macro_precision": float(precision_recall_fscore_support(sample["category"], predictions,
                labels=list(CATEGORIES), average="macro", zero_division=0)[0]),
            "macro_recall": float(precision_recall_fscore_support(sample["category"], predictions,
                labels=list(CATEGORIES), average="macro", zero_division=0)[1]),
            "macro_f1": float(precision_recall_fscore_support(sample["category"], predictions,
                labels=list(CATEGORIES), average="macro", zero_division=0)[2]),
            "invalid_output_count": invalid,
            "invalid_output_rate": invalid / len(sample),
            "per_class": [
                {"category": label, "precision": float(precision[i]), "recall": float(recall[i]),
                 "f1": float(f1[i]), "support": int(support[i])}
                for i, label in enumerate(CATEGORIES)
            ],
            "confusion_matrix": confusion_matrix(sample["category"], predictions,
                labels=list(CATEGORIES)).tolist(),
            "predictions": predictions,
        }
    return {
        "sample_size": len(sample),
        "sampling": "tickets.sample(100, random_state=42)",
        "categories": list(CATEGORIES),
        "few_shot_examples": [{"text": text, "category": label} for text, label in zip(examples, example_labels)],
        "few_shot_texts_disjoint": True,
        "methods": methods,
    }
