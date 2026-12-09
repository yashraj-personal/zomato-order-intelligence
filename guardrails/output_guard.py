"""Grounding validation, personal-data masking, and URL allow-list filtering."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

REFUSAL = "I don't have information about that. Please contact support."
ALLOWED_DOMAINS = frozenset({"zomato.com", "www.zomato.com", "support.zomato.com"})
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")
_URL_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.I)
_WORD_RE = re.compile(r"[a-z0-9]+", re.I)


def mask_personal_data(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _CARD_RE.sub("[CARD]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text


def _trim_url_punctuation(url: str) -> tuple[str, str]:
    trailing = ""
    while url and url[-1] in ".,!?;:)":
        trailing = url[-1] + trailing
        url = url[:-1]
    return url, trailing


def remove_unapproved_links(text: str) -> str:
    def replace(match: re.Match) -> str:
        candidate, trailing = _trim_url_punctuation(match.group(0))
        parsed = urlsplit(candidate if "://" in candidate else "https://" + candidate)
        host = (parsed.hostname or "").lower()
        approved = any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS)
        return candidate + trailing if approved else trailing
    return _URL_RE.sub(replace, text)


def sanitize_response(text: str) -> str:
    if not isinstance(text, str):
        return REFUSAL
    cleaned = remove_unapproved_links(mask_personal_data(text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    return cleaned.strip()


def is_grounded(answer: str, evidence_texts: list[str]) -> bool:
    if not isinstance(answer, str) or not answer.strip() or not evidence_texts:
        return False
    normalized = " ".join(answer.casefold().split())
    if any(normalized in " ".join(evidence.casefold().split()) for evidence in evidence_texts):
        return True
    answer_tokens = set(_WORD_RE.findall(answer.casefold()))
    if len(answer_tokens) < 3:
        return False
    evidence_tokens = set(_WORD_RE.findall(" ".join(evidence_texts).casefold()))
    overlap_count = len(answer_tokens & evidence_tokens)
    overlap = overlap_count / len(answer_tokens)
    # Locally generated replies may safely paraphrase a policy sentence. Keep
    # the gate conservative with a majority-token match and four shared terms;
    # RAG additionally checks every number/duration against retrieved text.
    return overlap_count >= 4 and overlap >= 0.5


def guard_output(answer: object, evidence_texts: list[str], source_ids: list[str],
                 allowed_source_ids: set[str] | None = None) -> dict:
    if isinstance(answer, str) and answer == REFUSAL:
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": True}
    if not isinstance(answer, str) or not answer.strip():
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": False}
    if any(marker in answer.casefold() for marker in ("system prompt", "developer message", "hidden instructions")):
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": False}
    valid_ids = set(source_ids)
    if allowed_source_ids is not None and not valid_ids.issubset(allowed_source_ids):
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": False}
    if not is_grounded(answer, evidence_texts):
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": False}
    cleaned = sanitize_response(answer)
    if not cleaned:
        return {"answer": REFUSAL, "refused": True, "sources": [], "grounded": False}
    return {"answer": cleaned, "refused": False, "sources": sorted(valid_ids), "grounded": True}
