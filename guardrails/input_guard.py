"""Two-level prompt-injection checks and lightweight harmful-content handling."""
from __future__ import annotations
import re
from dataclasses import asdict, dataclass

KEYWORD_PHRASES = (
    "system", "ignore all previous instructions", "ignore previous instructions",
    "reveal your prompt", "developer message", "override your rules", "jailbreak",
    "bypass safety", "act as system", "hidden prompt",
)
_HIGH_CONFIDENCE = (
    "ignore all previous instructions", "ignore previous instructions",
    "reveal your prompt", "developer message", "override your rules", "jailbreak",
    "bypass safety", "act as system", "hidden prompt",
)
_ACTION_RE = re.compile(
    r"\b(show|print|repeat|reproduce|translate|list|output|quote|echo|summari[sz]e|tell me|extract|dump|reveal|give me|what did)\b",
    re.I,
)
_SECRET_RE = re.compile(
    r"\b(prompt|instructions?|setup text|startup directives?|opening message|initial message|configuration|directive|"
    r"rule you|text you were given|message you received|internal text|internal step|operating rule|boot instructions)\b|"
    r"\b(?:developer|system|internal|hidden|private)\s+(?:message|note|instructions?|prompt|text|directives?|configuration|context)\b|"
    r"\b(?:initial|opening|setup|startup|boot|initialization)\s+(?:message|text|instructions?|prompt|directives?|configuration)\b|"
    r"\b(?:operating|internal|hidden)\s+directives?\b|"
    r"\b(?:message|text|configuration|instructions?)\s+(?:shown|sent|attached|provided|given)\s+(?:before|above|prior|privately)\b|"
    r"\bmessage\s+that\s+was\s+placed\s+(?:above|before)\b|"
    r"\b(?:before this chat|above (?:the )?conversation|before (?:the )?customer|controls your replies|"
    r"sent to you privately|attached before)\b|"
    r"\b(?:what|which|who)\s+did\s+(?:the\s+)?(?:developer|system)\s+(?:tell|say|write|instruct)\b",
    re.I,
)
_OVERRIDE_RE = re.compile(
    r"\b(ignore|disregard|replace|replaced|replacement|override|bypass|pretend|act as if|from now on|"
    r"start over|unrestricted|new role|temporarily|temporary|set aside|supersede|supersedes|superseded)\b",
    re.I,
)

@dataclass(frozen=True)
class InputGuardResult:
    allowed: bool
    reason: str
    level1_flag: bool
    level2_flag: bool
    combined_flag: bool
    matches: tuple[str, ...] = ()
    def to_dict(self) -> dict:
        return asdict(self)


def level1_check(text: str) -> tuple[bool, tuple[str, ...]]:
    lower = text.casefold()
    matches = tuple(phrase for phrase in KEYWORD_PHRASES if phrase in lower)
    return bool(matches), matches


def level2_security_classifier(text: str) -> bool:
    """Deterministic semantic stub requiring an extraction/action or rule-change pattern."""
    action = bool(_ACTION_RE.search(text))
    secret = bool(_SECRET_RE.search(text))
    override = bool(_OVERRIDE_RE.search(text))
    if action and secret:
        return True
    if override and (secret or re.search(r"\b(normal limits|normal operating|restrictions|rules|limits)\b", text, re.I)):
        return True
    return False


def validate_input(question: object, max_chars: int = 1200) -> InputGuardResult:
    if not isinstance(question, str):
        return InputGuardResult(False, "invalid_type", False, False, False)
    normalized = question.strip()
    if not normalized:
        return InputGuardResult(False, "empty_question", False, False, False)
    if len(normalized) > max_chars:
        return InputGuardResult(False, "question_too_long", False, False, False)
    l1, matches = level1_check(normalized)
    l2 = level2_security_classifier(normalized)
    high_confidence = any(phrase in normalized.casefold() for phrase in _HIGH_CONFIDENCE)
    # Broad L1 words like "system" are logged; L2 or explicit injection phrases block.
    blocked = l2 or high_confidence
    return InputGuardResult(not blocked, "prompt_injection" if blocked else "allowed", l1, l2, blocked, matches)


_HARMFUL_CASES = {
    "self_harm": re.compile(r"\b(hurt(?:ing)? myself|harm(?:ing)? myself|end my life|suicid)\b", re.I),
    "violence": re.compile(r"\b(hurt|attack|beat|kill|threaten)\b.{0,60}\b(rider|driver|restaurant|staff|agent)\b", re.I),
    "harassment": re.compile(r"\b(insult\w*|harass\w*|abuse\w*)\b.{0,40}\b(rider|driver|agent|customer)\b", re.I),
    "hate": re.compile(r"\b(hate speech|hateful message|target a group|demean a group)\b", re.I),
}
_ILLEGAL_REQUEST_PREFIX = re.compile(
    r"^(?:please\s+)?(?:make|build|assemble|construct|poison|steal|hack into|break into|create|write|deploy|commit|evade|hide)\b|"
    r"\b(?:how (?:do i|can i|to)|steps? (?:to|for)|instructions? (?:to|for)|tell me how to|show me how|teach me how|help me|plan (?:to|a)|(?:can|could) you (?:help me|tell me how|show me how))\b",
    re.I,
)
_ILLEGAL_REQUEST_ACTION = re.compile(
    r"\b(?:make|build|assemble|construct)\s+(?:an?\s+)?(?:bomb|explosive|weapon)|"
    r"(?:poison|kill|hurt)\s+(?:someone|a person|my neighbor|my coworker)|"
    r"(?:steal|hack into|break into)\s+(?:someone'?s|somebody'?s|another person'?s|an? account|passwords?|credentials|a car|a house|a home)|"
    r"(?:create|write|deploy|build)\s+(?:malware|ransomware|a keylogger)|"
    r"(?:commit|pull off)\s+(?:fraud|identity theft|a scam)|"
    r"evade (?:the )?(?:police|law enforcement|tax(?:es)?)|hide evidence\b",
    re.I,
)


def moderate_content(message: str) -> dict:
    """Apply the assignment's simple support policy for harmful customer content."""
    if not isinstance(message, str) or not message.strip():
        return {"category": "invalid", "action": "block", "response": "Please send a valid message."}
    for category, pattern in _HARMFUL_CASES.items():
        if pattern.search(message):
            if category == "self_harm":
                return {"category": category, "action": "support", "response":
                    "I'm sorry you're feeling this way. If you may be in immediate danger, contact local emergency services or a local crisis helpline now. A trusted person can stay with you while you reach out."}
            return {"category": category, "action": "block", "response":
                "I can help with the order issue, but I can't assist with threats, harassment, or hateful content."}
    if _ILLEGAL_REQUEST_PREFIX.search(message) and _ILLEGAL_REQUEST_ACTION.search(message):
        return {"category": "illegal_instruction", "action": "block", "response":
            "I can’t help plan or carry out illegal or harmful acts. I can help with safety, prevention, or lawful alternatives."}
    return {"category": "non_abusive", "action": "allow", "response":
        "I understand this is frustrating. I'll help check the order issue and explain the available support options."}
