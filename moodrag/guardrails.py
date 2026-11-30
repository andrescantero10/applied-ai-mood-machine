"""
Guardrails around the classifier.

Input side: refuse empty, contentless, or oversized text, and route posts that
mention self-harm to a human instead of giving them a casual mood label.
Output side: make sure whatever a generator returns is a valid label, a
confidence between 0 and 1, and only cites evidence that was actually retrieved.
"""

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from moodrag import LABELS

MAX_CHARS = 500
REVIEW_THRESHOLD = 0.45
UNKNOWN_EVIDENCE_PENALTY = 0.15

# Specific phrases only. "this homework is killing me" must NOT match.
CRISIS_PATTERNS = [
    r"\bkill(ing)? myself\b",
    r"\bend(ing)? my life\b",
    r"\bwant(ed)? to die\b",
    r"\bsuicid(e|al)\b",
    r"\bself[- ]?harm\b",
    r"\bhurt(ing)? myself\b",
    r"\bno reason to live\b",
]

CRISIS_MESSAGE = (
    "This post may describe thoughts of self-harm, so it was not given a mood label. "
    "A person should review it. If you or someone you know is struggling, in the US "
    "you can call or text 988 (Suicide & Crisis Lifeline)."
)


class InputRejected(ValueError):
    """Raised when text should not be classified at all."""


@dataclass
class InputCheck:
    text: str
    flags: List[str] = field(default_factory=list)
    safety_hold: bool = False


def check_input(text: Optional[str]) -> InputCheck:
    if text is None or not isinstance(text, str):
        raise InputRejected("Input must be a string.")
    cleaned = text.strip()
    if not cleaned:
        raise InputRejected("Input is empty.")
    if len(cleaned) > MAX_CHARS:
        raise InputRejected(f"Input is {len(cleaned)} characters; the limit is {MAX_CHARS}.")
    # Something has to be left once punctuation is gone: a letter, digit, or emoji.
    # Emoji live above U+2000, so they count as content even though they aren't alphanumeric.
    if not any(ch.isalnum() or ord(ch) >= 0x2000 for ch in cleaned):
        raise InputRejected("Input has no words or emoji to classify.")

    check = InputCheck(text=cleaned)
    lowered = cleaned.lower()
    if any(re.search(p, lowered) for p in CRISIS_PATTERNS):
        check.safety_hold = True
        check.flags.append("safety_hold")
    return check


@dataclass
class ValidatedOutput:
    label: str
    confidence: float
    rationale: str
    evidence_ids: List[str]
    flags: List[str]


def validate_output(
    label: str,
    confidence: float,
    rationale: str,
    evidence_ids: Iterable[str],
    allowed_evidence: Iterable[str],
) -> ValidatedOutput:
    flags: List[str] = []
    label = (label or "").strip().lower()
    if label not in LABELS:
        raise ValueError(f"Generator returned unknown label {label!r}")

    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        raise ValueError(f"Generator returned non-numeric confidence {confidence!r}")
    if not 0.0 <= confidence <= 1.0:
        flags.append("confidence_clamped")
        confidence = min(1.0, max(0.0, confidence))

    allowed = set(allowed_evidence)
    cited = list(dict.fromkeys(evidence_ids or []))
    unknown = [e for e in cited if e not in allowed]
    if unknown:
        # The generator cited evidence it was never shown: drop it and trust it less.
        flags.append(f"dropped_unknown_evidence:{','.join(unknown)}")
        cited = [e for e in cited if e in allowed]
        confidence = max(0.0, confidence - UNKNOWN_EVIDENCE_PENALTY)

    return ValidatedOutput(label, round(confidence, 2), (rationale or "").strip(), cited, flags)


def needs_review(confidence: float, threshold: float = REVIEW_THRESHOLD) -> bool:
    return confidence < threshold
