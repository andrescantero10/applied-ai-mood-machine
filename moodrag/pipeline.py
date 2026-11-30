"""
End-to-end pipeline: guardrails -> retrieval -> generation -> validation -> log.

Every call returns a MoodResult, including refused and held inputs, and every
decision is appended to logs/decisions.jsonl so behavior can be audited later.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from moodrag import REJECTED_LABEL, REVIEW_LABEL
from moodrag.generators import ClaudeGenerator, EvidenceGenerator, GeneratorUnavailable
from moodrag.guardrails import (
    CRISIS_MESSAGE,
    REVIEW_THRESHOLD,
    InputRejected,
    check_input,
    needs_review,
    validate_output,
)
from moodrag.retriever import Retriever

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
logger = logging.getLogger("moodrag")


@dataclass
class MoodResult:
    text: str
    label: str                       # final answer: a mood, needs_review, or rejected
    suggested_label: Optional[str]   # what the generator picked, even if held for review
    confidence: float
    engine: str
    rationale: str
    evidence: List[Dict] = field(default_factory=list)
    glossary_terms: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    fallback_reason: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


class MoodPipeline:
    def __init__(
        self,
        engine: str = "auto",
        retriever: Optional[Retriever] = None,
        primary=None,
        fallback=None,
        review_threshold: float = REVIEW_THRESHOLD,
        log_dir: Optional[Path] = LOG_DIR,
    ) -> None:
        if engine not in ("auto", "claude", "local"):
            raise ValueError("engine must be 'auto', 'claude', or 'local'")
        self.retriever = retriever or Retriever()
        self.fallback = fallback or EvidenceGenerator()
        if primary is not None:
            self.primary = primary
        elif engine == "claude" or (engine == "auto" and ClaudeGenerator.credentials_available()):
            self.primary = ClaudeGenerator()
        else:
            self.primary = self.fallback
        self.review_threshold = review_threshold
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def analyze(self, text: Optional[str]) -> MoodResult:
        start = time.perf_counter()
        result = self._analyze(text)
        result.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        self._log(result)
        return result

    def _analyze(self, text: Optional[str]) -> MoodResult:
        try:
            check = check_input(text)
        except InputRejected as exc:
            logger.info("rejected input: %s", exc)
            return MoodResult(text=text if isinstance(text, str) else "", label=REJECTED_LABEL,
                              suggested_label=None, confidence=0.0, engine="guardrail",
                              rationale=str(exc), flags=["input_rejected"])

        if check.safety_hold:
            logger.warning("safety hold triggered")
            return MoodResult(text=check.text, label=REVIEW_LABEL, suggested_label=None,
                              confidence=0.0, engine="guardrail", rationale=CRISIS_MESSAGE,
                              flags=list(check.flags))

        retrieval = self.retriever.retrieve(check.text)
        flags = list(check.flags)
        fallback_reason = None
        generator = self.primary
        try:
            output = generator.generate(check.text, retrieval)
            validated = validate_output(output.label, output.confidence, output.rationale,
                                        output.evidence_ids, retrieval.evidence_ids())
        except (GeneratorUnavailable, ValueError) as exc:
            if generator is self.fallback:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("primary generator failed, using fallback: %s", fallback_reason)
            generator = self.fallback
            output = generator.generate(check.text, retrieval)
            validated = validate_output(output.label, output.confidence, output.rationale,
                                        output.evidence_ids, retrieval.evidence_ids())
            flags.append("used_fallback")

        flags += validated.flags + list(output.trace.get("flags", []))
        label = validated.label
        if needs_review(validated.confidence, self.review_threshold):
            flags.append("low_confidence")
            label = REVIEW_LABEL

        return MoodResult(
            text=check.text,
            label=label,
            suggested_label=validated.label,
            confidence=validated.confidence,
            engine=generator.name,
            rationale=validated.rationale,
            evidence=[{"id": r.example.id, "text": r.example.text, "label": r.example.label,
                       "similarity": r.similarity, "cited": r.example.id in validated.evidence_ids}
                      for r in retrieval.examples],
            glossary_terms=[g.term for g in retrieval.glossary],
            flags=flags,
            fallback_reason=fallback_reason,
        )

    # ------------------------------------------------------------------
    def _log(self, result: MoodResult) -> None:
        logger.info("label=%s conf=%.2f engine=%s flags=%s", result.label, result.confidence,
                    result.engine, result.flags)
        if not self.log_dir:
            return
        record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result.to_dict()}
        try:
            with open(self.log_dir / "decisions.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # logging must never break classification
            logger.error("could not write decision log: %s", exc)


def configure_logging(log_dir: Path = LOG_DIR, verbose: bool = False) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(log_dir / "moodrag.log", encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
