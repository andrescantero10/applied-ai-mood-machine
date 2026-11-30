"""
Generation step: turn the input plus retrieved evidence into a label.

Two interchangeable generators share one interface:

* ClaudeGenerator asks Claude to classify the post using ONLY the retrieved
  examples and glossary notes as context, and to cite the example ids it used.
* EvidenceGenerator is an offline engine that weighs the same retrieved
  evidence (neighbor labels, glossary polarity, sarcasm cues) together with the
  original rule-based score. It needs no API key, so the project always runs.

Both return a GeneratorOutput; the pipeline validates it with guardrails.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol

from mood_analyzer import MoodAnalyzer
from moodrag import LABELS
from moodrag.retriever import RetrievalResult


class GeneratorUnavailable(RuntimeError):
    """The generator could not produce an answer (no SDK, no key, API error, refusal)."""


@dataclass
class GeneratorOutput:
    label: str
    confidence: float
    rationale: str
    evidence_ids: List[str]
    trace: Dict = field(default_factory=dict)


class Generator(Protocol):
    name: str

    def generate(self, text: str, retrieval: RetrievalResult) -> GeneratorOutput: ...


# ---------------------------------------------------------------------------
# Offline evidence-weighing generator
# ---------------------------------------------------------------------------

NEIGHBOR_WEIGHT = 1.0
RULE_WEIGHT = 0.35
GLOSSARY_WEIGHT = 0.45
SARCASM_BOOST = 1.0
NEUTRAL_PRIOR = 0.25


class EvidenceGenerator:
    name = "local-evidence"

    def __init__(self, analyzer: Optional[MoodAnalyzer] = None) -> None:
        self.analyzer = analyzer or MoodAnalyzer()

    def generate(self, text: str, retrieval: RetrievalResult) -> GeneratorOutput:
        scores = {label: 0.0 for label in LABELS}
        scores["neutral"] = NEUTRAL_PRIOR
        reasons: List[str] = []

        # 1. Labels of the most similar known posts, weighted by similarity.
        for r in retrieval.examples:
            scores[r.example.label] += NEIGHBOR_WEIGHT * r.similarity
        if retrieval.examples:
            reasons.append(
                "similar posts: "
                + ", ".join(f"{r.example.id} ({r.example.label}, {r.similarity:.2f})" for r in retrieval.examples)
            )

        # 2. The original Mood Machine rules (word lists + negation).
        rule_score, pos_hits, neg_hits = self.analyzer._analyze(text)
        if rule_score > 0:
            scores["positive"] += RULE_WEIGHT * min(rule_score, 3)
        elif rule_score < 0:
            scores["negative"] += RULE_WEIGHT * min(-rule_score, 3)
        if pos_hits or neg_hits:
            reasons.append(f"rule words: +{pos_hits or []} -{neg_hits or []}")

        # 3. Glossary knowledge: slang direction, contrast words, sarcasm.
        kinds = {g.kind for g in retrieval.glossary}
        glossary_pos = [g.term for g in retrieval.glossary if g.polarity == "positive" and g.kind != "sarcasm_cue"]
        glossary_neg = [g.term for g in retrieval.glossary
                        if g.polarity == "negative" and g.kind not in ("sarcasm_cue", "negative_situation")]
        scores["positive"] += GLOSSARY_WEIGHT * len(glossary_pos)
        scores["negative"] += GLOSSARY_WEIGHT * len(glossary_neg)
        if glossary_pos or glossary_neg:
            reasons.append(f"glossary: +{glossary_pos} -{glossary_neg}")

        flags: List[str] = []
        positive_signal = bool(pos_hits or glossary_pos)
        negative_signal = bool(neg_hits or glossary_neg)
        if "contrast" in kinds and positive_signal and negative_signal:
            scores["mixed"] += 0.5
            reasons.append("contrast word with feelings on both sides")

        sarcasm_cue = "sarcasm_cue" in kinds
        bad_situation = "negative_situation" in kinds
        if sarcasm_cue and bad_situation:
            scores["negative"] += SARCASM_BOOST
            scores["positive"] *= 0.3
            flags.append("possible_sarcasm")
            reasons.append("praise aimed at a bad situation reads as sarcasm")
        elif bad_situation and not positive_signal:
            scores["negative"] += GLOSSARY_WEIGHT

        if any(g.polarity == "ambiguous" for g in retrieval.glossary):
            flags.append("ambiguous_emoji")

        label = max(scores, key=scores.get)
        total = sum(scores.values())
        confidence = scores[label] / total if total else 0.0
        if retrieval.top_similarity < 0.1 and not (pos_hits or neg_hits or glossary_pos or glossary_neg):
            confidence *= 0.85  # little evidence of any kind
        if "ambiguous_emoji" in flags:
            confidence *= 0.85

        cited = [r.example.id for r in retrieval.examples if r.example.label == label]
        return GeneratorOutput(
            label=label,
            confidence=round(confidence, 2),
            rationale="; ".join(reasons) or "no sentiment evidence found, defaulting to neutral",
            evidence_ids=cited,
            trace={"scores": {k: round(v, 3) for k, v in scores.items()}, "flags": flags},
        )


# ---------------------------------------------------------------------------
# Claude generator
# ---------------------------------------------------------------------------

CLAUDE_MODEL = os.environ.get("MOODRAG_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """You classify the mood of short, casual social media posts.

Labels:
- positive: the writer feels good about something
- negative: the writer feels bad, annoyed, sad, or anxious
- neutral: no clear feeling, or plain information
- mixed: clearly expresses both a good and a bad feeling

You are given labeled example posts and glossary notes retrieved for this input.
Ground your answer in that evidence: slang meanings and sarcasm patterns in the
glossary override the literal meaning of words. Cite only the example ids you
were shown. If the evidence does not settle the question, say so through a lower
confidence rather than guessing confidently. Confidence is your probability
(0 to 1) that the label is what a typical reader would choose."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["label", "confidence", "rationale", "evidence_ids"],
    "additionalProperties": False,
}


def build_context(text: str, retrieval: RetrievalResult) -> str:
    examples = "\n".join(
        f"- [{r.example.id}] \"{r.example.text}\" -> {r.example.label}"
        + (f" (note: {r.example.note})" if r.example.note else "")
        + f" (similarity {r.similarity:.2f})"
        for r in retrieval.examples
    ) or "- (no similar examples found)"
    glossary = "\n".join(
        f"- \"{g.term}\" [{g.kind}, usually {g.polarity}]: {g.note}" for g in retrieval.glossary
    ) or "- (no glossary terms matched)"
    return (
        f"<retrieved_examples>\n{examples}\n</retrieved_examples>\n"
        f"<glossary>\n{glossary}\n</glossary>\n"
        f"<post>\n{text}\n</post>\n"
        "Classify the post."
    )


class ClaudeGenerator:
    name = "claude"

    def __init__(self, client=None, model: str = CLAUDE_MODEL) -> None:
        self.model = model
        self._client = client

    @staticmethod
    def credentials_available() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise GeneratorUnavailable("anthropic package is not installed") from exc
            self._client = anthropic.Anthropic(max_retries=2, timeout=30.0)
        return self._client

    def generate(self, text: str, retrieval: RetrievalResult) -> GeneratorOutput:
        client = self._get_client()
        prompt = build_context(text, retrieval)
        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            )
        except Exception as exc:  # anthropic.APIError subclasses, network errors
            raise GeneratorUnavailable(f"Claude API call failed: {type(exc).__name__}: {exc}") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            raise GeneratorUnavailable("Claude declined to classify this input")
        text_block = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
        if text_block is None:
            raise GeneratorUnavailable(f"No text in Claude response (stop_reason={response.stop_reason})")
        try:
            data = json.loads(text_block)
        except json.JSONDecodeError as exc:
            raise GeneratorUnavailable(f"Claude returned invalid JSON: {exc}") from exc

        usage = getattr(response, "usage", None)
        return GeneratorOutput(
            label=data.get("label", ""),
            confidence=data.get("confidence", 0.0),
            rationale=data.get("rationale", ""),
            evidence_ids=data.get("evidence_ids", []),
            trace={
                "model": getattr(response, "model", self.model),
                "prompt": prompt,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
            },
        )
