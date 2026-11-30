import json
from types import SimpleNamespace

import pytest

from moodrag import REJECTED_LABEL, REVIEW_LABEL
from moodrag.generators import ClaudeGenerator, GeneratorOutput, GeneratorUnavailable
from moodrag.pipeline import MoodPipeline


class FakeGenerator:
    name = "fake"

    def __init__(self, output=None, error=None):
        self.output, self.error, self.calls = output, error, 0

    def generate(self, text, retrieval):
        self.calls += 1
        if self.error:
            raise self.error
        return self.output


@pytest.fixture
def local(tmp_path):
    return MoodPipeline(engine="local", log_dir=tmp_path)


def test_sarcasm_is_read_as_negative(local):
    result = local.analyze("Love sitting in traffic for two hours")
    assert result.label == "negative"
    assert "possible_sarcasm" in result.flags
    assert any(e["cited"] for e in result.evidence)


def test_unknown_slang_is_grounded_by_glossary(local):
    assert local.analyze("dis food slaps fr").label == "positive"


def test_plain_fact_is_neutral(local):
    assert local.analyze("Library closes at 10 tonight").label == "neutral"


def test_mixed_feelings(local):
    assert local.analyze("happy for her but sad she's moving away").label == "mixed"


def test_rejected_input_never_reaches_generator(tmp_path):
    gen = FakeGenerator(GeneratorOutput("positive", 0.9, "", []))
    p = MoodPipeline(primary=gen, log_dir=tmp_path)
    assert p.analyze("   ").label == REJECTED_LABEL
    assert gen.calls == 0


def test_safety_hold_skips_classification(tmp_path):
    gen = FakeGenerator(GeneratorOutput("positive", 0.9, "", []))
    p = MoodPipeline(primary=gen, log_dir=tmp_path)
    result = p.analyze("i want to end my life")
    assert result.label == REVIEW_LABEL
    assert "988" in result.rationale
    assert gen.calls == 0


def test_primary_generator_output_is_used(tmp_path):
    gen = FakeGenerator(GeneratorOutput("negative", 0.9, "sarcasm", ["k08"]))
    result = MoodPipeline(primary=gen, log_dir=tmp_path).analyze("I love getting stuck in traffic")
    assert (result.label, result.engine, result.fallback_reason) == ("negative", "fake", None)


def test_falls_back_when_primary_fails(tmp_path):
    gen = FakeGenerator(error=GeneratorUnavailable("rate limited"))
    result = MoodPipeline(primary=gen, log_dir=tmp_path).analyze("this pizza is fire")
    assert result.engine == "local-evidence"
    assert "rate limited" in result.fallback_reason
    assert "used_fallback" in result.flags
    assert result.label == "positive"


def test_falls_back_when_primary_returns_invalid_label(tmp_path):
    gen = FakeGenerator(GeneratorOutput("ecstatic", 0.9, "", []))
    result = MoodPipeline(primary=gen, log_dir=tmp_path).analyze("this pizza is fire")
    assert result.engine == "local-evidence"


def test_hallucinated_evidence_is_dropped_and_penalized(tmp_path):
    gen = FakeGenerator(GeneratorOutput("negative", 0.9, "", ["k08", "k999"]))
    result = MoodPipeline(primary=gen, log_dir=tmp_path).analyze("I love getting stuck in traffic")
    assert result.confidence == pytest.approx(0.75)
    assert any(f.startswith("dropped_unknown_evidence") for f in result.flags)


def test_low_confidence_goes_to_human_review(tmp_path):
    gen = FakeGenerator(GeneratorOutput("positive", 0.3, "unsure", []))
    result = MoodPipeline(primary=gen, log_dir=tmp_path).analyze("ok then")
    assert result.label == REVIEW_LABEL
    assert result.suggested_label == "positive"
    assert "low_confidence" in result.flags


def test_every_decision_is_logged(tmp_path):
    p = MoodPipeline(engine="local", log_dir=tmp_path)
    p.analyze("so excited for the weekend")
    p.analyze("")
    lines = (tmp_path / "decisions.jsonl").read_text().splitlines()
    assert [json.loads(l)["label"] for l in lines] == ["positive", REJECTED_LABEL]


# --- ClaudeGenerator with a fake client (no network) -------------------------

def fake_client(payload=None, stop_reason="end_turn", error=None):
    def create(**kwargs):
        if error:
            raise error
        create.kwargs = kwargs
        content = [SimpleNamespace(type="text", text=json.dumps(payload))] if payload is not None else []
        return SimpleNamespace(content=content, stop_reason=stop_reason, model="claude-opus-5-5",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_claude_generator_parses_structured_output():
    client = fake_client({"label": "negative", "confidence": 0.8, "rationale": "r", "evidence_ids": ["k08"]})
    p = MoodPipeline(primary=ClaudeGenerator(client=client), log_dir=None)
    result = p.analyze("I love getting stuck in traffic")
    assert (result.label, result.engine) == ("negative", "claude")
    sent = client.messages.create.kwargs
    assert "k08" in sent["messages"][0]["content"]  # retrieved evidence is in the prompt
    assert sent["output_config"]["format"]["type"] == "json_schema"


def test_claude_refusal_triggers_fallback():
    p = MoodPipeline(primary=ClaudeGenerator(client=fake_client(stop_reason="refusal")), log_dir=None)
    result = p.analyze("this pizza is fire")
    assert result.engine == "local-evidence"
    assert "declined" in result.fallback_reason


def test_claude_api_error_triggers_fallback():
    p = MoodPipeline(primary=ClaudeGenerator(client=fake_client(error=ConnectionError("offline"))), log_dir=None)
    assert p.analyze("this pizza is fire").engine == "local-evidence"
