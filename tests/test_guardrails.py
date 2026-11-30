import pytest

from moodrag.guardrails import MAX_CHARS, InputRejected, check_input, needs_review, validate_output


@pytest.mark.parametrize("bad", ["", "    ", "!!! ...", None, 42])
def test_rejects_empty_or_contentless_input(bad):
    with pytest.raises(InputRejected):
        check_input(bad)


def test_rejects_oversized_input():
    with pytest.raises(InputRejected):
        check_input("a" * (MAX_CHARS + 1))


def test_emoji_only_input_is_allowed():
    assert check_input("😭").text == "😭"


@pytest.mark.parametrize("text", ["i want to end my life", "thinking about suicide", "I keep wanting to hurt myself"])
def test_safety_hold_on_self_harm_phrases(text):
    assert check_input(text).safety_hold


@pytest.mark.parametrize("text", ["this homework is killing me 💀", "I'm dead 😂", "my phone died"])
def test_everyday_hyperbole_does_not_trip_safety_hold(text):
    assert not check_input(text).safety_hold


def test_output_validation_rejects_unknown_label():
    with pytest.raises(ValueError):
        validate_output("ecstatic", 0.9, "", [], [])


def test_output_validation_clamps_confidence():
    out = validate_output("positive", 1.7, "x", [], [])
    assert out.confidence == 1.0
    assert "confidence_clamped" in out.flags


def test_output_validation_drops_evidence_that_was_never_retrieved():
    out = validate_output("negative", 0.8, "x", ["k08", "k99"], ["k08", "k29"])
    assert out.evidence_ids == ["k08"]
    assert out.confidence == pytest.approx(0.65)
    assert any(f.startswith("dropped_unknown_evidence") for f in out.flags)


def test_review_threshold():
    assert needs_review(0.3)
    assert not needs_review(0.9)
