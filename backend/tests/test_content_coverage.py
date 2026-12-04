"""Content-coverage guard.

`gloss_tokens_in_input` rejects invented words but accepts a truncation that
reuses real input words. These tests pin the second guard: a generation that
keeps less than half of the input's canonical content glosses falls back to the
faithful word-by-word translation instead of silently dropping meaning.
"""

import pytest

from main import (
    MIN_CONTENT_COVERAGE,
    gloss_preserves_content,
    gloss_tokens_in_input,
    stage_generate,
)


def test_old_guard_alone_accepts_truncation():
    text = "i am fine. thank you sir"
    # Both tokens are in the input, so the token-containment guard passes.
    assert gloss_tokens_in_input(["I", "SIR"], text) is True
    # Content coverage catches the dropped meaning.
    assert gloss_preserves_content(["I", "SIR"], text) is False


@pytest.mark.parametrize(
    "gloss,text",
    [
        ("YOU GOOD", "you are good"),
        ("WHAT YOU WANT", "what you want"),
        ("ME TRUTH TELL", "tell me truth"),
        ("SOFTLY SPEAK", "speak softly"),
        ("WORRY NOT", "do not worry"),
        ("NICE CHAT WITH YOU", "it was nice chatting with you"),
        ("YOU ANGRY WHY", "why are you angry"),
        ("YOU FROM WHERE", "where are you from"),
    ],
)
def test_legitimate_isl_outputs_pass(gloss, text):
    """Reordering, copula/article omission and base forms are not penalised."""
    assert gloss_preserves_content(gloss.split(), text) is True


def test_floor_is_documented_boundary():
    # 1 of 2 content words survive: exactly at the floor, so it passes.
    assert MIN_CONTENT_COVERAGE == 0.5
    assert gloss_preserves_content(["SIR"], "fine sir") is True
    assert gloss_preserves_content([], "fine sir") is False


def test_dropping_negation_is_rejected_even_at_the_floor():
    assert gloss_preserves_content(["YOU", "GO"], "you do not go") is False
    assert gloss_preserves_content(["YOU", "GO", "NOT"], "you do not go") is True


def test_duplicated_gloss_is_rejected():
    text = "how can i trust you"
    assert gloss_tokens_in_input(["I", "YOU", "TRUST", "HOW"], text) is True
    assert gloss_tokens_in_input(["I", "I", "YOU", "TRUST", "HOW"], text) is False


def test_legitimate_repetition_still_passes():
    text = "thank you thank you"
    assert gloss_tokens_in_input(["THANK", "YOU", "THANK", "YOU"], text) is True


def test_pipeline_falls_back_when_model_truncates(monkeypatch):
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)
    monkeypatch.setattr(gloss_generator, "generate_gloss", lambda *a, **k: "I SIR")

    out = stage_generate(
        "i am fine. thank you sir", [], False, allow_exact_match=False
    )

    assert out["method"] == "word_by_word"
    assert "FINE" in out["gloss_sequence"]
    # "thank you" is kept as one opaque gloss unit.
    assert any("THANK" in token for token in out["gloss_sequence"])


def test_pipeline_falls_back_when_model_duplicates(monkeypatch):
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)
    monkeypatch.setattr(
        gloss_generator, "generate_gloss", lambda *a, **k: "I I YOU TRUST HOW"
    )

    out = stage_generate("how can i trust you", [], False, allow_exact_match=False)

    assert out["method"] == "word_by_word"
    assert out["gloss_sequence"] == ["I", "YOU", "TRUST", "HOW"]


def test_pipeline_accepts_complete_generation(monkeypatch):
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)
    monkeypatch.setattr(gloss_generator, "generate_gloss", lambda *a, **k: "YOU GOOD")

    out = stage_generate("you are good", [], False, allow_exact_match=False)

    assert out["method"] == "t5"
    assert out["gloss_sequence"] == ["YOU", "GOOD"]
