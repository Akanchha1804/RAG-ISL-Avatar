"""RAG contract: context reaches the generator, and eval cannot use lookup.

These tests pin the behaviour the research comparison depends on:

  * a context-capable checkpoint receives the retrieved pairs when RAG is on
  * RAG off calls the same model with no pairs
  * allow_exact_match=False disables the deterministic lookup
  * a context-capable checkpoint never takes the extractive shortcut
  * the committed split manifest keeps test sentences out of train
"""

import json

import pytest

from paths import BACKEND_DIR


def _retrieved(sentence="are you free tomorrow", glosses="YOU FREE TOMORROW", sim=1.0):
    return [{
        "sentence": sentence,
        "glosses": glosses,
        "landmark_file": "x_landmarks.json",
        "similarity": sim,
        "distance": 0.0,
    }]


@pytest.fixture
def fake_context_model(monkeypatch):
    import gloss_generator

    captured = {}

    def fake_generate(sentence, retrieved_examples=None, use_rag=True, max_length=None):
        captured["sentence"] = sentence
        captured["retrieved"] = retrieved_examples
        captured["use_rag"] = use_rag
        return "YOU FREE TOMORROW"

    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)
    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(gloss_generator, "generate_gloss", fake_generate)
    return captured


def test_rag_on_feeds_retrieved_examples_to_the_model(fake_context_model):
    from main import stage_generate

    retrieved = _retrieved()
    out = stage_generate("are you free tomorrow", retrieved, True)

    assert out["method"] == "t5_context"
    assert out["rag_mode"] == "context"
    assert out["context_examples"] == 1
    assert fake_context_model["retrieved"] == retrieved
    assert fake_context_model["use_rag"] is True


def test_context_checkpoint_does_not_take_extractive_shortcut(fake_context_model):
    """Similarity 1.0 must still generate: RAG ON != curated lookup."""
    from main import stage_generate

    out = stage_generate("are you free tomorrow", _retrieved(sim=1.0), True)

    assert out["method"] == "t5_context"
    assert out["matched_sentence"] is None


def test_rag_off_calls_the_same_model_without_context(fake_context_model):
    from main import stage_generate

    out = stage_generate("are you free tomorrow", _retrieved(), False)

    assert out["method"] == "t5"
    assert out["rag_mode"] == "none"
    assert out["context_examples"] == 0
    assert fake_context_model["retrieved"] is None
    assert fake_context_model["use_rag"] is False


def test_allow_exact_match_false_disables_lookup(monkeypatch):
    import gloss_generator
    from main import stage_generate

    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: False)
    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(
        gloss_generator,
        "generate_gloss",
        lambda *a, **k: "HELLO",
    )

    # "hello how are you" is a fixture corpus key; the lookup must not run.
    out = stage_generate("hello how are you", [], True, allow_exact_match=False)

    assert out["method"] == "t5"
    assert out["matched_sentence"] is None


def test_legacy_checkpoint_keeps_labelled_curated_path(monkeypatch):
    import gloss_generator
    from main import stage_generate

    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: False)
    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(
        gloss_generator,
        "generate_gloss",
        lambda *a, **k: pytest.fail("legacy curated path must not call the model"),
    )

    retrieved = _retrieved(sentence="hello how are you", glosses="HI HOW ARE YOU")
    out = stage_generate("hello how are you today", retrieved, True)

    assert out["method"] == "rag"
    assert out["rag_mode"] == "curated_lookup"


def test_context_prompt_has_the_structured_shape(monkeypatch):
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)

    prompt = gloss_generator.build_prompt(
        "are you free tomorrow",
        [{"sentence": "are you free today", "glosses": "YOU FREE TODAY"}],
        use_rag=True,
    )

    assert "Retrieved examples:" in prompt
    assert "English: are you free today" in prompt
    assert "ISL: YOU FREE TODAY" in prompt
    assert "Target English: are you free tomorrow" in prompt
    assert prompt.rstrip().endswith("Generate ISL gloss:")

    bare = gloss_generator.build_prompt("are you free tomorrow", None, use_rag=False)
    assert "Retrieved examples:" not in bare
    assert "Target English: are you free tomorrow" in bare


def test_context_prompt_caps_examples_to_the_trained_shape(monkeypatch):
    """The checkpoint trained on 2 pairs; retrieval may return top_k=5.

    Slide 13's DFD says "sentence + 2-3 retrieved examples", and the training
    script uses CONTEXT_EXAMPLES = 2, so the prompt must not grow with top_k.
    """
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)

    examples = [
        {"sentence": f"example sentence {i}", "glosses": f"GLOSS {i}"}
        for i in range(5)
    ]
    prompt = gloss_generator.build_prompt("target", examples, use_rag=True)

    assert prompt.count("English: example sentence") == gloss_generator.MAX_CONTEXT_EXAMPLES == 2
    assert "example sentence 0" in prompt
    assert "example sentence 1" in prompt
    assert "example sentence 2" not in prompt
    assert "example sentence 4" not in prompt


def test_stage_generate_reports_prompt_examples_not_retrieved_count(fake_context_model):
    from main import stage_generate

    retrieved = [
        {
            "sentence": f"example sentence {i}",
            "glosses": f"GLOSS {i}",
            "landmark_file": "",
            "similarity": 0.6,
            "distance": 1.0,
        }
        for i in range(5)
    ]
    out = stage_generate("are you free tomorrow", retrieved, True)

    assert out["context_examples"] == 2
    # Retrieval evidence is still complete for the UI.
    assert len(fake_context_model["retrieved"]) == 5


def test_split_manifest_keeps_test_out_of_train():
    manifest_path = BACKEND_DIR / "data" / "splits.json"
    assert manifest_path.exists(), "run backend/build_splits.py"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["sentences"]

    by_split = {}
    for sentence, entry in entries.items():
        by_split.setdefault(entry["split"], set()).add(sentence)

    assert by_split["train"] & by_split["test"] == set()
    assert by_split["train"] & by_split["val"] == set()
    assert by_split["val"] & by_split["test"] == set()
    assert manifest["counts"] == {k: len(v) for k, v in by_split.items()}
    assert len(entries) == 101


def test_split_builder_is_deterministic(tmp_path):
    from build_splits import build_splits

    corpus = BACKEND_DIR / "ISL Corpus sign glosses.csv"
    first = build_splits(corpus, seed=42)
    second = build_splits(corpus, seed=42)

    assert first["sentences"] == second["sentences"]
    assert first["corpus_sha256"] == second["corpus_sha256"]
