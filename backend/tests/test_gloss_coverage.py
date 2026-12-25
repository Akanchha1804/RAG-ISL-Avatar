"""Coverage gate: every curated gloss target has a baked avatar animation.

The source-signer panel can show a CISLR reference clip for any sign in the
inventory, but the 3D avatar only plays a Unity bake. When those diverge, the
UI correctly reports a missing sign (this happened with LATE and AGAIN: the
source clips existed, the avatar bakes did not). This test keeps the curated
target list and the bake directory from drifting apart.
"""

from pathlib import Path
import json

import isl_grammar
import main

ROOT = Path(__file__).resolve().parents[2]


def _slug(word: str) -> str:
    return word.lower().replace(" ", "_")


def test_every_target_gloss_has_a_bake():
    targets = [
        line.strip()
        for line in (ROOT / "gloss_targets.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert targets, "gloss_targets.txt is empty"

    missing = [
        word
        for word in targets
        if not (main.ANIMATIONS_DIR / f"anim_gloss_{_slug(word)}.json").is_file()
    ]
    assert not missing, f"targets without a baked animation: {missing}"


def test_late_and_again_are_signable():
    clips = main.baked_gloss_animation_clips(["BUS", "LATE", "AGAIN"])
    assert [clip["gloss"] for clip in clips] == ["BUS", "LATE", "AGAIN"]


def _prime_gloss_vocab(monkeypatch):
    """Make stem mapping deterministic in tests (no Postgres/CSV cache needed)."""
    import csv

    import gloss_lookup

    backend_dir = Path(__file__).resolve().parent.parent
    vocab = {}
    with open(backend_dir / "dataset.csv", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            gloss = (row.get("gloss") or "").strip().lower()
            if gloss and gloss not in vocab:
                vocab[gloss] = row
    monkeypatch.setattr(gloss_lookup, "_gloss_vocab", vocab)


def test_every_corpus_gloss_resolves_to_a_bake(monkeypatch):
    """No curated sentence may fall back to the missing-animation banner."""
    _prime_gloss_vocab(monkeypatch)
    mapping = json.loads(
        (Path(__file__).resolve().parent.parent / "sentence_mapping.json").read_text(
            encoding="utf-8"
        )
    )
    gaps = {}
    for sentence, entry in mapping.items():
        canonical, _dropped = isl_grammar.canonicalize(
            [token for token in entry.get("glosses", "").split(" ") if token]
        )
        missing = [
            token
            for token in canonical
            if not (main.ANIMATIONS_DIR / f"anim_gloss_{_slug(token)}.json").is_file()
        ]
        if missing:
            gaps[sentence] = missing
    assert not gaps, f"curated sentences with unbaked glosses: {gaps}"


def test_gloss_animation_name_matches_player_url():
    assert main.gloss_animation_name("TWO") == "anim_gloss_two.json"
    assert main.gloss_animation_name("SO MUCH") == "anim_gloss_so_much.json"


def test_coverage_helper_tracks_runtime_tokens(monkeypatch, tmp_path):
    """Coverage must follow what the player requests, not the raw mapping."""
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    monkeypatch.setattr(main, "load_mapping", lambda: {"hello": {"glosses": "HELLO"}})

    coverage = main.gloss_bake_coverage()
    assert coverage["sentences"] == 1
    assert coverage["unique_glosses"] == 1
    assert coverage["covered_glosses"] == 0
    token = coverage["missing_glosses"][0]
    assert coverage["sentences_with_missing"] == {"hello": [token]}

    (tmp_path / main.gloss_animation_name(token)).write_text("{}", encoding="utf-8")
    covered = main.gloss_bake_coverage()
    assert covered["missing_glosses"] == []
    assert covered["covered_glosses"] == covered["unique_glosses"] == 1


def test_stage_generate_never_drops_a_baked_sign(monkeypatch):
    """The exact-lookup path must emit the multiword signs the bakes carry.

    Regression for THANK YOU / SO MUCH / A LOT / SOME ONE being split back into
    single words after normalisation, which made the avatar skip half the sign.
    """
    backend_dir = Path(__file__).resolve().parent.parent
    mapping = json.loads(
        (backend_dir / "sentence_mapping.json").read_text(encoding="utf-8")
    )
    _prime_gloss_vocab(monkeypatch)
    monkeypatch.setattr(main, "load_mapping", lambda: mapping)

    gaps = {}
    for sentence in mapping:
        generated = main.stage_generate(sentence, [], use_rag=False)
        sequence = generated.get("gloss_sequence") or []
        covered = {
            clip["gloss"] for clip in main.baked_gloss_animation_clips(sequence)
        }
        missing = [token for token in sequence if token not in covered]
        if missing:
            gaps[sentence] = missing
    assert not gaps, f"sentences with a sign the avatar cannot play: {gaps}"


def test_coverage_reports_full_dictionary(monkeypatch, tmp_path):
    """The endpoint must cover CISLR, not only the 101 curated sentences."""
    import animation_resolver

    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    monkeypatch.setattr(main, "load_mapping", lambda: {})
    monkeypatch.setattr(
        animation_resolver,
        "load_gloss_landmarks",
        lambda: {
            "namaste": {"status": "ready", "file": "gloss_namaste.json"},
            "x-ray": {"status": "ready", "file": "gloss_x_ray_hyphen.json"},
            "brave": {"status": "no_landmarks"},
        },
    )
    (tmp_path / "anim_gloss_namaste.json").write_text("{}", encoding="utf-8")

    coverage = main.gloss_bake_coverage()
    dictionary = coverage["dictionary"]
    assert coverage["scope"] == "curated_corpus"
    assert coverage["animations_dir"] == tmp_path.name
    assert dictionary["scope"] == "full_dictionary"
    assert dictionary["entries"] == 3
    assert dictionary["ready"] == 2
    assert dictionary["baked"] == 1
    assert dictionary["no_landmarks"] == ["brave"]
    assert dictionary["missing_bakes"] == ["x-ray"]


def test_corpus_only_gloss_resolves_its_landmark_clip(monkeypatch):
    """A baked ISL-CSLTR sign has no CISLR row but must still be playable."""
    import animation_resolver

    landmark_dir = ROOT / "ISL_MediaPipe" / "output_landmarks"
    clip = landmark_dir / "gloss_class.json"
    if not clip.is_file():
        import pytest

        pytest.skip("gloss_class.json is not in this checkout")

    monkeypatch.setattr(
        animation_resolver,
        "_gloss_landmarks_path",
        lambda: ROOT / "ISL_MediaPipe" / "gloss_landmarks.json",
    )
    animation_resolver.reset_registry()
    try:
        entry = animation_resolver.resolve_gloss_token("CLASS")
        assert entry is not None
        assert entry["landmark_clip_url"] == "/landmarks/gloss_class.json"
    finally:
        animation_resolver.reset_registry()
