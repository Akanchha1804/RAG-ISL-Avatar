"""Synthetic poses test routing only; they are NOT ISL alphabet assets."""
import json
import pathlib

import pytest

import animation_resolver
import fingerspelling
import main

SHIPPED_ANIMATIONS = pathlib.Path(__file__).resolve().parents[1] / "animations"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def alphabet(tmp_path, monkeypatch, letters="AB"):
    manifest = {"language": "Indian Sign Language", "letters": {}}
    for letter in letters:
        name = f"fingerspell_{letter.lower()}.json"
        pose = {"bones": [{"name": "LeftHand", "rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}]}
        (tmp_path / name).write_text(json.dumps({"fps": 25, "frames": [pose, pose]}))
        manifest["letters"][letter] = {"file": name, "reviewed": True,
            "reviewed_by": "TEST FIXTURE ONLY", "source": "synthetic-test-fixture"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(fingerspelling, "MANIFEST_PATH", path)
    return manifest, path


def test_repeated_letters_keep_order_and_each_letter_gets_its_own_clip():
    clips, failure = fingerspelling.spell_word("Abba", {"A": "/a", "B": "/b"})
    assert failure is None
    assert [c["letter"] for c in clips] == list("ABBA")
    assert [c["letter_index"] for c in clips] == [0, 1, 2, 3]
    assert all(c["gloss"] == "Abba" for c in clips)


def test_partial_alphabet_never_spells_part_of_a_word():
    clips, failure = fingerspelling.spell_word("RAHUL", {"R": "/r"})
    assert clips == []
    assert failure["missing_letters"] == ["A", "H", "L", "U"]


@pytest.mark.parametrize("word", ["राहुल", "A1", "A-B", "ß", "A" * 33, ""])
def test_unsupported_words_are_not_silently_transliterated(word):
    assert fingerspelling.spell_word(word, {})[1]["reason"] == "unsupported_characters_or_length"


def test_only_reviewed_valid_alphabet_clips_are_accepted(tmp_path, monkeypatch):
    manifest, path = alphabet(tmp_path, monkeypatch)
    assert set(fingerspelling.reviewed_alphabet(tmp_path)) == {"A", "B"}
    manifest["letters"]["A"]["reviewed"] = False
    path.write_text(json.dumps(manifest))
    (tmp_path / "fingerspell_b.json").write_text('{"frames": []}')
    assert fingerspelling.reviewed_alphabet(tmp_path) == {}


def test_word_i_cannot_be_reused_as_letter_i(tmp_path, monkeypatch):
    manifest, path = alphabet(tmp_path, monkeypatch, "I")
    manifest["letters"]["I"]["file"] = "anim_gloss_i.json"
    path.write_text(json.dumps(manifest))
    assert fingerspelling.reviewed_alphabet(tmp_path) == {}


def test_missing_letter_blocks_only_words_that_need_it(tmp_path, monkeypatch):
    alphabet(tmp_path, monkeypatch, LETTERS)
    assert set(fingerspelling.reviewed_alphabet(tmp_path)) == set(LETTERS)
    (tmp_path / "fingerspell_m.json").unlink()

    loaded = fingerspelling.reviewed_alphabet(tmp_path)
    assert set(loaded) == set(LETTERS) - {"M"}

    clips, failure = fingerspelling.spell_word("MOM", loaded)
    assert clips == []
    assert failure["reason"] == "missing_reviewed_letters"
    assert failure["missing_letters"] == ["M"]

    clips, failure = fingerspelling.spell_word("ABBA", loaded)
    assert failure is None
    assert [clip["letter"] for clip in clips] == list("ABBA")


def test_shipped_manifest_names_all_26_letters_and_uses_its_own_files(tmp_path, monkeypatch):
    shipped = json.loads(fingerspelling.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert set(shipped["letters"]) == set(LETTERS)
    clip = {"fps": 25, "frameCount": 2,
            "frames": [{"bones": [{"name": "LeftHand",
                                   "rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}]}] * 2}
    for letter, entry in shipped["letters"].items():
        assert entry["file"] == f"fingerspell_{letter.lower()}.json"
        (tmp_path / entry["file"]).write_text(json.dumps(clip), encoding="utf-8")
    loaded = fingerspelling.reviewed_alphabet(tmp_path)
    assert set(loaded) == set(LETTERS)
    assert loaded["A"] == "/animations/fingerspell_a.json"


def test_manifest_records_islrtc_source_and_is_honest_about_review():
    shipped = json.loads(fingerspelling.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert shipped["source"]["publisher"].startswith("Indian Sign Language Research")
    assert "VdwKSyza5oI" in shipped["source"]["url"]
    assert shipped["source"]["licence_url"] == "https://islrtc.nic.in/faq/"
    assert "Indian Sign Language Research and Training Centre" in shipped["source"]["attribution"]
    assert shipped["review"]["native_signer_validation"] is False
    assert shipped["review"]["reviewed_by"]


@pytest.mark.skipif(
    not all((SHIPPED_ANIMATIONS / f"fingerspell_{letter.lower()}.json").is_file()
            for letter in LETTERS),
    reason="reviewed alphabet bakes are not present in this checkout",
)
def test_reviewed_alphabet_loads_every_baked_letter():
    loaded = fingerspelling.reviewed_alphabet(SHIPPED_ANIMATIONS)
    assert set(loaded) == set(LETTERS)
    assert all(url.startswith("/animations/fingerspell_") for url in loaded.values())
    assert loaded["I"] == "/animations/fingerspell_i.json"


def test_baked_signs_win_unknown_words_spell_and_known_unbaked_words_wait(tmp_path, monkeypatch):
    alphabet(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    monkeypatch.setattr(animation_resolver, "resolve_gloss_token", lambda token: {} if token == "WALLET" else None)
    (tmp_path / "anim_gloss_my.json").write_text('{}')
    result = {"gloss_sequence": ["MY", "ABBA", "WALLET", "Z"]}
    main.attach_baked_animation(result, {"method": "word_by_word"})
    clips = result["animation_clips"]
    assert clips[0] == {"gloss": "MY", "url": "/animations/anim_gloss_my.json"}
    assert [c["letter"] for c in clips[1:]] == list("ABBA")
    status = result["animation"]["fingerspelling"]
    assert status["words"] == [{"word": "ABBA", "letters": list("ABBA")}]
    assert status["unavailable"] == [
        {"word": "WALLET", "reason": "word_animation_missing"},
        {"word": "Z", "reason": "missing_reviewed_letters", "missing_letters": ["Z"]},
    ]


def test_missing_alphabet_is_reported_not_claimed_as_playback(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerspelling, "MANIFEST_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    monkeypatch.setattr(animation_resolver, "resolve_gloss_token", lambda token: None)
    result = {"gloss_sequence": ["RAHUL"]}
    main.attach_baked_animation(result, {"method": "word_by_word"})
    assert "animation_clips" not in result
    assert result["animation"]["fingerspelling"]["unavailable"][0]["reason"] == "missing_reviewed_letters"


@pytest.mark.parametrize("transport", ["rest", "websocket"])
def test_fingerspelling_metadata_reaches_both_frontend_transports(tmp_path, monkeypatch, transport):
    from fastapi.testclient import TestClient

    alphabet(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    monkeypatch.setattr(animation_resolver, "resolve_gloss_token", lambda token: None)
    monkeypatch.setattr(main, "stage_translate", lambda text, language=None: (text, None))
    monkeypatch.setattr(main, "stage_retrieve", lambda *args: [])
    monkeypatch.setattr(main, "stage_generate", lambda *args: {
        "glosses": "ABBA", "gloss_sequence": ["ABBA"], "method": "word_by_word",
    })
    monkeypatch.setattr(main, "log_translation_in_background", lambda *args: None)

    async def resolve(*args):
        return {"clip_playlist": [], "resolved_tokens": [], "unresolved_tokens": ["ABBA"],
                "unsupported_tokens": ["ABBA"]}
    monkeypatch.setattr(main, "stage_resolve_animation", resolve)
    # No lifespan: database availability is irrelevant to serialization/routing.
    client = TestClient(main.app)
    if transport == "rest":
        response = client.post("/api/translate", json={"text": "Abba", "use_rag": False})
        assert response.status_code == 200
        body = response.json()
    else:
        with client.websocket_connect("/api/pipeline/ws") as ws:
            ws.send_json({"input_mode": "text", "text": "Abba", "use_rag": False})
            while True:
                message = ws.receive_json()
                if message["stage"] == "complete":
                    assert message["status"] == "done"
                    body = message["result"]
                    break
    assert [c["letter"] for c in body["animation_clips"]] == list("ABBA")
    assert body["animation"]["fingerspelling"]["words"][0]["word"] == "ABBA"
