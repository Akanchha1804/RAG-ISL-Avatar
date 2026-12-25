"""Baked-animation wiring: sentence clip vs per-gloss clips.

Regression guard for the "avatar only signs the demo sentences" bug: novel
sentences have no sentence-level bake, so they must fall back to the baked
per-gloss clips in signing order instead of returning no animation at all.
"""

import json
import math

import main


def _touch(directory, name):
    (directory / name).write_text("{}", encoding="utf-8")


def _write_clip(directory, name, degrees=120.0):
    """Write a minimal baked clip whose right upper arm moves by `degrees`."""
    half = math.radians(degrees) / 2.0
    rest = {"name": "RightUpperArm",
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}
    moved = {"name": "RightUpperArm",
             "rotation": {"x": round(math.sin(half), 6), "y": 0.0,
                          "z": 0.0, "w": round(math.cos(half), 6)}}
    payload = {"frames": [{"bones": [rest]}, {"bones": [moved]}]}
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def test_exact_lookup_keeps_multiword_signs(monkeypatch, tmp_path):
    """Re-normalising a gloss must not split THANK YOU into THANK + YOU.

    A split token has no bake (`anim_gloss_thank.json` does not exist), so the
    avatar silently dropped half of the sign even though the clip was present.
    """
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_gloss_thank_you.json")
    _write_clip(tmp_path, "anim_gloss_so_much.json")
    monkeypatch.setattr(
        main,
        "load_mapping",
        lambda: {
            "thank you so much": {
                "glosses": "THANK YOU SO MUCH",
                "landmark_file": "",
            }
        },
    )

    generated = main.stage_generate("thank you so much", [], use_rag=False)
    assert generated["gloss_sequence"] == ["THANK YOU", "SO MUCH"]

    result = {"gloss_sequence": generated["gloss_sequence"]}
    main.attach_baked_animation(result, generated)
    assert [clip["gloss"] for clip in result["animation_clips"]] == [
        "THANK YOU",
        "SO MUCH",
    ]


def test_single_word_sentence_prefers_the_dictionary_gloss_clip(tmp_path, monkeypatch):
    """A one-word input with a dictionary bake plays the citation sign.

    "congratulations" sentence takes point an index finger or wipe a flat
    hand; the ISLRTC dictionary clip is the held thumbs-up, so the sentence
    clip must not shadow it.
    """
    import animation_resolver

    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_congratulations.json")
    _write_clip(tmp_path, "anim_gloss_congratulations.json")
    monkeypatch.setattr(
        animation_resolver,
        "resolve_gloss_token",
        lambda token: (
            {"landmark_clip_url": "/landmarks/gloss_congratulations.json"}
            if token.strip().upper() == "CONGRATULATIONS"
            else None
        ),
    )
    result = {"gloss_sequence": ["CONGRATULATIONS"]}
    generated = {
        "method": "direct_lookup",
        "matched_sentence": "congratulations",
        "landmark_file": "congratulations_landmarks.json",
    }
    assert main.sentence_hit_from_generated(generated, ["CONGRATULATIONS"]) is None
    main.attach_baked_animation(result, generated)
    assert result.get("animation_url") is None
    assert result["animation_clips"] == [
        {
            "gloss": "CONGRATULATIONS",
            "url": "/animations/anim_gloss_congratulations.json",
        }
    ]


def test_sentence_match_plays_the_whole_sentence_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_hi_how_are_you.json")

    result = {"gloss_sequence": ["NAMASTE", "YOU", "HOW"]}
    main.attach_baked_animation(
        result,
        {
            "method": "direct_lookup",
            "matched_sentence": "Hi how are you",
            "landmark_file": "hi_how_are_you_landmarks.json",
        },
    )

    assert result["animation_url"] == "/animations/anim_hi_how_are_you.json"
    assert "animation_clips" not in result


def test_sentence_match_exposes_source_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_hi_how_are_you.json")
    monkeypatch.setattr(
        main,
        "sentence_source_video",
        lambda sentence, landmark_file: (
            (sentence, "clip.MP4")
            if sentence == "Hi how are you" and landmark_file
            else None
        ),
    )

    result = {
        "gloss_sequence": ["NAMASTE", "YOU", "HOW"],
        "animation": {"clip_playlist": [{"gloss": "YOU"}]},
    }
    main.attach_baked_animation(
        result,
        {
            "method": "direct_lookup",
            "matched_sentence": "Hi how are you",
            "landmark_file": "hi_how_are_you_landmarks.json",
        },
    )

    assert result["animation_url"] == "/animations/anim_hi_how_are_you.json"
    assert result["animation"]["sentence_source"] == {
        "sentence": "Hi how are you",
        "clip_url": "/sentence_clips/Hi%20how%20are%20you/clip.MP4",
        "landmark_file": "hi_how_are_you_landmarks.json",
    }


def test_novel_sentence_plays_gloss_clips_in_signing_order(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _touch(tmp_path, "anim_gloss_my.json")
    _touch(tmp_path, "anim_gloss_name.json")

    result = {"gloss_sequence": ["MY", "NAME", "RAHUL"]}
    main.attach_baked_animation(result, {"method": "t5"})

    assert result.get("animation_url") is None
    assert result["animation_clips"] == [
        {"gloss": "MY", "url": "/animations/anim_gloss_my.json"},
        {"gloss": "NAME", "url": "/animations/anim_gloss_name.json"},
    ]


def test_multiword_gloss_maps_to_one_baked_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _touch(tmp_path, "anim_gloss_thank_you.json")

    result = {"gloss_sequence": ["THANK YOU"]}
    main.attach_baked_animation(result, {"method": "word_by_word"})

    assert result["animation_clips"] == [
        {"gloss": "THANK YOU", "url": "/animations/anim_gloss_thank_you.json"}
    ]


def test_punctuated_gloss_uses_the_landmark_derived_bake(tmp_path, monkeypatch):
    """The baker names clips after sanitised landmark files, not raw tokens.

    "x-ray" is baked as anim_gloss_x_ray_hyphen.json; asking for
    anim_gloss_x-ray.json would drop a sign that exists.
    """
    import animation_resolver

    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _touch(tmp_path, "anim_gloss_x_ray_hyphen.json")
    monkeypatch.setattr(
        animation_resolver,
        "resolve_gloss_token",
        lambda token: {"landmark_clip_url": "/landmarks/gloss_x_ray_hyphen.json"},
    )

    result = {"gloss_sequence": ["X-RAY"]}
    main.attach_baked_animation(result, {"method": "word_by_word"})

    assert result["animation_clips"] == [
        {"gloss": "X-RAY", "url": "/animations/anim_gloss_x_ray_hyphen.json"}
    ]


def test_sentence_match_without_a_bake_falls_back_to_gloss_clips(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _touch(tmp_path, "anim_gloss_help.json")

    result = {"gloss_sequence": ["ME", "HELP"]}
    main.attach_baked_animation(
        result,
        {
            "method": "rag",
            "matched_sentence": "help me please",
            "landmark_file": "help_me_please_landmarks.json",
        },
    )

    assert result.get("animation_url") is None
    assert result["animation_clips"] == [
        {"gloss": "HELP", "url": "/animations/anim_gloss_help.json"}
    ]


def test_motionless_sentence_clip_falls_back_to_gloss_clips(tmp_path, monkeypatch):
    """A rest take is present but signs nothing; compose the real gloss clips."""
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_are_you_free_today.json", degrees=10)
    _write_clip(tmp_path, "anim_gloss_today.json")
    _write_clip(tmp_path, "anim_gloss_you.json")
    _write_clip(tmp_path, "anim_gloss_free.json")

    result = {"gloss_sequence": ["TODAY", "YOU", "FREE"]}
    generated = {
        "method": "direct_lookup",
        "matched_sentence": "are you free today",
        "landmark_file": "are_you_free_today_landmarks.json",
    }
    main.attach_baked_animation(result, generated)

    assert main.sentence_hit_from_generated(
        generated, ["TODAY", "YOU", "FREE"]
    ) is None
    assert result.get("animation_url") is None
    assert [clip["gloss"] for clip in result["animation_clips"]] == [
        "TODAY", "YOU", "FREE",
    ]


def test_motionless_sentence_clip_is_kept_without_a_gloss_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)
    _write_clip(tmp_path, "anim_lonely_sign.json", degrees=5)

    result = {"gloss_sequence": ["LONELY"]}
    generated = {
        "method": "direct_lookup",
        "matched_sentence": "lonely sign",
        "landmark_file": "lonely_sign_landmarks.json",
    }
    main.attach_baked_animation(result, generated)

    assert result["animation_url"] == "/animations/anim_lonely_sign.json"


def test_no_bake_leaves_the_result_without_animation(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ANIMATIONS_DIR", tmp_path)

    result = {"gloss_sequence": ["BLOCKCHAIN"]}
    main.attach_baked_animation(result, {"method": "word_by_word"})

    assert "animation_url" not in result
    assert "animation_clips" not in result
