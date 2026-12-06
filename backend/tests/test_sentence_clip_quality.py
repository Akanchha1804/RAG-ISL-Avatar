"""The sentence-clip quality gate.

Regression guard for "the avatar does nothing on are you free today": that
sentence's corpus take is a rest recording, so the baked clip moves the arms
by only ~31 degrees and must be rejected in favour of the per-gloss clips.
"""

from pathlib import Path

from sentence_clip_quality import has_identifiable_signing, max_motion_degrees

ANIMATIONS = Path(__file__).resolve().parents[1] / "animations"


def test_rest_take_is_not_accepted_as_a_sign():
    clip = ANIMATIONS / "anim_are_you_free_today.json"
    assert clip.is_file()
    assert max_motion_degrees(clip) < 40
    assert not has_identifiable_signing(clip)


def test_real_sentence_clip_is_accepted():
    clip = ANIMATIONS / "anim_help_me.json"
    assert clip.is_file()
    assert has_identifiable_signing(clip)


def test_missing_clip_is_not_signing():
    clip = ANIMATIONS / "anim_does_not_exist.json"
    assert max_motion_degrees(clip) == 0
    assert not has_identifiable_signing(clip)
