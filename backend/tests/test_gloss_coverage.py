"""Coverage gate: every curated gloss target has a baked avatar animation.

The source-signer panel can show a CISLR reference clip for any sign in the
inventory, but the 3D avatar only plays a Unity bake. When those diverge, the
UI correctly reports a missing sign (this happened with LATE and AGAIN: the
source clips existed, the avatar bakes did not). This test keeps the curated
target list and the bake directory from drifting apart.
"""

from pathlib import Path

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
