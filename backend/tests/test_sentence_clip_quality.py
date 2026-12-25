"""The sentence-clip quality gate.

Regression guard for "the avatar does nothing on are you free today": that
sentence's corpus take is a rest recording, so the baked clip moves the arms
by only ~31 degrees and must be rejected in favour of the per-gloss clips.

The rest take is kept as a fixture (tests/fixtures/anim_rest_take.json)
because the live animation is now baked from a take that does sign - the gate
must keep rejecting the original artefact without depending on which take is
currently mapped.
"""

import json
import math
from pathlib import Path

from sentence_clip_quality import has_identifiable_signing, max_motion_degrees

ROOT = Path(__file__).resolve().parents[2]
ANIMATIONS = ROOT / "backend" / "animations"
SIGN_BAKE = ROOT / "ISL-3D Avatar" / "Assets" / "Editor" / "SignBake.cs"
REST_TAKE = Path(__file__).resolve().parent / "fixtures" / "anim_rest_take.json"


def max_bone_step_degrees(clip_path):
    """Largest single-frame local rotation step of any bone in a baked clip."""
    data = json.loads(Path(clip_path).read_text(encoding="utf-8"))
    frames = [
        {
            bone["name"]: (
                bone["rotation"]["x"], bone["rotation"]["y"],
                bone["rotation"]["z"], bone["rotation"]["w"],
            )
            for bone in frame.get("bones") or []
        }
        for frame in data.get("frames") or []
    ]
    worst = 0.0
    for prev, cur in zip(frames, frames[1:]):
        for name, q in cur.items():
            if name not in prev:
                continue
            dot = abs(sum(a * b for a, b in zip(prev[name], q)))
            dot = min(1.0, max(-1.0, dot))
            worst = max(worst, math.degrees(2.0 * math.acos(dot)))
    return worst


def test_rest_take_is_not_accepted_as_a_sign():
    assert REST_TAKE.is_file()
    assert max_motion_degrees(REST_TAKE) < 40
    assert not has_identifiable_signing(REST_TAKE)


def test_real_sentence_clip_is_accepted():
    clip = ANIMATIONS / "anim_help_me.json"
    assert clip.is_file()
    assert has_identifiable_signing(clip)


def test_missing_clip_is_not_signing():
    clip = ANIMATIONS / "anim_does_not_exist.json"
    assert max_motion_degrees(clip) == 0
    assert not has_identifiable_signing(clip)


def test_reentry_easing_never_edits_measured_frames():
    """The hand re-entry ramp may only touch frames before the reappearance.

    The old implementation slerped frames *after* the first detection
    (`i + k`), rewriting measured motion and tearing >150 degree local steps
    out of the winning clips. Guard both the loop direction and the explicit
    measured-frame check in the baker source.
    """
    source = SIGN_BAKE.read_text(encoding="utf-8")
    start = source.index("static void EaseHandReentry")
    body = source[start:start + 2600]
    assert "for (var k = start; k < i; k++)" in body
    assert "if (has[k]) continue;" in body
    assert "i + k" not in body
    assert "frames[i + k]" not in body


def test_reentry_clips_have_no_artificial_single_frame_snap():
    """Rebaked clips whose hand reappears after a long gap stay continuous.

    The pre-fix ramp produced 153-161 degree single-frame hand snaps on
    thank-you-so-much / which-college and a no-ease hold produced 162 on
    feeling-cold. The only clip still over 150 is the measured source flip in
    serve_the_food / i_am_afraid_of_that, which is left as measured.
    """
    limits = {
        "anim_thank_you_so_much.json": 120.0,
        "anim_which_college_school_are_you_from.json": 130.0,
        "anim_i_am_feeling_cold.json": 120.0,
        "anim_i_am_afraid_of_that.json": 150.0,
    }
    for name, limit in limits.items():
        clip = ANIMATIONS / name
        assert clip.is_file(), name
        assert max_bone_step_degrees(clip) < limit, name
