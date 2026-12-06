"""Quality check for baked sentence clips.

A baked sentence clip can be present, download successfully and still show no
sign: the ISL-CSLTR mapping points at one take per sentence, and a few of those
takes are rest recordings where the signer stands with their hands clasped at
the waist for the whole clip (for example "are you free today (2).mp4"). The
bake is valid JSON with the right frame count, but almost every bone rotation
is constant, so the Unity player has nothing to animate.

`has_identifiable_signing` measures how far the arm and hand bones travel from
the clip's first frame. A real sign moves them by a visible amount; a clip that
never exceeds `MIN_SIGN_MOTION_DEGREES` is treated as having no sign, and the
caller falls back to the per-gloss clips instead of playing a motionless
recording.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

# Arm + hand bones are the ones a viewer reads as signing. Torso/head motion is
# deliberately ignored: a signer shifting their weight is not a sign.
MOTION_BONES = (
    "LeftUpperArm",
    "LeftLowerArm",
    "LeftHand",
    "RightUpperArm",
    "RightLowerArm",
    "RightHand",
)

# Largest rotation excursion (degrees, from the first frame) that still counts
# as "no identifiable sign". Real sentence clips in the corpus reach 40-180
# degrees; the static "are you free today" take peaks at 31 degrees.
MIN_SIGN_MOTION_DEGREES = 40.0


def _angle_between(a: dict, b: dict) -> float:
    """Angle in degrees between two unit quaternions."""
    dot = abs(
        a["x"] * b["x"]
        + a["y"] * b["y"]
        + a["z"] * b["z"]
        + a["w"] * b["w"]
    )
    return 2.0 * math.degrees(math.acos(max(-1.0, min(1.0, dot))))


@lru_cache(maxsize=256)
def _motion_degrees(path: str, _mtime_ns: int) -> float:
    """Peak arm/hand rotation excursion in a baked clip, cached per file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0

    frames = data.get("frames") or []
    if not frames:
        return 0.0

    reference = {
        bone.get("name"): bone.get("rotation")
        for bone in (frames[0].get("bones") or [])
        if bone.get("name") in MOTION_BONES and bone.get("rotation")
    }
    if not reference:
        return 0.0

    peak = 0.0
    for frame in frames[1:]:
        for bone in frame.get("bones") or []:
            name = bone.get("name")
            if name not in reference:
                continue
            rotation = bone.get("rotation")
            if not rotation:
                continue
            peak = max(peak, _angle_between(reference[name], rotation))
    return peak


def max_motion_degrees(path) -> float:
    """Peak arm/hand rotation excursion for a baked clip (0 for invalid)."""
    path = Path(path)
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return 0.0
    return _motion_degrees(str(path), mtime_ns)


def has_identifiable_signing(path) -> bool:
    """True when the clip moves the arms/hands enough to read as a sign."""
    return max_motion_degrees(path) >= MIN_SIGN_MOTION_DEGREES
