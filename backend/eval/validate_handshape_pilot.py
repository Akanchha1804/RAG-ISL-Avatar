"""Signed handshape checks for visibly reviewed pilot poses.

The standard angle-between-segments metric does not distinguish palmar curl,
hyperextension and sideways bending. These checks use the physical palm frame
and the distal-weighted mesh tip lengths of the shipped avatar.

The named source frames are narrow visual regression controls, not a claim
that every sign is linguistically valid.
"""
import math
import json
from pathlib import Path
import numpy as np
from compare_avatar_vs_signer import (
    ROOT, NAME_TO_IDX, DIST_AXIS, fk, qrot, unity_to_vrm,
)

RAW = ROOT / "ISL_MediaPipe" / "output_landmarks_pose"
ANIM = ROOT / "backend" / "animations"
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
TIP_RATIOS = (0.79, 1.17, 1.10, 1.07, 1.05)


def signed_flexion(segment, forward, palm, across):
    """Return signed curl and sideways angle. All three vectors are unit axes."""
    v = np.asarray(segment, dtype=float)
    v /= max(np.linalg.norm(v), 1e-12)
    flexion = math.degrees(math.atan2(np.dot(v, palm), np.dot(v, forward)))
    lateral = math.degrees(math.asin(np.clip(np.dot(v, across), -1, 1)))
    return flexion, lateral


def unit(a):
    return a / max(np.linalg.norm(a), 1e-12)


def avatar_tips(clip, frame, side):
    q = {
        unity_to_vrm(b["name"]): tuple(b["rotation"][k] for k in "xyzw")
        for b in clip["frames"][frame]["bones"]
    }
    rotations, positions = fk(q)
    prefix = "J_Bip_L_" if side == "Left" else "J_Bip_R_"
    wrist = np.asarray(positions[NAME_TO_IDX[prefix + "Hand"]])
    palm_length = np.linalg.norm(
        np.asarray(positions[NAME_TO_IDX[prefix + "Middle1"]]) - wrist
    )
    tips = []
    for name, ratio in zip(DIGITS, TIP_RATIOS):
        i2, i3 = (NAME_TO_IDX[prefix + name + str(n)] for n in (2, 3))
        length = np.linalg.norm(np.asarray(positions[i3]) - positions[i2]) * ratio
        direction = np.asarray(qrot(rotations[i3], DIST_AXIS[(side, name)]))
        tips.append(np.asarray(positions[i3]) + direction * length)
    return np.array(tips), palm_length


def source_tips(name, frame, side):
    source = json.loads((RAW / (name + ".json")).read_text(encoding="utf-8"))
    hand = next(h for h in source["frames"][frame]["hands"] if h["handedness"] == side)
    points = np.asarray([[p[k] for k in "xyz"] for p in hand.get("world", hand["landmarks"])])
    if not hand.get("world"):
        points *= [source["width"], source["height"], source["width"]]
    return points[[4, 8, 12, 16, 20]], np.linalg.norm(points[9] - points[0])


def verify_pilot():
    # POINT source frame 25 clearly shows thumb/index pinch. Require their
    # tips to be close, and not the thumb and an unrelated fingertip.
    name, frame, side = "gloss_point", 25, "Right"
    source, size = source_tips(name, frame, side)
    source_gap = np.linalg.norm(source[0] - source[1]) / size
    assert source_gap < 0.23, source_gap
    clip = json.loads((ANIM / ("anim_" + name + ".json")).read_text())
    tips, size = avatar_tips(clip, frame, side)
    gaps = np.linalg.norm(tips[1:] - tips[0], axis=1) / size
    assert gaps[0] < 0.16 and np.min(gaps[1:]) > gaps[0] + 0.10, gaps
    print("POINT: thumb-index gap", round(gaps[0] * size * 1000, 1), "mm")

    # OPEN and GOOD MORNING are visibly separated-finger controls. Require
    # each adjacent fingertip pair to remain apart, not hide in a mitten.
    for name, frame in (("gloss_open", 29), ("gloss_good_morning", 21)):
        source, size = source_tips(name, frame, "Right")
        source_gaps = np.linalg.norm(np.diff(source[1:], axis=0), axis=1) / size
        assert np.min(source_gaps) > 0.12, (name, source_gaps)
        clip = json.loads((ANIM / ("anim_" + name + ".json")).read_text())
        tips, size = avatar_tips(clip, frame, "Right")
        gaps = np.linalg.norm(np.diff(tips[1:], axis=0), axis=1) / size
        assert np.min(gaps) > 0.17, (name, gaps)
        print(name, "adjacent finger-tip gaps (mm)", np.round(gaps * size * 1000, 1))


if __name__ == "__main__":
    verify_pilot()
