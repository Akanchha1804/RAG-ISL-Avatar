"""Build the avatar's idle pose from the baked clips.

The web player shows a rest pose when a sentence has no baked sign. The VRM
file's own rest pose is a T-pose, which reads as a broken avatar rather than
as "nothing signed". Every baked clip opens on the signer's ready stance, so
the chordal mean of frame 0 across the baked animations is a real observed
stance (arms down, shoulders relaxed) instead of an invented one.

Run after any re-bake (the bake overwrites every clip):

    python make_idle_pose.py

Writes backend/animations/anim_rest.json in the same frame convention as every
other baked clip (VRM/glTF bone frame), so the player applies it through the
normal bone path with no special case.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ANIMATIONS_DIR = Path(__file__).resolve().parent / "animations"
OUT_PATH = ANIMATIONS_DIR / "anim_rest.json"


def chordal_mean(quats: list[tuple[float, float, float, float]]):
    """Mean of unit quaternions, resolved to one hemisphere first.

    A plain component mean of q and -q cancels, so every quaternion is
    flipped to agree with the first one before summing.
    """
    ref = quats[0]
    sx = sy = sz = sw = 0.0
    for x, y, z, w in quats:
        if x * ref[0] + y * ref[1] + z * ref[2] + w * ref[3] < 0:
            x, y, z, w = -x, -y, -z, -w
        sx += x
        sy += y
        sz += z
        sw += w
    n = math.sqrt(sx * sx + sy * sy + sz * sz + sw * sw)
    if n < 1e-9:
        return ref
    return (sx / n, sy / n, sz / n, sw / n)


def main() -> int:
    files = sorted(
        p for p in ANIMATIONS_DIR.glob("anim_*.json") if p.name != OUT_PATH.name
    )
    if not files:
        print(f"[IdlePose] no baked clips in {ANIMATIONS_DIR}")
        return 1

    per_bone: dict[str, list[tuple[float, float, float, float]]] = {}
    order: list[str] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        frames = payload.get("frames") or []
        if not frames:
            continue
        for entry in frames[0].get("bones", []):
            rot = entry.get("rotation") or {}
            try:
                quat = (
                    float(rot["x"]),
                    float(rot["y"]),
                    float(rot["z"]),
                    float(rot["w"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if entry["name"] not in per_bone:
                per_bone[entry["name"]] = []
                order.append(entry["name"])
            per_bone[entry["name"]].append(quat)

    bones = [
        {"name": name, "rotation": dict(zip(("x", "y", "z", "w"), chordal_mean(per_bone[name])))}
        for name in order
        if per_bone[name]
    ]
    if not bones:
        print("[IdlePose] no bone data found")
        return 1

    payload = {
        "sentence": "rest",
        "fps": 25.0,
        "frameCount": 1,
        "duration": 0.0,
        "hasPose": False,
        "frames": [{"frame": 0, "bones": bones}],
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(
        f"[IdlePose] {len(bones)} bones from frame 0 of {len(files)} clips -> {OUT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
