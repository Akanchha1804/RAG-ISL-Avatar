"""Compare baked avatar motion with the source hand that produced it.

For every per-gloss bake, measure which arm actually moves and how much of the
clip is motionless. This separates three failure modes that all look like "the
avatar is stuck / doing the wrong thing":

  * a long motionless stretch inside the clip (dead footage in the source);
  * the moving arm disagreeing with the hand the source clip shows;
  * both arms moving on a sign that is single-handed in the source.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANIM = ROOT / "backend" / "animations"
LM = ROOT / "ISL_MediaPipe" / "output_landmarks"


def quat_angle(a, b):
    dot = abs(a["x"] * b["x"] + a["y"] * b["y"] + a["z"] * b["z"] + a["w"] * b["w"])
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.degrees(math.acos(dot))


def bone_map(frame):
    return {b["name"]: b["rotation"] for b in (frame.get("bones") or []) if b.get("name")}


def side_speed(frames, side):
    total = 0.0
    prev = None
    for f in frames:
        bm = bone_map(f)
        cur = {n: r for n, r in bm.items() if n.startswith(side)}
        if prev is not None:
            for n, r in cur.items():
                if n in prev:
                    total += quat_angle(prev[n], r)
        prev = cur
    return total


def moving_ratio(frames, threshold=0.25):
    """Share of frames whose largest bone change exceeds threshold degrees."""
    moving = 0
    prev = None
    for f in frames:
        bm = bone_map(f)
        if prev is not None:
            change = max((quat_angle(prev[n], r) for n, r in bm.items() if n in prev), default=0.0)
            if change > threshold:
                moving += 1
        prev = bm
    return moving / max(1, len(frames) - 1)


def longest_still_run(frames, threshold=0.25):
    """Longest run of consecutive frames with almost no bone change."""
    best = run = 0
    prev = None
    for f in frames:
        bm = bone_map(f)
        if prev is not None:
            change = max((quat_angle(prev[n], r) for n, r in bm.items() if n in prev), default=0.0)
            if change <= threshold:
                run += 1
                best = max(best, run)
            else:
                run = 0
        prev = bm
    return best


def source_single_hand(gloss):
    p = LM / f"gloss_{gloss}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    labels = []
    for f in d.get("frames") or []:
        hs = [h for h in (f.get("hands") or []) if h.get("landmarks")]
        if len(hs) == 1:
            labels.append(hs[0].get("handedness"))
    if not labels:
        return None
    return max(set(labels), key=labels.count)


rows = []
for p in sorted(ANIM.glob("anim_gloss_*.json")):
    gloss = p.stem[len("anim_gloss_"):]
    d = json.loads(p.read_text(encoding="utf-8"))
    frames = d.get("frames") or []
    fps = d.get("fps") or 25.0
    if len(frames) < 2:
        continue
    left = side_speed(frames, "Left")
    right = side_speed(frames, "Right")
    rows.append(
        {
            "gloss": gloss,
            "fps": fps,
            "frames": len(frames),
            "dur": len(frames) / fps if fps else 0,
            "left": left,
            "right": right,
            "moving": moving_ratio(frames),
            "still": longest_still_run(frames),
            "source_side": source_single_hand(gloss),
        }
    )

print("== clips with the longest motionless run (looks frozen) ==")
for r in sorted(rows, key=lambda x: -x["still"])[:20]:
    print(
        f"  {r['gloss']:16s} still={r['still']:3d}/{r['frames']:3d} "
        f"({r['still'] / r['fps']:4.2f}s) moving={r['moving']:.2f} "
        f"L={r['left']:6.0f} R={r['right']:6.0f} src={r['source_side']}"
    )

print("\n== mostly motionless clips (moving share < 0.35) ==")
for r in sorted(rows, key=lambda x: x["moving"])[:20]:
    print(
        f"  {r['gloss']:16s} moving={r['moving']:.2f} still={r['still']:3d} "
        f"dur={r['dur']:4.2f} L={r['left']:6.0f} R={r['right']:6.0f} src={r['source_side']}"
    )

print("\n== moving arm vs source hand ==")
disagree = []
for r in rows:
    if r["source_side"] not in ("Left", "Right"):
        continue
    if max(r["left"], r["right"]) < 1e-6:
        continue
    avatar = "Left" if r["left"] > r["right"] else "Right"
    if avatar != r["source_side"]:
        disagree.append((r, avatar))
for r, avatar in sorted(disagree, key=lambda t: -max(t[0]["left"], t[0]["right"]))[:25]:
    print(
        f"  {r['gloss']:16s} source={r['source_side']:5s} avatar={avatar:5s} "
        f"L={r['left']:7.0f} R={r['right']:7.0f} dur={r['dur']:4.2f}"
    )
print("disagreements:", len(disagree), "of", sum(1 for r in rows if r["source_side"] in ("Left", "Right")))

print("\n== both arms move on a single-handed source ==")
both = []
for r in rows:
    if r["source_side"] not in ("Left", "Right"):
        continue
    if r["left"] > 0.15 * max(r["left"], r["right"]) and r["right"] > 0.15 * max(r["left"], r["right"]):
        both.append(r)
for r in sorted(both, key=lambda x: -min(x["left"], x["right"]))[:20]:
    print(
        f"  {r['gloss']:16s} src={r['source_side']:5s} L={r['left']:7.0f} R={r['right']:7.0f} dur={r['dur']:4.2f}"
    )
print("both-arm clips on single-handed source:", len(both))
