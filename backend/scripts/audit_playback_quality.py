"""Per-clip playback audit: dead time, hand coverage, side swaps, motion.

Reads the landmark clips (what the bake retargets) and the baked animations
(what the browser plays) and reports the properties that make the avatar look
stuck or wrong even when a clip exists for every gloss.
"""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LM = ROOT / "ISL_MediaPipe" / "output_landmarks"
ANIM = ROOT / "backend" / "animations"
MAP = ROOT / "ISL_MediaPipe" / "gloss_landmarks.json"


def hand_count(frame):
    return sum(1 for h in (frame.get("hands") or []) if h and h.get("landmarks"))


def hand_presence(frames):
    return [hand_count(f) for f in frames]


def wrist_xy(frame):
    pts = []
    for h in frame.get("hands") or []:
        lm = h.get("landmarks") or []
        if lm:
            pts.append((lm[0].get("x"), lm[0].get("y"), h.get("handedness")))
    return pts


rows = []
for p in sorted(LM.glob("gloss_*.json")):
    gloss = p.stem[len("gloss_"):]
    anim = ANIM / f"anim_gloss_{gloss}.json"
    if not anim.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    frames = d.get("frames") or []
    fps = d.get("fps") or 25.0
    presence = hand_presence(frames)
    first = next((i for i, c in enumerate(presence) if c), None)
    last = next((len(presence) - 1 - i for i, c in enumerate(reversed(presence)) if c), None)
    two = sum(1 for c in presence if c >= 2)
    one = sum(1 for c in presence if c == 1)
    zero = sum(1 for c in presence if c == 0)
    # wrist travel between consecutive frames that both have a hand
    travel = []
    prev = None
    for f in frames:
        pts = wrist_xy(f)
        if not pts:
            prev = None
            continue
        cur = pts[0]
        if prev and cur[2] == prev[2]:
            travel.append(math.dist(cur[:2], prev[:2]))
        prev = cur
    # side flips: dominant handedness of the single hand changes
    sides = [h.get("handedness") for f in frames for h in (f.get("hands") or []) if h.get("landmarks")]
    flips = sum(1 for a, b in zip(sides, sides[1:]) if a and b and a != b)

    ad = json.loads(anim.read_text(encoding="utf-8"))
    rows.append(
        {
            "gloss": gloss,
            "frames": len(frames),
            "fps": fps,
            "dur": len(frames) / fps if fps else 0,
            "lead": (first or 0) / fps if fps else 0,
            "tail": ((len(frames) - 1 - last) if last is not None else len(frames)) / fps if fps else 0,
            "zero": zero,
            "one": one,
            "two": two,
            "flips": flips,
            "travel": statistics.median(travel) if travel else 0,
            "anim_dur": ad.get("duration") or 0,
            "anim_frames": len(ad.get("frames") or []),
            "hasPose": bool(ad.get("hasPose")),
        }
    )

print("== dead lead-in / tail (seconds of no detected hand) ==")
for r in sorted(rows, key=lambda x: -(x["lead"] + x["tail"]))[:20]:
    print(
        f"  {r['gloss']:16s} dur={r['dur']:5.2f} lead={r['lead']:5.2f} tail={r['tail']:5.2f} "
        f"zero={r['zero']:3d} one={r['one']:3d} two={r['two']:3d} pose={r['hasPose']}"
    )

print("\n== clips with no hand at all ==")
for r in rows:
    if r["zero"] == r["frames"]:
        print("  ", r["gloss"], r["frames"], "frames")

print("\n== clips that are mostly one-handed ==")
for r in sorted(rows, key=lambda x: -(x["one"] / max(1, x["frames"])))[:15]:
    print(f"  {r['gloss']:16s} one={r['one']:3d}/{r['frames']:3d} two={r['two']:3d} zero={r['zero']:3d}")

print("\n== handedness flips ==")
for r in sorted(rows, key=lambda x: -x["flips"])[:15]:
    print(f"  {r['gloss']:16s} flips={r['flips']:3d} frames={r['frames']}")

print("\n== low motion (median wrist travel px/frame) ==")
for r in sorted(rows, key=lambda x: x["travel"])[:20]:
    print(f"  {r['gloss']:16s} travel={r['travel']:.4f} dur={r['dur']:5.2f} zero={r['zero']:3d}")

print("\n== pose clips ==")
for r in rows:
    if r["hasPose"]:
        print("  ", r)

m = json.loads(MAP.read_text(encoding="utf-8"))
print("\n== mapping entries for the longest clips ==")
for r in sorted(rows, key=lambda x: -x["dur"])[:8]:
    print("  ", r["gloss"], json.dumps(m.get(r["gloss"])))
