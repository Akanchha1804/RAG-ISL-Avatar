"""Audit the sentence-level bakes the avatar plays for exact corpus hits."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANIM = ROOT / "backend" / "animations"
LM = ROOT / "ISL_MediaPipe" / "output_landmarks"
POSE = ROOT / "ISL_MediaPipe" / "output_landmarks_pose"


def qa(a, b):
    d = abs(a["x"] * b["x"] + a["y"] * b["y"] + a["z"] * b["z"] + a["w"] * b["w"])
    return 2.0 * math.degrees(math.acos(max(-1.0, min(1.0, d))))


def bm(f):
    return {b["name"]: b["rotation"] for b in (f.get("bones") or []) if b.get("name")}


def still_run(frames, threshold=0.25):
    best = run = 0
    prev = None
    for f in frames:
        cur = bm(f)
        if prev is not None:
            change = max((qa(prev[n], r) for n, r in cur.items() if n in prev), default=0.0)
            if change <= threshold:
                run += 1
                best = max(best, run)
            else:
                run = 0
        prev = cur
    return best


rows = []
for p in sorted(ANIM.glob("anim_*.json")):
    name = p.stem[len("anim_"):]
    if name == "rest" or name.startswith("gloss_"):
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    frames = d.get("frames") or []
    fps = d.get("fps") or 25.0
    if not frames:
        continue
    src = POSE / f"{name}_landmarks.json"
    if not src.exists():
        src = LM / f"{name}_landmarks.json"
    src_pose = False
    if src.exists():
        s = json.loads(src.read_text(encoding="utf-8"))
        src_pose = bool(s.get("has_pose")) or any(f.get("pose") for f in (s.get("frames") or [])[:5])
    rows.append(
        {
            "name": name,
            "frames": len(frames),
            "fps": fps,
            "dur": len(frames) / fps if fps else 0,
            "still": still_run(frames),
            "hasPose": bool(d.get("hasPose")),
            "src_pose": src_pose,
        }
    )

print("sentence bakes:", len(rows))
print("\n== longest ==")
for r in sorted(rows, key=lambda x: -x["dur"])[:20]:
    print(f"  {r['name'][:48]:48s} dur={r['dur']:6.2f} frames={r['frames']:4d} still={r['still']:3d} pose={r['hasPose']} srcpose={r['src_pose']}")
print("\n== longest still run ==")
for r in sorted(rows, key=lambda x: -x["still"])[:20]:
    print(f"  {r['name'][:48]:48s} still={r['still']:3d} ({r['still'] / r['fps']:4.2f}s) dur={r['dur']:6.2f} pose={r['hasPose']} srcpose={r['src_pose']}")
print("\n== no pose ==")
for r in rows:
    if not r["hasPose"]:
        print(f"  {r['name'][:48]:48s} dur={r['dur']:6.2f} srcpose={r['src_pose']}")
