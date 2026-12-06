import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANIM = ROOT / "backend" / "animations"
LM = ROOT / "ISL_MediaPipe" / "output_landmarks"
EVAL = ROOT / "backend" / "eval" / "avatar_vs_signer.json"

print("== clip health ==")
rows = []
mismatch = []
nan = []
for p in sorted(ANIM.glob("anim_gloss_*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    frames = d.get("frames") or []
    fps = d.get("fps") or 0
    dur = d.get("duration") or 0
    bones = len(frames[0].get("bones", [])) if frames else 0
    rows.append((p.stem[len("anim_gloss_"):], len(frames), fps, dur, bones, bool(d.get("hasPose"))))
    if d.get("sentence") != p.stem:
        mismatch.append((p.name, d.get("sentence")))
    for f in frames:
        for b in f.get("bones", []):
            r = b.get("rotation", {})
            if any(not isinstance(r.get(k), (int, float)) for k in "xyzw"):
                nan.append((p.name, f.get("frame"), b.get("name")))
                break
        else:
            continue
        break

durs = [r[3] for r in rows if r[3]]
print("clips", len(rows), "duration median", round(statistics.median(durs), 2), "max", round(max(durs), 2))
print("longest:")
for r in sorted(rows, key=lambda x: -x[3])[:12]:
    print(" ", r[0], "frames", r[1], "fps", r[2], "dur", round(r[3], 2), "bones", r[4], "pose", r[5])
print("shortest:")
for r in sorted(rows, key=lambda x: x[3])[:6]:
    print(" ", r[0], "frames", r[1], "fps", r[2], "dur", round(r[3], 2), "bones", r[4], "pose", r[5])
print("sentence-field mismatches", len(mismatch), mismatch[:8])
print("non-numeric rotations", len(nan), nan[:5])
print("hasPose true", sum(1 for r in rows if r[5]), "of", len(rows))

print("\n== per-gloss fidelity (lowest within_10deg) ==")
ev = json.loads(EVAL.read_text(encoding="utf-8"))
per = ev.get("per_gloss", [])
for g in sorted(per, key=lambda x: x.get("within_10deg", 0))[:20]:
    print(f"  {g['gloss']:16s} within10={g['within_10deg']:.2f} within20={g['within_20deg']:.2f} mae={g['mae']:5.1f} frames={g['frames']}")
print("\n== per-gloss fidelity (highest mae) ==")
for g in sorted(per, key=lambda x: -x.get("mae", 0))[:15]:
    print(f"  {g['gloss']:16s} mae={g['mae']:5.1f} within10={g['within_10deg']:.2f} frames={g['frames']}")

print("\n== mapping uid duplicates ==")
m = json.loads((ROOT / "ISL_MediaPipe" / "gloss_landmarks.json").read_text(encoding="utf-8"))
by_uid = {}
for k, v in m.items():
    if isinstance(v, dict) and v.get("uid"):
        by_uid.setdefault(v["uid"], []).append(k)
dups = {u: ks for u, ks in by_uid.items() if len(ks) > 1}
print("duplicate uids", len(dups), list(dups.items())[:10])
print("mapping ready", sum(1 for v in m.values() if isinstance(v, dict) and v.get("status") == "ready"))
print("bakes", len(rows))

print("\n== animation_eval ==")
ae = json.loads((ROOT / "backend" / "eval" / "results" / "animation_eval.json").read_text(encoding="utf-8"))
print(json.dumps({k: ae[k] for k in ae if k != "missing_landmark_top"}, indent=2)[:1200])
print("missing top:", ae.get("missing_landmark_top", [])[:10])
