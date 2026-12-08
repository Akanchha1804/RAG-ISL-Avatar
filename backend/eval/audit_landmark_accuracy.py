"""Audit the extracted MediaPipe landmarks against ground truth and for quality.

Two kinds of evidence are produced:

**Accuracy against ground truth** is measured by
``ISL_MediaPipe/scripts/eval_freihand.py`` on the FreiHAND evaluation split,
which ships 2D and 3D hand annotations. That script needs OpenCV and
MediaPipe, so it lives with the extraction pipeline; this one is the corpus
audit that runs in the backend environment.

**Corpus quality** is what this script measures on the clips the avatar
actually plays. It cannot report "accuracy" because the ISL-CSLTR videos have
no landmark ground truth, so it reports measurable proxies:

* detection coverage - frames with 0/1/2 hands, pose coverage, longest gap;
* tracker consistency - handedness label flips and duplicate detections;
* cross-model agreement - image-plane distance between the MediaPipe hand
  wrist and the MediaPipe pose wrist, in shoulder widths. This is one model
  checking another, not ground truth;
* temporal stability - second difference (jitter) of landmarks normalised by
  shoulder width.

Usage:
    python eval/audit_landmark_accuracy.py
    python eval/audit_landmark_accuracy.py --dir ..\\ISL_MediaPipe\\output_landmarks
    python eval/audit_landmark_accuracy.py --json eval/results/landmark_audit.json

Exit code 0 always: this is a report, not a gate. ``backend/tests/
test_landmark_accuracy.py`` holds the regression thresholds.
"""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DIR = ROOT / "ISL_MediaPipe" / "output_landmarks_pose"

# Pose landmark indices (MediaPipe BlazePose, 33 points).
POSE_L_WRIST, POSE_R_WRIST = 15, 16
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE = {
    "Left": {"wrist": POSE_L_WRIST, "index": 19, "pinky": 17, "thumb": 21},
    "Right": {"wrist": POSE_R_WRIST, "index": 20, "pinky": 18, "thumb": 22},
}

# Mirrors clean_landmarks.SINGLE_MAJORITY: below this share of single-hand
# frames the clip is genuinely two-handed, so alternating labels are the
# signer switching hands, not a tracker flip.
SINGLE_MAJORITY = 0.5


def _xy(point):
    return float(point["x"]), float(point["y"])


def dist2(a, b):
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(ax - bx, ay - by)


def _valid_hand(hand):
    return (
        isinstance(hand, dict)
        and len(hand.get("landmarks") or []) == 21
        and hand.get("handedness") in ("Left", "Right")
    )


def _pose_points(frame):
    pose = ((frame or {}).get("pose") or {}).get("landmarks")
    if not pose or len(pose) < 23:
        return None
    return pose


def _shoulder_width(pose):
    """Image-plane shoulder width; the natural scale for a distant signer."""
    if not pose:
        return None
    width = dist2(pose[POSE_L_SHOULDER], pose[POSE_R_SHOULDER])
    return width if width > 1e-6 else None


def percentiles(values, points=(0.5, 0.9, 0.95, 0.99)):
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "p" + str(int(p * 100)): ordered[min(len(ordered) - 1, int(p * len(ordered)))]
        for p in points
    }


def fraction_below(values, threshold):
    return sum(1 for v in values if v <= threshold) / len(values) if values else 0.0


def audit_clip(dataset):
    """Return quality metrics for one landmark JSON object.

    ``wrist_raw`` is the hand-wrist to nearest-pose-wrist distance divided by
    shoulder width, computed only on frames where both a valid hand and a
    33-point pose exist. ``jitter_raw`` is the second difference of each
    landmark over consecutive single-hand frames, also in shoulder widths;
    smooth signing has small curvature, tracker noise does not. The raw lists
    are used for the corpus aggregate and stripped before JSON output.
    """
    frames = dataset.get("frames") or []
    fps = float(dataset.get("fps") or 25.0)
    result = {
        "frames": len(frames),
        "fps": fps,
        "hand_frames": 0,
        "pose_frames": 0,
        "hands_1": 0,
        "hands_2": 0,
        "hands_0": 0,
        "duplicate_label_frames": 0,
        "label_ok": 0,
        "label_bad": 0,
        "longest_gap": 0,
        "wrist_raw": [],
        "jitter_raw": [],
        "single_labels": [],
    }
    if not frames:
        return result

    run = 0
    for frame in frames:
        hands = [h for h in (frame.get("hands") or []) if _valid_hand(h)]
        pose = _pose_points(frame)

        if pose:
            result["pose_frames"] += 1
        if not hands:
            result["hands_0"] += 1
            run += 1
            result["longest_gap"] = max(result["longest_gap"], run)
            continue
        run = 0
        result["hand_frames"] += 1

        labels = [h["handedness"] for h in hands]
        if len(labels) == 1:
            result["hands_1"] += 1
            result["single_labels"].append(labels[0])
        else:
            result["hands_2"] += 1
            if len(set(labels)) != len(labels):
                result["duplicate_label_frames"] += 1

        width = _shoulder_width(pose)
        if pose and width:
            for hand in hands:
                side = hand["handedness"]
                same = POSE[side]["wrist"]
                other = POSE["Right" if side == "Left" else "Left"]["wrist"]
                d_same = dist2(hand["landmarks"][0], pose[same])
                d_other = dist2(hand["landmarks"][0], pose[other])
                if d_same < d_other:
                    result["label_ok"] += 1
                else:
                    result["label_bad"] += 1
                result["wrist_raw"].append(min(d_same, d_other) / width)

    # Gap classification: a hole that runs to the end of the clip is not
    # missing footage, so it must not be counted against the clip. This
    # mirrors clean_landmarks.splice_long_gaps().
    holes = []
    run = 0
    for i, frame in enumerate(frames):
        if [h for h in (frame.get("hands") or []) if _valid_hand(h)]:
            if run:
                holes.append((i - run, run))
                run = 0
        else:
            run += 1
    if run:
        holes.append((len(frames) - run, run))
    interior = [n for start, n in holes if start > 0 and start + n < len(frames)]
    result["longest_interior_gap"] = max(interior) if interior else 0
    result["longest_interior_gap_seconds"] = round(
        result["longest_interior_gap"] / fps, 3
    )
    result["empty_frames"] = sum(n for _, n in holes)

    # Label hygiene is only meaningful on a strongly single-handed clip; in a
    # genuinely two-handed clip the signer may alternate hands. Same rule as
    # clean_landmarks.audit().
    singles = result["single_labels"]
    single_share = len(singles) / result["hand_frames"] if result["hand_frames"] else 0.0
    result["single_share"] = single_share
    result["label_flip_clip"] = bool(
        single_share >= SINGLE_MAJORITY and len(set(singles)) > 1
    )
    result["label_flip_transitions"] = (
        sum(1 for a, b in zip(singles, singles[1:]) if a != b)
        if result["label_flip_clip"]
        else 0
    )

    # Temporal stability: per label, over runs of frames with exactly one hand.
    tracks = {"Left": [], "Right": []}
    for frame in frames:
        hands = [h for h in (frame.get("hands") or []) if _valid_hand(h)]
        if len(hands) != 1:
            tracks = {"Left": [], "Right": []}
            continue
        hand = hands[0]
        tracks[hand["handedness"]].append(hand)
        tracks["Right" if hand["handedness"] == "Left" else "Left"] = []

    pose_scale = None
    for frame in frames:
        pose_scale = _shoulder_width(_pose_points(frame))
        if pose_scale:
            break

    for hands in tracks.values():
        if len(hands) < 3 or not pose_scale:
            continue
        scale = pose_scale
        for a, b, c in zip(hands, hands[1:], hands[2:]):
            for i in range(21):
                second = (
                    (a["landmarks"][i]["x"] - 2 * b["landmarks"][i]["x"] + c["landmarks"][i]["x"]) ** 2
                    + (a["landmarks"][i]["y"] - 2 * b["landmarks"][i]["y"] + c["landmarks"][i]["y"]) ** 2
                ) ** 0.5
                result["jitter_raw"].append(second / scale)

    result["longest_gap_seconds"] = round(result["longest_gap"] / fps, 3)
    return result


def summarise_clip(row):
    """Public per-clip view: raw lists replaced by percentiles."""
    out = {
        k: v
        for k, v in row.items()
        if not k.endswith("_raw") and k != "single_labels"
    }
    wrist = row["wrist_raw"]
    jitter = row["jitter_raw"]
    out["wrist_ratio"] = percentiles(wrist) | {
        "n": len(wrist),
        "le_0.1": fraction_below(wrist, 0.1),
        "le_0.2": fraction_below(wrist, 0.2),
    }
    out["jitter"] = percentiles(jitter) | {"n": len(jitter)}
    return out


def aggregate(rows):
    """Summarise per-clip rows into the numbers reported in the docs."""
    total_frames = sum(r["frames"] for r in rows)
    hand_frames = sum(r["hand_frames"] for r in rows)
    pose_frames = sum(r["pose_frames"] for r in rows)
    label_ok = sum(r["label_ok"] for r in rows)
    label_bad = sum(r["label_bad"] for r in rows)
    gaps = [r["longest_interior_gap_seconds"] for r in rows if r["longest_interior_gap"]]
    wrist = [v for r in rows for v in r["wrist_raw"]]
    jitter = [v for r in rows for v in r["jitter_raw"]]

    return {
        "files": len(rows),
        "frames": total_frames,
        "hand_frames": hand_frames,
        "pose_frames": pose_frames,
        "hand_frame_rate": hand_frames / total_frames if total_frames else 0.0,
        "pose_frame_rate": pose_frames / total_frames if total_frames else 0.0,
        "hands_1": sum(r["hands_1"] for r in rows),
        "hands_2": sum(r["hands_2"] for r in rows),
        "hands_0": sum(r["hands_0"] for r in rows),
        "files_with_hands": sum(1 for r in rows if r["hand_frames"]),
        "label_agreement": label_ok / (label_ok + label_bad) if label_ok + label_bad else 0.0,
        "label_samples": label_ok + label_bad,
        "clips_with_label_flip": sum(1 for r in rows if r["label_flip_clip"]),
        "label_flip_transitions": sum(r["label_flip_transitions"] for r in rows),
        "duplicate_label_frames": sum(r["duplicate_label_frames"] for r in rows),
        "clips_with_duplicates": sum(1 for r in rows if r["duplicate_label_frames"]),
        "clips_with_gap": sum(1 for r in rows if r["longest_interior_gap"]),
        "longest_gap_seconds": max(gaps) if gaps else 0.0,
        "empty_frames": sum(r["empty_frames"] for r in rows),
        "wrist_ratio": percentiles(wrist) | {
            "n": len(wrist),
            "le_0.1": fraction_below(wrist, 0.1),
            "le_0.2": fraction_below(wrist, 0.2),
        },
        "jitter": percentiles(jitter) | {"n": len(jitter)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--pattern", default="*.json", help="filename glob, e.g. gloss_*.json")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    files = sorted(args.dir.glob(args.pattern))
    if not files:
        print(f"no JSON files under {args.dir}")
        return 0

    rows = []
    for path in files:
        dataset = json.loads(path.read_text(encoding="utf-8"))
        row = audit_clip(dataset)
        row["file"] = path.name
        rows.append(row)

    summary = aggregate(rows)
    wr = summary["wrist_ratio"]
    jt = summary["jitter"]

    print(f"files={summary['files']}  frames={summary['frames']}")
    print(
        f"hand coverage: {summary['hand_frames']}/{summary['frames']} frames "
        f"({summary['hand_frame_rate'] * 100:.1f}%), "
        f"1-hand {summary['hands_1']}, 2-hand {summary['hands_2']}, "
        f"0-hand {summary['hands_0']}"
    )
    print(
        f"pose coverage: {summary['pose_frames']}/{summary['frames']} frames "
        f"({summary['pose_frame_rate'] * 100:.1f}%)"
    )
    print(
        f"handedness: "
        + (
            f"{summary['label_agreement'] * 100:.1f}% agree with the nearer "
            f"pose wrist over {summary['label_samples']} hand instances; "
            if summary["label_samples"]
            else "no pose to check labels against; "
        )
        + f"{summary['clips_with_label_flip']} clips flip label "
        f"({summary['label_flip_transitions']} transitions); "
        f"{summary['duplicate_label_frames']} duplicate-label frames in "
        f"{summary['clips_with_duplicates']} clips"
    )
    if wr.get("n"):
        print(
            f"hand-vs-pose wrist: median {wr['p50']:.3f} sw, p90 {wr['p90']:.3f}, "
            f"p95 {wr['p95']:.3f}; "
            f"{wr['le_0.1'] * 100:.1f}% <= 0.1 sw, {wr['le_0.2'] * 100:.1f}% <= 0.2 sw "
            f"(n={wr['n']})"
        )
    else:
        print("hand-vs-pose wrist: no frames with both a hand and a pose")
    if jt.get("n"):
        print(
            f"temporal jitter (2nd difference): median {jt['p50']:.4f} sw, "
            f"p90 {jt['p90']:.4f}, p99 {jt['p99']:.4f} (n={jt['n']})"
        )
    print(
        f"gaps: {summary['clips_with_gap']} clips have an empty run; "
        f"longest {summary['longest_gap_seconds']:.2f} s"
    )

    worst = sorted(
        (r for r in rows if r["wrist_raw"]),
        key=lambda r: percentiles(r["wrist_raw"])["p50"],
        reverse=True,
    )[: args.top]
    if worst:
        print("\nweakest clips by median wrist disagreement:")
        for r in worst:
            stats = summarise_clip(r)["wrist_ratio"]
            print(
                f"  {r['file']}: {stats['p50']:.3f} sw "
                f"(p95 {stats['p95']:.3f}, frames {r['frames']})"
            )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "clips": [summarise_clip(r) for r in rows]}
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
