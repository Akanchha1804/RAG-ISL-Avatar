"""Add body anchors to existing per-gloss hand clips without changing handshape.

Example: python scripts/add_gloss_pose.py --gloss my --gloss name
Preserves the cleaned hand frames, original frame indices, and their timing.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def merge_pose(hands, extracted):
    if (hands["width"], hands["height"]) != (extracted["width"], extracted["height"]):
        raise ValueError("Source dimensions changed; cannot align body and hand coordinates")
    if not math.isclose(hands["fps"], extracted["fps"], rel_tol=1e-4):
        raise ValueError("Source frame rate changed; cannot align frames")
    if hands["video_name"] != extracted["video_name"]:
        raise ValueError("Body and hands must come from the same video")
    poses = {f["frame_index"]: f.get("pose") for f in extracted["frames"]}
    frames = []
    for frame in hands["frames"]:
        if frame["frame_index"] not in poses:
            raise ValueError("A cleaned hand frame has no corresponding source frame")
        frames.append({**frame, "pose": poses[frame["frame_index"]]})
    count = sum(f["pose"] is not None for f in frames)
    if not frames or count / len(frames) < 0.8:
        raise ValueError("Body pose available on fewer than 80% of the kept hand frames")
    return {**hands, "frames": frames, "has_pose": True, "pose_frames": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloss", action="append", default=[])
    parser.add_argument("--all", action="store_true",
                        help="add pose to every ready gloss clip")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip clips already present in output_landmarks_pose")
    args = parser.parse_args()
    words = list(args.gloss)
    if args.all:
        mapping = json.loads((ROOT / "ISL_MediaPipe/gloss_landmarks.json").read_text())
        words += sorted(
            word for word, entry in mapping.items()
            if isinstance(entry, dict) and entry.get("status") == "ready"
        )
    # Preserve order but drop duplicates.
    words = list(dict.fromkeys(word.lower() for word in words))
    if not words:
        raise SystemExit("nothing to do: pass --gloss or --all")

    # Lazy import keeps frame-alignment logic testable without MediaPipe.
    from extract_pose_hands import make_landmarkers, process_video
    mapping = json.loads((ROOT / "ISL_MediaPipe/gloss_landmarks.json").read_text())
    target_dir = ROOT / "ISL_MediaPipe/output_landmarks_pose"
    # This pass only merges body anchors into an existing hand clip, so the
    # hand predictor would be dead weight. Pose-only is the same output.
    _, pose_model = make_landmarkers(include_hands=False)
    failures = []
    try:
        with tempfile.TemporaryDirectory(prefix="isl-gloss-pose-") as temp:
            for index, word in enumerate(words):
                try:
                    entry = mapping[word]
                    if entry.get("status") != "ready":
                        raise ValueError(f"No ready hand clip for {word}")
                    source = ROOT / "ISL_MediaPipe/output_landmarks" / entry["file"]
                    target = target_dir / source.name
                    if args.skip_existing and target.exists():
                        print(f"{word}: already has pose, skipped")
                        continue
                    hands = json.loads(source.read_text())
                    video = ROOT / "Dataset/data/cislr/CISLR_v1.5-a_videos" / hands["video_name"]
                    if not video.exists():
                        raise FileNotFoundError(f"source video missing: {video}")
                    # Pose-only pass: passing None skips the hand model, which
                    # halves the runtime and cannot change the pose values.
                    raw = process_video(video, None, pose_model, Path(temp),
                                        output_name=f"raw_{index}.json", timestamp_offset=index * 10_000_000)
                    merged = merge_pose(hands, json.loads(raw.read_text()))
                    target.parent.mkdir(exist_ok=True)
                    target.write_text(json.dumps(merged), encoding="utf-8")
                    print(f"{word}: body anchors on {merged['pose_frames']}/{len(merged['frames'])} kept frames -> {target}")
                except Exception as exc:  # one bad clip must not stop the batch
                    failures.append((word, str(exc)))
                    print(f"{word}: FAILED - {exc}")
    finally:
        pose_model.close()

    if failures:
        print(f"\n{len(failures)} gloss(es) could not get pose:")
        for word, reason in failures:
            print(f"  {word}: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
