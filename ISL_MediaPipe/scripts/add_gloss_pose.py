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
    parser.add_argument("--gloss", action="append", required=True)
    args = parser.parse_args()
    # Lazy import keeps frame-alignment logic testable without MediaPipe.
    from extract_pose_hands import make_landmarkers, process_video
    mapping = json.loads((ROOT / "ISL_MediaPipe/gloss_landmarks.json").read_text())
    hand_model, pose_model = make_landmarkers()
    try:
        with tempfile.TemporaryDirectory(prefix="isl-gloss-pose-") as temp:
            for index, word in enumerate(args.gloss):
                entry = mapping[word.lower()]
                if entry.get("status") != "ready":
                    raise ValueError(f"No ready hand clip for {word}")
                source = ROOT / "ISL_MediaPipe/output_landmarks" / entry["file"]
                hands = json.loads(source.read_text())
                video = ROOT / "Dataset/data/cislr/CISLR_v1.5-a_videos" / hands["video_name"]
                raw = process_video(video, hand_model, pose_model, Path(temp),
                                    output_name=f"raw_{index}.json", timestamp_offset=index * 10_000_000)
                merged = merge_pose(hands, json.loads(raw.read_text()))
                target = ROOT / "ISL_MediaPipe/output_landmarks_pose" / source.name
                target.parent.mkdir(exist_ok=True)
                target.write_text(json.dumps(merged), encoding="utf-8")
                print(f"{word}: body anchors on {merged['pose_frames']}/{len(merged['frames'])} kept frames -> {target}")
    finally:
        hand_model.close()
        pose_model.close()


if __name__ == "__main__":
    main()
