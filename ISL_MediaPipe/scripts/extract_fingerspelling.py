"""Extract A-Z fingerspelling landmarks from the official ISLRTC alphabet video.

This is deliberately separate from the word-sign pipeline:

  * source segments come from ``fingerspelling_source.json``;
  * output goes to ``output_landmarks_pose_fingerspell/``;
  * it never writes ``gloss_landmarks.json`` or ``output_landmarks_pose/``;
  * every clip is cropped around the signer before MediaPipe runs, because the
    hands are only ~30 px in the full 1920x1080 frame and the hand detector
    misses most of them there.

The source video is not stored in the repository. Pass it with ``--video``:

    python scripts/extract_fingerspelling.py --video "path/to/islrtc_a_z.mp4"

Only the 26 clip segments are decoded, not the whole 143 s video.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bake_temp import bake_workspace  # noqa: E402
from extract_pose_hands import make_landmarkers, process_video  # noqa: E402
from retrim_fingerspelling import apply_hold_window  # noqa: E402

DEFAULT_SOURCE = PROJECT_DIR / "fingerspelling_source.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output_landmarks_pose_fingerspell"
MIN_CLIP_SECONDS = 1.00


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    segments = plan.get("segments")
    if not isinstance(segments, dict) or not segments:
        raise SystemExit(f"{path}: no segments")
    return plan


def crop_clip(source: Path, destination: Path, start: float, end: float,
              crop: dict) -> tuple[int, int, float]:
    """Write one cropped segment and return (frames, size, fps)."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x = int(crop["x"])
    y = int(crop["y"])
    size = int(crop["size"])
    if x < 0 or y < 0 or x + size > width or y + size > height:
        cap.release()
        raise SystemExit(
            f"crop {x},{y},{size} does not fit {width}x{height}"
        )

    first = max(0, int(round(start * fps)))
    last = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(round(end * fps)))
    if last - first < int(fps * MIN_CLIP_SECONDS):
        cap.release()
        raise SystemExit(
            f"segment {start:.2f}-{end:.2f}s is shorter than {MIN_CLIP_SECONDS}s"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size)
    )
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"cannot write {destination}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    written = 0
    try:
        while True:
            position = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if position >= last:
                break
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame[y:y + size, x:x + size])
            written += 1
    finally:
        writer.release()
        cap.release()
    if written == 0:
        raise SystemExit(f"segment {start:.2f}-{end:.2f}s produced no frames")
    return written, size, fps


def update_clip(path: Path, plan: dict, letter: str, segment: dict) -> int:
    """Apply the reviewed hold window and write the clip back."""
    data = json.loads(path.read_text(encoding="utf-8"))
    apply_hold_window(data, segment, plan["source"], letter)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return len(data["frames"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="path to the ISLRTC A-Z video")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--only", action="append", default=[],
                        help="letter to extract; repeatable (default: all)")
    args = parser.parse_args()

    source = Path(args.video).expanduser()
    if not source.is_file():
        raise SystemExit(f"missing video: {source}")
    plan = load_plan(Path(args.source))
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    wanted = {letter.upper() for letter in args.only} or set(plan["segments"])
    missing = wanted - set(plan["segments"])
    if missing:
        raise SystemExit(f"no segment for: {', '.join(sorted(missing))}")

    hand_landmarker, pose_landmarker = make_landmarkers()
    try:
        with bake_workspace("fingerspell-") as workspace:
            for index, letter in enumerate(sorted(wanted)):
                segment = plan["segments"][letter]
                clip_path = workspace / f"{letter.lower()}.mp4"
                frames, _size, fps = crop_clip(
                    source, clip_path, segment["start"], segment["end"],
                    plan["crop"],
                )
                print(f"{letter}: {frames} source frames", flush=True)
                landmark_path = process_video(
                    clip_path, hand_landmarker, pose_landmarker, output_dir,
                    output_name=f"fingerspell_{letter.lower()}.json",
                    timestamp_offset=index * 10_000_000,
                )
                kept = update_clip(landmark_path, plan, letter, segment)
                print(
                    f"{letter}: kept {kept} frames ({kept / fps:.2f}s)",
                    flush=True,
                )
    finally:
        hand_landmarker.close()
        pose_landmarker.close()

    print(f"wrote {len(wanted)} clips to {output_dir}")


if __name__ == "__main__":
    main()
