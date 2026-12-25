"""Build pose+hand landmark clips for curated glosses that the CISLR CSV misses.

The corpus CSV points at the general CISLR sign dictionary, but the 101
ISL-CSLTR sentences also use word-level takes stored next to each sentence
video (for example ``do me a favour/favour.MP4``) and a handful of words
that only survive as extracted frame folders. This script accepts either a
video or a frame folder, runs the same two MediaPipe passes as the main
pipeline, and writes the merged pose clip the Unity bake reads.

    python scripts/build_curated_clips.py
    python scripts/build_curated_clips.py --only favour,dare
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2

# Also make the shared helper importable when this file is loaded as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bake_temp import bake_workspace

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
ROOT = PROJECT_DIR.parent
CORPUS = (
    ROOT
    / "Dataset/data/isl_csltr/ISL_CSLRT_Corpus/ISL_CSLRT_Corpus"
)
VIDEOS = CORPUS / "Videos_Sentence_Level"
FRAMES = CORPUS / "Frames_Word_Level"
CISLR_VIDEOS = ROOT / "Dataset/data/cislr/CISLR_v1.5-a_videos"
OUT_HANDS = PROJECT_DIR / "output_landmarks"
OUT_POSE = PROJECT_DIR / "output_landmarks_pose"
MAPPING = PROJECT_DIR / "gloss_landmarks.json"

# gloss key -> ("video", path) | ("frames", folder name) | ("cislr", uid)
SOURCES = {
    # General CISLR dictionary: the gloss exists there with a usable clip.
    "congratulations": ("cislr", "c9hrMSMJFgw"),
    "feel": ("cislr", "IommKlI9JqQ_1"),
    "sit": ("cislr", "2AGfP7x3obk_1"),
    "suffer": ("cislr", "1Zy29R7mOcM"),
    "a lot": ("cislr", "HwgChfSHtlI"),
    "enjoy": ("cislr", "T976ElYJ-qY"),
    "happen": ("cislr", "pKb4DHICBuo"),
    # Isolated word takes recorded next to the sentence videos.
    "favour": ("video", "do me a favour/favour.MP4"),
    "abuse": ("video", "do not abuse him/abuse.MP4"),
    "dare": ("video", "how dare you/dare.MP4"),
    "afraid": ("video", "i am afraid of that/afraid.MP4"),
    "dilemma": ("video", "i am in dilemma what to do/dilemma.MP4"),
    "softly": ("video", "speak softly/softly.MP4"),
    "truth": ("video", "tell me truth/truth.MP4"),
    "disappointed": ("video", "why are you disappointed/disappointed.MP4"),
    "care": ("video", "you do anything, i do not care/care.MP4"),
    "somehow": ("video", "i somehow got to know about it/somehow.MP4"),
    "career": ("video", "what have you planned for your career/MVI_6499.MP4"),
    "grateful": ("video", "i am really grateful/MVI_6104.MP4"),
    "some one": ("video", "i was stopped by some one/MVI_6504.MP4"),
    # Word-level signs that only exist as sparse extracted keyframes. They are
    # written at 8 fps so a 3-10 frame sequence lasts long enough to read.
    "class": ("frames", "CLASS"),
    "appreciate": ("frames", "APPRECIATE"),
    "prepare": ("frames", "PREPARE"),
    "anything": ("frames", "ANYTHING"),
    "sure": ("frames", "SURE"),
    "number": ("frames", "NUMBER"),
    "so much": ("frames", "SO MUCH"),
}


def slug(key: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in key.lower()).strip("_")


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def video_from_frames(folder: Path, destination: Path) -> Path:
    images = sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=natural_key,
    )
    # The corpus ships a few tiny placeholder/blank frames next to the real
    # keyframes; they carry no sign and only lower the detection rate.
    real = [p for p in images if p.stat().st_size >= 20_000]
    if len(real) >= 3:
        images = [p for p in images if p.stat().st_size >= 20_000]
    if not images:
        raise SystemExit(f"no frames in {folder}")
    first = cv2.imread(str(images[0]))
    if first is None:
        raise SystemExit(f"cannot read {images[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (width, height)
    )
    if not writer.isOpened():
        raise SystemExit(f"cannot write {destination}")
    try:
        for image_path in images:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()
    return destination


def resolve(key: str, temp_dir: Path) -> Path:
    kind, value = SOURCES[key]
    if kind == "cislr":
        return CISLR_VIDEOS / f"{value}.mp4"
    if kind == "video":
        return VIDEOS / value
    return video_from_frames(FRAMES / value, temp_dir / f"{slug(key)}.mp4")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma-separated gloss keys")
    args = parser.parse_args()
    wanted = [w.strip().lower() for w in args.only.split(",") if w.strip()]
    keys = [k for k in SOURCES if not wanted or k in wanted]

    from batch_process import clean_frames, interpolate_gaps
    from add_gloss_pose import merge_pose
    from clean_landmarks import clean_dataset
    from extract_pose_hands import make_landmarkers, process_video as extract_pose
    from stabilize_landmarks import stabilize

    # One hands+pose pass gives the body anchors and the metric hand world set
    # together, so every kept hand detection keeps its 3D handshape.
    hand_model, pose_model = make_landmarkers()
    mapping = json.loads(MAPPING.read_text(encoding="utf-8")) if MAPPING.exists() else {}
    OUT_HANDS.mkdir(exist_ok=True)
    OUT_POSE.mkdir(exist_ok=True)
    ts_offset = 0
    failures = []

    try:
        with bake_workspace("isl-curated-") as temp_dir:
            for index, key in enumerate(keys, start=1):
                name = f"gloss_{slug(key)}.json"
                try:
                    video = resolve(key, temp_dir)
                    if not video.exists():
                        raise FileNotFoundError(f"source missing: {video}")
                    raw_path = extract_pose(
                        video, hand_model, pose_model, temp_dir,
                        output_name=f"raw_{index}.json", timestamp_offset=ts_offset,
                    )
                    ts_offset += 10_000_000
                    raw = json.loads(raw_path.read_text(encoding="utf-8"))
                    found = sum(1 for f in raw["frames"] if f.get("hands"))
                    data, _start, _end = clean_frames(raw)
                    data = interpolate_gaps(data)
                    clean_dataset(data)
                    merged = merge_pose(data, raw)
                    stabilize(merged)
                    # The image-landmark median can move two detections of the
                    # same hand within the hygiene merge distance, so run the
                    # repair pass once more on the final clip.
                    clean_dataset(merged)
                    hands_after = sum(1 for f in merged["frames"] if f["hands"])
                    total = len(merged["frames"]) or 1
                    rate = hands_after / total
                    minimum = 3 if SOURCES[key][0] == "frames" else 5
                    if hands_after < minimum or rate < 0.10:
                        raise ValueError(f"too little motion ({hands_after}/{total})")
                    hands_only = {
                        **merged,
                        "frames": [
                            {k: v for k, v in f.items() if k != "pose"}
                            for f in merged["frames"]
                        ],
                    }
                    (OUT_HANDS / name).write_text(json.dumps(hands_only), encoding="utf-8")
                    (OUT_POSE / name).write_text(json.dumps(merged), encoding="utf-8")
                    mapping[key] = {
                        "status": "ready",
                        "file": name,
                        # The reference panel must show the recording the bake
                        # came from, so uid is the source clip's stem.
                        "uid": video.stem,
                        "source": "cislr" if SOURCES[key][0] == "cislr" else "isl_csltr",
                        "frame_count": len(merged["frames"]),
                        "hands_frames": hands_after,
                        "detection_rate": round(rate, 4),
                        "pose_frames": merged.get("pose_frames", 0),
                    }
                    print(f"[{index}/{len(keys)}] {key}: {found}/{raw['processed_frames']} "
                          f"hands, {len(merged['frames'])} kept -> {name}")
                except Exception as exc:  # keep going; report at the end
                    failures.append((key, str(exc)))
                    print(f"[{index}/{len(keys)}] {key}: FAILED {exc}")
    finally:
        hand_model.close()
        pose_model.close()

    MAPPING.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"\ndone={len(keys) - len(failures)} failed={len(failures)} mapping={MAPPING}")
    for key, reason in failures:
        print(f"  {key}: {reason}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
