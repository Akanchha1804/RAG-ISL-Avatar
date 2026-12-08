"""Extract body pose and hand landmarks from the ISL-CSLTR videos.

The original pipeline used HandLandmarker alone, so every clip is hands only:
21 points per hand, no shoulder, no elbow, no torso. That is why the arm has to
be invented during retargeting. The source videos contain the full signer, so
this script runs PoseLandmarker alongside HandLandmarker on the same frames and
writes both.

Both MediaPipe world landmarks (metres, origin between the hips) and normalised
image landmarks are kept for the pose, because the world set supplies the depth
and scale the hand-only path had to guess. Hands get the same treatment: each
hand carries its own metric 3D set ("world"), so fingertips that point at the
camera keep their true depth instead of being flattened into the image plane.

Output goes to output_landmarks_pose/ by default, so the existing 288 hand-only
files stay untouched for comparison.

Usage:
    python scripts/extract_pose_hands.py --video "path/to/clip.mp4"
    python scripts/extract_pose_hands.py --sentence-mapping
    python scripts/extract_pose_hands.py --video clip.mp4 --overlay frame.png
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp

PROJECT_DIR = Path(__file__).resolve().parent.parent
HAND_MODEL = PROJECT_DIR / "models" / "hand_landmarker.task"
POSE_MODEL = PROJECT_DIR / "models" / "pose_landmarker_full.task"
DEFAULT_OUTPUT = PROJECT_DIR / "output_landmarks_pose"
DATASET_ROOT = (
    PROJECT_DIR.parent
    / "dataset" / "data" / "isl_csltr" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
)

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode


def make_landmarkers(include_hands=True):
    """Create the landmarkers used by the two extraction passes.

    Body-pose merging only needs pose landmarks; skipping the hand model in
    that pass roughly halves its cost and cannot change the pose values.
    """
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return (
        mp.tasks.vision.HandLandmarker.create_from_options(hand_options)
        if include_hands else None,
        mp.tasks.vision.PoseLandmarker.create_from_options(pose_options),
    )


def points(landmarks, world=False):
    out = []
    for lm in landmarks:
        p = {"x": lm.x, "y": lm.y, "z": lm.z}
        if world:
            p["visibility"] = getattr(lm, "visibility", None)
            p["presence"] = getattr(lm, "presence", None)
        out.append(p)
    return out


def process_video(video_path, hand_landmarker, pose_landmarker, output_dir,
                  output_name=None, overlay_path=None, timestamp_offset=0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    frame_index = 0
    previous = -1
    pose_frames = 0
    overview = None
    start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # The clips carry a rotation flag; OpenCV applies it, so trust the
        # decoded frame and refuse to write coordinates in the wrong space.
        if frame.shape[1] != width or frame.shape[0] != height:
            cap.release()
            raise SystemExit(
                f"{video_path.name}: decoded {frame.shape[1]}x{frame.shape[0]} "
                f"but metadata says {width}x{height}"
            )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(frame_index * 1000 / fps)
        if timestamp_ms <= previous:
            timestamp_ms = previous + 1
        previous = timestamp_ms
        stream_ts = timestamp_ms + timestamp_offset

        pose_result = pose_landmarker.detect_for_video(image, stream_ts)

        hands = []
        if hand_landmarker is not None:
            hand_result = hand_landmarker.detect_for_video(image, stream_ts)
            for i, hand in enumerate(hand_result.hand_landmarks):
                info = {"hand_index": i, "landmarks": points(hand)}
                # Metric 3D for the same 21 joints, in metres with the origin at
                # the hand's own centre. The image landmarks carry a z that is
                # only weakly scaled, which squashes fingertips that point at
                # the camera: measured 28 degrees of finger-direction error
                # against this set.
                if i < len(hand_result.hand_world_landmarks) and hand_result.hand_world_landmarks[i]:
                    info["world"] = points(hand_result.hand_world_landmarks[i], world=True)
                if i < len(hand_result.handedness) and hand_result.handedness[i]:
                    category = hand_result.handedness[i][0]
                    info["handedness"] = category.category_name
                    info["handedness_score"] = category.score
                hands.append(info)

        pose = None
        if pose_result.pose_landmarks:
            pose = {"landmarks": points(pose_result.pose_landmarks[0])}
            if pose_result.pose_world_landmarks:
                pose["world"] = points(pose_result.pose_world_landmarks[0], world=True)
            pose_frames += 1

        frames.append({
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "pose": pose,
            "hands": hands,
        })

        if overlay_path and pose and pose_frames == 1:
            overview = draw_overlay(frame, pose)
        frame_index += 1

    cap.release()

    if overview is not None:
        cv2.imwrite(str(overlay_path), overview)

    name = output_name or (video_path.stem + "_landmarks.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / name
    data = {
        "video_name": video_path.name,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "processed_frames": len(frames),
        "pose_frames": pose_frames,
        "has_pose": pose_frames > 0,
        "frames": frames,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(
        f"{video_path.name}: {len(frames)} frames, pose on {pose_frames}"
        f" ({100.0 * pose_frames / max(1, len(frames)):.0f}%), "
        f"{time.time() - start:.1f}s -> {output_path.name}"
    )
    return output_path


# Connections that matter for judging whether the arm is tracked, rather than
# all 35 pose edges.
ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def draw_overlay(frame, pose):
    out = frame.copy()
    h, w = out.shape[:2]
    lm = pose["landmarks"]
    for a, b in ARM_EDGES:
        pa = (int(lm[a]["x"] * w), int(lm[a]["y"] * h))
        pb = (int(lm[b]["x"] * w), int(lm[b]["y"] * h))
        cv2.line(out, pa, pb, (0, 255, 0), 2)
    for i, p in enumerate(lm):
        colour = (0, 0, 255) if i in (11, 12, 13, 14, 15, 16, 23, 24) else (255, 128, 0)
        cv2.circle(out, (int(p["x"] * w), int(p["y"] * h)), 3, colour, -1)
    return out


def videos_from_mapping():
    mapping_file = PROJECT_DIR / "sentence_mapping.json"
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    videos_dir = DATASET_ROOT / "Videos_Sentence_Level"
    items = []
    for sentence, meta in mapping.items():
        if meta.get("status") != "ready" or not meta.get("video_used"):
            continue
        video = videos_dir / sentence / meta["video_used"]
        items.append((video, meta["landmark_file"]))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="append", default=[],
                        help="video path; repeatable")
    parser.add_argument("--sentence-mapping", action="store_true",
                        help="process every ready sentence clip from sentence_mapping.json")
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--name", default=None,
                        help="output file name for a single --video job "
                             "(default: <video stem>_landmarks.json)")
    parser.add_argument("--overlay", default=None,
                        help="write a pose-overlay PNG of the first frame that has pose")
    args = parser.parse_args()

    for model in (HAND_MODEL, POSE_MODEL):
        if not model.exists():
            raise SystemExit(f"missing model: {model}")

    jobs = [(Path(v), None) for v in args.video]
    if args.sentence_mapping:
        jobs += videos_from_mapping()
    if not jobs:
        raise SystemExit("nothing to do: pass --video or --sentence-mapping")
    if args.name:
        if len(jobs) != 1:
            raise SystemExit("--name only makes sense with exactly one --video")

    output_dir = Path(args.out)
    if args.name:
        jobs = [(jobs[0][0], args.name)]
    hand_landmarker, pose_landmarker = make_landmarkers()
    stream_offset = 0
    try:
        for video, name in jobs:
            if not video.exists():
                print(f"skip (missing): {video}")
                continue
            overlay = Path(args.overlay) if args.overlay and len(jobs) == 1 else None
            process_video(video, hand_landmarker, pose_landmarker, output_dir,
                          output_name=name, overlay_path=overlay,
                          timestamp_offset=stream_offset)
            # One shared landmarker stream per run: timestamps must never go
            # backwards, so park the next video well past this one.
            stream_offset += 10_000_000
    finally:
        hand_landmarker.close()
        pose_landmarker.close()


if __name__ == "__main__":
    main()
