"""Measure MediaPipe hand-landmark accuracy on the FreiHAND evaluation split.

FreiHAND ships 3D annotations (21 joints, metres, camera space) and the camera
intrinsics for 3,960 real RGB images, so it is the one labelled reference
available for the hand model used by this project. This script projects the
annotations into the image, runs the same ``hand_landmarker.task`` the
pipeline uses, and reports 2D and 3D joint error.

Two configurations are measured:

* ``image`` - one hand per frame, no tracking. The per-frame ceiling.
* ``video`` - ``num_hands=2`` and the 0.5 confidences used by
  ``scripts/extract_pose_hands.py``, frames fed as a stream. This is the
  configuration the corpus was extracted with, but the FreiHAND images are
  unrelated, so tracking has nothing real to follow; treat it as a stress
  test, not the corpus rate.

The detection is never selected using the ground truth: when two hands are
returned, the higher ``handedness`` score is scored.

Download the evaluation archive (758 MB) from
https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip

Usage (ISL_MediaPipe venv, which has OpenCV and MediaPipe):
    python scripts/eval_freihand.py --zip C:\\path\\FreiHAND_pub_v2_eval.zip
    python scripts/eval_freihand.py --zip ... --samples 500 --json out.json
"""

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "ISL_MediaPipe" / "models" / "hand_landmarker.task"


def load_gt(zf):
    xyz = np.array(json.loads(zf.read("evaluation_xyz.json")), dtype=np.float64)
    k = np.array(json.loads(zf.read("evaluation_K.json")), dtype=np.float64)
    names = sorted(
        n for n in zf.namelist()
        if n.startswith("evaluation/rgb/") and n.lower().endswith(".jpg")
    )
    return xyz, k, names


def project(points, k):
    projected = (k @ points.T).T
    return projected[:, :2] / projected[:, 2:3]


def similarity_align(src, dst):
    """Least-squares rotation + uniform scale + translation, src -> dst."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    s = src - mu_s
    d = dst - mu_d
    h = s.T @ d
    u, sv, vt = np.linalg.svd(h)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, sign])
    rotation = vt.T @ correction @ u.T
    scale = (sv * np.array([1.0, 1.0, sign])).sum() / (s ** 2).sum()
    return scale * (s @ rotation.T) + mu_d


def errors_2d(hand_xy, gt_xy):
    return np.linalg.norm(hand_xy - gt_xy, axis=1)


def errors_3d(world, gt):
    root_relative = np.linalg.norm(
        (world - world[0]) - (gt - gt[0]), axis=1
    )
    aligned = np.linalg.norm(similarity_align(world, gt) - gt, axis=1)
    return root_relative, aligned


def summarise(values, thresholds):
    values = np.asarray(values, dtype=np.float64)
    out = {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "n": int(values.size),
    }
    for threshold in thresholds:
        out[f"pck_{threshold:g}"] = float((values <= threshold).mean())
    return out


def image_run(zf, xyz, k, names, limit):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    rows = []
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for index in sample_indices(len(names), limit):
            image = cv2.imdecode(
                np.frombuffer(zf.read(names[index]), np.uint8), cv2.IMREAD_COLOR
            )
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            gt = xyz[index]
            if not result.hand_landmarks or not result.hand_world_landmarks:
                rows.append({"index": index, "detected": False})
                continue
            # Highest-score detection, never chosen with the ground truth.
            best = max(
                range(len(result.hand_landmarks)),
                key=lambda i: (result.handedness[i][0].score
                               if result.handedness else 0.0),
            )
            hand_xy = np.array(
                [[p.x * image.shape[1], p.y * image.shape[0]]
                 for p in result.hand_landmarks[best]]
            )
            world = np.array(
                [[p.x, p.y, p.z] for p in result.hand_world_landmarks[best]]
            )
            gt_xy = project(gt, k[index])
            e2 = errors_2d(hand_xy, gt_xy)
            root, aligned = errors_3d(world, gt)
            rows.append({
                "index": index,
                "detected": True,
                "err2d": e2.tolist(),
                "err2d_rel": (e2 / image.shape[1] * 100).tolist(),
                "err3d_root": root.tolist(),
                "err3d_aligned": aligned.tolist(),
            })
    return rows


def video_run(zf, xyz, k, names, limit):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    rows = []
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for step, index in enumerate(sample_indices(len(names), limit)):
            image = cv2.imdecode(
                np.frombuffer(zf.read(names[index]), np.uint8), cv2.IMREAD_COLOR
            )
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                step * 40,  # 25 fps
            )
            gt = xyz[index]
            if not result.hand_landmarks or not result.hand_world_landmarks:
                rows.append({"index": index, "detected": False})
                continue
            best = max(
                range(len(result.hand_landmarks)),
                key=lambda i: (result.handedness[i][0].score
                               if result.handedness else 0.0),
            )
            hand_xy = np.array(
                [[p.x * image.shape[1], p.y * image.shape[0]]
                 for p in result.hand_landmarks[best]]
            )
            world = np.array(
                [[p.x, p.y, p.z] for p in result.hand_world_landmarks[best]]
            )
            gt_xy = project(gt, k[index])
            e2 = errors_2d(hand_xy, gt_xy)
            root, aligned = errors_3d(world, gt)
            rows.append({
                "index": index,
                "detected": True,
                "multi": len(result.hand_landmarks),
                "err2d": e2.tolist(),
                "err2d_rel": (e2 / image.shape[1] * 100).tolist(),
                "err3d_root": root.tolist(),
                "err3d_aligned": aligned.tolist(),
            })
    return rows


def sample_indices(total, limit):
    if limit <= 0 or limit >= total:
        return list(range(total))
    step = total / limit
    return [int(i * step) for i in range(limit)]


def report(rows, label):
    detected = [r for r in rows if r["detected"]]
    print(f"\n[{label}] samples={len(rows)} detected={len(detected)} "
          f"({len(detected) / len(rows) * 100:.1f}%)")
    if not detected:
        return {"samples": len(rows), "detected": 0}
    e2 = np.concatenate([r["err2d"] for r in detected])
    e2rel = np.concatenate([r["err2d_rel"] for r in detected])
    root = np.concatenate([r["err3d_root"] for r in detected])
    aligned = np.concatenate([r["err3d_aligned"] for r in detected])
    result = {
        "samples": len(rows),
        "detected": len(detected),
        "detection_rate": len(detected) / len(rows),
        "err2d_px": summarise(e2, (5, 10, 15, 20, 25)),
        "err2d_pct": summarise(e2rel, (1, 2, 3, 5)),
        "err3d_root_mm": summarise(root * 1000, (20, 30, 50)),
        "err3d_aligned_mm": summarise(aligned * 1000, (20, 30, 50)),
        "per_joint_2d_px": [float(v) for v in e2.reshape(-1, 21).mean(axis=0)],
        "per_joint_3d_mm": [float(v) for v in (aligned.reshape(-1, 21) * 1000).mean(axis=0)],
    }
    s2 = result["err2d_px"]
    print(f"  2D px      mean {s2['mean']:.2f}  median {s2['median']:.2f}  "
          f"p90 {s2['p90']:.2f}  PCK@10 {s2['pck_10'] * 100:.1f}%  "
          f"PCK@20 {s2['pck_20'] * 100:.1f}%")
    s2r = result["err2d_pct"]
    print(f"  2D % width median {s2r['median']:.2f}%  PCK@2% {s2r['pck_2'] * 100:.1f}%  "
          f"PCK@3% {s2r['pck_3'] * 100:.1f}%")
    sr = result["err3d_root_mm"]
    print(f"  3D root    mean {sr['mean']:.2f} mm  median {sr['median']:.2f}  "
          f"PCK@30 {sr['pck_30'] * 100:.1f}%  PCK@50 {sr['pck_50'] * 100:.1f}%")
    sa = result["err3d_aligned_mm"]
    print(f"  3D aligned mean {sa['mean']:.2f} mm  median {sa['median']:.2f}  "
          f"PCK@30 {sa['pck_30'] * 100:.1f}%  PCK@50 {sa['pck_50'] * 100:.1f}%")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as zf:
        xyz, k, names = load_gt(zf)
        print(f"images={len(names)} annotations={len(xyz)} model={MODEL.name}")
        image_rows = image_run(zf, xyz, k, names, args.samples)
        video_rows = video_run(zf, xyz, k, names, args.samples)

    payload = {
        "dataset": "FreiHAND_pub_v2_eval",
        "model": MODEL.name,
        "samples": args.samples,
        "image": report(image_rows, "image: 1 hand, per frame"),
        "video": report(video_rows, "video: 2 hands, production confidences"),
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
