"""The landmark audit must measure the right things, and the corpus must pass.

``eval/audit_landmark_accuracy.py`` reports detection coverage, label
hygiene, hand-vs-pose wrist agreement and temporal jitter. None of those is
ground-truth accuracy - the source videos are unlabelled - so the tests here
pin the metric behaviour and the corpus bounds rather than an "accuracy"
number. Ground-truth accuracy is measured separately on FreiHAND by
``ISL_MediaPipe/scripts/eval_freihand.py``.
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend" / "eval"))
import audit_landmark_accuracy as audit  # noqa: E402

LANDMARKS = REPO / "ISL_MediaPipe" / "output_landmarks"
POSE_LANDMARKS = REPO / "ISL_MediaPipe" / "output_landmarks_pose"


def _point(x=0.0, y=0.0):
    return {"x": x, "y": y, "z": 0.0}


def _hand(label="Right", x=0.30, y=0.50):
    return {
        "handedness": label,
        "handedness_score": 0.9,
        "landmarks": [_point(x, y) for _ in range(21)],
    }


def _pose():
    points = [_point() for _ in range(33)]
    points[11] = _point(0.40, 0.50)  # left shoulder
    points[12] = _point(0.60, 0.50)  # right shoulder -> width 0.2
    points[15] = _point(0.35, 0.60)  # left wrist
    points[16] = _point(0.30, 0.50)  # right wrist
    return {"landmarks": points, "world": []}


def _clip(frames, fps=25.0):
    return {"fps": fps, "frames": frames}


def _frame(hands, pose=True):
    return {"hands": hands, "pose": _pose() if pose else None}


def test_metric_helpers():
    values = [0.0, 0.1, 0.2, 0.3, 0.4]
    assert audit.fraction_below(values, 0.2) == pytest.approx(0.6)
    assert audit.percentiles(values)["p50"] == pytest.approx(0.2)
    assert audit.dist2(_point(0, 0), _point(3, 4)) == pytest.approx(5.0)


def test_a_clean_static_clip_scores_zero_error():
    frames = [_frame([_hand("Right", 0.30, 0.50)]) for _ in range(10)]
    row = audit.audit_clip(_clip(frames))

    assert row["frames"] == 10
    assert row["hand_frames"] == 10
    assert row["hands_1"] == 10
    assert row["hands_0"] == 0
    assert row["label_ok"] == 10
    assert row["label_bad"] == 0
    assert row["label_flip_clip"] is False
    assert row["duplicate_label_frames"] == 0
    # Wrist is exactly on the pose wrist -> ratio 0.
    assert all(v == pytest.approx(0.0) for v in row["wrist_raw"])
    # A static clip has no curvature and therefore no jitter.
    assert row["jitter_raw"] and all(
        v == pytest.approx(0.0) for v in row["jitter_raw"]
    )
    assert row["longest_interior_gap"] == 0


def test_a_wrong_side_label_is_counted_against_the_pose():
    # Label says Right, but the wrist sits on the left pose wrist.
    frame = _frame([_hand("Right", 0.35, 0.60)])
    row = audit.audit_clip(_clip([frame]))
    assert row["label_bad"] == 1
    assert row["label_ok"] == 0


def test_interior_gap_is_separated_from_a_trailing_gap():
    hands = [_frame([_hand("Right", 0.30, 0.50)]) for _ in range(4)]
    empty = [_frame([], pose=False) for _ in range(2)]
    clip = _clip(hands + empty + hands + empty)
    row = audit.audit_clip(clip)

    # The 2-frame hole in the middle is missing footage; the 2-frame hole at
    # the end is just where the clip stopped.
    assert row["longest_gap"] == 2
    assert row["longest_interior_gap"] == 2
    assert row["empty_frames"] == 4
    assert row["hands_0"] == 4


def test_a_gap_shorter_than_the_hold_is_still_reported():
    hands = [_frame([_hand("Right", 0.30, 0.50)]) for _ in range(3)]
    empty = [_frame([], pose=False)]
    row = audit.audit_clip(_clip(hands + empty + hands))
    assert row["longest_gap"] == 1
    assert row["longest_interior_gap"] == 1  # the 0.5 s rule is applied by the caller


def test_label_flip_is_mscoped_to_single_handed_clips():
    flipped = [
        _frame([_hand("Right", 0.30, 0.50)]),
        _frame([_hand("Left", 0.35, 0.60)]),
    ] * 5
    row = audit.audit_clip(_clip(flipped))
    assert row["label_flip_clip"] is True
    assert row["label_flip_transitions"] >= 1

    # A genuinely two-handed clip may alternate the hand that is visible.
    mixed = []
    for i in range(10):
        mixed.append(_frame([_hand("Right", 0.30, 0.50)] if i % 2 else
                            [_hand("Left", 0.35, 0.60)]))
        mixed.append(_frame([_hand("Right", 0.30, 0.50),
                             _hand("Left", 0.35, 0.60)]))
        mixed.append(_frame([_hand("Right", 0.30, 0.50),
                             _hand("Left", 0.35, 0.60)]))
    row = audit.audit_clip(_clip(mixed))
    assert row["single_share"] < 0.5
    assert row["label_flip_clip"] is False


def test_duplicate_label_frame_is_flagged():
    frame = _frame([_hand("Left", 0.30, 0.50), _hand("Left", 0.60, 0.50)])
    row = audit.audit_clip(_clip([frame]))
    assert row["duplicate_label_frames"] == 1


def _load_clip(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def _gloss_files():
    if not POSE_LANDMARKS.is_dir():
        return []
    return sorted(POSE_LANDMARKS.glob("gloss_*.json"))


def _sentence_files():
    if not LANDMARKS.is_dir():
        return []
    return sorted(LANDMARKS.glob("*_landmarks.json"))


def test_the_pose_enriched_gloss_corpus_is_complete():
    files = _gloss_files()
    if len(files) <= 150:
        pytest.skip("pose-enriched gloss corpus is generated locally, not checked in")
    rows = [audit.audit_clip(_load_clip(p)) for p in files]

    summary = audit.aggregate(rows)
    assert summary["pose_frame_rate"] == pytest.approx(1.0), (
        "every gloss frame should have a pose")
    assert summary["hand_frame_rate"] > 0.95
    assert summary["clips_with_label_flip"] == 0, (
        "clean the pose files with clean_landmarks.py")
    assert summary["duplicate_label_frames"] == 0
    assert summary["label_agreement"] > 0.95
    assert summary["wrist_ratio"]["p50"] < 0.10
    assert summary["wrist_ratio"]["p90"] < 0.25


def test_the_sentence_corpus_has_no_missing_footage():
    files = _sentence_files()
    assert len(files) > 90, "sentence landmark corpus looks truncated"
    rows = [audit.audit_clip(_load_clip(p)) for p in files]
    summary = audit.aggregate(rows)

    assert summary["hand_frame_rate"] > 0.90
    assert summary["clips_with_label_flip"] == 0
    assert summary["duplicate_label_frames"] == 0
    # Same 0.5 s rule as clean_landmarks.MAX_GAP_SECONDS.
    assert summary["longest_gap_seconds"] < 0.5


def _world_hands(clip):
    for frame in clip.get("frames") or []:
        for hand in frame.get("hands") or []:
            if hand.get("world"):
                yield hand["world"]


def test_the_sentence_pose_corpus_carries_metric_hand_landmarks():
    """Fingers are built from the metric world landmarks, not the image z.

    98 of the 101 shipped sentence clips had no `world` hand landmarks: their
    finger directions came from the image-only z, which the retargeter
    documents as about a third of the true depth. That is what made the
    fingers splay and close at random on a held sign, so a clip without world
    landmarks is not usable for handshape.
    """
    files = [p for p in sorted(POSE_LANDMARKS.glob("*_landmarks.json"))]
    assert len(files) > 90, "sentence pose corpus looks truncated"
    missing = [p.name for p in files if not any(_world_hands(_load_clip(p)))]
    assert not missing, (
        f"{len(missing)} of {len(files)} sentence pose clips have no world hand "
        f"landmarks: {missing[:5]}")


def test_the_sentence_pose_corpus_has_a_stable_palm():
    """A held sign must not spin the palm frame 40 degrees every frame.

    The retargeter aims every finger from the palm frame, so palm-normal jitter
    is finger flop. Stabilisation halves the median; this bounds it corpus-wide.
    """
    import math

    steps_by_clip = []
    for path in sorted(POSE_LANDMARKS.glob("*_landmarks.json")):
        normals = []
        for frame in _load_clip(path).get("frames") or []:
            hand = next((h for h in frame.get("hands") or []
                         if h.get("handedness") == "Right"), None)
            if not hand or not hand.get("world"):
                continue
            w = hand["world"]
            if len(w) < 18:
                continue
            a = [w[5][k] - w[0][k] for k in ("x", "y", "z")]
            b = [w[17][k] - w[0][k] for k in ("x", "y", "z")]
            n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                 a[0] * b[1] - a[1] * b[0]]
            norm = math.sqrt(sum(v * v for v in n))
            if norm < 1e-9:
                continue
            normals.append([v / norm for v in n])
        steps = []
        for p, q in zip(normals, normals[1:]):
            dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(p, q))))
            steps.append(math.degrees(math.acos(dot)))
        if len(steps) >= 10:
            steps.sort()
            steps_by_clip.append(steps[len(steps) // 2])

    assert len(steps_by_clip) > 80, "too few sentence clips carry a palm frame"
    steps_by_clip.sort()
    median = steps_by_clip[len(steps_by_clip) // 2]
    assert median < 12.0, f"median palm-normal step is {median:.1f} deg/frame"
