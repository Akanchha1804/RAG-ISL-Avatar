"""The landmark corpus must stay free of the artefacts that broke the avatar.

The retargeters cluster detections and ignore the handedness label precisely
because the shipped clips could not be trusted, but the data itself was left
dirty: 79 of 184 per-gloss clips flipped a hand's label mid-clip and 113
reported one physical hand twice. ``ISL_MediaPipe/clean_landmarks.py`` repairs
those in place; this test is the gate that stops a re-generated corpus from
quietly reintroducing them.

It runs against the checked-in JSON, so it needs a full checkout (CI has one).
"""

import copy
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LANDMARKS = REPO / "ISL_MediaPipe" / "output_landmarks"

sys.path.insert(0, str(REPO / "ISL_MediaPipe"))
import clean_landmarks as cl  # noqa: E402  (path has to be set up first)


def _files() -> list[Path]:
    if not LANDMARKS.is_dir():
        return []
    return [
        p
        for p in sorted(LANDMARKS.glob("*.json"))
        if not p.name.endswith("_mapping.json")
    ]


_CACHE: dict = {}


def _audit_all() -> dict:
    """path -> list of hygiene problems, computed once per session."""
    if "audit" not in _CACHE:
        results = {}
        for path in _files():
            dataset = cl.json.loads(path.read_text(encoding="utf-8"))
            problems = cl.audit(dataset)
            if problems:
                results[path.name] = problems
        _CACHE["audit"] = results
    return _CACHE["audit"]


def _hand(label: str, x: float, y: float, score: float = 0.9) -> dict:
    point = {"x": x, "y": y, "z": 0.0}
    return {
        "handedness": label,
        "handedness_score": score,
        "landmarks": [dict(point) for _ in range(21)],
    }


def _dirty_clip() -> dict:
    """A clip with every artefact the cleaner exists for."""
    frames = []
    for i in range(10):
        # One flip at the end: the arm used to hop mid-sign.
        label = "Right" if i < 9 else "Left"
        frames.append({"hands": [_hand(label, 0.30 + i * 0.01, 0.50)]})
    # One hand reported twice, same label, 1 cm apart.
    frames.append({"hands": [_hand("Left", 0.40, 0.50), _hand("Left", 0.41, 0.50, 0.4)]})
    # A hallucinated second hand, far enough apart not to merge by distance.
    frames.append({"hands": [_hand("Right", 0.42, 0.50), _hand("Left", 0.46, 0.56, 0.3)]})
    return {"fps": 30.0, "frame_count": len(frames), "frames": frames}


def test_the_corpus_is_present():
    assert LANDMARKS.is_dir(), f"missing landmark directory: {LANDMARKS}"
    assert len(_files()) > 100, "landmark corpus looks truncated"


def test_every_clip_passes_the_hygiene_audit():
    dirty = _audit_all()
    assert not dirty, (
        f"{len(dirty)} clip(s) still carry tracker artefacts; run "
        f"`python ISL_MediaPipe/clean_landmarks.py --apply`:\n"
        + "\n".join(f"  {name}: {problems[:3]}" for name, problems in list(dirty.items())[:20])
    )


def test_the_cleaner_is_idempotent_on_the_shipped_clips():
    changed = {}
    for path in _files():
        dataset = cl.json.loads(path.read_text(encoding="utf-8"))
        stats = cl.clean_dataset(dataset)
        if any(stats.values()):
            changed[path.name] = stats
    assert not changed, f"cleaner would still change {len(changed)} clip(s): {list(changed)[:10]}"


def test_every_hand_has_21_landmarks():
    bad = []
    for path in _files():
        dataset = cl.json.loads(path.read_text(encoding="utf-8"))
        for i, frame in enumerate(dataset.get("frames") or []):
            for hand in frame.get("hands") or []:
                if len(hand.get("landmarks") or []) != 21:
                    bad.append(f"{path.name} frame {i}")
    assert not bad, f"malformed hands in {len(bad)} place(s): {bad[:10]}"


def test_the_audit_catches_the_artefacts():
    clip = _dirty_clip()
    problems = cl.audit(clip)
    assert any("flips" in p for p in problems), problems
    assert any("share a label" in p or "duplicate" in p for p in problems), problems


def test_the_cleaner_repairs_a_dirty_clip():
    clip = _dirty_clip()
    before = copy.deepcopy(clip)
    stats = cl.clean_dataset(clip)

    assert stats["merged"] >= 1, "duplicate detection was not merged"
    assert stats["dropped"] >= 1, "hallucinated second hand was not dropped"
    assert stats["relabelled"] >= 1, "flipping label was not stabilised"
    assert cl.audit(clip) == [], "cleaner left the clip dirty"
    assert before != clip, "cleaner reported changes but wrote none"

    # One hand per frame in a strongly single-handed clip, one label throughout.
    for frame in clip["frames"]:
        hands = frame["hands"]
        assert len(hands) == 1
        assert hands[0]["handedness"] == "Right"

    # Running it again must not move anything.
    again = cl.clean_dataset(clip)
    assert all(value == 0 for value in again.values()), again


def test_no_clip_has_a_dead_stretch_longer_than_the_hold():
    """A hole longer than HAND_GAP_HOLD is missing footage and must be spliced."""
    bad = []
    for path in _files():
        dataset = cl.json.loads(path.read_text(encoding="utf-8"))
        fps = float(dataset.get("fps") or 25.0)
        run = 0
        for i, frame in enumerate(dataset.get("frames") or []):
            has_hand = any(
                len(h.get("landmarks") or []) == 21 for h in (frame.get("hands") or [])
            )
            if has_hand:
                if run and i - run > 0 and run / fps >= cl.MAX_GAP_SECONDS:
                    bad.append(f"{path.name}: {run} dead frames ({run / fps:.2f}s) at {i - run}")
                run = 0
            else:
                run += 1
    assert not bad, (
        f"{len(bad)} clip(s) still freeze mid-sign; run "
        f"`python ISL_MediaPipe/clean_landmarks.py --apply`:\n" + "\n".join(bad[:10])
    )


def test_the_cleaner_splices_long_holes_but_keeps_short_dropouts():
    frames = [{"hands": [_hand("Right", 0.30, 0.50)]} for _ in range(10)]
    frames += [{"hands": []} for _ in range(10)]  # 0.33 s: bridged at runtime
    frames += [{"hands": [_hand("Right", 0.32, 0.50)]} for _ in range(10)]
    frames += [{"hands": []} for _ in range(30)]  # 1.0 s: missing footage
    frames += [{"hands": [_hand("Right", 0.34, 0.50)]} for _ in range(10)]
    clip = {"fps": 30.0, "frame_count": len(frames), "frames": frames}

    removed = cl.splice_long_gaps(clip)

    assert removed == 30
    assert len(clip["frames"]) == 40
    assert clip["cleaned_frame_count"] == 40
    # The short dropout stays: the retargeters hold the pose through it.
    assert sum(1 for f in clip["frames"] if not f["hands"]) == 10


def test_the_cleaner_keeps_genuine_two_handed_clips():
    """A clip with many two-hand frames must keep both hands and both labels."""
    frames = []
    for i in range(10):
        frames.append({
            "hands": [
                _hand("Right", 0.45, 0.52),
                _hand("Left", 0.55, 0.52),
            ]
        })
    clip = {"fps": 30.0, "frame_count": len(frames), "frames": frames}
    cl.clean_dataset(clip)
    for frame in clip["frames"]:
        labels = sorted(h["handedness"] for h in frame["hands"])
        assert labels == ["Left", "Right"]
    assert cl.audit(clip) == []


def _pose_with_wrists(left_x, right_x, y=0.50):
    points = [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(33)]
    points[15] = {"x": left_x, "y": y, "z": 0.0}
    points[16] = {"x": right_x, "y": y, "z": 0.0}
    return {"landmarks": points}


def test_strong_single_frame_keeps_hand_nearest_its_pose_wrist():
    """With pose available, keep the retargeter's hand over a continuity lure."""
    frames = []
    for i in range(10):
        hand = _hand("Right", 0.40, 0.50)
        frames.append({
            "hands": [hand],
            "pose": _pose_with_wrists(0.20, 0.40),
        })
    # One hallucinated detection sits right on the previous wrist with a higher
    # score; the real hand sits on the right pose wrist with a lower score.
    frames.append({
        "hands": [
            _hand("Right", 0.40, 0.50, score=0.99),
            _hand("Right", 0.60, 0.50, score=0.55),
        ],
        "pose": _pose_with_wrists(0.20, 0.60),
    })
    clip = {"fps": 30.0, "frame_count": len(frames), "frames": frames}
    cl.clean_dataset(clip)
    kept = clip["frames"][-1]["hands"]
    assert len(kept) == 1
    assert kept[0]["landmarks"][0]["x"] == pytest.approx(0.60)


def test_dedupe_prefers_the_pose_aligned_detection():
    frame = {
        "hands": [
            _hand("Right", 0.500, 0.50, score=0.95),
            _hand("Right", 0.520, 0.50, score=0.55),
        ],
        "pose": _pose_with_wrists(0.20, 0.520),
    }
    out = cl.dedupe(frame["hands"], frame)
    assert len(out) == 1
    assert out[0]["landmarks"][0]["x"] == pytest.approx(0.520)


def test_strong_single_keeps_a_pose_backed_second_hand_when_one_wrist_glitches():
    """A genuine second hand survives R3 even if its pose wrist fails on one frame."""
    frames = []
    for i in range(18):
        frames.append({
            "hands": [_hand("Right", 0.40, 0.50)],
            "pose": _pose_with_wrists(0.70, 0.40),
        })
    for i in range(2):
        hands = [_hand("Right", 0.40, 0.50), _hand("Left", 0.70, 0.50)]
        if i == 0:
            pose = _pose_with_wrists(0.70, 0.40)
        else:
            # The left pose wrist jumps onto the right wrist for one frame,
            # so per-frame pose proximity cannot place the second detection.
            pose = _pose_with_wrists(0.40, 0.40)
        frames.append({"hands": hands, "pose": pose})

    clip = {"fps": 25.0, "frame_count": len(frames), "frames": frames}
    stats = cl.clean_dataset(clip)

    assert stats["dropped"] == 0
    for frame in clip["frames"][-2:]:
        assert len(frame["hands"]) == 2
        labels = sorted(h["handedness"] for h in frame["hands"])
        assert labels == ["Left", "Right"]
    assert cl.audit(clip) == []
    again = cl.clean_dataset(clip)
    assert all(value == 0 for value in again.values()), again


def test_stationary_palm_track_keeps_one_side_when_detector_labels_flip():
    """Track evidence labels a resting hand even when its raw labels flip."""
    frames = []
    for i, label in enumerate(("Right", "Right", "Left", "Left", "Left", "Right")):
        frames.append({
            "hands": [_hand(label, 0.47, 0.50)],
            "pose": _pose_with_wrists(0.47, 0.20, y=0.50),
        })
    clip = {"fps": 25.0, "frame_count": len(frames), "frames": frames}
    cl.clean_dataset(clip)
    assert [f["hands"][0]["handedness"] for f in clip["frames"]] == ["Left"] * 6
    assert cl.audit(clip) == []


def test_same_side_overlap_does_not_flip_confident_tracks():
    """One questionable overlap cannot flip a long pose-backed track."""
    frames = []
    for _ in range(10):
        frames.append({
            "hands": [_hand("Right", 0.30, 0.50), _hand("Right", 0.35, 0.50)],
            "pose": _pose_with_wrists(0.70, 0.30),
        })
    assigned = cl.assign_hand_sides(frames)
    assert assigned == [["Right", "Right"]] * 10

    clip = {"fps": 25.0, "frame_count": len(frames), "frames": frames}
    cl.clean_dataset(clip)
    assert cl.audit(clip) == []
    again = cl.clean_dataset(clip)
    assert all(value == 0 for value in again.values()), again


def test_nearby_hand_swap_splits_tracks_instead_of_merging_both_hands():
    """A different hand taking over a resting spot starts a new wrist track."""
    frames = []
    for _ in range(3):
        frames.append({
            "hands": [_hand("Right", 0.478, 0.832)],
            "pose": _pose_with_wrists(0.537, 0.478, y=0.840),
        })
    for _ in range(3):
        frames.append({
            "hands": [_hand("Right", 0.537, 0.840)],
            "pose": _pose_with_wrists(0.537, 0.478, y=0.840),
        })
    clip = {"fps": 25.0, "frame_count": len(frames), "frames": frames}

    hands_by_frame = [cl.valid_hands(frame) for frame in frames]
    tracks, _owner = cl._build_tracks(frames, hands_by_frame)
    assert len(tracks) == 2

    cl.clean_dataset(clip)
    labels = [frame["hands"][0]["handedness"] for frame in clip["frames"]]
    assert labels == ["Right"] * 3 + ["Left"] * 3
    assert cl.audit(clip) == []
    again = cl.clean_dataset(clip)
    assert all(value == 0 for value in again.values()), again


def test_small_pose_wobble_on_a_stationary_hand_stays_one_track():
    """The pose wrist can wobble between sides without splitting a still hand."""
    frames = []
    for i in range(4):
        # Same measured wrist at 0.30; the pose labels it Right on the first two
        # frames and Left on the next two (the help_me stationary palm glitch).
        pose = (
            _pose_with_wrists(0.70, 0.30, y=0.50)
            if i < 2
            else _pose_with_wrists(0.30, 0.70, y=0.50)
        )
        frames.append({
            "hands": [_hand("Left", 0.30, 0.50)],
            "pose": pose,
        })
    hands_by_frame = [cl.valid_hands(frame) for frame in frames]
    tracks, owner = cl._build_tracks(frames, hands_by_frame)
    assert len(tracks) == 1
    assert len(owner) == 4

    assigned = cl.assign_hand_sides(frames)
    assert assigned == [["Left"]] * 4


def test_clear_handoff_tail_splits_when_wrist_jump_is_small():
    """A sustained hand swap at nearly the same wrist spot starts a new track.

    The incoming hand is only 0.02 from the resting hand's wrist, inside
    TRACK_SIDE_SPLIT_DIST, so the linker alone merges the two hands. The tail
    has strong pose and detector-label agreement for the opposite side, so the
    handoff split recovers the two physical identities.
    """
    frames = []
    for _ in range(12):
        frames.append({
            "hands": [_hand("Left", 0.52, 0.87)],
            "pose": _pose_with_wrists(0.52, 0.15, y=0.87),
        })
    for _ in range(10):
        frames.append({
            "hands": [_hand("Right", 0.50, 0.87)],
            "pose": _pose_with_wrists(0.56, 0.49, y=0.87),
        })
    hands_by_frame = [cl.valid_hands(frame) for frame in frames]
    tracks, owner = cl._build_tracks(frames, hands_by_frame)
    assert len(tracks) == 2
    assert [tracks[t]["entries"][0][0] for t in (0, 1)] == [0, 12]
    assert len(owner) == 22

    assigned = cl.assign_hand_sides(frames)
    assert assigned == [["Left"]] * 12 + [["Right"]] * 10

    clip = {"fps": 25.0, "frame_count": len(frames), "frames": frames}
    cl.clean_dataset(clip)
    labels = [frame["hands"][0]["handedness"] for frame in clip["frames"]]
    assert labels == ["Left"] * 12 + ["Right"] * 10
    assert cl.audit(clip) == []


def test_handoff_tail_with_disagreeing_detector_labels_stays_one_track():
    """A pose-only tail flip without label agreement must not split a hand."""
    frames = []
    for _ in range(12):
        frames.append({
            "hands": [_hand("Left", 0.52, 0.87)],
            "pose": _pose_with_wrists(0.52, 0.15, y=0.87),
        })
    for _ in range(10):
        frames.append({
            "hands": [_hand("Left", 0.50, 0.87)],
            "pose": _pose_with_wrists(0.56, 0.49, y=0.87),
        })
    hands_by_frame = [cl.valid_hands(frame) for frame in frames]
    tracks, _owner = cl._build_tracks(frames, hands_by_frame)
    assert len(tracks) == 1
    assigned = cl.assign_hand_sides(frames)
    assert assigned == [["Left"]] * 22
