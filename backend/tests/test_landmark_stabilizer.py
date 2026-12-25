"""The landmark stabiliser: remove tracker spikes, keep real movement."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ISL_MediaPipe"))

import stabilize_landmarks as stabilizer  # noqa: E402


def _point(x, y, z=0.0):
    return {"x": x, "y": y, "z": z}


def _pose(y, x=0.4):
    landmarks = [_point(x, y) for _ in range(33)]
    return {"landmarks": landmarks}


def _hand(x, y, z=0.0):
    return {
        "handedness": "Right",
        "handedness_score": 0.9,
        "landmarks": [_point(x, y, z) for _ in range(21)],
    }


def _pose_two(left_x, right_x, y=0.60):
    """Body pose whose left/right wrists sit at the given image x."""
    landmarks = [_point((left_x + right_x) / 2.0, y) for _ in range(33)]
    landmarks[15] = _point(left_x, y)   # signer's left wrist: image right
    landmarks[16] = _point(right_x, y)  # signer's right wrist: image left
    return {"landmarks": landmarks}


def _clip(frames):
    return {"fps": 25.0, "frame_count": len(frames), "frames": frames}


# --- synthetic metric hands for the world-hand filter ---------------------

_FINGER_BASES = {
    "Index": (0.024, 0.072),
    "Middle": (0.008, 0.082),
    "Ring": (-0.008, 0.078),
    "Little": (-0.024, 0.068),
}
_FINGER_LENS = {
    "Index": [0.017, 0.022, 0.021],
    "Middle": [0.019, 0.025, 0.023],
    "Ring": [0.017, 0.023, 0.021],
    "Little": [0.015, 0.019, 0.018],
}
_STRONG_FINGERS = {
    "Index": ([75.0, 150.0, 200.0], 4.0),
    "Middle": ([70.0, 152.0, 205.0], 6.0),
    "Ring": ([80.0, 160.0, 200.0], 12.0),
    "Little": ([78.0, 155.0, 195.0], 10.0),
}
_CORRUPT_FINGERS = {
    "Index": ([20.0, 45.0, 60.0], 5.0),
    "Middle": ([25.0, 50.0, 65.0], 5.0),
    "Ring": ([30.0, 55.0, 70.0], 5.0),
    "Little": ([35.0, 60.0, 75.0], 5.0),
}
_OPEN_FINGERS = {
    "Index": ([0.0, 8.0, 15.0], 10.0),
    "Middle": ([2.0, 8.0, 15.0], 5.0),
    "Ring": ([4.0, 10.0, 18.0], 0.0),
    "Little": ([6.0, 12.0, 20.0], -8.0),
}
_STRONG_THUMB = {
    "dirs": [(0.5, 0.7, 0.5), (0.3, 0.85, 0.4), (0.25, 0.94, 0.2)],
    "lens": [0.030, 0.035, 0.028],
}


def _world_hand(finger_specs=None, thumb=None, scale=1.0, x=0.30, y=0.60):
    """A 21-point metric hand whose local basis is (side, forward, normal)."""
    import math

    finger_specs = finger_specs or _STRONG_FINGERS
    thumb = thumb or _STRONG_THUMB
    local = [(0.0, 0.0, 0.0)] * 21
    tx, ty, tz = 0.020, 0.025, 0.0
    local[1] = (tx, ty, tz)
    for j, (direction, length) in enumerate(zip(thumb["dirs"], thumb["lens"])):
        norm = math.sqrt(sum(c * c for c in direction))
        tx += direction[0] / norm * length
        ty += direction[1] / norm * length
        tz += direction[2] / norm * length
        local[2 + j] = (tx, ty, tz)
    for name, start in stabilizer.HAND_FINGERS:
        if name == "Thumb":
            continue
        flex, abduct = finger_specs[name]
        px, py = _FINGER_BASES[name]
        pz = 0.0
        local[start] = (px, py, pz)
        for j in range(3):
            direction = stabilizer._direction_from_angles(flex[j], abduct)
            length = _FINGER_LENS[name][j]
            px += direction[0] * length
            py += direction[1] * length
            pz += direction[2] * length
            local[start + j + 1] = (px, py, pz)
    hand = _hand(x, y)
    hand["world"] = [_point(px * scale, py * scale, pz * scale) for px, py, pz in local]
    return hand


def _ramp_pose(i, hold_at=None):
    # 0.05 per frame is clearly moving (max_speed is 0.02).
    y = 0.40 + 0.05 * (i if hold_at is None else min(i, hold_at))
    return _pose(y)


def test_single_frame_pose_spike_is_removed():
    frames = [{"pose": _pose(0.50), "hands": []} for _ in range(11)]
    frames[5]["pose"] = _pose(0.90)
    stabilizer.stabilize(_clip(frames))
    assert frames[5]["pose"]["landmarks"][16]["y"] == 0.50


def test_a_steady_hold_gets_one_handshape():
    frames = []
    for i in range(12):
        # The pose wrist is still; two frames read a finger 0.1 too far down.
        y = 0.70 if i in (6, 7) else 0.60
        frames.append({"pose": _pose(0.60), "hands": [_hand(0.30, y)]})
    stabilizer.stabilize(_clip(frames))
    ys = {round(f["hands"][0]["landmarks"][8]["y"], 6) for f in frames}
    assert ys == {0.6}, ys


def test_real_hand_movement_is_left_alone():
    frames = []
    for i in range(12):
        # The pose wrist travels 0.05 per frame: a transition, not a hold.
        frames.append({"pose": _pose(0.40 + i * 0.05), "hands": [_hand(0.20 + i * 0.01, 0.60)]})
    before = [[dict(p) for p in f["hands"][0]["landmarks"]] for f in frames]
    stabilizer.stabilize(_clip(frames))
    after = [[dict(p) for p in f["hands"][0]["landmarks"]] for f in frames]
    assert before == after


def test_hand_is_not_medianed_across_a_detection_gap():
    frames = []
    for i in range(6):
        frames.append({"pose": _pose(0.60), "hands": [_hand(0.30, 0.60)]})
    frames.append({"pose": _pose(0.60), "hands": []})  # one-frame dropout
    for i in range(6):
        frames.append({"pose": _pose(0.60), "hands": [_hand(0.70, 0.60)]})
    stabilizer.stabilize(_clip(frames))
    assert frames[0]["hands"][0]["landmarks"][0]["x"] == 0.30
    assert frames[-1]["hands"][0]["landmarks"][0]["x"] == 0.70


def test_a_single_frame_hand_flip_in_motion_is_removed():
    """Moving hands still lose an isolated flip; their run ends stay put."""
    frames = []
    for i in range(7):
        x = 0.30 + i * 0.01
        hand = _hand(x, 0.60)
        if i == 3:
            hand["landmarks"][8]["x"] = 0.90  # one-frame finger flip
        frames.append({"pose": _pose(0.40 + i * 0.05), "hands": [hand]})
    stabilizer.stabilize(_clip(frames))
    # the flipped finger lands on its later neighbour, not on 0.90
    assert frames[3]["hands"][0]["landmarks"][8]["x"] == pytest.approx(0.34)
    # run ends are measured, not slid inward
    assert frames[0]["hands"][0]["landmarks"][8]["x"] == pytest.approx(0.30)
    assert frames[-1]["hands"][0]["landmarks"][8]["x"] == pytest.approx(0.36)


def test_hands_are_grouped_by_pose_wrist_not_detector_label():
    """A mislabelled detection belongs to the wrist it is nearest."""
    frames = []
    for i in range(8):
        pose = _pose_two(0.70, 0.30)
        pose["landmarks"][15]["y"] = 0.60  # steady wrists: a hold
        left = _hand(0.70, 0.60 + (0.05 if i == 4 else 0.0))
        left["handedness"] = "Right"  # detector mislabels the left hand
        right = _hand(0.30, 0.60)
        right["handedness"] = "Right"
        frames.append({"pose": pose, "hands": [left, right]})
    stabilizer.stabilize(_clip(frames))
    # the left hand's spike is removed; the right hand is untouched by it
    assert frames[4]["hands"][0]["landmarks"][0]["y"] == pytest.approx(0.60)
    assert frames[4]["hands"][0]["landmarks"][0]["x"] == pytest.approx(0.70)
    assert frames[4]["hands"][1]["landmarks"][0]["x"] == pytest.approx(0.30)


def test_short_hand_run_stays_as_measured():
    """Runs shorter than the 3-frame minimum are one real gesture, not noise."""
    frames = [
        {"pose": _pose(0.60), "hands": [_hand(0.30, 0.60)]},
        {"pose": _pose(0.60), "hands": [_hand(0.30, 0.90)]},
    ]
    before = [[dict(p) for p in f["hands"][0]["landmarks"]] for f in frames]
    stabilizer.stabilize(_clip(frames))
    after = [[dict(p) for p in f["hands"][0]["landmarks"]] for f in frames]
    assert after == before


def test_side_resolution_falls_back_to_label_when_wrists_are_unclear():
    hand = _hand(0.50, 0.60)
    hand["handedness"] = "Left"
    # Equidistant wrists: the tie falls back to the tracker's own label.
    pose = _pose_two(0.55, 0.45)
    assert stabilizer.resolve_side(hand, {"pose": pose}) == "Left"
    # Both wrists far from the detection: do not invent a side.
    far = _hand(0.50, 0.20)
    far["handedness"] = "Right"
    pose = _pose_two(0.70, 0.30)
    assert stabilizer.resolve_side(far, {"pose": pose}) == "Right"


def test_picked_hands_keeps_the_detection_nearest_its_side_wrist():
    pose = _pose_two(0.80, 0.30)
    farther = _hand(0.36, 0.60)
    nearer = _hand(0.30, 0.60)
    for h in (farther, nearer):
        h["handedness"] = "Right"
    picked = stabilizer.picked_hands({"pose": pose, "hands": [farther, nearer]})
    assert picked["Right"] is nearer
    assert picked["Left"] is None


def test_strict_observation_gate_rejects_collapsed_palm_and_over_adduction():
    views = [
        stabilizer._raw_hand_view(_world_hand(), "Right") for _ in range(4)
    ]
    references = stabilizer._finger_reference_ratios(views)
    palm_reference = stabilizer._palm_reference(views)

    normal = stabilizer._observation_from_view(views[0], references, palm_reference)
    assert set(normal["fingers"]) == {"Thumb", "Index", "Middle", "Ring", "Little"}

    collapsed_hand = _world_hand(_CORRUPT_FINGERS, scale=0.5)
    collapsed_view = stabilizer._raw_hand_view(collapsed_hand, "Right")
    assert collapsed_view["palm"] < stabilizer.PALM_SCALE_LOW * palm_reference
    collapsed = stabilizer._observation_from_view(
        collapsed_view, references, palm_reference
    )
    assert collapsed["fingers"] == {}

    over_adducted = dict(_STRONG_FINGERS)
    over_adducted["Middle"] = ([70.0, 152.0, 205.0], -50.0)
    bad_view = stabilizer._raw_hand_view(_world_hand(over_adducted), "Right")
    bad_obs = stabilizer._observation_from_view(bad_view, references, palm_reference)
    assert "Middle" not in bad_obs["fingers"]
    assert "Index" in bad_obs["fingers"]


def test_collapsed_hold_recovers_the_incoming_fist_consensus():
    frames = []
    for i in range(5):
        frames.append({
            "pose": _ramp_pose(i),
            "hands": [_world_hand(_STRONG_FINGERS)],
        })
    for i in range(5, 12):
        # Still hand, but every metric frame is collapsed and shallow.
        frames.append({
            "pose": _ramp_pose(i, hold_at=4),
            "hands": [_world_hand(_CORRUPT_FINGERS, scale=0.5)],
        })
    stabilizer.smooth_hands(frames)

    for i in (7, 10, 11):
        hand = stabilizer.picked_hands(frames[i])["Right"]
        view = stabilizer._raw_hand_view(hand, "Right")
        assert view is not None
        for name, (flex, abduct) in _STRONG_FINGERS.items():
            got = view["fingers"][name]
            assert got["flex"] == pytest.approx(flex, abs=2.0)
            assert got["abduct"] == pytest.approx(abduct, abs=2.0)
        thumb = view["fingers"]["Thumb"]
        for got_dir, want_dir in zip(thumb["dirs"], _STRONG_THUMB["dirs"]):
            want = stabilizer._unit(want_dir)
            assert sum(a * b for a, b in zip(got_dir, want)) == pytest.approx(
                1.0, abs=2e-3
            )


def test_real_exit_transition_is_not_pulled_back_to_the_hold_consensus():
    frames = []
    for i in range(5):
        frames.append({
            "pose": _ramp_pose(i),
            "hands": [_world_hand(_STRONG_FINGERS)],
        })
    for i in range(5, 10):
        frames.append({
            "pose": _ramp_pose(i, hold_at=4),
            "hands": [_world_hand(_CORRUPT_FINGERS, scale=0.5)],
        })
    for i in range(10, 16):
        frames.append({
            "pose": _pose(0.60 + 0.05 * (i - 9)),
            "hands": [_world_hand(_OPEN_FINGERS)],
        })
    stabilizer.smooth_hands(frames)

    hold_hand = stabilizer.picked_hands(frames[7])["Right"]
    hold_view = stabilizer._raw_hand_view(hold_hand, "Right")
    assert hold_view["fingers"]["Index"]["flex"][0] > 60.0

    for i in (12, 14, 15):
        hand = stabilizer.picked_hands(frames[i])["Right"]
        view = stabilizer._raw_hand_view(hand, "Right")
        assert view is not None
        for name, (flex, _abduct) in _OPEN_FINGERS.items():
            assert view["fingers"][name]["flex"] == pytest.approx(flex, abs=2.0)


def test_reliable_in_hold_finger_motion_is_not_flattened():
    frames = []
    specs = []
    for i in range(11):
        spec = {
            "Index": ([10.0 + 6.0 * i, 40.0 + 6.0 * i, 70.0 + 6.0 * i], 5.0),
            "Middle": ([12.0 + 6.0 * i, 42.0 + 6.0 * i, 72.0 + 6.0 * i], 4.0),
            "Ring": ([14.0 + 6.0 * i, 44.0 + 6.0 * i, 74.0 + 6.0 * i], 2.0),
            "Little": ([16.0 + 6.0 * i, 46.0 + 6.0 * i, 76.0 + 6.0 * i], 1.0),
        }
        specs.append(spec)
        frames.append({
            "pose": _pose(0.60),
            "hands": [_world_hand(spec)],
        })
    stabilizer.smooth_hands(frames)

    proximal = []
    for i in range(11):
        hand = stabilizer.picked_hands(frames[i])["Right"]
        view = stabilizer._raw_hand_view(hand, "Right")
        proximal.append(view["fingers"]["Index"]["flex"][0])
    # A consensus would give every still frame one identical value.
    assert max(proximal) - min(proximal) > 20.0
    assert proximal[-1] > proximal[0] + 15.0


def _rotate_world_hand(hand, degrees):
    import math

    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    for point in hand["world"]:
        x, y = point["x"], point["y"]
        point["x"] = x * c - y * s
        point["y"] = x * s + y * c
    return hand


def test_moving_run_end_keeps_its_own_orientation_when_a_finger_is_invalid():
    """A moving run end must not be outvoted by earlier, different poses."""
    frames = []
    for i in range(6):
        frames.append({
            "pose": _ramp_pose(i),
            "hands": [_world_hand(_STRONG_FINGERS, x=0.30 + i * 0.01, y=0.50)],
        })
    # One over-adducted finger makes the frame only partially valid, while a
    # real 90-degree orientation change completes the move at the run end.
    specs = dict(_STRONG_FINGERS)
    specs["Little"] = ([35.0, 60.0, 75.0], 50.0)
    tail = _rotate_world_hand(_world_hand(specs, x=0.36, y=0.50), 90.0)
    frames[-1]["hands"] = [tail]

    stabilizer.smooth_hands(frames)

    hand = stabilizer.picked_hands(frames[-1])["Right"]
    view = stabilizer._raw_hand_view(hand, "Right")
    assert view is not None
    # The old inward-sliding median replaced this with (0, 1, 0).
    assert view["forward"] == pytest.approx((-1.0, 0.0, 0.0), abs=0.05)


def test_partial_still_run_start_is_smoothed_with_the_still_span():
    """A glitched, partially valid first frame of a hold takes the hold shape."""
    frames = []
    for i in range(8):
        hand = _world_hand(_STRONG_FINGERS, x=0.30 + 0.001 * i)
        if i == 0:
            _rotate_world_hand(hand, 80.0)
            # One over-adducted finger: this frame is only partially valid.
            specs = dict(_STRONG_FINGERS)
            specs["Little"] = ([35.0, 60.0, 75.0], 50.0)
            hand = _rotate_world_hand(
                _world_hand(specs, x=0.30), 80.0
            )
        frames.append({"pose": _pose(0.60), "hands": [hand]})

    stabilizer.smooth_hands(frames)

    hand = stabilizer.picked_hands(frames[0])["Right"]
    view = stabilizer._raw_hand_view(hand, "Right")
    assert view is not None
    assert view["forward"] == pytest.approx((0.0, 1.0, 0.0), abs=0.05)
    for name, (flex, abduct) in _STRONG_FINGERS.items():
        got = view["fingers"][name]
        assert got["flex"] == pytest.approx(flex, abs=1.0)
        assert got["abduct"] == pytest.approx(abduct, abs=1.0)


def test_stationary_measured_palm_overrides_mislocated_pose_wrist():
    """A still detected hand is still even when the pose wrist jumps around."""
    frames = []
    for i in range(8):
        # Pose wrist zigzags far on every frame; the detected hand stays put.
        pose_x = 0.30 if i % 2 == 0 else 0.80
        pose = _pose_two(0.70, pose_x, y=0.60)
        hand = _hand(0.30, 0.50, z=0.0)
        if i == 7:
            # A one-frame finger spike at the run end: moving-run ends keep
            # their measured value, so only still classification can remove it.
            hand["landmarks"][8]["x"] = 0.90
        frames.append({"pose": pose, "hands": [hand]})

    slots = [frame["hands"][0] for frame in frames]
    assert stabilizer.hand_wrist_spread(slots, 7) == pytest.approx(0.0)
    assert stabilizer.pose_path_straightness(frames, 6, "Right") < 0.9

    stabilizer.smooth_hands(frames)
    assert frames[7]["hands"][0]["landmarks"][8]["x"] == pytest.approx(0.30)


def test_still_hold_with_unmeasurable_finger_uses_one_consensus_shape():
    """A finger rejected on every frame of a hold must not flicker frame to frame."""
    frames = []
    for i in range(8):
        specs = dict(_STRONG_FINGERS)
        # Always over-adducted (so rejected by the anatomical gate), while the
        # clamped raw flexion changes every frame like noisy fallback data.
        specs["Middle"] = (
            [20.0 + 6.0 * i, 50.0 + 6.0 * i, 70.0 + 6.0 * i],
            50.0,
        )
        frames.append({
            "pose": _pose(0.60),
            "hands": [_world_hand(specs)],
        })

    stabilizer.smooth_hands(frames)

    flexions = []
    for frame in frames:
        hand = stabilizer.picked_hands(frame)["Right"]
        view = stabilizer._raw_hand_view(hand, "Right")
        flexions.append(view["fingers"]["Middle"]["flex"])
    first = flexions[0]
    for flexion in flexions[1:]:
        assert flexion == pytest.approx(first, abs=0.75)
    # And it stays near the middle of the measured raw variation (proto ~40 deg),
    # rather than pinning the first or last frame.
    assert 30.0 < first[0] < 55.0
