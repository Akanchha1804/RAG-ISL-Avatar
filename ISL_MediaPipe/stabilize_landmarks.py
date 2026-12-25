"""Stabilise landmark clips before they are baked.

Two artefacts reach the avatar from the tracker:

* a single-frame pose spike, where a wrist or elbow jumps to another part of
  the body for one frame and back (seen on ``congratulations`` take 5 at
  frame 44: the wrist moves 0.26 of the frame height, then returns);
* hand-shape flop, where a blurred or loosely curled hand is read as a
  different configuration almost every frame. On a held sign the fingers
  splay and close at 25 fps even though the signer is still.

Pose spikes are removed with a centred 3-frame median on every pose point.
Hands are grouped by the physical side the body pose assigns them to (the
tracker's own label is wrong about one hand in four) and median-filtered
within each contiguous detection run: a still hand (pose wrist speed
<= max_speed) over a centred 5-frame window, a moving hand over a 3-frame
centred window on interior frames only, so run ends and real transitions
stay measured. Every replacement value is one of the clip's own frames.

The image landmarks keep that coordinate-wise median (they are what places the
wrist in the frame). The metric hand set ("world") is filtered in the hand's
own palm frame instead: each frame's shape is reduced to palm-relative finger
flexion/abduction angles and segment lengths. Wrapped cumulative flexion
angles (a closed fist's distal segment points back past 180 degrees) are
unwrapped, non-thumb fingers are held to hinge-joint limits (no sideways bend
at PIP/DIP, no backwards knuckle beyond tolerance, bounded MCP abduction), and
frames whose metric fingers violate those limits, collapse in length/scale or
adduct far outside the anatomical range are bridged from the run's own valid
frames in angle space. When a still span (wrist at rest) has too few valid
finger measurements, its held handshape is recovered as the consensus of the
valid frames entering that span (lookback plus the span), rather than
interpolated toward whatever the hand does after it starts moving again. The
thumb is kept from its own measured directions because its screen direction
stays stable while the metric fingers collapse. The window median is then
applied to those angles, the palm orientation and the local knuckle positions
before the 21 world points are rebuilt. This keeps a held handshape coherent
when the tracker's metric depth estimate wobbles frame to frame.

Usage:
  python stabilize_landmarks.py --dir D:\\FY PROJECT\\ISL_MediaPipe\\output_landmarks_pose
  python stabilize_landmarks.py --dir DIR --apply
  python stabilize_landmarks.py --file A.json --apply
"""
import argparse
import json
import math
from pathlib import Path

POSE_WRIST = {"Left": 15, "Right": 16}
HAND_MIN_RUN = 3       # shorter detection runs stay as measured
HAND_MOVE_WINDOW = 3   # centred median on moving interior frames only
# The measured hand wrist is the direct evidence that the hand being filtered
# is still. The body pose can mislocate a wrist while two hands overlap (the
# help_me handoff frames 61-66), so a detected hand whose own wrist stays
# within this radius (normalised frame units) over a 5-frame neighbourhood is
# treated as still even when the pose wrist says otherwise - but only while
# the pose wrist path is itself erratic rather than a coherent move. Detector
# wrist jitter on a resting hand is ~0.01; a real moving hand travels further.
HAND_STILL_SPREAD = 0.015
HAND_STILL_RADIUS = 2
HAND_STILL_STRAIGHTNESS = 0.9

HAND_FINGERS = (("Thumb", 1), ("Index", 5), ("Middle", 9), ("Ring", 13), ("Little", 17))

# Anatomical limits used to turn noisy metric finger directions into a valid
# handshape. Flexion is measured from the palm-forward axis toward the palm
# side; abduction is the sideways tilt within the palm plane. The four fingers
# hinge about the knuckle row, so each finger has one abduction angle (at the
# MCP) and flexion that does not bend backwards at PIP/DIP.
MAX_FINGER_ABDUCTION = 20.0
PROX_FLEX_MIN, PROX_FLEX_MAX = -10.0, 95.0
MAX_PIP_FLEX = 105.0
MAX_DIP_FLEX = 70.0
MAX_TOTAL_FLEX = 185.0


def median(values):
    data = sorted(values)
    n = len(data)
    if n == 0:
        return 0.0
    return data[n // 2] if n % 2 else 0.5 * (data[n // 2 - 1] + data[n // 2])


def smooth_pose(frames, window=3):
    """Centred median on every pose point; visibility comes from the centre."""
    half = window // 2
    smoothed = 0
    for i, frame in enumerate(frames):
        pose = frame.get("pose")
        if not pose or not pose.get("landmarks"):
            continue
        neighbours = []
        for j in range(max(0, i - half), min(len(frames), i + half + 1)):
            other = frames[j].get("pose")
            if other and other.get("landmarks"):
                neighbours.append(other)
        if len(neighbours) < 3:
            continue
        for key in ("landmarks", "world"):
            points = pose.get(key)
            if not points:
                continue
            for p, point in enumerate(points):
                xs = [n[key][p] for n in neighbours if n.get(key) and len(n[key]) > p]
                if len(xs) < 3:
                    continue
                points[p] = {
                    "x": median([q["x"] for q in xs]),
                    "y": median([q["y"] for q in xs]),
                    "z": median([q["z"] for q in xs]),
                }
                for extra in ("visibility", "presence"):
                    if extra in point:
                        points[p][extra] = point[extra]
        smoothed += 1
    return smoothed


def pose_speed(frames, i, side):
    idx = POSE_WRIST[side]
    if i == 0:
        if len(frames) < 2:
            return None
        prev, now = frames[0].get("pose"), frames[1].get("pose")
    else:
        prev, now = frames[i - 1].get("pose"), frames[i].get("pose")
    if not prev or not now:
        return None
    a = (prev.get("landmarks") or [])
    b = (now.get("landmarks") or [])
    if len(a) <= idx or len(b) <= idx:
        return None
    return math.hypot(b[idx]["x"] - a[idx]["x"], b[idx]["y"] - a[idx]["y"])


def hand_wrist_spread(slot, i):
    """Largest distance between this wrist and nearby detected frames."""
    lo = max(0, i - HAND_STILL_RADIUS)
    hi = min(len(slot) - 1, i + HAND_STILL_RADIUS)
    points = []
    for j in range(lo, hi + 1):
        hand = slot[j]
        landmarks = hand.get("landmarks") if hand else None
        if landmarks and landmarks[0]:
            points.append(landmarks[0])
    if len(points) < 2:
        return None
    wrist = points[0]
    spread = 0.0
    for a in points:
        for b in points:
            spread = max(spread, math.hypot(a["x"] - b["x"], a["y"] - b["y"]))
    return spread


def pose_path_straightness(frames, i, side, radius=HAND_STILL_RADIUS):
    """Net pose-wrist displacement over the local path length around frame i.

    A coherent arm move travels straight (ratio near 1); a mislocated pose
    wrist that jumps back and forth has a high path length for little net
    travel (ratio well below 1). Used only to decide whether a stationary
    detected hand should override the pose speed.
    """
    idx = POSE_WRIST[side]
    points = []
    lo = max(0, i - radius)
    hi = min(len(frames) - 1, i + radius)
    for j in range(lo, hi + 1):
        pose = frames[j].get("pose") or {}
        landmarks = pose.get("landmarks") or []
        if len(landmarks) > idx and landmarks[idx]:
            points.append(landmarks[idx])
    if len(points) < 3:
        return 1.0
    path = 0.0
    for a, b in zip(points, points[1:]):
        path += math.hypot(b["x"] - a["x"], b["y"] - a["y"])
    if path <= 1e-9:
        return 1.0
    net = math.hypot(points[-1]["x"] - points[0]["x"],
                     points[-1]["y"] - points[0]["y"])
    return net / path


def pose_wrist(frame, side):
    pose = frame.get("pose") or {}
    points = pose.get("landmarks") or []
    idx = POSE_WRIST[side]
    if len(points) > idx and points[idx]:
        return points[idx]
    return None


def resolve_side(hand, frame):
    """Physical side of a detection: nearest body-pose wrist.

    Mirrors SignRetarget.ResolveSide so this filter groups the same hand the
    baker will pose. The detector's own label is wrong about one hand in four
    on this corpus; grouping by that label can median the other hand in.
    """
    label = hand.get("handedness")
    landmarks = hand.get("landmarks")
    if not landmarks:
        return label
    left = pose_wrist(frame, "Left")
    right = pose_wrist(frame, "Right")
    if left is None or right is None:
        return label
    wrist = landmarks[0]
    dl = math.hypot(wrist["x"] - left["x"], wrist["y"] - left["y"])
    dr = math.hypot(wrist["x"] - right["x"], wrist["y"] - right["y"])
    if min(dl, dr) > 0.15 or abs(dl - dr) < 0.015:
        return label
    return "Left" if dl < dr else "Right"


def picked_hands(frame):
    """Best detection for each physical side, as SignRetarget.BestHand."""
    picked = {"Left": None, "Right": None}
    cost = {"Left": float("inf"), "Right": float("inf")}
    for hand in frame.get("hands") or []:
        landmarks = hand.get("landmarks")
        if not landmarks or len(landmarks) < 21:
            continue
        side = resolve_side(hand, frame)
        if side not in picked:
            continue
        wrist = landmarks[0]
        anchor = pose_wrist(frame, side)
        if anchor is not None:
            value = math.hypot(wrist["x"] - anchor["x"], wrist["y"] - anchor["y"])
        else:
            confidence = hand.get("handedness_score") or 0.0
            value = 1.0 - (confidence if confidence > 0 else 1.0)
        if value < cost[side]:
            cost[side] = value
            picked[side] = hand
    return picked


def picked_hands_sequence(frames):
    """Per-frame side picks using temporal, track-consistent hand identity.

    A one-frame pose-wrist error must not hand the left palm to the right arm
    for a few frames before the real right hand appears (the identity handoff
    seen on ``help_me`` at frame 65). ``clean_landmarks.assign_hand_sides``
    resolves each detection from its whole wrist track; here those sides feed
    the same nearest-own-wrist pick as :func:`picked_hands`.
    """
    from clean_landmarks import assign_hand_sides

    hands_by_frame = []
    for frame in frames:
        hands_by_frame.append([
            hand for hand in (frame.get("hands") or [])
            if hand.get("landmarks") and len(hand["landmarks"]) >= 21
        ])
    pose_present = False
    for frame in frames:
        landmarks = (frame.get("pose") or {}).get("landmarks") or []
        if len(landmarks) > 16 and landmarks[15] and landmarks[16]:
            pose_present = True
            break
    assignments = (
        assign_hand_sides(frames, hands_by_frame) if pose_present else None
    )
    picks = []
    for fi, frame in enumerate(frames):
        picked = {"Left": None, "Right": None}
        cost = {"Left": float("inf"), "Right": float("inf")}
        hands = hands_by_frame[fi]
        for hi, hand in enumerate(hands):
            assigned = (
                assignments[fi][hi] if assignments is not None else None
            )
            side = assigned if assigned in ("Left", "Right") else resolve_side(hand, frame)
            if side not in picked:
                continue
            wrist = hand["landmarks"][0]
            anchor = pose_wrist(frame, side)
            if anchor is not None:
                value = math.hypot(wrist["x"] - anchor["x"], wrist["y"] - anchor["y"])
            else:
                confidence = hand.get("handedness_score") or 0.0
                value = 1.0 - (confidence if confidence > 0 else 1.0)
            if value < cost[side]:
                cost[side] = value
                picked[side] = hand
        picks.append(picked)
    return picks


def median_window(n, j, window):
    """(lo, hi) of a centred window that slides inward at the run ends."""
    half = window // 2
    if n >= window:
        start = min(max(0, j - half), n - window)
        return start, start + window - 1
    return 0, n - 1


# --- metric handshape filtering ------------------------------------------

# A finger direction is measured relative to the palm frame as a cumulative
# flexion angle from the palm-forward axis toward the palm side and one
# abduction angle. Flexion past 180 degrees (a closed fist's distal segment
# points back toward the wrist) wraps to a negative atan2 angle, so raw
# measurements are unwrapped before limits are applied.
FINGER_JOINT_TOLERANCE = 20.0
PROX_MEASURED_MIN, PROX_MEASURED_MAX = -25.0, 110.0
SEGMENT_RATIO_LOW = 0.6
SEGMENT_RATIO_HIGH = 1.6
THUMB_RATIO_LOW = 0.55
THUMB_RATIO_HIGH = 1.7
# A whole-hand metric scale collapse shrinks the palm below the clip's own
# reference; no finger measured on that frame can be trusted even if its
# length ratios happen to land inside the segment window.
PALM_SCALE_LOW = 0.8
# Raw MCP abduction is clamped to MAX_FINGER_ABDUCTION when written back.
# Measurements well past that clamp are a collapsed palm frame (the fingers
# converge toward one side), not a real spread hand, so reject them instead.
RAW_ABDUCTION_LIMIT = 25.0
HAND_SHAPE_SPEED = 12.0  # degrees per frame: a moving fingerspelling hand
# Still-span recovery: a hold whose fingers are mostly unmeasured borrows the
# consensus handshape of the valid frames entering the span (lookback plus the
# span). Future frames after the hand moves again are deliberately excluded so
# the next transition does not bleed backwards into the hold.
HAND_CONSENSUS_MIN_SPAN = 3
HAND_SPAN_RELIABLE_FRACTION = 0.5
HAND_SHAPE_LOOKBACK = 15
HAND_CONSENSUS_MIN_SAMPLES = 2


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _length(a)
    if n < 1e-12:
        return None
    return (a[0] / n, a[1] / n, a[2] / n)


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _percentile(values, fraction):
    data = sorted(values)
    if not data:
        return 0.0
    position = (len(data) - 1) * fraction
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return data[low]
    return data[low] * (high - position) + data[high] * (position - low)


def _palm_axes(points, side):
    """Wrist and (side, forward, palm-normal) axes of one metric hand.

    The cross product of wrist->index and wrist->little knuckles points toward
    the palm side on a right hand and toward the back of the hand on a left
    hand (the landmarks mirror with the hand), so the palm normal is flipped on
    the left. Flexion is then positive toward the palm on both hands.
    """
    wrist = points[0]
    forward = (0.0, 0.0, 0.0)
    for index in (5, 9, 13, 17):
        forward = _add(forward, _sub(points[index], wrist))
    forward = _unit(forward)
    if forward is None:
        return None
    normal = _cross(_sub(points[5], wrist), _sub(points[17], wrist))
    normal = _sub(normal, _scale(forward, _dot(normal, forward)))
    normal = _unit(normal)
    if normal is None:
        return None
    if side == "Left":
        normal = _scale(normal, -1.0)
    side_axis = _cross(forward, normal)
    return wrist, side_axis, forward, normal


def _direction_angles(direction):
    """Palm-local direction -> (flexion, abduction) in degrees."""
    direction = _unit(direction)
    if direction is None:
        return None
    lateral = _clamp(direction[0], -1.0, 1.0)
    abduction = math.degrees(math.asin(lateral))
    flexion = math.degrees(math.atan2(direction[2], direction[1]))
    return flexion, abduction


def _direction_from_angles(flexion, abduction):
    flex = math.radians(flexion)
    abduct = math.radians(abduction)
    return (
        math.sin(abduct),
        math.cos(abduct) * math.cos(flex),
        math.cos(abduct) * math.sin(flex),
    )


def _clean_finger(flexions, abduction):
    """Clamp one finger chain to hinge-joint limits and one MCP abduction.

    Flexion is cumulative (MCP, PIP and DIP angles are added), so a closed
    fist may exceed 180 degrees at the fingertip; only each joint's increment
    is limited.
    """
    out = []
    previous = None
    for joint, flexion in enumerate(flexions):
        if previous is None:
            flexion = _clamp(flexion, PROX_FLEX_MIN, PROX_FLEX_MAX)
        elif joint == 1:
            flexion = _clamp(flexion, previous, previous + MAX_PIP_FLEX)
        else:
            flexion = _clamp(flexion, previous, previous + MAX_DIP_FLEX)
        out.append(flexion)
        previous = flexion
    return out, _clamp(abduction, -MAX_FINGER_ABDUCTION, MAX_FINGER_ABDUCTION)


def _unwrap_flexions(raw_flexions):
    """Unwrap one finger's three measured directions into monotonic flexion.

    Returns None when the measurement cannot be made anatomically plausible
    (for example a proximal phalanx bending backwards through the knuckle or a
    PIP joint folding the wrong way beyond tolerance).
    """
    p0, p1, p2 = raw_flexions
    if not (PROX_MEASURED_MIN <= p0 <= PROX_MEASURED_MAX):
        return None

    def choose(raw, previous, maximum):
        best = None
        for turn in (-1, 0, 1, 2):
            candidate = raw + 360.0 * turn
            if previous - FINGER_JOINT_TOLERANCE <= candidate <= previous + maximum + FINGER_JOINT_TOLERANCE:
                if best is None or abs(candidate - previous) < abs(best - previous):
                    best = candidate
        return best

    pip = choose(p1, p0, MAX_PIP_FLEX)
    if pip is None:
        return None
    dip = choose(p2, pip, MAX_DIP_FLEX)
    if dip is None:
        return None
    return [p0, pip, dip]


def _read_hand_points(hand):
    world = hand.get("world")
    if not world or len(world) < 21:
        return None
    points = []
    for p in world[:21]:
        if not p:
            return None
        try:
            point = (float(p["x"]), float(p["y"]), float(p["z"]))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in point):
            return None
        points.append(point)
    return points


def _raw_hand_view(hand, side):
    """Palm-frame decomposition of one measured hand, with no filtering yet.

    Each non-thumb finger carries its unwrapped cumulative flexion candidate,
    measured abduction and segment lengths. The thumb keeps its three measured
    local direction vectors because its carpometacarpal joint is not planar.
    """
    points = _read_hand_points(hand)
    if points is None:
        return None
    axes = _palm_axes(points, side)
    if axes is None:
        return None
    wrist, side_axis, forward, normal = axes
    local = []
    for point in points:
        rel = _sub(point, wrist)
        local.append((_dot(rel, side_axis), _dot(rel, forward), _dot(rel, normal)))

    palm = _length(_sub(local[9], local[0]))
    view = {
        "wrist": wrist,
        "side": side_axis,
        "forward": forward,
        "normal": normal,
        "base": {},
        "fingers": {},
        "palm": palm,
    }
    for name, start in HAND_FINGERS:
        view["base"][name] = local[start]
        segments = [
            _sub(local[start + j + 1], local[start + j]) for j in range(3)
        ]
        lengths = [_length(segment) for segment in segments]
        if name == "Thumb":
            directions = []
            for segment, length in zip(segments, lengths):
                direction = _unit(segment) if length > 1e-9 else None
                if direction is None:
                    directions = None
                    break
                directions.append(direction)
            seg_ratios = [length / palm for length in lengths] if palm > 1e-9 else [0.0] * 3
            view["fingers"][name] = {
                "dirs": directions,
                "lens": lengths,
                "seg_ratios": seg_ratios,
                "ok": directions is not None and palm > 1e-9,
            }
        else:
            raw_flex = []
            raw_abduct = []
            valid_shape = palm > 1e-9
            for segment, length in zip(segments, lengths):
                angles = _direction_angles(segment) if length > 1e-9 else None
                if angles is None:
                    valid_shape = False
                    raw_flex.append(0.0)
                    raw_abduct.append(0.0)
                else:
                    raw_flex.append(angles[0])
                    raw_abduct.append(angles[1])
            flexions = _unwrap_flexions(raw_flex) if valid_shape else None
            if flexions is not None and any(length <= 1e-9 for length in lengths):
                flexions = None
            seg_ratios = [length / palm for length in lengths] if palm > 1e-9 else [0.0] * 3
            view["fingers"][name] = {
                "flex": flexions,
                "raw_flex": raw_flex,
                "abduct": median(raw_abduct),
                "lens": lengths,
                "seg_ratios": seg_ratios,
                "ok": flexions is not None and valid_shape,
            }
    return view


def _finger_reference_ratios(views):
    """Upper-quartile length/palm ratio per finger segment for one hand.

    Metric depth noise collapses phalanges toward the palm rather than
    stretching them, so the upper quartile is a better reference for the
    signer's true finger proportions than the median of a noisy clip. Segment
    ratios catch a single phalanx folding into the palm while the finger's
    total length still looks plausible.
    """
    references = {}
    for name, _start in HAND_FINGERS:
        references[name] = []
        for j in range(3):
            values = []
            for view in views:
                if view is None:
                    continue
                entry = view["fingers"][name]
                if entry.get("ok") and entry["seg_ratios"][j] > 0:
                    values.append(entry["seg_ratios"][j])
            references[name].append(
                _percentile(values, 0.75) if len(values) >= 3 else None
            )
    return references


def _palm_reference(views):
    """Upper-quartile palm length for one hand across the clip."""
    values = [view["palm"] for view in views if view is not None and view["palm"] > 0]
    if len(values) < 3:
        return 0.0
    return _percentile(values, 0.75)


def _segment_ratios_ok(entry, references, low, high):
    ratios = entry.get("seg_ratios")
    if not ratios:
        return True
    for value, ref in zip(ratios, references):
        if ref and not (low * ref <= value <= high * ref):
            return False
    return True


def _observation_from_view(view, references, palm_reference=0.0):
    """Cleaned per-frame observation; fingers failing checks are omitted.

    A frame whose metric palm has collapsed below the clip's own reference is
    rejected whole: even finger proportions that land inside the segment window
    are distorted when the palm frame itself has shrunk. A non-thumb finger is
    also rejected when its raw MCP abduction is far outside the anatomical
    clamp, because that is the signature of fingers collapsing toward one side
    of a bad palm frame rather than a real spread hand.
    """
    fingers = {}
    palm = view.get("palm") or 0.0
    collapsed = palm_reference > 0 and palm < PALM_SCALE_LOW * palm_reference
    if not collapsed:
        thumb = view["fingers"]["Thumb"]
        thumb_ok = thumb["ok"]
        thumb_refs = references.get("Thumb") or (None, None, None)
        if thumb_ok:
            thumb_ok = _segment_ratios_ok(
                thumb, thumb_refs, THUMB_RATIO_LOW, THUMB_RATIO_HIGH)
        if thumb_ok:
            fingers["Thumb"] = {
                "dirs": [direction for direction in thumb["dirs"]],
                "lens": list(thumb["lens"]),
            }

        for name in ("Index", "Middle", "Ring", "Little"):
            entry = view["fingers"][name]
            if not entry["ok"]:
                continue
            refs = references.get(name) or (None, None, None)
            if not _segment_ratios_ok(entry, refs, SEGMENT_RATIO_LOW, SEGMENT_RATIO_HIGH):
                continue
            if abs(entry["abduct"]) > RAW_ABDUCTION_LIMIT:
                continue
            flex, abduct = _clean_finger(entry["flex"], entry["abduct"])
            fingers[name] = {
                "flex": flex,
                "abduct": abduct,
                "lens": list(entry["lens"]),
            }
    return {
        "wrist": view["wrist"],
        "side": view["side"],
        "forward": view["forward"],
        "normal": view["normal"],
        "base": {name: view["base"][name] for name, _start in HAND_FINGERS},
        "fingers": fingers,
    }


def _fallback_finger(view, name):
    """Clamped raw finger data used when a clip has no valid sample at all."""
    entry = view["fingers"][name]
    if name == "Thumb":
        directions = entry.get("dirs")
        if directions is None:
            directions = [(0.0, 0.0, 1.0)] * 3
        return {"dirs": [tuple(direction) for direction in directions],
                "lens": list(entry["lens"])}
    if entry.get("flex") is not None:
        flex, abduct = _clean_finger(entry["flex"], entry["abduct"])
    else:
        flex, abduct = _clean_finger(entry["raw_flex"], entry["abduct"])
    return {"flex": flex, "abduct": abduct, "lens": list(entry["lens"])}


def _copy_finger(source, name):
    if name == "Thumb":
        return {"dirs": [tuple(direction) for direction in source["dirs"]],
                "lens": list(source["lens"])}
    return {
        "flex": list(source["flex"]),
        "abduct": source["abduct"],
        "lens": list(source["lens"]),
    }


def _consensus_finger(entries, name):
    """One held finger shape from several reliable per-frame observations."""
    lens = [
        median([entry["lens"][j] for entry in entries]) for j in range(3)
    ]
    if name == "Thumb":
        dirs = []
        for j in range(3):
            mixed = tuple(
                median([entry["dirs"][j][c] for entry in entries]) for c in range(3)
            )
            direction = _unit(mixed)
            if direction is None:
                direction = entries[0]["dirs"][j]
            dirs.append(direction)
        return {"dirs": dirs, "lens": lens}
    flexions = [
        median([entry["flex"][j] for entry in entries]) for j in range(3)
    ]
    abduction = median([entry["abduct"] for entry in entries])
    clean_flex, clean_abduct = _clean_finger(flexions, abduction)
    return {"flex": clean_flex, "abduct": clean_abduct, "lens": lens}


def _apply_still_span_consensus(observations, still_flags, raw_views=None):
    """Recover held fingers from the valid frames entering a still span.

    A still span whose reliable measurement coverage is below the threshold is
    treated as one held handshape: each finger takes the median of its reliable
    observations from the span plus the preceding lookback window. Frames after
    the hand resumes moving are never consulted, so an opening exit transition
    cannot leak backwards into the hold. Reliable in-hold measurements (enough
    coverage) stay per-frame and are not flattened. When the whole still span
    has no reliable measurement for a finger at all, its clamped raw
    measurements across the span are used instead of leaving every frame on a
    different noisy fallback.
    """
    recovered = 0
    n = len(observations)
    k = 0
    while k < n:
        if not still_flags[k]:
            k += 1
            continue
        start = k
        while k < n and still_flags[k]:
            k += 1
        end = k - 1
        if end - start + 1 < HAND_CONSENSUS_MIN_SPAN:
            continue
        span_with_obs = [
            m for m in range(start, end + 1) if observations[m] is not None
        ]
        if not span_with_obs:
            continue
        lookback_start = max(0, start - HAND_SHAPE_LOOKBACK)
        for name, _start in HAND_FINGERS:
            valid_in_span = sum(
                1 for m in span_with_obs
                if observations[m]["fingers"].get(name) is not None
            )
            if valid_in_span / float(len(span_with_obs)) >= HAND_SPAN_RELIABLE_FRACTION:
                continue
            samples = []
            for m in range(lookback_start, start):
                obs = observations[m]
                if obs is not None and obs["fingers"].get(name) is not None:
                    samples.append(obs["fingers"][name])
            for m in span_with_obs:
                entry = observations[m]["fingers"].get(name)
                if entry is not None:
                    samples.append(entry)
            if not samples and raw_views is not None:
                for m in span_with_obs:
                    if raw_views[m] is not None:
                        samples.append(_fallback_finger(raw_views[m], name))
            if len(samples) < HAND_CONSENSUS_MIN_SAMPLES:
                continue
            consensus = _consensus_finger(samples, name)
            for m in span_with_obs:
                observations[m]["fingers"][name] = _copy_finger(consensus, name)
            recovered += 1
    return recovered


def _interpolate_finger(a, b, t, name):
    if name == "Thumb":
        directions = []
        for da, db in zip(a["dirs"], b["dirs"]):
            mixed = _add(_scale(da, 1.0 - t), _scale(db, t))
            direction = _unit(mixed)
            directions.append(direction if direction is not None else da)
        lens = [la * (1.0 - t) + lb * t for la, lb in zip(a["lens"], b["lens"])]
        return {"dirs": directions, "lens": lens}
    flex = [fa * (1.0 - t) + fb * t for fa, fb in zip(a["flex"], b["flex"])]
    abduct = a["abduct"] * (1.0 - t) + b["abduct"] * t
    lens = [la * (1.0 - t) + lb * t for la, lb in zip(a["lens"], b["lens"])]
    return {"flex": flex, "abduct": abduct, "lens": lens}


def _fill_observations(observations, raw_views):
    """Bridge frames whose finger measurement failed anatomical checks.

    A contiguous invalid span between two valid measurements is interpolated
    in palm-relative angle space; an invalid start or end copies the nearest
    valid frame. If a finger was never valid in the run, its clamped measured
    value is kept as a last resort.
    """
    filled = []
    for obs in observations:
        if obs is None:
            filled.append(None)
            continue
        filled.append({
            "wrist": obs["wrist"],
            "side": obs["side"],
            "forward": obs["forward"],
            "normal": obs["normal"],
            "base": dict(obs["base"]),
            "fingers": {
                name: _copy_finger(obs["fingers"][name], name)
                if obs["fingers"].get(name) is not None else None
                for name, _start in HAND_FINGERS
            },
        })

    n = len(filled)
    for name, _start in HAND_FINGERS:
        valid_positions = [
            i for i in range(n)
            if filled[i] is not None and filled[i]["fingers"][name] is not None
        ]
        if not valid_positions:
            for i in range(n):
                if filled[i] is None or raw_views[i] is None:
                    continue
                filled[i]["fingers"][name] = _fallback_finger(raw_views[i], name)
            continue
        for i in range(n):
            if filled[i] is None or filled[i]["fingers"][name] is not None:
                continue
            prev_pos = None
            next_pos = None
            for pos in valid_positions:
                if pos < i:
                    prev_pos = pos
                elif pos > i:
                    next_pos = pos
                    break
            if prev_pos is not None and next_pos is not None:
                t = (i - prev_pos) / float(next_pos - prev_pos)
                filled[i]["fingers"][name] = _interpolate_finger(
                    filled[prev_pos]["fingers"][name],
                    filled[next_pos]["fingers"][name],
                    t,
                    name,
                )
            elif prev_pos is not None:
                filled[i]["fingers"][name] = _copy_finger(
                    filled[prev_pos]["fingers"][name], name)
            else:
                filled[i]["fingers"][name] = _copy_finger(
                    filled[next_pos]["fingers"][name], name)
    return filled


def _observation_speed(a, b):
    """Largest per-finger angular change between two filled observations."""
    if a is None or b is None:
        return 0.0
    speed = 0.0
    for name in ("Index", "Middle", "Ring", "Little"):
        fa = a["fingers"].get(name)
        fb = b["fingers"].get(name)
        if fa is None or fb is None:
            continue
        changes = [abs(fa["flex"][j] - fb["flex"][j]) for j in range(3)]
        changes.append(abs(fa["abduct"] - fb["abduct"]))
        speed = max(speed, sum(changes) / len(changes))
    ta = a["fingers"].get("Thumb")
    tb = b["fingers"].get("Thumb")
    if ta is not None and tb is not None:
        angles = []
        for da, db in zip(ta["dirs"], tb["dirs"]):
            ua = _unit(da) or (0.0, 0.0, 1.0)
            ub = _unit(db) or (0.0, 0.0, 1.0)
            angles.append(math.degrees(math.acos(_clamp(_dot(ua, ub), -1.0, 1.0))))
        speed = max(speed, sum(angles) / len(angles))
    return speed


def _median_observation(observations):
    """Temporal median of filled palm-relative observations."""
    if not observations:
        return None
    first = observations[0]
    forward = _unit(tuple(
        median([obs["forward"][c] for obs in observations]) for c in range(3)
    )) or first["forward"]
    normal_raw = tuple(
        median([obs["normal"][c] for obs in observations]) for c in range(3)
    )
    normal = _unit(_sub(normal_raw, _scale(forward, _dot(normal_raw, forward))))
    if normal is None:
        fallback = _unit(_sub(first["normal"], _scale(forward, _dot(first["normal"], forward))))
        normal = fallback or _unit(first["normal"]) or first["normal"]
    side_axis = _cross(forward, normal)
    wrist = tuple(
        median([obs["wrist"][c] for obs in observations]) for c in range(3)
    )

    base = {}
    fingers = {}
    for name, _start in HAND_FINGERS:
        base[name] = tuple(
            median([obs["base"][name][c] for obs in observations]) for c in range(3)
        )
        entries = [obs["fingers"][name] for obs in observations if obs["fingers"].get(name)]
        if not entries:
            continue
        lens = [
            median([entry["lens"][j] for entry in entries]) for j in range(3)
        ]
        if name == "Thumb":
            dirs = []
            for j in range(3):
                mixed = tuple(
                    median([entry["dirs"][j][c] for entry in entries]) for c in range(3)
                )
                direction = _unit(mixed)
                if direction is None:
                    direction = entries[0]["dirs"][j]
                dirs.append(direction)
            fingers[name] = {"dirs": dirs, "lens": lens}
        else:
            flexions = [
                median([entry["flex"][j] for entry in entries]) for j in range(3)
            ]
            abduction = median([entry["abduct"] for entry in entries])
            clean_flex, clean_abduct = _clean_finger(flexions, abduction)
            fingers[name] = {
                "flex": clean_flex,
                "abduct": clean_abduct,
                "lens": lens,
            }
    return {
        "wrist": wrist,
        "side": side_axis,
        "forward": forward,
        "normal": normal,
        "base": base,
        "fingers": fingers,
    }


def _observation_to_world(observation):
    """Rebuild 21 world points from a palm-relative observation."""
    wrist = observation["wrist"]
    side_axis = observation["side"]
    forward = observation["forward"]
    normal = observation["normal"]

    def to_world(local):
        return (
            wrist[0] + local[0] * side_axis[0] + local[1] * forward[0] + local[2] * normal[0],
            wrist[1] + local[0] * side_axis[1] + local[1] * forward[1] + local[2] * normal[1],
            wrist[2] + local[0] * side_axis[2] + local[1] * forward[2] + local[2] * normal[2],
        )

    points = [None] * 21
    points[0] = wrist
    for name, start in HAND_FINGERS:
        local = observation["base"][name]
        points[start] = to_world(local)
        finger = observation["fingers"].get(name)
        if finger is None:
            continue
        for j in range(3):
            if name == "Thumb":
                step = _scale(finger["dirs"][j], finger["lens"][j])
            else:
                direction = _direction_from_angles(finger["flex"][j], finger["abduct"])
                step = _scale(direction, finger["lens"][j])
            local = _add(local, step)
            if start + j + 1 < 21:
                points[start + j + 1] = to_world(local)
    return points


def _write_world_shape(hand, observation):
    rebuilt = _observation_to_world(observation)
    if any(point is None for point in rebuilt):
        return False
    center = hand["world"]
    for p, point in enumerate(rebuilt):
        replacement = {"x": point[0], "y": point[1], "z": point[2]}
        if p < len(center):
            for extra in ("visibility", "presence"):
                if extra in center[p]:
                    replacement[extra] = center[p][extra]
        center[p] = replacement
    return True


def smooth_world_hand(hand, sources, side):
    """Replace a hand's metric world points with the window's cleaned median."""
    if not hand.get("world"):
        return False
    raw_views = [
        _raw_hand_view(source, side) for source in sources if source is not None
    ]
    raw_views = [view for view in raw_views if view is not None]
    if not raw_views:
        return False
    references = _finger_reference_ratios(raw_views)
    palm_reference = _palm_reference(raw_views)
    observations = [
        _observation_from_view(view, references, palm_reference) for view in raw_views
    ]
    filled = _fill_observations(observations, raw_views) or observations
    median_obs = _median_observation(filled)
    if median_obs is None:
        return False
    return _write_world_shape(hand, median_obs)


def smooth_hands(frames, window=5, max_speed=0.02, min_run=HAND_MIN_RUN):
    """Median-filter each physical hand within its contiguous detections.

    The image landmarks keep the coordinate-wise median policy: a still hand
    (pose wrist speed <= max_speed) gets the full `window` centred median, run
    ends included; a moving hand only gets a 3-frame centred median on frames
    with both neighbours inside the run. The metric world handset is filtered
    in palm-relative angle space with anatomical checks, invalid metric frames
    bridged from the run's valid measurements, and temporal medians on the
    resulting palm orientation and finger angles. Runs shorter than min_run
    stay as measured.
    """
    runs = frames_filtered = 0
    picks = picked_hands_sequence(frames)
    for side in ("Left", "Right"):
        slot = [pick[side] for pick in picks]
        groups = []
        run = []
        for i, hand in enumerate(slot):
            if hand is not None:
                run.append(i)
            elif run:
                groups.append(run)
                run = []
        if run:
            groups.append(run)

        # Reference finger proportions use every metric frame of this hand in
        # the clip, so a short run still inherits a sensible scale.
        all_views = []
        for group in groups:
            if len(group) < min_run:
                continue
            for i in group:
                if slot[i] and slot[i].get("world"):
                    view = _raw_hand_view(slot[i], side)
                    if view is not None:
                        all_views.append(view)
        references = _finger_reference_ratios(all_views)
        palm_reference = _palm_reference(all_views)

        for group in groups:
            n = len(group)
            if n < min_run:
                continue
            runs += 1
            landmark_src = [
                [dict(p) for p in slot[i]["landmarks"]]
                if slot[i] and slot[i].get("landmarks") else None
                for i in group
            ]
            raw_views = [
                _raw_hand_view(slot[i], side) if slot[i] and slot[i].get("world") else None
                for i in group
            ]
            observations = [
                _observation_from_view(view, references, palm_reference)
                if view is not None else None
                for view in raw_views
            ]
            still_flags = []
            for i in group:
                speed = pose_speed(frames, i, side)
                measured_spread = hand_wrist_spread(slot, i)
                still_flags.append(
                    speed is None
                    or speed <= max_speed
                    or (
                        measured_spread is not None
                        and measured_spread <= HAND_STILL_SPREAD
                        and pose_path_straightness(frames, i, side)
                        < HAND_STILL_STRAIGHTNESS
                    )
                )
            _apply_still_span_consensus(observations, still_flags, raw_views)
            filled = _fill_observations(observations, raw_views)
            owned_world = []
            for obs in observations:
                if obs is None:
                    owned_world.append(False)
                else:
                    owned_world.append(all(
                        obs["fingers"].get(name) is not None
                        for name, _start in HAND_FINGERS
                    ))

            shape_speed = [0.0] * n
            if n > 1:
                for m in range(n):
                    reference = filled[m - 1] if m > 0 else filled[1]
                    shape_speed[m] = _observation_speed(filled[m], reference)

            for k, i in enumerate(group):
                hand = slot[i]
                if not hand:
                    continue
                changed = False
                still = still_flags[k]
                if still:
                    lo, hi = median_window(n, k, window)
                else:
                    half = HAND_MOVE_WINDOW // 2
                    if k - half < 0 or k + half >= n:
                        lo = hi = None  # keep the measured run end
                    else:
                        lo, hi = k - half, k + half

                # Image landmarks: coordinate-wise median (wrist placement).
                if hand.get("landmarks") and lo is not None:
                    with_key = [
                        landmark_src[m]
                        for m in range(lo, hi + 1)
                        if landmark_src[m] is not None
                    ]
                    if len(with_key) >= 2:
                        for p in range(len(hand["landmarks"])):
                            points = [s[p] for s in with_key if len(s) > p]
                            if len(points) < 2:
                                continue
                            replacement = {
                                "x": median([q["x"] for q in points]),
                                "y": median([q["y"] for q in points]),
                                "z": median([q["z"] for q in points]),
                            }
                            for extra in ("visibility", "presence"):
                                if extra in hand["landmarks"][p]:
                                    replacement[extra] = hand["landmarks"][p][extra]
                            hand["landmarks"][p] = replacement
                            changed = True

                # Metric hand set: cleaned palm-relative temporal median.
                if hand.get("world") and filled[k] is not None:
                    # A still wrist's palm orientation is always smoothed by
                    # the still window; a fast finger-shape change may keep
                    # the moving finger policy, but a single-frame orientation
                    # glitch at the span edge must not survive it.
                    world_still = still and (
                        shape_speed[k] <= HAND_SHAPE_SPEED or not owned_world[k]
                    )
                    median_obs = None
                    if still:
                        wlo, whi = median_window(n, k, window)
                        still_observations = [
                            filled[m] for m in range(wlo, whi + 1)
                            if filled[m] is not None
                        ]
                        orientation_obs = (
                            _median_observation(still_observations)
                            if still_observations else None
                        )
                        if world_still or orientation_obs is None:
                            median_obs = orientation_obs
                        else:
                            half = HAND_MOVE_WINDOW // 2
                            if k - half >= 0 and k + half < n:
                                shape_observations = [
                                    filled[m] for m in range(k - half, k + half + 1)
                                    if filled[m] is not None
                                ]
                                shape_obs = (
                                    _median_observation(shape_observations)
                                    if shape_observations else None
                                )
                            else:
                                shape_obs = None
                            fingers_obs = shape_obs or filled[k]
                            median_obs = {
                                "wrist": orientation_obs["wrist"],
                                "side": orientation_obs["side"],
                                "forward": orientation_obs["forward"],
                                "normal": orientation_obs["normal"],
                                "base": orientation_obs["base"],
                                "fingers": fingers_obs["fingers"],
                            }
                    else:
                        half = HAND_MOVE_WINDOW // 2
                        if k - half < 0 or k + half >= n:
                            # Never slide a moving run-end window inward over
                            # an earlier, different hand pose: that median can
                            # outvote the real run-end orientation and snap the
                            # hand back to the old pose. A fully valid frame is
                            # already measured; a partially valid frame keeps
                            # its own measured palm frame and only rebuilds its
                            # fingers from the cleaned own-frame observation.
                            if not owned_world[k]:
                                if _write_world_shape(hand, filled[k]):
                                    changed = True
                        else:
                            wlo, whi = k - half, k + half
                            window_observations = [
                                filled[m] for m in range(wlo, whi + 1)
                                if filled[m] is not None
                            ]
                            if window_observations:
                                median_obs = _median_observation(window_observations)
                    if median_obs is not None and _write_world_shape(hand, median_obs):
                        changed = True
                if changed:
                    frames_filtered += 1
    return runs, frames_filtered


def stabilize(dataset, hand_window=5, pose_window=3, max_speed=0.02):
    frames = dataset.get("frames") or []
    smoothed = smooth_pose(frames, pose_window)
    runs, filtered = smooth_hands(frames, hand_window, max_speed)
    return {"pose_frames": smoothed, "runs": runs, "hand_frames": filtered}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=None,
                    help="directory of *_landmarks.json (default: the pose folder when no --file)")
    ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--hand-window", type=int, default=5)
    ap.add_argument("--pose-window", type=int, default=3)
    ap.add_argument("--max-speed", type=float, default=0.02)
    ap.add_argument("--exclude", action="append", default=[],
                    help="glob to skip, e.g. --exclude 'gloss_*' (repeatable)")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    paths = [Path(p) for p in args.file]
    if args.dir is None and not paths:
        args.dir = str(Path(__file__).resolve().parent / "output_landmarks_pose")
    if args.dir:
        paths += sorted(Path(args.dir).glob("*_landmarks.json"))
    for pattern in args.exclude:
        skipped = [p for p in paths if p.match(pattern)]
        paths = [p for p in paths if not p.match(pattern)]
        print(f"excluding {len(skipped)} file(s) matching {pattern}")
    if args.apply:
        print(f"about to write {len(paths)} file(s)")

    total = 0
    changed = 0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        stats = stabilize(data, args.hand_window, args.pose_window, args.max_speed)
        total += 1
        touched = stats["hand_frames"] or stats["pose_frames"]
        if touched:
            changed += 1
        if args.apply and touched:
            # Match extract_pose_hands.py: indented JSON, so a stabilised file
            # stays reviewable and diffs stay readable.
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        elif total <= 20 or stats["hand_frames"]:
            print(f"{path.name}: pose={stats['pose_frames']} "
                  f"runs={stats['runs']} hand_frames={stats['hand_frames']}")
    print(f"files {total}, changed {changed}, applied={args.apply}")


if __name__ == "__main__":
    main()
