"""Remove tracker artefacts from the landmark clips, in place.

The MediaPipe pass that produced ``output_landmarks`` trusts the model's
per-frame handedness label and keeps every detection it emits. Measured on
the clips shipped in this repo:

* 79 of the 184 per-gloss clips have a hand label that flips mid-clip
  (283 flips), and 38 of the 104 sentence clips (144 flips);
* 113 gloss clips and 86 sentence clips contain frames where ONE physical
  hand is reported twice (520 and 486 frames).

Both artefacts reached the avatars: the web and Unity retargeters bucket
hands by that label, so a flip moved the sign to the other arm - across the
body, into the space the idle hand occupied - and a duplicate drove two
arms to the same place. That was the overlapping-hands symptom.

This pass repairs the data rather than the two consumers, so both clients
are fixed at once:

R1  Within a frame, drop duplicate detections of one hand: same label twice
    (left/right are unique per frame) or wrists closer than MERGE_DIST.
    The higher ``handedness_score`` wins.
R2  Resolve each single detection's label from the body pose when the pose
    wrists separate unambiguously, and from nearby pose-resolved frames when
    the wrists are too close. A clip-wide majority label is only the fallback
    when no pose can arbitrate (pose-less clips). Pose-supported left/right
    switches are real (for example one hand resting in the lap while the other
    signs) and must not be flattened to one label.
R3  In a STRONGLY single-handed clip (two-hand frames <= 10%), drop extra
    detections only when they are not a distinct pose-supported hand. Two
    detections that resolve to left and right pose wrists are genuine and are
    kept even though the clip is mostly single-handed. Same-side or
    unsupported seconds are tracker hallucinations: keep the detection nearest
    its own pose wrist, otherwise the one nearest the previous kept wrist.
R4  Remove interior stretches with no usable hand that last MAX_GAP_SECONDS
    or longer. A short dropout is bridged by the retargeters (they hold the
    last pose for HAND_GAP_HOLD); a longer one is missing footage, and playing
    it froze the sign or dropped the arm to rest mid-sign. The frames are
    removed, not retimed, so the clip simply gets shorter.

Mixed clips (many genuine two-hand frames) keep their two-hand frames; only
R1, R2 and R4 apply there. The pass is idempotent, writes only files that
changed, and prints a before/after summary.

Usage (from the repo root):

    python ISL_MediaPipe/clean_landmarks.py            # report only
    python ISL_MediaPipe/clean_landmarks.py --apply    # rewrite in place
    python ISL_MediaPipe/clean_landmarks.py --dir PATH # another directory
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

MERGE_DIST = 0.04  # normalised image distance treated as the same hand
SINGLE_MAJORITY = 0.5  # >= this share of single-hand frames -> stabilise labels
STRONG_SINGLE = 0.10  # <= this share of two-hand frames -> keep one hand/frame
MAX_GAP_SECONDS = 0.5  # interior no-hand stretch that is missing footage, not a hold


def wrist(hand: dict) -> dict:
    return hand["landmarks"][0]


def wrist_dist(a: dict, b: dict) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def valid_hands(frame: dict) -> list[dict]:
    hands = []
    for hand in frame.get("hands") or []:
        lms = hand.get("landmarks")
        if isinstance(lms, list) and len(lms) == 21:
            hands.append(hand)
    return hands


def pose_side(hand: dict, frame: dict):
    """Physical side when the two pose wrists can arbitrate, else None.

    Matches SignRetarget.ResolveSide and stabilize_landmarks.resolve_side:
    nearest wrist wins only inside the 0.15 gate and with a 0.015 margin.
    Outside that the detector's label/continuity has to decide.
    """
    pose = frame.get("pose") or {}
    points = pose.get("landmarks") or []
    if len(points) <= 16:
        return None
    left, right = points[15], points[16]
    landmarks = hand.get("landmarks") or []
    if not left or not right or not landmarks:
        return None
    wrist_point = landmarks[0]
    dl = wrist_dist(wrist_point, left)
    dr = wrist_dist(wrist_point, right)
    if min(dl, dr) > 0.15 or abs(dl - dr) < 0.015:
        return None
    return "Left" if dl < dr else "Right"


def _hand_claim_cost(hand: dict, frame: dict):
    """Distance from a detection's wrist to the pose wrist for its own side.

    Mirrors SignRetarget.ResolveSide/BestHand so the cleaner keeps the same
    detection the baker will choose when the pose is available.
    """
    pose = frame.get("pose") or {}
    points = pose.get("landmarks") or []
    if len(points) <= 16:
        return None
    left, right = points[15], points[16]
    if not left or not right:
        return None
    landmarks = hand.get("landmarks") or []
    if not landmarks:
        return None
    wrist_point = landmarks[0]
    side = pose_side(hand, frame)
    if side is None:
        side = hand.get("handedness")
    anchor = left if side == "Left" else right if side == "Right" else None
    if anchor is None:
        return None
    return wrist_dist(wrist_point, anchor)


def _better_candidate(challenger: dict, incumbent: dict, frame: dict) -> bool:
    """True when ``challenger`` should replace ``incumbent`` on the same hand.

    Pose wrist proximity wins when both frames carry a pose (it matches the
    retargeter); handedness confidence is the fallback for pose-less clips.
    """
    new_cost = _hand_claim_cost(challenger, frame) if frame is not None else None
    old_cost = _hand_claim_cost(incumbent, frame) if frame is not None else None
    if new_cost is not None and old_cost is not None and abs(new_cost - old_cost) > 1e-9:
        return new_cost < old_cost
    return (challenger.get("handedness_score") or 0.0) > (
        incumbent.get("handedness_score") or 0.0
    )


def dedupe(hands: list[dict], frame: dict | None = None) -> list[dict]:
    """R1: keep one detection per physical hand, in place order.

    A shared label is NOT evidence of a duplicate. MediaPipe labels both hands
    of a two-handed sign the same way often enough that the earlier
    ``same_label or close`` test deleted a real hand: 787 frames in 181 clips,
    always keeping whichever detection had the marginally higher score, which
    alternated frame to frame. The retarget then teleported the hand between two
    positions and rolled it up to 180 degrees - measured as the worst jitter in
    the corpus. Only the wrist distance identifies the same physical hand
    reported twice. Two hands at different places are two hands, and the
    two-hand branch of clean_dataset labels them by position afterwards.
    """
    kept: list[dict] = []
    for hand in hands:
        dup = None
        for i, other in enumerate(kept):
            if wrist_dist(wrist(hand), wrist(other)) < MERGE_DIST:
                dup = i
                break
        if dup is None:
            kept.append(hand)
        elif _better_candidate(hand, kept[dup], frame):
            kept[dup] = hand
    return kept


def splice_long_gaps(dataset: dict) -> int:
    """R4: remove interior stretches with no usable hand (>= MAX_GAP_SECONDS).

    Returns how many frames were removed. A clip that ends inside a hole keeps
    it: playback stops there anyway and the player eases the arms down.
    """
    frames = dataset.get("frames") or []
    fps = float(dataset.get("fps") or 25.0)
    keep: list[dict] = []
    removed = 0
    i = 0
    while i < len(frames):
        if valid_hands(frames[i]):
            keep.append(frames[i])
            i += 1
            continue
        j = i
        while j < len(frames) and not valid_hands(frames[j]):
            j += 1
        interior = i > 0 and j < len(frames)
        if interior and (j - i) / fps >= MAX_GAP_SECONDS:
            removed += j - i
        else:
            keep.extend(frames[i:j])
        i = j
    if removed:
        dataset["frames"] = keep
        dataset["cleaned_frame_count"] = len(keep)
    return removed


def _has_pose(frame: dict) -> bool:
    pose = frame.get("pose") or {}
    points = pose.get("landmarks") or []
    return len(points) > 16 and bool(points[15]) and bool(points[16])


def _opposite(side: str) -> str:
    return "Left" if side == "Right" else "Right"


# Frame-to-frame detection linking for physical-side identity. A hand keeps
# the same side across a dropped detection frame, and a hand moving quickly
# may shift a little further between frames, so the distance gate grows with
# the number of skipped frames. Conservative enough not to link two different
# hands through an occlusion.
TRACK_MAX_GAP = 2
TRACK_DIST_BASE = 0.06
TRACK_DIST_STEP = 0.06
# Track side resolution is a small robust labelling problem: each track pays
# its accumulated pose-wrist costs plus a weak detector-label cost, and two
# tracks seen together in one frame prefer opposite sides. The pose-wrist
# distances are the measurement; the raw detector label is only a tie-breaker
# for pose-less or ambiguous frames. Keep the label weight well below the
# smallest pose-resolvable wrist margin (0.015) per frame, otherwise a long
# mislabelled track can outvote consistent pose evidence.
TRACK_LABEL_WEIGHT = 0.01
TRACK_CONFLICT_PENALTY = 0.25
TRACK_SOLVER_PASSES = 16
# A hand that stops being detected and a different hand of the other side
# appearing at a nearby resting spot can have almost identical wrist
# coordinates. Do not let one track absorb that new hand when the wrist
# visibly jumped to the other side; a small pose-wrist wobble on the same
# still hand (well under this distance) stays linked and is resolved by the
# track's accumulated evidence instead.
TRACK_SIDE_SPLIT_DIST = 0.03
# A real handoff can still slip past TRACK_SIDE_SPLIT_DIST: one hand leaves a
# resting spot and the other arrives at almost the same wrist coordinates.
# Split such a tail off only when both sides are strongly backed by independent
# evidence: the prefix has a clear pose-wrist margin and detector-label
# majority for its side, and the terminal tail has at least eight opposite-pose
# detections with a near-unanimous opposite detector label. Pose wobble or a
# detector label that disagrees with pose leaves the track intact.
TRACK_HANDOFF_MIN_VOTES = 8
TRACK_HANDOFF_MIN_PREFIX_MARGIN = 0.15
TRACK_HANDOFF_MIN_LABEL_CONSENSUS = 0.9


def _pose_distances(hand: dict, frame: dict):
    """Distances to the pose wrists when those wrists can arbitrate a side.

    Same gate as :func:`pose_side`, but keeps both distances so a temporal
    assignment can compare candidate sides instead of only the local winner.
    """
    pose = frame.get("pose") or {}
    points = pose.get("landmarks") or []
    if len(points) <= 16:
        return None
    left, right = points[15], points[16]
    landmarks = hand.get("landmarks") or []
    if not left or not right or not landmarks:
        return None
    wrist_point = landmarks[0]
    dl = wrist_dist(wrist_point, left)
    dr = wrist_dist(wrist_point, right)
    if min(dl, dr) > 0.15 or abs(dl - dr) < 0.015:
        return None
    return dl, dr


def _pair_labels(hands: list[dict], frame: dict) -> list[str]:
    """Give two detections one Left and one Right label.

    Pose wrists arbitrate when they identify distinct physical sides. If only
    one detection resolves, the other gets the opposite label (they are two
    distinct detections, not a merged duplicate). With no useful pose, fall
    back to the front-facing camera order: the signer's right hand is on the
    viewer's left (smaller x).
    """
    sides = [pose_side(hand, frame) for hand in hands]
    resolved = {}
    for hand, side in zip(hands, sides):
        if side is not None and side not in resolved:
            resolved[side] = hand
    labels = [None] * len(hands)
    if len(resolved) == 2:
        for i, hand in enumerate(hands):
            for side, chosen in resolved.items():
                if chosen is hand:
                    labels[i] = side
                    break
        return labels
    if len(resolved) == 1:
        side, chosen = next(iter(resolved.items()))
        for i, hand in enumerate(hands):
            if chosen is hand:
                labels[i] = side
            else:
                labels[i] = _opposite(side)
        return labels
    order = sorted(range(len(hands)), key=lambda i: wrist(hands[i])["x"])
    for rank, index in enumerate(order):
        labels[index] = "Right" if rank == 0 else "Left"
    return labels


def _track_running_side(track):
    """Current side implied by everything linked into a track so far."""
    cost_left = track.get("cost_left", 0.0)
    cost_right = track.get("cost_right", 0.0)
    labels = track.get("labels") or {}
    left = cost_left + TRACK_LABEL_WEIGHT * labels.get("Right", 0)
    right = cost_right + TRACK_LABEL_WEIGHT * labels.get("Left", 0)
    if abs(left - right) <= 1e-9:
        return None
    return "Left" if left < right else "Right"


def _add_to_track(track, fi, hi, hand, frame):
    track.setdefault("entries", []).append((fi, hi))
    track["last_frame"] = fi
    track["last_wrist"] = wrist(hand)
    track["last_side"] = pose_side(hand, frame)
    track["last_label"] = hand.get("handedness")
    distances = _pose_distances(hand, frame)
    if distances is not None:
        dl, dr = distances
        track["cost_left"] = track.get("cost_left", 0.0) + dl
        track["cost_right"] = track.get("cost_right", 0.0) + dr
        track["pose_votes"] = track.get("pose_votes", 0) + 1
    label = hand.get("handedness")
    if label in ("Left", "Right"):
        labels = track.setdefault("labels", {})
        labels[label] = labels.get(label, 0) + 1


def _build_tracks(frames, hands_by_frame):
    """Link detections across frames into per-hand tracks.

    Returns ``(tracks, owner)`` where each track holds its ``(frame, hand)``
    entries and ``owner[(frame, hand)]`` is its track index. Detections are
    matched to the nearest active track within a gap-scaled wrist radius;
    one detection can only join one track and one track can only claim one
    detection per frame. A link across skipped frames is only made when the
    per-frame pose side or the detector label agrees at both ends, so a hand
    that leaves one side of the lap and a different hand that arrives near the
    same spot after a gap do not become one track. A wrist that has visibly
    moved to the opposite pose-resolved side also starts a new track instead
    of carrying the old hand's identity across the body.
    """
    tracks = []
    active = []
    owner = {}
    for fi, hands in enumerate(hands_by_frame):
        active = [
            ti for ti in active
            if fi - tracks[ti]["last_frame"] - 1 <= TRACK_MAX_GAP
        ]
        candidates = []
        for hi, hand in enumerate(hands):
            w = wrist(hand)
            label = hand.get("handedness")
            side = pose_side(hand, frames[fi])
            for ti in active:
                track = tracks[ti]
                gap = fi - track["last_frame"] - 1
                if gap < 0 or gap > TRACK_MAX_GAP:
                    continue
                limit = TRACK_DIST_BASE + TRACK_DIST_STEP * gap
                dist = wrist_dist(w, track["last_wrist"])
                if dist > limit:
                    continue
                if gap > 0:
                    same_pose = (
                        side is not None and side == track["last_side"]
                    )
                    same_label = (
                        label in ("Left", "Right")
                        and label == track["last_label"]
                    )
                    if not (same_pose or same_label):
                        continue
                settled = _track_running_side(track)
                if (
                    side is not None
                    and settled is not None
                    and side != settled
                    and dist > TRACK_SIDE_SPLIT_DIST
                ):
                    continue
                candidates.append((dist, hi, ti))
        candidates.sort()
        used_hands = set()
        used_tracks = set()
        for _dist, hi, ti in candidates:
            if hi in used_hands or ti in used_tracks:
                continue
            _add_to_track(tracks[ti], fi, hi, hands[hi], frames[fi])
            used_hands.add(hi)
            used_tracks.add(ti)
            owner[(fi, hi)] = ti
        for hi, hand in enumerate(hands):
            if hi in used_hands:
                continue
            ti = len(tracks)
            track = {}
            _add_to_track(track, fi, hi, hand, frames[fi])
            tracks.append(track)
            owner[(fi, hi)] = ti
            active.append(ti)
    return _split_handoff_tails(frames, hands_by_frame, tracks, owner)


def _track_from_entries(entries, frames, hands_by_frame):
    """Rebuild a track (and its running evidence) from its linked entries."""
    track = {"entries": []}
    for fi, hi in entries:
        _add_to_track(
            track, fi, hi, hands_by_frame[fi][hi], frames[fi]
        )
    return track


def _split_handoff_tails(frames, hands_by_frame, tracks, owner):
    """Split a clearly evidenced handoff suffix off an existing track.

    The wrist linker normally starts a new track when a new detection arrives
    on the opposite pose-resolved side, but two hands resting at nearly the
    same spot can be closer than TRACK_SIDE_SPLIT_DIST. A long suffix that
    consistently disagrees with the track's established side is then trapped
    inside the old track and outvoted by its accumulated prefix. Splitting it
    recovers the second hand's true side. The gates intentionally require
    agreement from both pose-wrist geometry and the detector labels over a
    sustained suffix, because a single noisy pose wrist (especially with
    crossing or overlapping arms) also produces short opposite-side tails
    that should stay with the original hand.
    """
    base_count = len(tracks)
    if base_count == 0:
        return tracks, owner
    sides_before = [_track_running_side(track) for track in tracks]
    side_lookup = list(sides_before)
    for ti in range(base_count):
        track = tracks[ti]
        entries = track.get("entries") or []
        if len(entries) < TRACK_HANDOFF_MIN_VOTES + 1:
            continue
        base_side = sides_before[ti]
        if base_side is None:
            continue
        opposite = _opposite(base_side)
        suffix_start = None
        votes = 0
        for idx in range(len(entries) - 1, -1, -1):
            fi, hi = entries[idx]
            ps = pose_side(hands_by_frame[fi][hi], frames[fi])
            if ps == base_side:
                break
            if ps == opposite:
                votes += 1
                suffix_start = idx
        if (
            suffix_start is None
            or suffix_start == 0
            or votes < TRACK_HANDOFF_MIN_VOTES
        ):
            continue
        prefix_entries = entries[:suffix_start]
        suffix_entries = entries[suffix_start:]

        prefix_support = 0
        prefix_margin = 0.0
        prefix_labels = collections.Counter()
        for fi, hi in prefix_entries:
            hand = hands_by_frame[fi][hi]
            label = hand.get("handedness")
            if label in ("Left", "Right"):
                prefix_labels[label] += 1
            distances = _pose_distances(hand, frames[fi])
            if distances is None:
                continue
            dl, dr = distances
            if (dl < dr) == (base_side == "Left"):
                prefix_support += 1
                prefix_margin += abs(dl - dr)
        if prefix_support == 0:
            continue
        if prefix_margin / prefix_support < TRACK_HANDOFF_MIN_PREFIX_MARGIN:
            continue
        if prefix_labels.get(base_side, 0) <= prefix_labels.get(opposite, 0):
            continue

        suffix_labels = collections.Counter()
        for fi, hi in suffix_entries:
            label = hands_by_frame[fi][hi].get("handedness")
            if label in ("Left", "Right"):
                suffix_labels[label] += 1
        labelled = sum(suffix_labels.values())
        if (
            labelled == 0
            or suffix_labels.get(opposite, 0) / labelled
            < TRACK_HANDOFF_MIN_LABEL_CONSENSUS
        ):
            continue

        # If the other hand is already detected on the opposite side during
        # the suffix, this pose flip is a wrist mix-up inside a two-hand
        # overlap, not a handoff.
        overlap_total = 0
        overlap_same = 0
        for fi, hi in suffix_entries:
            if len(hands_by_frame[fi]) != 2:
                continue
            other_ti = owner.get((fi, 1 - hi))
            if other_ti is None or other_ti == ti:
                continue
            other_side = (
                side_lookup[other_ti]
                if other_ti < len(side_lookup)
                else None
            )
            if other_side is None:
                continue
            overlap_total += 1
            if other_side == opposite:
                overlap_same += 1
        if overlap_total and overlap_same * 2 >= overlap_total:
            continue

        tracks[ti] = _track_from_entries(
            prefix_entries, frames, hands_by_frame
        )
        new_track = _track_from_entries(
            suffix_entries, frames, hands_by_frame
        )
        new_ti = len(tracks)
        for fi, hi in suffix_entries:
            owner[(fi, hi)] = new_ti
        tracks.append(new_track)
        side_lookup.append(opposite)
    return tracks, owner


def _track_evidence(track, frames, hands_by_frame):
    """Pose-wrist cost and detector-label votes accumulated over one track."""
    cost_left = cost_right = 0.0
    pose_votes = 0
    labels = collections.Counter()
    for fi, hi in track["entries"]:
        hand = hands_by_frame[fi][hi]
        label = hand.get("handedness")
        if label in ("Left", "Right"):
            labels[label] += 1
        distances = _pose_distances(hand, frames[fi])
        if distances is not None:
            dl, dr = distances
            cost_left += dl
            cost_right += dr
            pose_votes += 1
    return cost_left, cost_right, pose_votes, labels


def _track_supports_side(evidence, side):
    """True when a track's own pose evidence favours the assigned side.

    A two-hand frame in a strongly single-handed clip may only keep both
    detections when each wrist track is backed by pose evidence across its
    lifetime, not merely because the same-frame constraint forced one track to
    each side. Without this check a one-frame hallucination near a real hand
    would be given the opposite side by the constraint and survive R3.
    """
    cost_left, cost_right, pose_votes, _labels = evidence
    if pose_votes <= 0:
        return False
    if side == "Left":
        return cost_left < cost_right
    if side == "Right":
        return cost_right < cost_left
    return False


def _track_unary_costs(evidence):
    """Unary Left/Right costs for one track.

    Pose-wrist distances over the track carry the measurement; a raw detector
    label vote is a weak cost so it can settle a resting hand whose pose wrist
    is noisy, but cannot outvote a long confidently measured track.
    """
    cost_left, cost_right, pose_votes, labels = evidence
    return (
        cost_left + TRACK_LABEL_WEIGHT * labels.get("Right", 0),
        cost_right + TRACK_LABEL_WEIGHT * labels.get("Left", 0),
        pose_votes,
    )


def _assign_hand_sides_detailed(frames: list[dict], hands_by_frame=None):
    """Temporal side assignment plus the track evidence behind it.

    Returns ``(result, tracks, owner, supported)``: the per-detection labels
    (same shape as :func:`assign_hand_sides`), the wrist tracks, the
    ``(frame, hand_index) -> track`` map, and one bool per track saying whether
    its own pose evidence favours the side it was assigned.

    Tracks are scored independently from their accumulated pose-wrist cost and
    detector-label votes first. Two tracks that share a frame then pay a finite
    conflict cost when given the same side, so a confident moving hand settles
    a weak stationary palm next to it without letting one bad overlap cascade
    through every track in the clip.
    """
    if hands_by_frame is None:
        hands_by_frame = [valid_hands(frame) for frame in frames]
    result = [[None] * len(hands) for hands in hands_by_frame]
    tracks, owner = _build_tracks(frames, hands_by_frame)
    supported = [False] * len(tracks)
    if not tracks:
        return result, tracks, owner, supported

    edge_counts: dict[tuple[int, int], int] = {}
    for fi, hands in enumerate(hands_by_frame):
        if len(hands) != 2:
            continue
        a = owner.get((fi, 0))
        b = owner.get((fi, 1))
        if a is None or b is None or a == b:
            continue
        key = (a, b) if a < b else (b, a)
        edge_counts[key] = edge_counts.get(key, 0) + 1
    adjacency: list[list[tuple[int, int]]] = [[] for _ in tracks]
    for (a, b), count in edge_counts.items():
        adjacency[a].append((b, count))
        adjacency[b].append((a, count))

    evidence = [_track_evidence(track, frames, hands_by_frame) for track in tracks]
    unary = [_track_unary_costs(item) for item in evidence]
    sides: list[str | None] = [None] * len(tracks)
    tied = [abs(cost_left - cost_right) <= 1e-9 for cost_left, cost_right, _ in unary]
    for ti, (cost_left, cost_right, _votes) in enumerate(unary):
        if tied[ti]:
            continue
        sides[ti] = "Left" if cost_left < cost_right else "Right"

    def energy(ti: int, side: str) -> float:
        cost_left, cost_right, _votes = unary[ti]
        total = cost_left if side == "Left" else cost_right
        for neighbour, overlap in adjacency[ti]:
            if sides[neighbour] == side:
                total += TRACK_CONFLICT_PENALTY * overlap
        return total

    # Deterministic coordinate descent. A track only moves when its total
    # cost (measurement plus conflicts) strictly improves, so an already clean
    # clip is a fixed point and the pass is idempotent.
    for _ in range(TRACK_SOLVER_PASSES):
        changed = False
        for ti in range(len(tracks)):
            if tied[ti]:
                continue
            current = sides[ti]
            left = energy(ti, "Left")
            right = energy(ti, "Right")
            if left < right - 1e-9:
                want = "Left"
            elif right < left - 1e-9:
                want = "Right"
            else:
                want = current
            if want is not None and want != current:
                sides[ti] = want
                changed = True
        if not changed:
            break

    # Tracks with no preference at all (no usable pose and tied labels) adopt
    # the opposite of a settled neighbour when one exists; otherwise they
    # stay None and the caller falls back to per-frame resolution.
    for ti in range(len(tracks)):
        if not tied[ti]:
            continue
        left = energy(ti, "Left")
        right = energy(ti, "Right")
        if left < right - 1e-9:
            sides[ti] = "Left"
        elif right < left - 1e-9:
            sides[ti] = "Right"

    for ti, side in enumerate(sides):
        if side is None:
            continue
        for fi, hi in tracks[ti]["entries"]:
            result[fi][hi] = side
        supported[ti] = _track_supports_side(evidence[ti], side)
    return result, tracks, owner, supported


def assign_hand_sides(frames: list[dict], hands_by_frame=None) -> list[list[str | None]]:
    """Resolve each detection to a physical side with temporal consistency.

    Per-frame pose-wrist proximity is used as the per-track evidence, but a
    hand is one physical object for as long as its wrist track is continuous:
    it cannot change sides halfway through. Two detections visible in the same
    frame must be the two different hands, so their tracks are constrained to
    opposite sides. Solving those constraints over each connected group of
    tracks stops a noisy pose wrist from handing one physical hand to the
    other arm when the true hand of that arm enters or leaves around it
    (the ``help_me`` frame-61..65 handoff). Returns side labels aligned with
    ``hands_by_frame``; ``None`` entries fall back to per-frame resolution.
    """
    return _assign_hand_sides_detailed(frames, hands_by_frame)[0]


def _temporal_two_hand_support(fi, hand_count, assignments, owner, supported):
    """True when two detections are distinct, pose-backed wrist tracks."""
    if hand_count != 2 or assignments is None:
        return False
    assigned = assignments[fi]
    if len(assigned) != 2 or set(assigned) != {"Left", "Right"}:
        return False
    for hi in range(2):
        track = owner.get((fi, hi))
        if track is None or track >= len(supported) or not supported[track]:
            return False
    return True


def _resolved_pair_labels(hands, frame, assigned):
    """Labels clean_dataset writes for a two-hand frame.

    A complete opposite temporal pair is trusted. One known side fixes the
    other as its opposite. When both tracks resolve to the same side (two
    detections of one physical hand or a pose-wrist glitch), or the temporal
    resolver has no opinion, fall back to the per-frame pose/x-order pairing so
    the frame still gives the retargeter one detection per arm. ``audit`` uses
    this same helper, keeping the cleaner and its gate in agreement.
    """
    sides = list(assigned) if assigned is not None else [None] * len(hands)
    while len(sides) < len(hands):
        sides.append(None)
    labels = [side if side in ("Left", "Right") else None for side in sides[: len(hands)]]
    if len(hands) == 2:
        if labels[0] and not labels[1]:
            labels[1] = _opposite(labels[0])
        elif labels[1] and not labels[0]:
            labels[0] = _opposite(labels[1])
    if not all(labels) or len(set(labels)) != len(labels):
        labels = _pair_labels(hands, frame)
    return labels


def clean_dataset(dataset: dict) -> dict:
    """Return {'merged', 'relabelled', 'dropped', 'spliced'} for one clip."""
    stats = {"merged": 0, "relabelled": 0, "dropped": 0, "spliced": 0}
    frames = dataset.get("frames") or []
    with_hands = 0
    single = 0
    two = 0
    pose_present = False

    # Pass 1: R1 dedupe, and count the shape of the clip.
    cleaned: list[list[dict]] = []
    for frame in frames:
        if _has_pose(frame):
            pose_present = True
        before = valid_hands(frame)
        after = dedupe(before, frame)
        stats["merged"] += max(0, len(before) - len(after))
        cleaned.append(after)
        if after:
            with_hands += 1
            if len(after) == 1:
                single += 1
            else:
                two += 1

    if with_hands == 0:
        return stats

    single_share = single / with_hands
    majority = None
    if single_share >= SINGLE_MAJORITY:
        counts = collections.Counter(
            hands[0].get("handedness") for hands in cleaned if len(hands) == 1
        )
        # Ties keep the earliest-seen label: deterministic and stable.
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        majority = ordered[0][0]

    strong_single = two / with_hands <= STRONG_SINGLE

    # Before pruning, resolve wrist tracks over every deduped detection: R3
    # needs the track's accumulated pose evidence to tell a genuine second
    # hand at a frame with one mislocalized pose wrist from a tracker
    # hallucination near the real hand.
    pre_assignments = pre_owner = pre_supported = None
    if strong_single and pose_present:
        (
            pre_assignments,
            _pre_tracks,
            pre_owner,
            pre_supported,
        ) = _assign_hand_sides_detailed(frames, cleaned)

    # Pass 2: R3 strong-single pruning (and the at-most-two-hands cap). This
    # runs before final side assignment so tracks only link hands that survive.
    prev_wrist = None
    for fi, (frame, hands) in enumerate(zip(frames, cleaned)):
        if not hands:
            continue
        pose = _has_pose(frame)
        if strong_single and len(hands) > 1:
            if pose:
                # Keep at most one detection per pose-resolved physical side,
                # and keep a second hand only when the pose actually supports
                # a distinct side for it. A hallucinated extra detection lands
                # on the same side or resolves to no wrist. A genuine second
                # hand whose pose wrist glitched on this frame is recovered
                # when its whole wrist track is pose-backed on its side.
                by_side: dict[str, tuple[float, dict]] = {}
                unresolved: list[tuple[float, dict]] = []
                for hand in hands:
                    side = pose_side(hand, frame)
                    cost = _hand_claim_cost(hand, frame)
                    if side is None or cost is None:
                        fallback = (
                            wrist_dist(wrist(hand), prev_wrist)
                            if prev_wrist is not None
                            else 0.0
                        )
                        unresolved.append((fallback, hand))
                        continue
                    current = by_side.get(side)
                    if current is None or cost < current[0]:
                        by_side[side] = (cost, hand)
                kept = [entry[1] for entry in by_side.values()]
                if len(kept) < 2 and _temporal_two_hand_support(
                    fi, len(hands), pre_assignments, pre_owner, pre_supported
                ):
                    kept = hands
                elif not kept and unresolved:
                    kept = [min(unresolved, key=lambda item: item[0])[1]]
                elif len(kept) == 1 and unresolved:
                    # A second hand the pose cannot place is a hallucination
                    # in a strongly single-handed clip.
                    pass
                elif len(kept) >= 2:
                    # At most two physical hands; keep the two best-supported.
                    kept = sorted(
                        by_side.values(), key=lambda item: item[0]
                    )[:2]
                    kept = [entry[1] for entry in kept]
                stats["dropped"] += len(hands) - len(kept)
                hands = kept
            else:
                # No pose: preserve the conservative one-hand rule by
                # continuity with the previous kept wrist.
                pose_costs = [_hand_claim_cost(h, frame) for h in hands]
                use_pose = any(cost is not None for cost in pose_costs)
                ordered = sorted(
                    zip(hands, pose_costs),
                    key=lambda item: (
                        (item[1] if use_pose and item[1] is not None else float("inf"))
                        if use_pose
                        else 0.0,
                        wrist_dist(wrist(item[0]), prev_wrist)
                        if prev_wrist is not None
                        else 0.0,
                        -(item[0].get("handedness_score") or 0.0),
                    ),
                )
                hands = [item[0] for item in ordered]
                stats["dropped"] += len(hands) - 1
                hands = hands[:1]
        if len(hands) >= 2 and len(hands) > 2:
            original = len(hands)
            hands = sorted(
                hands, key=lambda h: -(h.get("handedness_score") or 0.0)
            )[:2]
            stats["dropped"] += original - 2
        if hands:
            prev_wrist = wrist(hands[0])
        cleaned[fi] = hands

    # Pass 3: physical-side resolution across time. When the clip has a pose,
    # link detections into hand tracks and let the track's shared side and
    # same-frame distinct-hand constraints decide each label. Pose-less clips
    # keep the old per-frame rule.
    assignments = assign_hand_sides(frames, cleaned) if pose_present else None

    prev_wrist = None
    prev_side = None
    for fi, (frame, hands) in enumerate(zip(frames, cleaned)):
        if not hands:
            continue
        pose = _has_pose(frame)
        if len(hands) >= 2:
            assigned = assignments[fi] if assignments is not None else [None, None]
            labels = _resolved_pair_labels(hands, frame, assigned)
            for hand, want in zip(hands, labels):
                if hand.get("handedness") != want:
                    hand["handedness"] = want
                    stats["relabelled"] += 1
            order = sorted(range(len(hands)), key=lambda i: wrist(hands[i])["x"])
            hands = [hands[i] for i in order]
            # Track the primary (viewer-left / signer-right) hand for continuity.
            primary = hands[0]
            prev_wrist = wrist(primary)
            prev_side = primary.get("handedness")
        else:
            hand = hands[0]
            assigned = assignments[fi][0] if assignments is not None else None
            if assigned in ("Left", "Right"):
                want = assigned
            else:
                side = pose_side(hand, frame)
                if side is not None:
                    want = side
                elif pose:
                    # Close pose wrists: prefer continuity with the previous
                    # physical hand when it has not jumped, else the detector.
                    if (
                        prev_side is not None
                        and prev_wrist is not None
                        and wrist_dist(wrist(hand), prev_wrist) <= 0.15
                    ):
                        want = prev_side
                    else:
                        raw = hand.get("handedness")
                        want = raw if raw in ("Left", "Right") else majority
                        if want is None:
                            want = prev_side or "Right"
                else:
                    want = (
                        majority if majority is not None else hand.get("handedness")
                    )
            if want is not None and hand.get("handedness") != want:
                hand["handedness"] = want
                stats["relabelled"] += 1
            prev_wrist = wrist(hand)
            prev_side = hand.get("handedness")
        frame["hands"] = hands

    stats["spliced"] = splice_long_gaps(dataset)

    return stats


def audit(dataset: dict) -> list[str]:
    """The invariants clean_dataset enforces; empty means clean."""
    problems = []
    frames = dataset.get("frames") or []
    with_hands = single = two = 0
    labels = []
    two_frames = []
    pose_present = False
    for frame in frames:
        if _has_pose(frame):
            pose_present = True
    hands_by_frame = [valid_hands(frame) for frame in frames]
    assignments = assignment_owner = assignment_supported = None
    if pose_present:
        (
            assignments,
            _assignment_tracks,
            assignment_owner,
            assignment_supported,
        ) = _assign_hand_sides_detailed(frames, hands_by_frame)
    for i, frame in enumerate(frames):
        hands = hands_by_frame[i]
        if not hands:
            continue
        with_hands += 1
        if len(hands) == 1:
            single += 1
            label = hands[0].get("handedness")
            labels.append(label)
            side = assignments[i][0] if assignments is not None else None
            if side is None:
                side = pose_side(hands[0], frame)
            if side is not None and label != side:
                problems.append(
                    f"frame {i}: label {label} disagrees with resolved side {side}"
                )
        else:
            two += 1
            two_frames.append((i, hands, frame))
            for a in range(len(hands)):
                for b in range(a + 1, len(hands)):
                    if hands[a].get("handedness") == hands[b].get("handedness"):
                        problems.append(f"frame {i}: two hands share a label")
                    elif wrist_dist(wrist(hands[a]), wrist(hands[b])) < MERGE_DIST:
                        problems.append(f"frame {i}: duplicate detection")
            if len(hands) == 2:
                assigned = assignments[i] if assignments is not None else None
                expected = _resolved_pair_labels(hands, frame, assigned)
                for hand, side in zip(hands, expected):
                    if side is not None and hand.get("handedness") != side:
                        problems.append(
                            f"frame {i}: label {hand.get('handedness')} "
                            f"disagrees with resolved side {side}"
                        )
            else:
                for idx, hand in enumerate(hands):
                    side = None
                    if assignments is not None and i < len(assignments) and idx < len(assignments[i]):
                        side = assignments[i][idx]
                    if side is None:
                        side = pose_side(hand, frame)
                    if side is not None and hand.get("handedness") != side:
                        problems.append(
                            f"frame {i}: label {hand.get('handedness')} "
                            f"disagrees with resolved side {side}"
                        )
    if with_hands:
        # Without a pose the majority label is the only stabiliser; a pose-less
        # mostly single-handed clip must not flip. With a pose, real side
        # switches are checked against the pose wrists above instead.
        if (
            not pose_present
            and single / with_hands >= SINGLE_MAJORITY
            and len(set(labels)) > 1
        ):
            problems.append(f"hand label flips mid-clip ({len(set(labels))} labels)")
        if two / with_hands <= STRONG_SINGLE and two:
            for i, hands, frame in two_frames:
                sides = [pose_side(hand, frame) for hand in hands]
                genuine = (
                    len(hands) == 2
                    and all(side is not None for side in sides)
                    and sides[0] != sides[1]
                )
                if not genuine and _temporal_two_hand_support(
                    i, len(hands), assignments, assignment_owner,
                    assignment_supported,
                ):
                    genuine = True
                if not genuine:
                    problems.append(
                        f"frame {i}: unsupported two-hand frame in a single-handed clip"
                    )
    # R4: a long hole in the middle is missing footage, not a hold.
    fps = float(dataset.get("fps") or 25.0)
    run = 0
    for i, frame in enumerate(frames):
        if valid_hands(frame):
            if run and i - run > 0 and run / fps >= MAX_GAP_SECONDS:
                problems.append(
                    f"{run} dead frames ({run / fps:.2f}s) inside the clip at frame {i - run}"
                )
            run = 0
        else:
            run += 1
    return problems


def iter_files(root: Path):
    for path in sorted(root.glob("*.json")):
        if path.name.endswith("_mapping.json"):
            continue
        yield path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=None, help="landmark directory (default: output_landmarks)")
    ap.add_argument("--apply", action="store_true", help="rewrite changed files in place")
    args = ap.parse_args()

    root = Path(args.dir) if args.dir else Path(__file__).resolve().parent / "output_landmarks"
    totals = collections.Counter()
    changed = 0
    dirty_before = 0
    dirty_after = 0
    for path in iter_files(root):
        dataset = json.loads(path.read_text(encoding="utf-8"))
        before = audit(dataset)
        if before:
            dirty_before += 1
        stats = clean_dataset(dataset)
        after = audit(dataset)
        if after:
            dirty_after += 1
            print(f"STILL DIRTY {path.name}: {after[:3]}")
        for key, value in stats.items():
            totals[key] += value
        if any(stats.values()):
            changed += 1
            if args.apply:
                path.write_text(
                    json.dumps(dataset, ensure_ascii=False),
                    encoding="utf-8",
                )
    print(f"files        : {changed} of {sum(1 for _ in iter_files(root))} needed changes")
    print(f"dirty before : {dirty_before}")
    print(f"dirty after  : {dirty_after}")
    print(f"merged dups  : {totals['merged']}")
    print(f"relabelled   : {totals['relabelled']}")
    print(f"dropped      : {totals['dropped']}")
    print(f"spliced      : {totals['spliced']} frames")
    if not args.apply and changed:
        print("(report only - pass --apply to rewrite)")
    return 0 if dirty_after == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
