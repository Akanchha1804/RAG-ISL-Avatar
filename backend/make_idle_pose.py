"""Build the avatar's idle stance: hands relaxed at the sides.

The VRM file's own rest pose is a T-pose, which reads as a broken avatar while
the player loads or when a sentence has nothing to play. The idle pose is a
one-frame baked clip (`anim_rest.json`) so the player applies it through the
normal bone path, with no special case.

It used to be built as the chordal mean of frame 0 of every baked clip. That
mean is not a stance: clip openings are mid-sign, so the arms ended up
half-raised and asymmetric (one hand in front of the chest, the other near the
hip). This script instead solves the arms directly:

  * both wrists are put beside the thighs, just below the hip joint;
  * the elbows bend slightly backwards, which is where a standing elbow sits;
  * the fingers point down with the palms towards the thighs;
  * the fingers get a small, even curl so the hands are not stiff.

The pose is computed in the VRM's own glTF space (the same convention every
baked clip uses) from the model file, so it needs no Unity run and no external
rig. It assumes the standard VRM 1.0 T-pose: arms along +/-X with the palms
facing down.

Run from the repository root after cloning (the VRM is not in the backend
image, so this is a development tool, not a runtime one):

    python backend/make_idle_pose.py

Writes backend/animations/anim_rest.json.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VRM_PATH = ROOT / "ISL-3D Avatar" / "Assets" / "model_isl.vrm"
OUT_PATH = ROOT / "backend" / "animations" / "anim_rest.json"

# Arm chain and finger names in the avatar's humanoid naming. The baked clips
# use these names, and the player maps them onto the VRM bones.
SIDES = (("Left", "J_Bip_L_"), ("Right", "J_Bip_R_"))


# --------------------------------------------------------------------------
# small linear algebra helpers
# --------------------------------------------------------------------------
def q2m(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def m2q(m):
    """Quaternion (x, y, z, w) from a rotation matrix, numerically stable."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rot_axis(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    x, y, z = axis
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def rot_between(a, b):
    """Smallest rotation taking unit vector a onto unit vector b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:
        if np.dot(a, b) > 0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, helper)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        return rot_axis(np.cross(a, helper), 180.0)
    angle = math.degrees(math.atan2(np.linalg.norm(axis), np.dot(a, b)))
    return rot_axis(axis, angle)


# --------------------------------------------------------------------------
# VRM skeleton
# --------------------------------------------------------------------------
class Skeleton:
    def __init__(self, path: Path):
        with path.open("rb") as f:
            magic, version, length = struct.unpack("<III", f.read(12))
            if magic != 0x46546C67:  # 'glTF'
                raise ValueError(f"{path} is not a glTF/VRM container")
            chunk_length, chunk_type = struct.unpack("<II", f.read(8))
            self.gltf = json.loads(f.read(chunk_length))
        self.nodes = self.gltf["nodes"]
        self.by_name = {n.get("name"): i for i, n in enumerate(self.nodes)}
        self.parent = {}
        for i, node in enumerate(self.nodes):
            for child in node.get("children", []):
                self.parent[child] = i
        self._world = {}
        for i in range(len(self.nodes)):
            self._world[i] = self._world_matrix(i)

    def _local(self, i):
        node = self.nodes[i]
        t = np.eye(4)
        t[:3, 3] = node.get("translation", [0, 0, 0])
        r = np.eye(4)
        r[:3, :3] = q2m(node.get("rotation", [0, 0, 0, 1]))
        s = np.eye(4)
        s[:3, :3] = np.diag(node.get("scale", [1, 1, 1]))
        return t @ r @ s

    def _world_matrix(self, i):
        chain = []
        k = i
        while k is not None:
            chain.append(k)
            k = self.parent.get(k)
        m = np.eye(4)
        for k in reversed(chain):
            m = m @ self._local(k)
        return m

    def index(self, name):
        if name not in self.by_name:
            raise KeyError(name)
        return self.by_name[name]

    def world_rotation(self, node_index):
        return self._world[node_index][:3, :3]

    def world_position(self, node_index):
        return self._world[node_index][:3, 3]

    def rest_local_rotation(self, node_index):
        return q2m(self.nodes[node_index].get("rotation", [0, 0, 0, 1]))

    def child_translation(self, node_index, child_name):
        child = self.index(child_name)
        return np.array(self.nodes[child].get("translation", [0, 0, 0]))


# --------------------------------------------------------------------------
# pose construction
# --------------------------------------------------------------------------
def solve_arm(skel: Skeleton, side: str, prefix: str):
    """Return local rotations for UpperArm/LowerArm/Hand of one arm."""
    upper = skel.index(f"{prefix}UpperArm")
    lower = skel.index(f"{prefix}LowerArm")
    hand = skel.index(f"{prefix}Hand")

    shoulder = skel.world_position(upper)
    elbow = skel.world_position(lower)
    wrist = skel.world_position(hand)
    l1 = float(np.linalg.norm(elbow - shoulder))
    l2 = float(np.linalg.norm(wrist - elbow))

    # Which way is "out" for this arm, in the model's own +X = character left.
    out = 1.0 if side == "Left" else -1.0

    # Wrists hang just below the hip joint and a little in front of the body.
    # The outward offset clears the hips: the upper-leg joints sit at about
    # x = +/-0.085 and the jeans are wider than that, so a wrist kept at the
    # shoulder's own x would disappear inside the mesh.
    target = shoulder + np.array([0.105 * out, -0.475, 0.030])

    to_target = target - shoulder
    distance = float(np.linalg.norm(to_target))
    da = min(max(distance, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
    direction = to_target / distance

    # Elbow bends slightly backwards and outwards.
    pole = np.array([0.25 * out, -0.05, -1.0])
    pole = pole - direction * np.dot(pole, direction)
    pole /= np.linalg.norm(pole)

    cos_a = (l1 * l1 + da * da - l2 * l2) / (2.0 * l1 * da)
    a = math.acos(min(1.0, max(-1.0, cos_a)))
    elbow_pos = shoulder + (direction * math.cos(a) + pole * math.sin(a)) * l1
    # Keep the forearm length exact when the target is clamped.
    hand_pos = elbow_pos + (target - elbow_pos) / np.linalg.norm(target - elbow_pos) * l2

    upper_dir = (elbow_pos - shoulder) / l1
    lower_dir = (hand_pos - elbow_pos) / l2

    # The rest arm points along +X on the left and -X on the right. Take the
    # direction from the bones themselves rather than assuming an axis: the
    # right side's local frame is mirrored, and rotating +X instead of the
    # real direction raised that arm over the head.
    rest_upper_world = skel.world_rotation(upper)
    rest_dir = elbow - shoulder
    rest_dir /= np.linalg.norm(rest_dir)
    upper_world = rot_between(rest_dir, upper_dir) @ rest_upper_world

    # The forearm keeps the upper arm's roll and bends from its direction to
    # the solved forearm direction, so the elbow has no invented twist.
    rest_lower_local = skel.rest_local_rotation(lower)
    lower_world = rot_between(upper_dir, lower_dir) @ upper_world @ rest_lower_local

    # Hand frame: fingers down and slightly forward, palm towards the body.
    fingers = np.array([0.0, -0.98, 0.20])
    fingers /= np.linalg.norm(fingers)
    palm = np.array([-1.0 * out, 0.0, 0.0])  # towards the midline
    palm = palm - fingers * np.dot(palm, fingers)
    palm /= np.linalg.norm(palm)
    hand_world = _frame_rotation(skel, prefix, hand, fingers, palm)

    parent_world = skel.world_rotation(skel.parent[upper])
    local_upper = parent_world.T @ upper_world
    local_lower = upper_world.T @ lower_world
    local_hand = lower_world.T @ hand_world
    return local_upper, local_lower, local_hand, upper_dir, lower_dir, shoulder, elbow_pos, hand_pos


def _frame_rotation(skel, prefix, hand, fingers_world, palm_world):
    """World rotation putting the hand's finger axis along fingers, palm along palm."""
    rest_hand_world = skel.world_rotation(hand)
    # The hand's own finger axis is the offset of its first knuckle, and it is
    # +X on the left hand but -X on the right. Deriving the palm side from
    # cross products alone also flips sign between the hands, so the palm side
    # is taken from the model's known T-pose (palms face world down).
    fingers_local = np.array(skel.nodes[skel.index(f"{prefix}Index1")].get("translation", [1, 0, 0]))
    fingers_local /= np.linalg.norm(fingers_local)
    palm_local = rest_hand_world.T @ np.array([0.0, -1.0, 0.0])
    palm_local = palm_local - fingers_local * np.dot(palm_local, fingers_local)
    palm_local /= np.linalg.norm(palm_local)

    local_basis = np.column_stack([fingers_local, palm_local, np.cross(fingers_local, palm_local)])
    target_basis = np.column_stack([fingers_world, palm_world, np.cross(fingers_world, palm_world)])
    return target_basis @ local_basis.T


def curl_fingers(skel: Skeleton, side: str, prefix: str, hand_world, fingers, palm):
    """Small even curl for the four fingers, keeping the thumb where it is."""
    flex_axis = np.cross(fingers, palm)  # tips move towards the palm
    flex_axis /= np.linalg.norm(flex_axis)

    rotations = {}
    parent_world = hand_world
    for name in ("Index", "Middle", "Ring", "Little"):
        chain = [f"{prefix}{name}1", f"{prefix}{name}2", f"{prefix}{name}3"]
        angles = (14.0, 20.0, 10.0)
        for bone, angle in zip(chain, angles):
            node = skel.index(bone)
            rest_local = skel.rest_local_rotation(node)
            world = rot_axis(flex_axis, angle) @ parent_world @ rest_local
            rotations[bone] = m2q(parent_world.T @ world)
            parent_world = world
    return rotations


def bone_name(prefix: str, joint: str) -> str:
    # Baked clips use humanoid names: LeftUpperArm, LeftIndex1, ...
    return prefix.replace("J_Bip_L_", "Left").replace("J_Bip_R_", "Right") + joint


def main() -> int:
    if not VRM_PATH.is_file():
        print(f"[IdlePose] VRM not found at {VRM_PATH}")
        return 1

    skel = Skeleton(VRM_PATH)
    bones = []

    for side, prefix in SIDES:
        local_upper, local_lower, local_hand, upper_dir, lower_dir, shoulder, elbow, wrist = solve_arm(
            skel, side, prefix
        )
        fingers = np.array([0.0, -0.98, 0.20])
        fingers /= np.linalg.norm(fingers)
        out = 1.0 if side == "Left" else -1.0
        palm = np.array([-1.0 * out, 0.0, 0.0])
        palm = palm - fingers * np.dot(palm, fingers)
        palm /= np.linalg.norm(palm)
        hand_world = _frame_rotation(skel, prefix, skel.index(f"{prefix}Hand"), fingers, palm)

        for joint, rotation in (
            ("UpperArm", local_upper),
            ("LowerArm", local_lower),
            ("Hand", local_hand),
        ):
            q = m2q(rotation)
            bones.append({"name": bone_name(prefix, joint), "rotation": _q(q)})

        for name, q in curl_fingers(skel, side, prefix, hand_world, fingers, palm).items():
            bones.append({"name": bone_name(prefix, name.replace(prefix, "")), "rotation": _q(q)})

        # Thumb: leave it at the skeleton's rest orientation. It is the one
        # chain whose rest pose already lies along the hand naturally.
        for i in (1, 2, 3):
            node = skel.index(f"{prefix}Thumb{i}")
            q = m2q(skel.rest_local_rotation(node))
            bones.append({"name": bone_name(prefix, f"Thumb{i}"), "rotation": _q(q)})

        print(
            f"[IdlePose] {side}: shoulder {np.round(shoulder, 3)} "
            f"elbow {np.round(elbow, 3)} wrist {np.round(wrist, 3)}"
        )

    payload = {
        "sentence": "rest",
        "fps": 25.0,
        "frameCount": 1,
        "duration": 0.0,
        "hasPose": False,
        "source": "hands-at-sides stance solved from the VRM rest skeleton",
        "frames": [{"frame": 0, "bones": bones}],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=None), encoding="utf-8")
    print(f"[IdlePose] {len(bones)} bones -> {OUT_PATH}")
    return 0


def _q(q):
    return {k: float(v) for k, v in zip("xyzw", q)}


if __name__ == "__main__":
    raise SystemExit(main())
