"""Regression guard for the hands-at-sides idle stance.

`anim_rest.json` used to be the component-wise mean of every clip's first frame.
Clip openings are mid-sign, so the avatar sat in a half-raised, asymmetric stance
with one hand in front of the chest. These tests forward-kinematic the committed
pose through the VRM skeleton so a future regeneration cannot quietly bring that
back. The generator is `backend/make_idle_pose.py`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VRM_PATH = ROOT / "ISL-3D Avatar" / "Assets" / "model_isl.vrm"
REST_PATH = ROOT / "backend" / "animations" / "anim_rest.json"

needs_vrm = pytest.mark.skipif(
    not VRM_PATH.is_file() or not REST_PATH.is_file(),
    reason="VRM avatar or baked rest clip is not available",
)


def _quat_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _read_json_chunk(path: Path) -> dict:
    with path.open("rb") as handle:
        magic, _version, _length = struct.unpack("<III", handle.read(12))
        assert magic == 0x46546C67, f"{path} is not a glTF/VRM container"
        chunk_length, _chunk_type = struct.unpack("<II", handle.read(8))
        return json.loads(handle.read(chunk_length))


def _vrm_node(name: str) -> str:
    """Map a baked bone name (LeftUpperArm) to its VRM node name."""
    if name.startswith("Left"):
        return "J_Bip_L_" + name[len("Left") :]
    if name.startswith("Right"):
        return "J_Bip_R_" + name[len("Right") :]
    raise AssertionError(f"unexpected bone name {name!r}")


class _Skeleton:
    def __init__(self, vrm_path: Path, rest_path: Path):
        gltf = _read_json_chunk(vrm_path)
        self.nodes = gltf["nodes"]
        self.index = {node.get("name"): i for i, node in enumerate(self.nodes)}
        self.parent = {}
        for i, node in enumerate(self.nodes):
            for child in node.get("children", []):
                self.parent[child] = i

        rest = json.loads(rest_path.read_text(encoding="utf-8"))
        self.overrides = {}
        for bone in rest["frames"][0]["bones"]:
            node = _vrm_node(bone["name"])
            q = bone["rotation"]
            self.overrides[self.index[node]] = _quat_matrix(
                (q["x"], q["y"], q["z"], q["w"])
            )

    def _local(self, node_index: int, use_overrides: bool) -> np.ndarray:
        node = self.nodes[node_index]
        translation = np.eye(4)
        translation[:3, 3] = node.get("translation", [0, 0, 0])
        rotation = np.eye(4)
        if use_overrides and node_index in self.overrides:
            rotation[:3, :3] = self.overrides[node_index]
        else:
            rotation[:3, :3] = _quat_matrix(node.get("rotation", [0, 0, 0, 1]))
        scale = np.eye(4)
        scale[:3, :3] = np.diag(node.get("scale", [1, 1, 1]))
        return translation @ rotation @ scale

    def world(self, node_index: int, use_overrides: bool = True) -> np.ndarray:
        chain = []
        current = node_index
        while current is not None:
            chain.append(current)
            current = self.parent.get(current)
        matrix = np.eye(4)
        for index in reversed(chain):
            matrix = matrix @ self._local(index, use_overrides)
        return matrix


def test_rest_clip_has_one_unit_quaternion_per_avatar_bone():
    rest = json.loads(REST_PATH.read_text(encoding="utf-8"))
    assert rest["frameCount"] == 1
    bones = rest["frames"][0]["bones"]

    expected = {
        f"{side}{joint}"
        for side in ("Left", "Right")
        for joint in (
            "UpperArm",
            "LowerArm",
            "Hand",
            "Thumb1",
            "Thumb2",
            "Thumb3",
            "Index1",
            "Index2",
            "Index3",
            "Middle1",
            "Middle2",
            "Middle3",
            "Ring1",
            "Ring2",
            "Ring3",
            "Little1",
            "Little2",
            "Little3",
        )
    }
    assert {bone["name"] for bone in bones} == expected

    for bone in bones:
        q = np.array([bone["rotation"][key] for key in "xyzw"])
        assert abs(np.linalg.norm(q) - 1.0) < 1e-5, bone["name"]


@needs_vrm
def test_rest_clip_hands_hang_beside_the_hips():
    skeleton = _Skeleton(VRM_PATH, REST_PATH)
    hips_y = skeleton.world(skeleton.index["J_Bip_C_Hips"])[1, 3]
    thigh_x = abs(skeleton.world(skeleton.index["J_Bip_L_UpperLeg"])[0, 3])

    joints = {}
    for side in ("L", "R"):
        joints[side] = {
            part: skeleton.world(skeleton.index[f"J_Bip_{side}_{part}"])[:3, 3]
            for part in ("UpperArm", "LowerArm", "Hand")
        }

        shoulder = joints[side]["UpperArm"]
        elbow = joints[side]["LowerArm"]
        wrist = joints[side]["Hand"]

        # The wrist is below the hip joint and clearly outside the thigh, so
        # the hand is visible beside the leg instead of inside the jeans.
        assert hips_y - 0.09 < wrist[1] < hips_y - 0.02
        assert 0.18 < abs(wrist[0]) < 0.24
        assert abs(wrist[0]) > thigh_x + 0.09
        assert abs(wrist[2]) < 0.06

        # Arms are not locked straight: a relaxed elbow keeps a soft bend.
        upper = (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
        lower = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        bend = np.degrees(np.arccos(np.clip(np.dot(upper, lower), -1.0, 1.0)))
        assert 10.0 < bend < 35.0

    # The stance is symmetric left to right (x mirrored, y and z equal).
    left = joints["L"]["Hand"]
    right = joints["R"]["Hand"]
    assert abs(left[0] + right[0]) < 1e-5
    assert abs(left[1] - right[1]) < 1e-5
    assert abs(left[2] - right[2]) < 1e-5


@needs_vrm
def test_rest_clip_fingers_point_down_and_palms_face_inwards():
    skeleton = _Skeleton(VRM_PATH, REST_PATH)

    for side, outward in (("L", 1.0), ("R", -1.0)):
        hand = skeleton.index[f"J_Bip_{side}_Hand"]
        hand_rotation = skeleton.world(hand)[:3, :3]
        rest_hand_rotation = skeleton.world(hand, use_overrides=False)[:3, :3]

        # The hand's local finger axis is the first knuckle offset; the palm
        # side comes from the model's T-pose (palms face world down).
        fingers_local = np.array(
            skeleton.nodes[skeleton.index[f"J_Bip_{side}_Index1"]]["translation"]
        )
        fingers_local /= np.linalg.norm(fingers_local)
        palm_local = rest_hand_rotation.T @ np.array([0.0, -1.0, 0.0])
        palm_local -= fingers_local * np.dot(palm_local, fingers_local)
        palm_local /= np.linalg.norm(palm_local)

        fingers = hand_rotation @ fingers_local
        palm = hand_rotation @ palm_local
        assert fingers[1] < -0.9, side
        assert float(np.dot(palm, np.array([-outward, 0.0, 0.0]))) > 0.9, side
