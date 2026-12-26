"""Verify deictic direction in the actual baked VRM coordinates.

These three exact source recordings have visually reviewed gestures. The
test evaluates 3D fingertip rays and body-relative contact, not unsigned
joint angles or the camera projection.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_avatar_vs_signer import ROOT, NAME_TO_IDX, DIST_AXIS, fk, qrot, unity_to_vrm
ANIM = ROOT / "backend" / "animations"
RAW = ROOT / "ISL_MediaPipe" / "output_landmarks_pose"
REVIEW = ROOT / "ISL_MediaPipe" / "output_landmarks_pose_reviewed"


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def check_pose(name, frame, digit):
    source = json.loads((RAW / (name + ".json")).read_text())
    data = json.loads((REVIEW / (name + ".json")).read_text())
    assert source["frames"] == data["frames"] and source["video_name"] == data["video_name"]
    for gesture in data["reviewed_directional_gestures"]:
        start, full, hold, end = gesture["phase"]
        assert 0 <= start < full <= frame <= hold < end < len(source["frames"])
    clip = json.loads((ANIM / ("anim_" + name + ".json")).read_text())
    q = {unity_to_vrm(b["name"]): tuple(b["rotation"][k] for k in "xyzw")
         for b in clip["frames"][frame]["bones"]}
    rot, pos = fk(q)
    prefix = "J_Bip_R_" + digit
    start, mid, end = (NAME_TO_IDX[prefix + str(i)] for i in (1, 2, 3))
    length = np.linalg.norm(np.asarray(pos[end]) - pos[mid])
    tip = np.asarray(pos[end]) + np.asarray(qrot(rot[end], DIST_AXIS[("Right", digit)])) * length * (1.17 if digit == "Index" else 0.79)
    ray = unit(tip - pos[start])
    chest = np.asarray(pos[NAME_TO_IDX["J_Bip_C_Chest"]])
    toe = np.asarray(pos[NAME_TO_IDX["J_Bip_L_ToeBase"]])
    foot = np.asarray(pos[NAME_TO_IDX["J_Bip_L_Foot"]])
    forward = unit((toe - foot) * np.array([1., 0., 1.]))
    projected_depth = float(np.dot(ray, forward))
    return ray, projected_depth, tip - chest


def verify():
    ray, depth, tip = check_pose("gloss_you", 15, "Index")
    assert depth > 0.9, ("YOU", ray)
    print("YOU points outward: forward component", round(depth, 3))
    ray, depth, tip = check_pose("gloss_me", 16, "Index")
    assert depth < -0.45 and abs(tip[0]) < 0.09 and 0.05 < tip[2] < 0.17, ("ME", ray, tip)
    print("ME points back towards chest: forward component", round(depth, 3), "tip depth", round(tip[2]*1000,1), "mm")
    ray, depth, tip = check_pose("gloss_i", 14, "Thumb")
    assert ray[1] > 0.8 and abs(depth) < 0.35 and tip[2] < 0.25, ("I", ray, tip)
    print("I uses upright thumb close to chest: vertical component", round(ray[1],3))


if __name__ == "__main__":
    verify()

