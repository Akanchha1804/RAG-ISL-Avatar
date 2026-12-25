"""Regression checks for chest-level gloss placement and frame alignment."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend/eval'))
import compare_avatar_vs_signer as C
import rebake_gloss_placement as R

spec = importlib.util.spec_from_file_location('add_gloss_pose',ROOT/'ISL_MediaPipe/scripts/add_gloss_pose.py')
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_pose_merge_uses_original_frame_indices_and_preserves_hands():
    hands = {'video_name':'sign.mp4','width':300,'height':300,'fps':25,
        'frames':[{'frame_index':4,'timestamp_ms':160,'hands':[{'landmarks':['original']}]}]}
    extracted = {**hands,'frames':[{'frame_index':3,'pose':{'id':3}}, {'frame_index':4,'pose':{'id':4}}]}
    merged = P.merge_pose(hands,extracted)
    assert merged['frames'][0] == {**hands['frames'][0],'pose':{'id':4}}
    assert 'pose' not in hands['frames'][0]


@pytest.mark.parametrize('change',[{'width':640},{'fps':30},{'video_name':'different.mp4'}])
def test_pose_merge_refuses_misaligned_source(change):
    data = {'video_name':'sign.mp4','width':300,'height':300,'fps':25,'frames':[]}
    with pytest.raises(ValueError):
        P.merge_pose(data,{**data,**change})


def test_pose_merge_carries_matching_hand_world_from_extraction():
    world = [{'x':i,'y':0.0,'z':0.0} for i in range(21)]
    hands = {'video_name':'sign.mp4','width':300,'height':300,'fps':25,
        'frames':[{'frame_index':4,'timestamp_ms':160,
            'hands':[{'hand_index':0,'landmarks':[{'x':0.5,'y':0.5,'z':0.0}]}]}]}
    extracted = {**hands,'frames':[{'frame_index':4,'pose':{'id':4},
        'hands':[{'hand_index':0,'landmarks':[{'x':0.51,'y':0.5,'z':0.0}],'world':world}]}]}
    merged = P.merge_pose(hands,extracted)
    assert merged['frames'][0]['hands'][0]['world'] == world
    assert 'world' not in hands['frames'][0]['hands'][0]


def test_pose_merge_ignores_world_for_a_different_hand():
    world = [{'x':i,'y':0.0,'z':0.0} for i in range(21)]
    hands = {'video_name':'sign.mp4','width':300,'height':300,'fps':25,
        'frames':[{'frame_index':4,'timestamp_ms':160,
            'hands':[{'hand_index':0,'landmarks':[{'x':0.5,'y':0.5,'z':0.0}]}]}]}
    extracted = {**hands,'frames':[{'frame_index':4,'pose':{'id':4},
        'hands':[{'hand_index':0,'landmarks':[{'x':0.1,'y':0.1,'z':0.0}],'world':world}]}]}
    merged = P.merge_pose(hands,extracted)
    assert 'world' not in merged['frames'][0]['hands'][0]


@pytest.mark.parametrize('word',['my','name'])
def test_signing_hand_stays_on_source_side_and_idle_arm_stays_at_rest(word):
    animation = json.loads((ROOT/f'backend/animations/anim_gloss_{word}.json').read_text())
    source = json.loads((ROOT/f'ISL_MediaPipe/output_landmarks_pose/gloss_{word}.json').read_text())
    assert animation['hasPose']
    assert len(animation['frames']) == len(source['frames'])
    for frame in animation['frames']:
        q = {C.unity_to_vrm(b['name']):tuple(b['rotation'][k] for k in 'xyzw') for b in frame['bones']}
        _,world = C.fk(q)
        midpoint = (world[C.NAME_TO_IDX['J_Bip_L_UpperArm']][0]+world[C.NAME_TO_IDX['J_Bip_R_UpperArm']][0])/2
        # Both source signers use the right hand on image-left of the torso.
        # The old wrist-centred bake put it on/across the midline. A chest-touch
        # sign passes close to the midline for a frame or two, so the guard is
        # "stays on the source side", not a fixed 3 cm clearance.
        assert world[C.NAME_TO_IDX['J_Bip_R_Hand']][0] < midpoint-0.02
        assert world[C.NAME_TO_IDX['J_Bip_L_Hand']][0] > midpoint+0.10
        hips_y = world[C.NAME_TO_IDX['J_Bip_C_Hips']][1]
        assert abs(world[C.NAME_TO_IDX['J_Bip_L_Hand']][1]-hips_y) < 0.10


@pytest.mark.parametrize('word',['my','name'])
def test_rebuild_preserves_signing_hand_orientation_fingers_and_timing(word):
    animation = json.loads((ROOT/f'backend/animations/anim_gloss_{word}.json').read_text())
    source = json.loads((ROOT/f'ISL_MediaPipe/output_landmarks_pose/gloss_{word}.json').read_text())
    output,report = R.rebuild(animation,source)
    assert report['wrist_target_error_after_m'] < 0.001
    assert output['fps'] == animation['fps']
    for before,after in zip(animation['frames'],output['frames']):
        qb = {C.unity_to_vrm(b['name']):tuple(b['rotation'][k] for k in 'xyzw') for b in before['bones']}
        qa = {C.unity_to_vrm(b['name']):tuple(b['rotation'][k] for k in 'xyzw') for b in after['bones']}
        rb,_ = C.fk(qb)
        ra,_ = C.fk(qa)
        h = C.NAME_TO_IDX['J_Bip_R_Hand']
        assert abs(R.dot(rb[h],ra[h])) == pytest.approx(1,abs=1e-5)
        for b,a in zip(before['bones'],after['bones']):
            if b['name'].startswith('Right') and b['name'] not in ('RightUpperArm','RightLowerArm','RightHand'):
                assert a == b
        assert after['frame'] == before['frame']


def test_long_pose_gap_is_rejected_instead_of_inventing_arm_motion():
    source = json.loads((ROOT/'ISL_MediaPipe/output_landmarks_pose/gloss_my.json').read_text())
    broken = copy.deepcopy(source)
    for frame in broken['frames'][:20]:
        frame['pose']['world'][16]['visibility'] = 0.01
    with pytest.raises(ValueError,match='Unbridgeable'):
        R.fill_short_pose_gaps(broken,['Right'])
