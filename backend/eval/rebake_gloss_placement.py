"""Rebuild arm placement from aligned body pose, retaining baked handshape.

Offline alternative when Unity cannot start. Uses the same two-bone arm IK and
body-relative scale as SignRetarget. Only UpperArm, LowerArm and Hand rotations
change; world hand orientation and all finger rotations are preserved.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics

import compare_avatar_vs_signer as C

ROOT = Path(__file__).resolve().parents[2]


def mul(v, s):
    return tuple(x * s for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def xyz(p):
    return tuple(p[k] for k in "xyz")


def normalized_q(q):
    length = math.sqrt(sum(x*x for x in q))
    return tuple(x / length for x in q)


def from_to(a, b):
    a, b = C.vnorm(a), C.vnorm(b)
    cosine = max(-1, min(1, dot(a, b)))
    if cosine < -0.999999:
        axis = cross(a, (1, 0, 0))
        if C.vlen(axis) < 1e-6:
            axis = cross(a, (0, 1, 0))
        return (*C.vnorm(axis), 0)
    return normalized_q((*cross(a, b), 1 + cosine))


def set_world(q, bone, rotation, world_rotations):
    parent = C.PARENT[C.NAME_TO_IDX[bone]]
    q[bone] = normalized_q(C.qmul(C.qinv(world_rotations[parent]), rotation))


def solve_arm(q, side, target, pole):
    pre = f"J_Bip_{side[0]}_"
    upper, lower, hand = [pre + name for name in ("UpperArm", "LowerArm", "Hand")]
    ui, li, hi = [C.NAME_TO_IDX[n] for n in (upper, lower, hand)]
    wr, wp = C.fk(q)
    saved_hand_rotation = wr[hi]
    shoulder = wp[ui]
    l1, l2 = math.dist(wp[ui], wp[li]), math.dist(wp[li], wp[hi])
    delta = C.vsub(target, shoulder)
    distance = max(abs(l1-l2)+0.001, min(C.vlen(delta), l1+l2-0.001))
    direction = C.vnorm(delta)
    cosine = max(-1, min(1, (l1*l1+distance*distance-l2*l2)/(2*l1*distance)))
    perpendicular = C.vsub(pole, mul(direction, dot(pole, direction)))
    if C.vlen(perpendicular) < 1e-6:
        perpendicular = cross(direction, (0, 1, 0))
    if C.vlen(perpendicular) < 1e-6:
        perpendicular = (0, 0, 1)
    upper_direction = C.vadd(mul(direction, cosine), mul(C.vnorm(perpendicular), math.sqrt(1-cosine*cosine)))
    rotation = C.qmul(from_to(C.vsub(wp[li], shoulder), upper_direction), wr[ui])
    set_world(q, upper, rotation, wr)
    wr, wp = C.fk(q)
    rotation = C.qmul(from_to(C.vsub(wp[hi], wp[li]), C.vsub(target, wp[li])), wr[li])
    set_world(q, lower, rotation, wr)
    wr, _ = C.fk(q)
    set_world(q, hand, saved_hand_rotation, wr)


def reliable(p):
    visibility = p.get("visibility")
    return all(math.isfinite(p[k]) for k in "xyz") and (not visibility or visibility >= 0.5)


def calibration(source):
    _, rest = C.fk({})
    shoulder_mid = mul(C.vadd(rest[C.NAME_TO_IDX['J_Bip_L_UpperArm']], rest[C.NAME_TO_IDX['J_Bip_R_UpperArm']]), 0.5)
    reaches = {}
    for side in ('Left', 'Right'):
        pre = f'J_Bip_{side[0]}_'
        pts = [rest[C.NAME_TO_IDX[pre+n]] for n in ('UpperArm','LowerArm','Hand')]
        reaches[side] = math.dist(pts[0],pts[1])+math.dist(pts[1],pts[2])
    spacings, pixel_spacings, arms = [], [], []
    for frame in source['frames']:
        pose = frame.get('pose') or {}
        world, pixels = pose.get('world', []), pose.get('landmarks', [])
        if len(world) < 25 or len(pixels) < 25:
            continue
        if all(reliable(world[i]) for i in (11,12)):
            spacings.append(math.dist(xyz(world[11]),xyz(world[12])))
            pixel_spacings.append(math.hypot((pixels[11]['x']-pixels[12]['x'])*source['width'],(pixels[11]['y']-pixels[12]['y'])*source['height']))
        for s,e,w in ((11,13,15),(12,14,16)):
            if all(reliable(world[i]) for i in (s,e,w)):
                arms.append(math.dist(xyz(world[s]),xyz(world[e]))+math.dist(xyz(world[e]),xyz(world[w])))
    if not spacings or not arms or statistics.mean(pixel_spacings) < 1:
        raise ValueError('Insufficient body anchors to calibrate clip')
    mpp = statistics.mean(spacings)/statistics.mean(pixel_spacings)
    scale = max(0.6,min(1.6,statistics.mean(reaches.values())/statistics.mean(arms)))
    return shoulder_mid,reaches,mpp,scale


def detected_hand(frame, side):
    pose = frame['pose']['landmarks']
    choices = []
    for hand in frame.get('hands', []):
        wrist = hand['landmarks'][0]
        distances = [math.hypot(wrist['x']-pose[i]['x'],wrist['y']-pose[i]['y']) for i in (15,16)]
        label = hand.get('handedness')
        if min(distances) <= 0.15 and abs(distances[0]-distances[1]) >= 0.015:
            label = 'Left' if distances[0] < distances[1] else 'Right'
        if label == side:
            choices.append((distances[0 if side == 'Left' else 1], wrist))
    return min(choices,key=lambda item:item[0])[1] if choices else None


def wrist_pixel(frame, side):
    return detected_hand(frame, side) or frame['pose']['landmarks'][15 if side == 'Left' else 16]


def fill_short_pose_gaps(source, active_sides):
    output = copy.deepcopy(source)
    repaired = 0
    for side in active_sides:
        indices = (11,12,13,15) if side == 'Left' else (11,12,14,16)
        good = [i for i,f in enumerate(source['frames'])
                if all(reliable(f['pose']['world'][j]) for j in indices)]
        if not good:
            raise ValueError(f'No reliable {side} body anchors')
        for i,frame in enumerate(output['frames']):
            if i in good:
                continue
            near = min(good,key=lambda j:abs(j-i))
            frame_number = source['frames'][i]['frame_index']
            if abs(source['frames'][near]['frame_index']-frame_number)>8:
                raise ValueError(f'Unbridgeable {side} pose gap at frame {i}')
            left = max((j for j in good if j<i),default=near)
            right = min((j for j in good if j>i),default=near)
            first = source['frames'][left]['frame_index']
            last = source['frames'][right]['frame_index']
            t = (frame_number-first)/(last-first) if last!=first else 0
            for index in indices:
                a,b = [source['frames'][j]['pose']['world'][index] for j in (left,right)]
                frame['pose']['world'][index] = {key:a[key]*(1-t)+b[key]*t for key in a if isinstance(a[key],(int,float)) and isinstance(b.get(key),(int,float))}
            repaired += 1
    return output,repaired


def body_goal(frame, source, side, calibration_data):
    mid_avatar,reaches,mpp,scale = calibration_data
    pose = frame.get('pose') or {}
    world,pixels = pose.get('world',[]),pose.get('landmarks',[])
    s,e,w = (11,13,15) if side == 'Left' else (12,14,16)
    if len(world)<25 or len(pixels)<25 or not all(reliable(world[i]) for i in (11,12,s,e,w)):
        raise ValueError(f'Missing reliable {side} arm pose at source frame {frame["frame_index"]}')
    midpoint = mul(C.vadd(xyz(world[11]),xyz(world[12])),0.5)
    mid_px = ((pixels[11]['x']+pixels[12]['x'])*0.5,(pixels[11]['y']+pixels[12]['y'])*0.5)
    px = wrist_pixel(frame,side)
    dx,dy = (px['x']-mid_px[0])*source['width']*mpp,(px['y']-mid_px[1])*source['height']*mpp
    planar = math.hypot(dx,dy)
    arm = C.vsub(xyz(world[w]),midpoint)
    distance = C.vlen(arm)
    triangle = math.sqrt(max(0,distance*distance-planar*planar))
    angle = min(math.atan2(abs(arm[2]),math.hypot(arm[0],arm[1])),math.pi/3)
    depth = max(triangle,planar*math.tan(angle))
    if arm[2]<0:
        depth = -depth
    goal = C.vadd(mid_avatar,mul((dx,-dy,-depth),scale))
    # Keep the wrist in front of the torso without changing its lateral/vertical
    # placement. Moving sideways to escape the torso corrupts chest-level signs.
    lateral = goal[0]-mid_avatar[0]
    if abs(lateral)<0.16 and abs(goal[1]-mid_avatar[1])<0.45:
        goal = (goal[0],goal[1],max(goal[2],mid_avatar[2]+math.sqrt(0.16**2-lateral**2)))
    _,rest = C.fk({})
    shoulder = rest[C.NAME_TO_IDX[f'J_Bip_{side[0]}_UpperArm']]
    delta = C.vsub(goal,shoulder)
    limit = reaches[side]*0.92
    if C.vlen(delta)>limit:
        goal = C.vadd(shoulder,mul(C.vnorm(delta),limit))
    elbow = C.vsub(xyz(world[e]),midpoint)
    pole = mul((elbow[0],-elbow[1],-elbow[2]),scale)
    return goal,pole


def rebuild(animation, source):
    if len(animation['frames']) != len(source['frames']):
        raise ValueError('Animation and cleaned hand frames must align exactly')
    if not math.isclose(animation['fps'],source['fps'],rel_tol=1e-4):
        raise ValueError('Animation and source frame rates differ')
    output = copy.deepcopy(animation)
    cal = calibration(source)
    active_sides = [side for side in ('Left','Right') if any(detected_hand(f,side) for f in source['frames'])]
    source,repaired = fill_short_pose_gaps(source,active_sides)
    idle = json.loads((ROOT/'backend/animations/anim_rest.json').read_text())['frames'][0]['bones']
    idle_q = {C.unity_to_vrm(b['name']):tuple(b['rotation'][k] for k in 'xyzw') for b in idle}
    before,after = [],[]
    for baked,frame in zip(output['frames'],source['frames']):
        q = {C.unity_to_vrm(b['name']):tuple(b['rotation'][k] for k in 'xyzw') for b in baked['bones']}
        _,old_world = C.fk(q)
        goals = {}
        for side in ('Left','Right'):
            if side not in active_sides:
                # A hand never detected in the clip has no measured handshape.
                # Use the existing neutral stance instead of a stale sign pose.
                for name,value in idle_q.items():
                    if name.startswith(f'J_Bip_{side[0]}_'):
                        q[name] = value
                # anim_rest is a shared ready-to-sign pose, not arms-at-sides.
                # Park the untracked arm by its own hip so it cannot overlap
                # the active chest-level sign. This is explicitly neutral,
                # not a reconstruction of an unobserved sign.
                wr,wp = C.fk(q)
                prefix = f'J_Bip_{side[0]}_'
                hi = C.NAME_TO_IDX[prefix+'Hand']
                finger = C.NAME_TO_IDX[prefix+'Middle1']
                forward = C.vsub(wp[finger],wp[hi])
                downward = (0,-1,0.05)
                set_world(q,prefix+'Hand',C.qmul(from_to(forward,downward),wr[hi]),wr)
                shoulder = wp[C.NAME_TO_IDX[prefix+'UpperArm']]
                outward = 1 if side == 'Left' else -1
                goal = C.vadd(shoulder,(outward*0.12,-cal[1][side]*0.85,0.06))
                solve_arm(q,side,goal,(outward,-1,0))
                continue
            goal,pole = body_goal(frame,source,side,cal)
            goals[side] = goal
            before.append(math.dist(old_world[C.NAME_TO_IDX[f'J_Bip_{side[0]}_Hand']],goal))
            solve_arm(q,side,goal,pole)
        _,new_world = C.fk(q)
        for side in active_sides:
            after.append(math.dist(new_world[C.NAME_TO_IDX[f'J_Bip_{side[0]}_Hand']],goals[side]))
        for bone in baked['bones']:
            side = 'Left' if bone['name'].startswith('Left') else 'Right'
            if side not in active_sides or bone['name'] in ('LeftUpperArm','LeftLowerArm','LeftHand','RightUpperArm','RightLowerArm','RightHand'):
                bone['rotation'] = dict(zip('xyzw',q[C.unity_to_vrm(bone['name'])]))
    output['hasPose'] = True
    output['placement_source'] = 'aligned_body_pose_preserved_handshape'
    return output,{'wrist_target_error_before_m':statistics.mean(before),'wrist_target_error_after_m':statistics.mean(after),'frame_count':len(output['frames']),'bridged_pose_samples':repaired,'active_sides':active_sides}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gloss',action='append',required=True)
    args = parser.parse_args()
    prepared = []
    for word in args.gloss:
        if not word.isascii() or not word.isalpha():
            raise ValueError('Use alphabetic gloss names')
        source = ROOT/'ISL_MediaPipe/output_landmarks_pose'/f'gloss_{word.lower()}.json'
        target = ROOT/'backend/animations'/f'anim_gloss_{word.lower()}.json'
        output,report = rebuild(json.loads(target.read_text()),json.loads(source.read_text()))
        prepared.append((target,output))
        print(word,json.dumps(report))
    for path,output in prepared:
        path.write_text(json.dumps(output,indent=4),encoding='utf-8')


if __name__ == '__main__':
    main()
