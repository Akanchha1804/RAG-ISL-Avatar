"""Source-reviewed final double thumbs-up hold regression."""
import json
import numpy as np
from pathlib import Path
from compare_avatar_vs_signer import ROOT, NAME_TO_IDX, DIST_AXIS, fk, qrot, unity_to_vrm, avatar_angles

name="hi_how_are_you_landmarks.json"
source=json.loads((ROOT/"ISL_MediaPipe/output_landmarks_pose"/name).read_text())
reviewed=json.loads((ROOT/"ISL_MediaPipe/output_landmarks_pose_reviewed"/name).read_text())
assert source["frames"]==reviewed["frames"] and source["video_name"]==reviewed["video_name"]
clip=json.loads((ROOT/"backend/animations/anim_hi_how_are_you.json").read_text())
assert len(clip["frames"])==len(source["frames"])==108
mins={"Left":[1.,180.],"Right":[1.,180.]}
for i in range(84,108):
    q={unity_to_vrm(b["name"]):tuple(b["rotation"][k] for k in "xyzw") for b in clip["frames"][i]["bones"]}
    rotation,position=fk(q)
    for side,short in (("Left","L"),("Right","R")):
        prefix="J_Bip_"+short+"_Thumb"
        a,b,c=[NAME_TO_IDX[prefix+str(j)] for j in (1,2,3)]
        length=np.linalg.norm(np.asarray(position[c])-position[b])*0.79
        tip=np.asarray(position[c])+np.asarray(qrot(rotation[c],DIST_AXIS[(side,"Thumb")]))*length
        v=tip-position[a]
        thumb=float(v[1]/np.linalg.norm(v))
        bends=avatar_angles(position,rotation,side)
        pip=min(bends[(digit,"mid")] for digit in ("index","middle","ring","little"))
        assert thumb>.78 and pip>75,(i,side,thumb,pip)
        mins[side][0]=min(mins[side][0],thumb)
        mins[side][1]=min(mins[side][1],pip)
print("All 24 held frames of both hands preserve an upright thumb and curled fingers.",mins)

