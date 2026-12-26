"""Check selected reviewed animation sources and their current Unity bakes."""
import argparse
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"ISL_MediaPipe"/"output_landmarks_pose"
REVIEW=ROOT/"ISL_MediaPipe"/"output_landmarks_pose_reviewed"
ANIM=ROOT/"backend"/"animations"
def angle(a,b):
    dot=abs(sum(a[k]*b[k] for k in ("x","y","z","w")))
    return math.degrees(2*math.acos(min(1,dot)))
def validate(stem):
    filename=stem+".json" if stem.startswith("gloss_") else stem+"_landmarks.json"
    source=json.loads((RAW/filename).read_text(encoding="utf-8"))
    p=REVIEW/filename
    reviewed=json.loads(p.read_text(encoding="utf-8")) if p.exists() else source
    clip=json.loads((ANIM/("anim_"+stem+".json")).read_text(encoding="utf-8"))
    n=len(source["frames"])
    assert source["video_name"]==reviewed["video_name"], stem
    assert source["fps"]==reviewed["fps"]==clip["fps"], stem
    assert n==len(reviewed["frames"])==clip["frameCount"]==len(clip["frames"]),stem
    for a,b in zip(source["frames"],reviewed["frames"]):
        assert a["frame_index"]==b["frame_index"] and a["timestamp_ms"]==b["timestamp_ms"] and a["pose"]==b["pose"],stem
        assert len(b["hands"])<=2,stem
        if reviewed.get("recovery",{}).get("method")=="pose_wrist_multicrop_consensus":
            assert b["hands"][:len(a["hands"])]==a["hands"],stem
    for gesture in reviewed.get("reviewed_support_gestures",[]):
        for name in ("contact","open","fist","chest_guide","settle","right_open"):
            if name in gesture:
                start,full,hold,end=gesture[name]
                assert 0<=start<full<=hold<end<n,(stem,name)
        for key in gesture.get("right_open_keys",[]):
            assert 0<=key["frame"]<n and all(math.isfinite(key[v]) for v in ("up","forward","across")),(stem,key)
    for contact in reviewed.get("reviewed_palm_contacts",[]):
        start,full,hold,end=contact["phase"]
        assert 0<=start<full<=hold<end<n,(stem,"palm contact")
    peak=0
    for frame in clip["frames"]:
        assert len(frame["bones"])==36 and len({b["name"] for b in frame["bones"]})==36,stem
        for b in frame["bones"]:
            q=b["rotation"]
            assert all(math.isfinite(q[k]) for k in ("x","y","z","w")),stem
            assert abs(sum(q[k]**2 for k in ("x","y","z","w"))-1)<.001,stem
    for a,b in zip(clip["frames"],clip["frames"][1:]):
        old={v["name"]:v["rotation"] for v in a["bones"]}
        for v in b["bones"]:
            if v["name"].endswith(("Arm","Hand")): continue
            peak=max(peak,angle(old[v["name"]],v["rotation"]))
    limit=max(10,min(55,700/clip["fps"]))
    assert peak<=limit+.05,(stem,peak,limit)
    print(stem,n,"frames; valid unit quaternions; max finger step",round(peak,2),"degrees")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--clip",action="append",required=True,help="Animation sentence stem; repeat per selected clip")
    for name in p.parse_args().clip: validate(name)
