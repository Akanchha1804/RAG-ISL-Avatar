"""Recover occluded hands from original footage, without inventing landmarks.

The raw pose files remain immutable. A candidate is accepted only if two
independent crops agree, the pose wrist and detector handedness agree where
distinguishable, and a neighbouring frame supports the same track.
Run explicit clips only; outputs are staged for review, not auto-published.
"""
import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "output_landmarks_pose"
DATA = ROOT.parent / "Dataset" / "data" / "isl_csltr" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus" / "Videos_Sentence_Level"
MODEL = ROOT / "models" / "hand_landmarker.task"
EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
SIDES = ("Left", "Right")

def xy(p, w, h):
    return np.array([p["x"] * w, p["y"] * h], dtype=float)

def coords(hand, w, h):
    return np.array([xy(p,w,h) for p in hand["landmarks"]])

def valid_hand(hand):
    return len(hand.get("landmarks", [])) == len(hand.get("world", [])) == 21 and all(
        math.isfinite(p[k]) for key in ("landmarks","world") for p in hand[key] for k in ("x","y","z")
    )

def pose_info(frame, w, h):
    p = (frame.get("pose") or {}).get("landmarks") or []
    if len(p) < 25: return None
    shoulder = np.linalg.norm(xy(p[11],w,h)-xy(p[12],w,h))
    if shoulder < 20: return None
    wrists = [xy(p[i],w,h) for i in (15,16)]
    centers = [0.65*wrists[s]+0.35*np.mean([xy(p[i],w,h) for i in (17+s,19+s,21+s)],axis=0) for s in range(2)]
    if not np.isfinite(np.array(wrists+centers)).all(): return None
    return wrists, centers, shoulder

def label_map(data):
    # Infer the video-specific MediaPipe label convention from distinctive
    # original wrist positions instead of assuming mirrored/unmirrored input.
    votes = Counter()
    w,h=data["width"],data["height"]
    for f in data["frames"]:
        info=pose_info(f,w,h)
        if info is None: continue
        wrists,_,s=info
        for hand in f.get("hands") or []:
            if not valid_hand(hand): continue
            label=hand.get("handedness")
            if label not in SIDES: continue
            d=[np.linalg.norm(coords(hand,w,h)[0]-v)/s for v in wrists]
            winner=int(np.argmin(d))
            if min(d)<0.25 and abs(d[0]-d[1])>0.18:
                votes["same" if label==SIDES[winner] else "flip"]+=1
    if max(votes.values(),default=0)<4 or abs(votes["same"]-votes["flip"])<4:
        return None
    return votes["flip"]>votes["same"]

def hand_side(hand, info, w, h, flip):
    wrists,_,s=info
    d=np.array([np.linalg.norm(coords(hand,w,h)[0]-v)/s for v in wrists])
    near=int(np.argmin(d))
    label=hand.get("handedness")
    labelled=SIDES.index(label)^int(flip) if flip is not None and label in SIDES else None
    if d[near]>.35: return None
    if abs(d[0]-d[1])>.10:
        if labelled is not None and labelled!=near and hand.get("handedness_score",0)>0.92: return None
        return near
    if labelled is not None and hand.get("handedness_score",0)>=.85 and d[labelled]<.28:
        return labelled
    return None

def detect_crop(landmarker, frame, center, half):
    h,w=frame.shape[:2]
    x0,y0=max(0,int(center[0]-half)),max(0,int(center[1]-half))
    x1,y1=min(w,int(center[0]+half)),min(h,int(center[1]+half))
    if min(x1-x0,y1-y0)<45: return []
    crop=frame[y0:y1,x0:x1]
    rgb=cv2.cvtColor(cv2.resize(crop,(384,384),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    result=landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    hands=[]
    for i,lm in enumerate(result.hand_landmarks):
        if i>=len(result.hand_world_landmarks) or len(lm)!=21: continue
        # z is normalized to the original image width, just as raw extraction.
        hand={"landmarks":[{"x":(p.x*(x1-x0)+x0)/w,"y":(p.y*(y1-y0)+y0)/h,"z":p.z*(x1-x0)/w} for p in lm],
              "world":[{"x":p.x,"y":p.y,"z":p.z} for p in result.hand_world_landmarks[i]],
              "handedness":result.handedness[i][0].category_name,
              "handedness_score":float(result.handedness[i][0].score)}
        if valid_hand(hand): hands.append(hand)
    return hands

def duplicate(a,b,w,h,scale):
    aa,bb=coords(a,w,h),coords(b,w,h)
    return np.linalg.norm(aa[0]-bb[0])<.12*scale and np.median(np.linalg.norm(aa-bb,axis=1))<.10*scale

def agreement(a,b,w,h,scale):
    aa,bb=coords(a,w,h),coords(b,w,h)
    return np.linalg.norm(aa[0]-bb[0])<.12*scale and np.median(np.linalg.norm(aa-bb,axis=1))<.11*scale

def elevated(info, frame,w,h,side):
    wrists,_,s=info
    p=frame["pose"]["landmarks"]
    # Not a requirement that both hands be raised; a single active signing
    # hand can also be missed. Don't hallucinate an idle hand below the crop.
    hip=(p[23]["y"]+p[24]["y"])*h/2
    wrist=wrists[side]
    return 0<=wrist[0]<=w and 0<=wrist[1]<min(h,hip+.15*s)

def recover(data, video, landmarker, out):
    result=copy.deepcopy(data); frames=data["frames"]; w,h=data["width"],data["height"]
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError(f"Cannot open {video}")
    fps=cap.get(cv2.CAP_PROP_FPS)
    if abs(fps-data["fps"])>.05 or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(frames):
        raise ValueError(f"Source timing mismatch {video}: {fps}, {cap.get(cv2.CAP_PROP_FRAME_COUNT)}")
    flip=label_map(data); staged={}; original={}; photos={}; attempted=Counter()
    for i,f in enumerate(frames):
        ok,img=cap.read()
        if not ok or img.shape[:2]!=(h,w) or f["frame_index"]!=i:
            raise ValueError(f"Frame mapping mismatch {video}, {i}")
        info=pose_info(f,w,h)
        if info is None: continue
        wrists,centers,s=info
        old=[x for x in f.get("hands") or [] if valid_hand(x)]
        # Never evict or rewrite a measured detection, even if ambiguous.
        known={}
        for hand in old:
            side=hand_side(hand,info,w,h,flip)
            if side is not None: known[side]=hand
        original[i]=known
        if len(old)>=2: continue
        for side in range(2):
            if side in known or not elevated(info,f,w,h,side): continue
            attempted[SIDES[side]]+=1
            candidates=[]
            for factor in (.32,.46,.60):
                detections=detect_crop(landmarker,img,centers[side],s*factor)
                best=[]
                for hand in detections:
                    if hand_side(hand,info,w,h,flip)!=side: continue
                    if any(duplicate(hand,o,w,h,s) for o in old): continue
                    if np.linalg.norm(coords(hand,w,h)[0]-wrists[side])>.30*s:continue
                    if hand["handedness_score"]<.65:continue
                    best.append(hand)
                if best: candidates.append(min(best,key=lambda q:np.linalg.norm(coords(q,w,h)[0]-wrists[side])))
            if len(candidates)<2:continue
            pairs=[(a,b) for x,a in enumerate(candidates) for b in candidates[x+1:] if agreement(a,b,w,h,s)]
            if not pairs:continue
            best=max((q for pair in pairs for q in pair),key=lambda q:q["handedness_score"])
            staged[i,side]=best
            if i not in photos: photos[i]=cv2.resize(img,(640,360))
    cap.release()
    # Require at least one neighbouring observation of the same anatomical
    # side. Large isolated hallucinations stay unresolved for human review.
    accepted=Counter(); rejected=Counter(); unresolved=Counter()
    for (i,side),hand in sorted(staged.items()):
        info=pose_info(frames[i],w,h)
        s=info[2]
        near=[]
        for n in (i-2,i-1,i+1,i+2):
            q=staged.get((n,side),original.get(n,{}).get(side))
            if q is not None:
                near.append(np.linalg.norm(coords(q,w,h)[0]-coords(hand,w,h)[0])/s)
        if not near or min(near)>.35:
            rejected[SIDES[side]]+=1
            continue
        existing=result["frames"][i]["hands"]
        if len(existing)>=2 or any(duplicate(hand,o,w,h,s) for o in existing if valid_hand(o)):continue
        hand["hand_index"]=len(existing)
        hand["recovery_side"]=SIDES[side]
        hand["recovery_method"]="pose_wrist_multicrop_consensus"
        existing.append(hand); accepted[SIDES[side]]+=1
    for i,f in enumerate(result["frames"]):
        info=pose_info(f,w,h)
        if info and len(f["hands"])<2 and all(elevated(info,f,w,h,k) for k in range(2)):
            if np.linalg.norm(info[0][0]-info[0][1])<.7*info[2]:unresolved["close_elevated_frames"]+=1
    result["recovery"]={"source_video":str(video.relative_to(ROOT.parent)), "method":"pose_wrist_multicrop_consensus", "label_flip":flip,
                        "attempted":dict(attempted),"candidates":len(staged), "accepted":dict(accepted),
                        "isolated_rejected":dict(rejected), "unresolved":dict(unresolved),
                        "note":"Only recovered measurements added; raw source and timing unchanged. Candidate poses require visual review."}
    # Contact sheet: actual source frames with recovered hands green and
    # original hands blue; labels identify physical side and frame index.
    chosen=[i for i,f in enumerate(result["frames"]) if any(x.get("recovery_side") for x in f["hands"])]
    if chosen:
        picked=sorted(set(chosen[round(k*(len(chosen)-1)/min(11,len(chosen)-1))] for k in range(min(12,len(chosen))))) if len(chosen)>1 else chosen
        tiles=[]
        for i in picked:
            tile=photos[i].copy()
            for hand in result["frames"][i]["hands"]:
                pts=coords(hand,640,360).astype(int)
                colour=(60,220,90) if hand.get("recovery_side") else (255,160,70)
                for a,b in EDGES: cv2.line(tile,tuple(pts[a]),tuple(pts[b]),colour,2)
                for pt in pts:cv2.circle(tile,tuple(pt),2,colour,-1)
            cv2.putText(tile,f"{i} / {i/fps:.2f}s",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            tiles.append(cv2.resize(tile,(480,270)))
        while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--clip",action="append",required=True,help="Sentence raw JSON stem; repeat for selected clips")
    parser.add_argument("--out",type=Path,required=True,help="New review staging folder")
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2,min_hand_detection_confidence=.4,min_hand_presence_confidence=.4)
    mapping=json.loads((ROOT/"sentence_mapping.json").read_text(encoding="utf-8"))
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for name in args.clip:
            name=name.removesuffix(".json")
            source=RAW/(name+".json")
            data=json.loads(source.read_text(encoding="utf-8"))
            sentence=next(k for k,v in mapping.items() if v.get("landmark_file")==source.name)
            # IMPORTANT: raw pose metadata is authoritative; the legacy
            # sentence mapping may refer to a completely different recording.
            video=DATA/sentence/data["video_name"]
            if not video.is_file():raise FileNotFoundError(video)
            result=recover(data,video,detector,args.out/(name+"_review.jpg"))
            target=args.out/source.name
            target.write_text(json.dumps(result,separators=(",",":")),encoding="utf-8")
            print(name,json.dumps(result["recovery"],ensure_ascii=True),flush=True)
if __name__=="__main__":
    main()
