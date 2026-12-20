"""Targeted second pass. Only re-detected person boxes may bracket the gate."""
import os
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from recovery import bridge, flow_match


def overlap(a,b):
    area=lambda q:max(1,(q[2]-q[0])*(q[3]-q[1]))
    return (max(0,min(a[2],b[2])-max(a[0],b[0]))*
            max(0,min(a[3],b[3])-max(a[1],b[1]))/min(area(a),area(b)))


def side(g,box):
    return g.sign*(box[3]-g.y((box[0]+box[2])/2))


def anchor(p):
    if p.get("mat_time") is not None or not p["ever_moving"] or len(p.get("embeddings",[]))<2:
        return None
    g=p["gate"]
    clear=[o for o in p["observations"] if not o[4] and o[2][3]-o[2][1]>=65]
    for i,o in enumerate(clear[:-2]):
        x,y,r,b=o[2]
        if (0<=side(g,o[2])<=.85*(b-y) and g.bounds[0]-(b-y)<(x+r)/2<g.bounds[1]+(b-y)
                and clear[i+2][0]-o[0]<=4.2/g.fps):
            return o


def detect(model,frame,origin,encoder,ref,occupied):
    boxes=model.predict(frame,classes=[0],conf=.30,imgsz=768,device=0,verbose=False)[0].boxes
    found=boxes.xyxy.cpu().numpy().astype(int).tolist()
    probes={}
    for i,box in enumerate(found):
        x,y,r,b=box
        if (min(x,y)<2 or b>=frame.shape[0]-2 or r>=frame.shape[1]-2 or b-y<60 or
                any(j!=i and overlap(box,z)>.16 for j,z in enumerate(found))):
            continue
        u,v=origin
        absolute=(x+u,y+v,r+u,b+v)
        if any(overlap(absolute,z)>.32 for z in occupied):
            continue
        probes[absolute]=dict(reid_samples=[(0,cv2.resize(frame[y:b,x:r],(128,256)))])
    encoder.encode(probes)
    return [(float(np.median(ref@np.asarray(q["embeddings"][0]))),box)
            for box,q in probes.items() if q.get("embeddings")]


def search(cap,p,start,model,encoder,occupied,first_frame):
    gate=p["gate"]
    fps=gate.fps
    x,y,r,b=start[2]
    h=b-y
    u,v=max(0,int(min(x,gate.bounds[0])-h)),max(0,int(y-1.2*h))
    right,bottom=int(max(r,gate.bounds[1])+h),int(b+h)
    begin=max(first_frame,start[1]-round(2.5*fps))
    if begin>=start[1] or not cap.set(cv2.CAP_PROP_POS_FRAMES,begin):
        return []
    images=[]
    for f in range(begin,start[1]+1):
        ok,img=cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-1-f)>.51:
            return []
        ms=cap.get(cv2.CAP_PROP_POS_MSEC)
        images.append((f,ms/1000 if ms>0 else f/fps,img[v:bottom,u:right].copy()))
    ref=np.asarray(p["embeddings"])
    def relative(q):
        return (q[0]-u,q[1]-v,q[2]-u,q[3]-v)
    latest=start
    rescued=[]
    for f,t,img in reversed(images[:-1]):
        gap=latest[0]-t
        if gap>1:
            break
        if gap<=0:
            continue
        candidates=[]
        for sim,box in detect(model,img,(u,v),encoder,ref,occupied.get(f,())):
            height=box[3]-box[1]
            if sim<.86 or not .67*h<=height<=1.25*h or side(gate,box)>side(gate,latest[2])+3:
                continue
            diff=np.linalg.norm(np.subtract(box,latest[2]))/(2*height)
            if diff<.075+1.45*gap:
                candidates.append((sim-.18*diff,box))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.07):
            continue
        box=candidates[0][1]
        frames=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for _,_,im in images[f-begin:latest[1]-begin+1]]
        if not flow_match(frames,relative(box),relative(latest[2])):
            continue
        latest=(t,f,box,True,False,None)
        rescued.append(latest)
        if (len(rescued)>=4 and side(gate,rescued[-4][2])<0 and side(gate,box)<=-5
                and rescued[-4][0]-t<=6.3/fps):
            break
    return rescued


def reverse_pass(cap,people,encoder,first_frame,stats):
    weights=Path(os.getenv("MARATHON_RESCUE_MODEL","yolo11m.pt"))
    if encoder is None or not weights.is_file():
        stats["reverse_disabled"]=1
        return
    targets=[(k,o) for k,p in people.items() if (o:=anchor(p)) is not None]
    if not targets:
        return
    from ultralytics import YOLO
    model=YOLO(str(weights))
    occupied=defaultdict(list)
    for p in people.values():
        if p.get("mat_time") is not None:
            for o in p["observations"]:
                occupied[o[1]].append(o[2])
    for k,start in targets:
        p=people[k]
        stats["reverse_attempts"]+=1
        found=search(cap,p,start,model,encoder,occupied,first_frame)
        if not found:
            continue
        by_frame={o[1]:o for o in p["observations"] if o[1]>=start[1]}
        by_frame.update({o[1]:o for o in found})
        gate=p["gate"]
        bridge(gate,[by_frame[f] for f in sorted(by_frame)],True)
        if gate.result:
            gate.result["timing_source"]="yolo11m_flow_osnet_rts"
            gate.candidates[-1]["reverse_frames"]=[o[1] for o in found]
            p.update(gate.result)
            p["reverse_observations"]=found
            for o in found+p["observations"]:
                occupied[o[1]].append(o[2])
            stats["reverse_recovered"]+=1
