"""Single-camera evidence recovery. Optical flow never supplies a foot coordinate."""
import os
import hashlib
from pathlib import Path
import cv2
import numpy as np

SHA="e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277"


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        path=Path(os.environ.get("MARATHON_OSNET",Path(__file__).with_name("osnet_x0_25_msmt17.onnx")))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
            raise RuntimeError("Missing or incorrect OSNet MSMT17 weights: "+str(path))
        if hasattr(ort,"preload_dlls"):
            ort.preload_dlls()
        self.model=ort.InferenceSession(str(path),providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        print("OSNet:",self.model.get_providers())
        self.input=self.model.get_inputs()[0]
        self.batch=self.input.shape[0] if isinstance(self.input.shape[0],int) else 16

    def encode(self,people):
        items=[(p,img) for p in people.values() for _,img in p.pop("reid_samples",[])]
        for i in range(0,len(items),self.batch):
            part=items[i:i+self.batch]
            imgs=[img for p,img in part]
            imgs.extend([imgs[-1]]*(self.batch-len(imgs)))
            x=np.stack(imgs).astype(np.float32)[:,:,:,::-1]/255.
            x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            vectors=self.model.run(None,{self.input.name:np.ascontiguousarray(x.transpose(0,3,1,2))})[0]
            for (p,_),v in zip(part,vectors):
                v=v.flatten()
                norm=np.linalg.norm(v)
                if np.isfinite(norm) and norm>1e-6:
                    p.setdefault("embeddings",[]).append((v/norm).round(6).tolist())


def sample(person,frame,box,t,crowded):
    x,y,r,b=box
    if crowded or b>=frame.shape[0]-2 or min(x,y)<2 or r>=frame.shape[1]-2 or b-y<85:
        return
    samples=person.setdefault("reid_samples",[])
    if samples and t-samples[-1][0]<.18:
        return
    samples.append((t,cv2.resize(frame[y:b,x:r],(128,256))))
    if len(samples)>5:
        samples.pop(1)


def similarity(a,b):
    x,y=a.get("embeddings",[]),b.get("embeddings",[])
    if min(len(x),len(y))<2:
        return None
    return float(np.median(np.asarray(x)@np.asarray(y).T))


def flow_match(frames,start,end):
    """Track texture backwards, check each step forwards, reject drift and background."""
    x,y,r,b=end
    mask=np.zeros_like(frames[-1])
    w,h=r-x,b-y
    mask[y+int(.2*h):y+int(.72*h),x+int(.2*w):r-int(.2*w)]=255
    pts=cv2.goodFeaturesToTrack(frames[-1],60,.015,4,mask=mask)
    if pts is None or len(pts)<6:
        return False
    original=pts.copy()
    for k in range(len(frames)-1,0,-1):
        cur,prev=frames[k],frames[k-1]
        back,ok,_=cv2.calcOpticalFlowPyrLK(cur,prev,pts,None)
        if back is None:
            return False
        forward,ok2,_=cv2.calcOpticalFlowPyrLK(prev,cur,back,None)
        if forward is None:
            return False
        valid=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm((forward-pts)[:,0],axis=1)<1.5)
        pts,original=back[valid],original[valid]
        if len(pts)<6:
            return False
    x,y,r,b=start
    u,v=pts[:,0].T
    delta=(pts-original)[:,0]
    expected=(np.add(start[:2],start[2:])-np.add(end[:2],end[2:]))/2
    return bool(np.mean((u>x)&(u<r)&(v>y)&(v<b))>=.8 and
                np.linalg.norm(np.median(delta,axis=0)-expected)<.18*h and
                np.median(np.linalg.norm(delta,axis=1))>2)


def flow_between(cap,a,b,fps):
    left,right=a["observations"][-1],b["observations"][0]
    if not 1<=right[1]-left[1]<=fps:
        return False
    cap.set(cv2.CAP_PROP_POS_FRAMES,left[1])
    frames=[]
    for _ in range(right[1]-left[1]+1):
        ok,img=cap.read()
        if not ok:
            return False
        frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
    return flow_match(frames,left[2],right[2])


def smooth(t,z):
    """Constant velocity Kalman filter followed by a Rauch–Tung–Striebel pass."""
    m=np.array([z[0],(z[-1]-z[0])/(t[-1]-t[0])])
    P=np.diag([9.,40000.])
    states=[(m,P)]
    forecasts=[]
    for dt,value in zip(np.diff(t),z[1:]):
        F=np.array([[1.,dt],[0.,1.]])
        Q=40000*np.outer([dt*dt/2,dt],[dt*dt/2,dt])
        pred=F@m
        cov=F@P@F.T+Q
        forecasts.append((F,pred,cov))
        gain=cov[:,0]/(cov[0,0]+9.)
        m=pred+gain*(value-pred[0])
        P=cov-np.outer(gain,cov[0])
        states.append((m,P))
    result=[m[0]]
    for (prior,P),(F,pred,cov) in zip(reversed(states[:-1]),reversed(forecasts)):
        m=prior+np.linalg.solve(cov.T,F@P.T).T@(m-pred)
        result.append(m[0])
    return np.asarray(result[::-1])


def bridge(gate,obs,corroborated=False):
    """Require three measured positions on each flank, including the signed crossing."""
    if gate.result or not any(o[3] for o in obs):
        return
    points=[]
    for t,f,box,_,crowd,ankle in obs:
        x=(box[0]+box[2])/2
        h=box[3]-box[1]
        if h<50 or (crowd and ankle is None):
            continue
        foot=box[3] if ankle is None else .7*box[3]+.3*ankle
        points.append((t,x,gate.sign*(foot-gate.y(x)),h,f,box))
    for i in range(3,len(points)-2):
        a,b=points[i-1:i+1]
        if not a[2]<0<=b[2] or b[0]-a[0]>(1. if corroborated else gate.max_gap)+1e-7:
            continue
        t,x,d,h=np.array([p[:4] for p in points[i-3:i+3]]).T
        dt=np.diff(t)
        # A slow runner may move less than five pixels in three frames.
        # Require observed clearance on each side, without changing the six fit points.
        before,after=d[0],d[-1]
        if corroborated and i>=4 and i+3<len(points):
            prev,nxt=points[i-4],points[i+3]
            if (0<t[0]-prev[0]<=2.1/gate.fps and 0<nxt[0]-t[-1]<=2.1/gate.fps
                    and 0<=d[0]-prev[2]<=3 and 0<=nxt[2]-d[-1]<=3
                    and abs(prev[1]-x[0])<.1*h[0] and abs(nxt[1]-x[-1])<.1*h[-1]):
                before,after=prev[2],nxt[2]
        if (min(dt)<=0 or max(dt[[0,1,3,4]])>2.1/gate.fps or max(h)>1.35*min(h)
            or min(np.diff(d))< -3 or before>-5 or after<5 or d[2]-d[0]<2 or d[5]-d[3]<2
            or abs(x[3]-x[2])>min(h) or max(abs(d[2:4]))>1.5*gate.zone):
            continue
        sd,sx=smooth(t,d),smooth(t,x)
        if not sd[2]<0<=sd[3] or max(abs(sd-d))>max(5,.035*min(h)) or max(abs(sx-x))>.05*min(h):
            continue
        ratio=-sd[2]/(sd[3]-sd[2])
        at=float(t[2]+dt[2]*ratio)
        cx=float(sx[2]+(sx[3]-sx[2])*ratio)
        if not gate.bounds[0]<=cx<=gate.bounds[1] or abs(at-(a[0]-dt[2]*a[2]/(b[2]-a[2])))>.065:
            continue
        gate.candidates.append(dict(seconds=at,x=cx,before=a[4],after=b[4],edge=False,
                              grade="B",reason="rts_bracket",interval=[a[0],b[0]]))
        gate.result=dict(mat_time=at,mat_frame=round(at*gate.fps),mat_box=b[5],
            mat_point=(cx,gate.y(cx)),mat_sample_frame=b[4],mat_bridged=True,
            timing_grade="B",edge=False,confirmed_at=float(t[-1]),timing_source="rts_bracket")
        return

def retry_gap(cap,gate,observations):
    """Validate a longer interruption using actual torso texture at both ends."""
    if gate.result or not observations or not any(o[3] for o in observations):
        return False
    clear=[o for o in observations if not o[4] and o[2][3]-o[2][1]>=60]
    for i in range(3,len(clear)-2):
        a,b=clear[i-1:i+1]
        if not gate.max_gap<b[0]-a[0]<=1:
            continue
        candidate=type(gate)(gate.line,gate.bounds,"down" if gate.sign>0 else "up",gate.fps)
        bridge(candidate,clear[i-3:i+3],True)
        if candidate.result and flow_between(cap,{"observations":[a]},{"observations":[b]},gate.fps):
            gate.result=candidate.result
            gate.result["timing_source"]="flow_rts"
            gate.candidates.extend(candidate.candidates)
            return True
    return False


def sample_parts(person,frame,pose,others,t):
    """Only visible pose regions, never a fixed crop through another runner."""
    pts=pose.get("landmarks")
    if pts is None or len(pts)<17:
        return
    for name,ids in (("torso",[5,6,11,12]),("thigh",[11,12,13,14]),("shin",[13,14,15,16])):
        data=person.setdefault("parts",{}).setdefault(name,{})
        samples=data.setdefault("reid_samples",[])
        if len(samples)>=4 or (samples and t-samples[-1][0]<.2):
            continue
        p=pts[ids]
        if not np.isfinite(p).all() or min(p[:,2])<.65:
            continue
        x,y,w,h=cv2.boundingRect(np.ascontiguousarray(p[:,:2],dtype=np.float32))
        if w<16 or h<18 or min(x,y)<0 or x+w>frame.shape[1] or y+h>frame.shape[0]:
            continue
        if any(max(0,min(x+w,r)-max(x,l))*max(0,min(y+h,b)-max(y,u))>.10*w*h for l,u,r,b in others):
            continue
        crop=frame[y:y+h,x:x+w]
        hist=cv2.calcHist([cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)],[0,1,2],None,[8,3,4],[0,180,0,256,0,256])
        data.setdefault("hsv",[]).append((hist/hist.sum()).flatten().round(5).tolist())
        samples.append((t,cv2.resize(crop,(128,256))))


def part_match(a,b):
    left,right=(r.get("parts",r.get("segment",{}).get("parts",{})) for r in (a,b))
    hits=[]
    for key in sorted(left.keys() & right.keys()):
        x,y=left[key],right[key]
        sim=similarity(x,y)
        if sim is None or min(len(x.get("hsv",[])),len(y.get("hsv",[])))<2:
            continue
        dist=float(np.median(np.sqrt(np.maximum(0,1-np.sqrt(x["hsv"])@np.sqrt(y["hsv"]).T))))
        hits.append((key,sim,dist))
    if not hits:
        return None
    return dict(parts=[v[0] for v in hits],cosine=float(np.median([v[1] for v in hits])),
                distance=float(np.median([v[2] for v in hits])))
