"""Collect measured crossings immediately. Never turn a prediction into a measured time."""
from collections import deque
import cv2
import numpy as np


def update_vote(person, frame, seconds, number, score):
    person.setdefault("vote_pool", {})[frame] = (float(seconds), number, float(score))
    select_votes(person)


def select_votes(person):
    # Prefer the best observation, even across the former 200 ms bucket boundary.
    selected = {}
    for f, (t, n, w) in sorted(person.get("vote_pool", {}).items(), key=lambda v: (-v[1][2], v[0])):
        if all(abs(t-other[0]) >= .2-1e-7 for other in selected.values()):
            selected[f] = (t, n, w)
    person["time_groups"] = {f: selected[f][1:] for f in sorted(selected)}
    person["bib_readings"] = list(person["time_groups"].values())


def fit_post(points, bounds):
    """Local robust fit of signed distance and x versus time. Diagnostic only."""
    p = points[:12]
    if len(p)<6 or any(d<=0 or crowd for t,x,d,crowd,h in p):
        return None
    t,x,d,_,h = np.asarray(p,float).T
    t = t-t[0]
    if t[-1]<.15 or t[-1]>.55 or np.max(np.diff(t))>.12 or max(h)>1.18*min(h):
        return None
    slopes = [(d[j]-d[i])/(t[j]-t[i]) for j in range(len(t)) for i in range(j) if t[j]>t[i]]
    v = np.median(slopes)
    # Exhaustive two-point consensus (small-sample RANSAC), deterministic.
    def inliers(slope):
        offsets=d-slope*t
        return abs(offsets-np.median(offsets))<=3
    best=max(slopes,key=lambda slope:(int(inliers(slope).sum()),-abs(slope-v)))
    err = d-best*t
    keep = abs(err-np.median(err))<=3
    if keep.sum()<6 or v<25 or np.any(np.diff(d)<-3):
        return None
    speed,intercept = np.polyfit(t[keep],d[keep],1)
    vx,x0 = np.polyfit(t[keep],x[keep],1)
    if speed<25 or abs(v-speed)>.2*speed:
        return None
    dt = intercept/speed
    cross_x = x0-vx*dt
    rms = np.sqrt(np.mean((d[keep]-speed*t[keep]-intercept)**2))
    if speed>3*min(h) or intercept>.6*min(h):
        return None
    if not (0<dt<=.50 and bounds[0]<=cross_x<=bounds[1]) or rms>2 or rms/speed>.04:
        return None
    if np.max(abs(x[keep]-vx*t[keep]-x0))>6 or p[0][0]<dt:
        return None
    return dict(seconds=round(float(p[0][0]-dt),4), residual_px=round(float(rms),3),
                fit_error_sec=round(float(rms/speed),4), x=round(float(cross_x),2))


class Gate:
    def __init__(self,line,bounds,direction,fps,max_gap=.40):
        if direction not in ("up","down") or line[2]==line[0] or fps<=0 or max_gap<=0:
            raise ValueError("Invalid gate, frame rate or gap")
        self.max_gap=min(.40,max_gap)
        self.line = line
        self.bounds = sorted(bounds)
        self.sign = 1 if direction=="down" else -1
        self.slope = (line[3]-line[1])/(line[2]-line[0])
        self.fps = fps
        self.pad = .04*(self.bounds[1]-self.bounds[0])
        self.zone = max(24.,self.pad*6)
        self.samples = deque(maxlen=max(30,round(fps*1.4)))
        self.pending = deque()
        self.candidates = []
        self.result = None
        self.post = []
        self.approach = None
        self.phase = "unknown"
        self.filter = None
        self.bad = 0
        self.last_raw = None
        self.rejected = []

    def y(self,x):
        return self.line[1]+self.slope*(x-self.line[0])

    def smooth(self,t,d,h):
        # Filter is only an innovation check. The clock uses real observations.
        if self.filter is None or t-self.last_t>.4:
            self.filter = cv2.KalmanFilter(2,1)
            self.filter.measurementMatrix = np.array([[1,0]],np.float32)
            self.filter.statePost = np.array([[d],[0]],np.float32)
            self.filter.errorCovPost = np.diag([16,40000]).astype(np.float32)
            self.filter.measurementNoiseCov = np.array([[9]],np.float32)
            self.filter.processNoiseCov = np.diag([5,250]).astype(np.float32)
            self.last_t = t
            return True
        self.filter.transitionMatrix = np.array([[1,t-self.last_t],[0,1]],np.float32)
        self.last_t = t
        predicted = float(self.filter.predict()[0,0])
        if abs(predicted-d)>max(23,.16*h):
            self.bad += 1
            if self.bad>=3:
                self.approach=None
                self.pending.clear()
                self.samples.clear()
                self.filter = None
            return False
        self.bad = 0
        self.filter.correct(np.array([[d]],np.float32))
        return True

    def observe(self,t,f,box,moving,crowd,ankle=None):
        if self.result and (self.result["timing_grade"]!="A" or t>self.result["mat_time"]+.55):
            return
        x = (box[0]+box[2])/2
        h = box[3]-box[1]
        foot = box[3]
        if ankle is not None and abs(ankle-foot)<=.12*h:
            foot = .7*foot+.3*ankle
        d = self.sign*(foot-self.y(x))
        if self.last_raw is not None and t<=self.last_raw:
            return
        self.last_raw = t
        if self.samples:
            last=self.samples[-1]
            dt=t-last[0]
            # An occluded box can shrink to the chest and instantly reappear.
            if dt<=1.6/self.fps and (abs(h-last[4])>max(18,.18*max(h,last[4]))
                    or abs(d-last[2])>max(24,.22*max(h,last[4]))):
                self.rejected.append((f,"box_jump"))
                return
        if not self.smooth(t,d,h):
            self.rejected.append((f,"innovation"))
            return
        prev = self.samples[-1] if self.samples else None
        if prev and t-prev[0]>self.max_gap+1e-7:
            self.pending.clear()
            self.approach = None
            self.samples.clear()
            prev = None
        self.samples.append((t,x,d,crowd,h,f))
        if self.result:
            return
        if self.approach is None and d>0 and len(self.post)<12:
            self.post.append((t,x,d,crowd,h))
        if d<=-4:
            self.approach=t
            self.phase="approach" if d < -self.zone else "in_zone"
            self.post.clear()
        if prev and prev[2]<0<=d:
            ratio=-prev[2]/(d-prev[2])
            cx=prev[1]+ratio*(x-prev[1])
            at=prev[0]+ratio*(t-prev[0])
            gap=t-prev[0]
            bridge=gap>1.6/self.fps
            edge=not self.bounds[0]<=cx<=self.bounds[1]
            reason="pending"
            if not self.bounds[0]-self.pad<=cx<=self.bounds[1]+self.pad:
                reason="outside_gate"
            elif self.approach is None or t-self.approach>.8:
                reason="missing_approach"
            elif bridge and (gap>.4 or crowd or prev[3] or abs(h-prev[4])>.25*h or
                             abs(x-prev[1])>.65*h or prev[2]<-self.zone or d>self.zone):
                reason="unsafe_gap"
            c=dict(seconds=at,x=cx,before=prev[5],after=f,edge=edge,grade="B" if bridge else "A",reason=reason)
            self.candidates.append(c)
            if reason=="pending":
                self.pending.append((c,box))
                self.phase="pending"
        while self.pending:
            c,b=self.pending[0]
            if t-c["seconds"]>.6 or d < -max(12,.25*self.zone):
                c["reason"]="expired_or_reversed"
                self.pending.popleft()
                continue
            tail=[p for p in self.samples if p[5]>=c["after"]]
            n=3 if c["edge"] else 2
            recent=[p[2] for p in tail[-3:]]
            stable=len(tail)>=n and min(recent[-n:])>=4 and np.median(recent)>=4
            if moving and stable:
                c["reason"]="accepted"
                self.phase="crossed"
                self.result=dict(mat_time=c["seconds"],mat_frame=round(c["seconds"]*self.fps),
                    mat_box=b,mat_point=(c["x"],self.y(c["x"])),mat_sample_frame=c["after"],
                    mat_bridged=c["grade"]=="B",timing_grade=c["grade"],edge=c["edge"],confirmed_at=t)
                for later,_ in list(self.pending)[1:]:
                    later["reason"]="repeat"
                self.pending.clear()
            break

    def recover(self, observations):
        """Second pass over measured points. Require two stable flanks, never extrapolate."""
        if self.result or len(observations)<6 or not any(o[3] for o in observations):
            return
        points=[]
        for t,f,box,moving,crowd,ankle in observations:
            x=(box[0]+box[2])/2
            h=box[3]-box[1]
            if h<40 or (crowd and (ankle is None or abs(ankle-box[3])>.12*h)):
                continue
            foot=box[3]
            if ankle is not None and abs(ankle-foot)<=.12*h:
                foot=.7*foot+.3*ankle
            d=self.sign*(foot-self.y(x))
            if abs(d)<=2*self.zone:
                points.append((t,x,d,h,f,box))
        # Reject an isolated jump, a reversal, or two incompatible scales.
        for j in range(3,len(points)-2):
            right=points[j:j+3]
            b=right[0]
            if b[2]<0 or right[-1][2]<5:
                continue
            # Do not search past a reliable reversal to manufacture another crossing.
            for i in range(j-1,1,-1):
                left=points[i-2:i+1]
                a=left[-1]
                gap=b[0]-a[0]
                if gap>self.max_gap+1e-7:
                    break
                if a[2]<-4 and any(p[2]>5 for p in points[i+1:j]):
                    break
                if gap<=0 or a[2]>=0 or left[0][2]>-5:
                    continue
                t,x,d,h=np.array([p[:4] for p in left+right]).T
                dt=np.diff(t)
                if (min(dt)<=0 or max(dt[[0,1,3,4]])>2.1/self.fps or
                    max(h)>1.24*min(h) or min(np.diff(d))<-3 or
                    d[2]-d[0]<2 or d[-1]-d[3]<2 or
                    abs(x[3]-x[2])>.70*min(h)):
                    continue
                speed=(d[3]-d[2])/gap
                u=t-t[2]
                rise,offset=np.polyfit(u,d,1)
                vx,x0=np.polyfit(u,x,1)
                if (rise<20 or speed>max(2*rise,60) or
                    max(abs(d-rise*u-offset))>max(4,.024*min(h)) or
                    max(abs(x-vx*u-x0))>max(5,.04*min(h))):
                    continue
                ratio=-a[2]/(b[2]-a[2])
                at=a[0]+gap*ratio
                cx=a[1]+ratio*(b[1]-a[1])
                if not self.bounds[0]<=cx<=self.bounds[1] or abs(at-a[0]+offset/rise)>.065:
                    continue
                self.candidates.append(dict(seconds=at,x=cx,before=a[4],after=b[4],
                                            edge=False,grade="B",reason="stable_bracket"))
                self.result=dict(mat_time=at,mat_frame=round(at*self.fps),mat_box=b[5],
                    mat_point=(cx,self.y(cx)),mat_sample_frame=b[4],mat_bridged=True,
                    timing_grade="B",edge=False,confirmed_at=right[-1][0],
                    timing_source="stable_bracket")
                self.phase="crossed"
                return

    def estimate(self):
        if self.result or self.approach is not None or self.candidates or self.bad:
            return None
        return fit_post(self.post,self.bounds)

    def masked_error(self):
        # Hide the pre-crossing measurements of an A event and compare the estimate.
        if not self.result or self.result["timing_grade"]!="A":
            return None
        points=[p[:5] for p in self.samples if p[0]>self.result["mat_time"]+.05]
        fit=fit_post(points,self.bounds)
        return round(fit["seconds"]-self.result["mat_time"],4) if fit else None
