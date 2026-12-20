"""Quality controls and conservative offline track assignment."""
import cv2
import numpy as np
import lap
from identity import center
from clothing import clothing_distance
from gate import Gate, select_votes


def quality(crop, occlusion):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1)
    grad = float(np.mean(gx*gx+gy*gy))
    lap_var = float(cv2.Laplacian(gray,cv2.CV_64F).var())
    density = float(np.mean(cv2.Canny(gray,55,140)>0))
    contrast = float(gray.std())
    exposure = float(np.mean((gray>8)&(gray<247)))
    sharp = (.5*min(1,lap_var/250)+.5*min(1,grad/8000))*min(1,density/.035)
    size = min(1,gray.shape[0]/24,gray.shape[1]/48)
    score = .30*sharp+.20*min(1,contrast/50)+.20*size+.20*(1-occlusion)+.10*exposure
    return dict(width=gray.shape[1],height=gray.shape[0],score=round(score,4),laplacian=round(lap_var,2),tenengrad=round(grad,2),
                edge_density=round(density,4),contrast=round(contrast,2),
                exposure=round(exposure,3),occlusion=round(occlusion,3))


def contrast_due(person, metrics, seconds):
    # Always allow the first fallback and periodic retries for low-quality crops.
    elapsed = seconds-person.get("last_contrast",-10)
    if elapsed>=.5 or (metrics["score"]>=.48 and metrics["edge_density"]>.018
                       and metrics["exposure"]>.35 and metrics["occlusion"]<.5):
        person["last_contrast"]=seconds
        return True
    return False


def descriptors(person):
    samples = person.get("outfit_samples",[])
    ref = person.get("mat_time")
    if ref is None:
        ref = person["closest"][1]
    ordered=sorted(samples,key=lambda s:(s[3],abs(s[0]-ref)))
    return [dict(frame=f,histogram=h.round(5).tolist(),crowded=c) for _,f,h,c in ordered[:6]]


def incompatible(a,b):
    if a["bib"] and b["bib"] and a["bib"]!=b["bib"]:
        return True
    left={n for _,n,_ in a.get("vote_pool",{}).values()}
    right={n for _,n,_ in b.get("vote_pool",{}).values()}
    return bool(left and right and left.isdisjoint(right))


def digit_support(state):
    """Describe disagreement by position without constructing an unseen bib."""
    readings=state.get("bib_readings",[])
    if not readings or len({len(n) for n,w in readings})!=1:
        return []
    result=[]
    for i in range(len(readings[0][0])):
        scores={}
        for n,w in readings:
            scores[n[i]]=round(scores.get(n[i],0)+float(w),5)
        result.append(scores)
    return result


def verified_reread(state, winner, frames):
    accepted=[t for f,(t,n,w) in state.get("vote_pool",{}).items()
              if f in frames and f in state.get("time_groups",{}) and n==winner and w>0]
    if len(accepted)<2 or max(accepted)-min(accepted)<.20-1e-7:
        return False
    support=digit_support(state)
    return bool(support) and all(pos.get(digit,0)>max((v for k,v in pos.items() if k!=digit),default=0)
                                 for digit,pos in zip(winner,support))


from recovery import similarity, flow_between, bridge


def stitch(people, line, bounds, direction, fps, cap=None):
    """One-to-one LAPJV. Reconsider explicit splits only with corroboration."""
    ids=[i for i,p in people.items() if p["seen_count"]>=4 and p.get("appearance") is not None
         and len(p["observations"])>=4]
    ids.sort(key=lambda i:people[i]["start_frame"])
    if not ids:
        return {}
    evidence={}
    costs=np.full((len(ids),len(ids)),10.)
    for i,pid in enumerate(ids):
        a=people[pid]
        first,last=a["trajectory_tail"][0],a["trajectory_tail"][-1]
        velocity=(center(last[1])-center(first[1]))/max(1,last[0]-first[0])
        h=a["box"][3]-a["box"][1]
        if h<60 or np.linalg.norm(velocity)<.25:
            continue
        for j in range(i+1,len(ids)):
            b=people[ids[j]]
            gap=b["start_frame"]-a["last_frame"]
            if gap>2*fps:
                break
            if gap<=0 or (a["mat_time"] is not None and b["mat_time"] is not None):
                continue
            if not (a.get("ever_moving") or b.get("ever_moving")):
                continue
            if incompatible(a,b):
                continue
            box=b["observations"][0][2]
            if not .7<(box[3]-box[1])/h<1.45:
                continue
            delta=center(box)-center(a["box"])
            if np.dot(delta,velocity)<0 or np.dot(center(b["observations"][3][2])-center(box),velocity)<0:
                continue
            dist=clothing_distance(a["appearance"],b["appearance"])
            err=np.linalg.norm(delta-gap*velocity)/h
            split=a.get("split_retired") or b.get("split_start")
            sim=similarity(a,b)
            if sim is not None and sim<.60:
                continue
            strong=sim is not None and sim>=.86 and dist<=.19 and err<=.32
            if gap>.8*fps and not strong:
                continue
            flow=False
            if cap is not None and (split or gap>.4*fps) and gap<=fps and err<=.32 and dist<=.25:
                flow=flow_between(cap,a,b,fps)
            if strong or (flow and sim is not None and sim>=.78 and dist<=.19):
                costs[i,j]=.6*dist+.65*err+.05*gap/fps+.15*(1-sim)-.04*flow
                evidence[i,j]=dict(cosine=round(sim,4),flow=flow,gap=gap/fps)
                continue
            if split:
                if (a["raw_id"]!=b.get("raw_ids",[b["raw_id"]])[0] or gap>.6*fps
                        or not .80<(box[3]-box[1])/h<1.25 or err>.18):
                    continue
                # Compare several uncontaminated clothing observations, not a shared ID alone.
                past=[v[2] for v in a.get("outfit_samples",[]) if not v[3]][-3:]
                future=[v[2] for v in b.get("outfit_samples",[]) if not v[3]][:3]
                if min(len(past),len(future))<2:
                    continue
                multi=float(np.median([clothing_distance(x,y) for x in past for y in future]))
                if multi>.15 or dist>.24:
                    continue
                dist=multi
            if dist<=.20 and err<=.26:
                costs[i,j]=dist+err+.08*gap/fps
    _,assignment,_=lap.lapjv(costs,cost_limit=.48)
    aliases={}
    for i,j in enumerate(assignment):
        if j<0:
            continue
        cost=costs[i,j]
        if any(np.count_nonzero(v<cost+.10)>1 for v in (costs[i],costs[:,j])):
            continue
        root=aliases.get(ids[i],ids[i])
        a,b=people[root],people[ids[j]]
        if a["mat_time"] is not None and b["mat_time"] is not None:
            continue
        if incompatible(a,b):
            continue
        trial=Gate(line,bounds,direction,fps)
        observations=a["observations"]+b["observations"]
        for sample in observations:
            trial.observe(*sample)
        trial.recover(observations)
        proof=evidence.get((i,j),{})
        bridge(trial,observations,bool(proof))
        # Never replace an existing measured event with a different crossing.
        existing=next((p["mat_time"] for p in (a,b) if p["mat_time"] is not None),None)
        if existing is not None and (not trial.result or abs(trial.result["mat_time"]-existing)>.001):
            continue
        aliases[ids[j]]=root
        a.setdefault("join_evidence",[]).append(dict(segment=f"P{ids[j]}",cost=float(cost),**proof))
        a.setdefault("embeddings",[]).extend(b.get("embeddings",[]))
        for name,part in b.get("parts",{}).items():
            dest=a.setdefault("parts",{}).setdefault(name,{})
            for key in ("embeddings","hsv"):
                dest.setdefault(key,[]).extend(part.get(key,[]))
        a["observations"]=observations
        a["seen_count"]+=b["seen_count"]
        a["ever_moving"]=a.get("ever_moving",False) or b.get("ever_moving",False)
        a.setdefault("joined_segments",[]).append(f"P{ids[j]}")
        for k,v in b.get("stage_counts",{}).items():
            counts=a.setdefault("stage_counts",{})
            counts[k]=counts.get(k,0)+v
        a["gate"]=trial
        if trial.result:
            a.update(trial.result)
        a["last_frame"]=b["last_frame"]
        a["last_foot"]=b["last_foot"]
        a["box"]=b["box"]
        a["closest"]=min(a["closest"],b["closest"])
        a.setdefault("raw_ids",[a["raw_id"]]).extend(b.get("raw_ids",[b["raw_id"]]))
        a.setdefault("outfit_samples",[]).extend(b.get("outfit_samples",[]))
        a.setdefault("vote_pool",{}).update(b.get("vote_pool",{}))
        select_votes(a)
        if not a["bib"]:
            a["bib"]=b["bib"]
    for old in aliases:
        del people[old]
    return aliases
