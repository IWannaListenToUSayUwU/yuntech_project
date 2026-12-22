"""Reconcile measured passage events without fabricating missing times or identities."""
import csv
import json
from collections import Counter, defaultdict
from clip_clock import at, recording_start
from datetime import datetime, timedelta
from itertools import combinations
from statistics import median

import numpy as np

from clothing import clothing_distance
from recovery import bridge
from gate import Gate


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cached(holder,key,source,build):
    """Array view of a list that may grow later (rows absorb other rows): rebuilt when the list changes."""
    cached=holder.get(key)
    if cached is None or cached[0] is not source or cached[1]!=len(source):
        cached=holder[key]=(source,len(source),build(source))
    return cached[2]


def _profiles(profiles):
    """Profiles padded to 3 bands plus the band count of each (2 = outfit crop, 3 = torso descriptor)."""
    if any(getattr(p,"ndim",0)!=2 or p.shape[0] not in (2,3) or p.shape[1]!=15 for p in profiles):
        return None
    stacked=np.zeros((len(profiles),3,15),np.float32)
    for i,p in enumerate(profiles):
        stacked[i,:len(p)]=p
    return stacked,np.array([len(p) for p in profiles])


def appearance(a,b):
    if not a["profiles"] or not b["profiles"]:
        return float("inf")
    left=_cached(a,"_profiles",a["profiles"],_profiles)
    right=_cached(b,"_profiles",b["profiles"],_profiles)
    if left is not None and right is not None:
        # clothing_distance for every pair at once: three bands when both have three, else the first two.
        (x,nx),(y,ny)=left,right
        d=np.sqrt(1-np.sqrt(x[:,None]*y[None]).sum(axis=-1).clip(0,1))
        upper=.70
        pair=np.where((nx[:,None]==3)&(ny[None]==3),
                      .65*d[...,0]+.25*d[...,1]+.10*d[...,2],
                      upper*d[...,0]+(1-upper)*d[...,1])
        distances=sorted(float(v) for v in pair.ravel())
    else:
        distances = sorted(clothing_distance(x,y) for x in a["profiles"] for y in b["profiles"])
    return median(distances[:max(1,len(distances)//3)])


def _embedding_array(values):
    return np.asarray(values)


def similarity(a,b):
    """recovery.similarity with the embedding arrays converted once per row."""
    x,y=a.get("embeddings",[]),b.get("embeddings",[])
    if min(len(x),len(y))<2:
        return None
    return float(np.median(_cached(a,"_embeddings",x,_embedding_array)@_cached(b,"_embeddings",y,_embedding_array).T))


def part_match(a,b):
    """recovery.part_match with per-part arrays cached."""
    left,right=(r.get("parts",r.get("segment",{}).get("parts",{})) for r in (a,b))
    hits=[]
    for key in sorted(left.keys() & right.keys()):
        x,y=left[key],right[key]
        sim=similarity(x,y)
        if sim is None or min(len(x.get("hsv",[])),len(y.get("hsv",[])))<2:
            continue
        hx=_cached(x,"_sqrt_hsv",x["hsv"],np.sqrt)
        hy=_cached(y,"_sqrt_hsv",y["hsv"],np.sqrt)
        dist=float(np.median(np.sqrt(np.maximum(0,1-hx@hy.T))))
        hits.append((key,sim,dist))
    if not hits:
        return None
    return dict(parts=[v[0] for v in hits],cosine=float(np.median([v[1] for v in hits])),
                distance=float(np.median([v[2] for v in hits])))


def candidate_set(row):
    return set(filter(None,row.get("all_bib_candidates","").split("|"))) | ({row["bib_candidate"]} if row.get("bib_candidate") else set())


def partial_support(row, bib):
    """Incomplete OCR can influence ranking but never establish an identity alone."""
    import re
    digits=bib.lstrip("#")
    for value in row.get("partial_candidates", "").split("|"):
        if len(value)==len(digits) and "?" in value:
            if all(a in ("?",b) for a,b in zip(value,digits)):
                return True
        elif value.isdigit() and len(value)>=3 and len(value)<len(digits):
            if re.search(".*".join(value),digits):
                return True
    return False


def load(config, output):
    groups = defaultdict(list)
    for station in config["stations"]:
        for clip in station["videos"]:
            from pathlib import Path
            folder=output/station["id"]/Path(clip["path"]).stem
            archive=folder/"recovery.json"
            recovery=json.loads(archive.read_text(encoding="utf8")) if archive.is_file() else {}
            files=list(folder.glob("*_passage_events.csv")) or list(folder.glob("*_timing.csv"))
            if len(files)!=1:
                raise ValueError(f"Expected one timing CSV in {folder}")
            votes=defaultdict(lambda:defaultdict(set))
            groups_file=list(folder.glob("*_vote_groups.jsonl"))
            if groups_file:
                with groups_file[0].open(encoding="utf8") as stream:
                    for line in stream:
                        item=json.loads(line)
                        for frame,(number,_) in item.get("groups",{}).items():
                            votes[item["track_id"]]["#"+number].add(frame)
            else:
                for numbers in folder.glob("*_bib_numbers.csv"):
                    with numbers.open(encoding="utf-8-sig",newline="") as stream:
                        for row in csv.DictReader(stream):
                            if row["person_track_id"] and row["bib_number"] and float(row["confidence"])>=.30:
                                times=votes[row["person_track_id"]][row["bib_number"]]
                                t=float(row["timestamp_sec"])
                                if all(abs(t-other)>=.2-1e-7 for other in times):
                                    times.add(t)
            with files[0].open(encoding="utf-8-sig",newline="") as stream:
                for row in csv.DictReader(stream):
                    row["measured"]=bool(row.get("first_mat_time_sec")) and row.get("timing_grade","A") in ("A","B")
                    if not row["measured"]:
                        row["first_mat_time_sec"]=""
                    row["event_id"]=row.get("event_id") or f"{station['id']}:{row['source_file']}:{row['runner_track_id']}"
                    row["station"]=station["id"]
                    row["recovery"]=recovery
                    camera=clip.get("camera") or station.get("camera") or {}
                    row["mat"],row["clock_offset"]=camera.get("mat"),camera.get("clock_offset")
                    row["segment"]=recovery.get("tracks",{}).get(row["runner_track_id"],{})
                    row["embeddings"]=row["segment"].get("embeddings",[])
                    row["recording"]=recording_start(clip["path"],clip.get("start_time"))
                    row["time"]=at(recording_start(clip["path"], clip.get("start_time")), row["first_mat_time_sec"])
                    row["reference_time"]=row["time"] or at(recording_start(clip["path"],clip.get("start_time")),row.get("nearest_sec"))
                    row["profiles"]=[np.array(p["histogram"],dtype=np.float32) for p in json.loads(row.get("outfit_descriptors") or "[]")]
                    row["clean_frames"]={p["frame"] for p in json.loads(row.get("outfit_descriptors") or "[]")
                                           if "frame" in p and not p.get("crowded")}
                    if row.get("outfit_crop"):
                        import cv2
                        from clothing import clothing_descriptor
                        path=folder/row["outfit_crop"]
                        if path.is_file():
                            image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
                            descriptor=clothing_descriptor(image,outfit_crop=True)
                            if descriptor is not None:
                                row["profiles"].append(descriptor)
                    row["candidates"]=candidate_set(row)
                    row["support"]=votes[row["runner_track_id"]]
                    row["original_bib"]=row.get("bib_number","")
                    row["resolved_bib"]=row["original_bib"]
                    row["identity_source"]="observed" if row["original_bib"] else "unknown"
                    row["duplicate_of_event"]=""
                    groups[station["id"]].append(row)
    return groups


def deduplicate(rows):
    by_bib=defaultdict(list)
    for row in rows:
        if row["measured"] and row["original_bib"]:
            by_bib[row["original_bib"]].append(row)
    for same in by_bib.values():
        if len(same)<2:
            continue
        if len({r["source_file"] for r in same})==1:
            same.sort(key=lambda r:float(r["first_mat_time_sec"]))
        elif all(r["time"] is not None for r in same):
            same.sort(key=lambda r:r["time"])
        else:
            for row in same:
                row["identity_source"]="duplicate_time_unknown"
            continue
        first=same[0]
        for later in same[1:]:
            if appearance(first,later)<=.32:
                later["duplicate_of_event"]=first["event_id"]
                later["identity_source"]="duplicate"
            else:
                first["identity_source"]=later["identity_source"]="same_number_conflict"


def elapsed(a,b):
    return (b["reference_time"]-a["reference_time"]).total_seconds() if a["reference_time"] is not None and b["reference_time"] is not None else None


def window(anchors,row):
    ref=row.get("reference_time")
    if ref is not None:
        for minutes in (5,10,15):
            unique={r["original_bib"]:t for r,t in anchors if r["time"] is not None
                    and abs((r["time"]-ref).total_seconds())<=60*minutes}
            if len(unique)<6:
                continue
            times=np.array(list(unique.values()))
            mid=median(times)
            q1,q3=np.percentile(times,[25,75])
            limit=max(15.,min(4.45*median(abs(times-mid)),2*(q3-q1)))
            keep=sorted(float(v) for v in times if abs(v-mid)<=limit)
            if len(keep)>=6:
                return keep,minutes
    return [],0


def _micro(value):
    return None if value is None else (value-datetime(2000,1,1))//timedelta(microseconds=1)


def _windows(anchors):
    """window() with the anchor times as arrays; the plain version is kept for repeated numbers."""
    simple=len({r["original_bib"] for r,_ in anchors})==len(anchors) and all(r["time"] is not None for r,_ in anchors)
    if not simple or not anchors:
        return lambda row: window(anchors,row)
    when=np.array([_micro(r["time"]) for r,_ in anchors],np.int64)
    travel=np.array([t for _,t in anchors])

    def fast(row):
        ref=row.get("reference_time")
        if ref is not None:
            gap=np.abs(when-_micro(ref))
            for minutes in (5,10,15):
                times=travel[gap<=60_000_000*minutes]
                if len(times)<6:
                    continue
                mid=median(times)
                q1,q3=np.percentile(times,[25,75])
                limit=max(15.,min(4.45*median(abs(times-mid)),2*(q3-q1)))
                keep=sorted(float(v) for v in times if abs(v-mid)<=limit)
                if len(keep)>=6:
                    return keep,minutes
        return [],0
    return fast


class _Finder:
    """Right-hand rows worth a full comparison. Only drops pairs that compare() would drop anyway."""
    def __init__(self,rows,clock_aligned):
        self.rows,self.aligned=rows,clock_aligned
        micro=[_micro(r["reference_time"]) for r in rows]
        self.known=np.array([m is not None for m in micro],bool)
        self.when=np.array([m or 0 for m in micro],np.int64)
        self.measured=np.array([bool(r["measured"]) for r in rows],bool)
        self.number=np.array([r["original_bib"] or "" for r in rows],object)
        blocks,self.counts,self.plain=[],np.zeros(len(rows),int),np.zeros(len(rows),bool)
        for i,r in enumerate(rows):
            data=_cached(r,"_profiles",r["profiles"],_profiles) if r["profiles"] else None
            if data is None:
                self.plain[i]=True                # no colour samples (or unusual ones): decided by the full comparison
            else:
                blocks.append(data); self.counts[i]=len(data[1])
        self.has_parts=np.array([bool(r["profiles"]) or bool(r.get("parts",r.get("segment",{}).get("parts",{}))) for r in rows],bool)
        self.root=np.sqrt(np.concatenate([b[0] for b in blocks])) if blocks else np.zeros((0,3,15),np.float32)
        self.bands=np.concatenate([b[1] for b in blocks]) if blocks else np.zeros(0,int)

    def candidates(self,a,low,high):
        keep=self.has_parts.copy() if a["measured"] else self.has_parts & self.measured
        if self.aligned:
            if a["reference_time"] is None:
                return []
            gap=self.when-_micro(a["reference_time"])
            keep&=self.known&(gap>0)
            if low is not None:
                keep&=(gap>=(low-.001)*1e6)&(gap<=(high+.001)*1e6)
        elif low is not None and a["reference_time"] is not None:
            gap=self.when-_micro(a["reference_time"])
            keep&=~self.known|(gap>=(low-.001)*1e6)&(gap<=(high+.001)*1e6)
        if not keep.any():
            return []
        mine=_cached(a,"_profiles",a["profiles"],_profiles) if a["profiles"] else None
        if mine is None:
            if not a["profiles"] and not a.get("parts",a.get("segment",{}).get("parts",{})):
                return []
            return [self.rows[i] for i in np.flatnonzero(keep)]
        use=keep&~self.plain
        rows=np.flatnonzero(use)
        if len(rows):
            chosen=np.repeat(use,self.counts)
            root,bands=self.root[chosen],self.bands[chosen]
            x,nx=np.sqrt(mine[0]),mine[1]
            d=np.stack([np.sqrt(np.maximum(0,1-x[:,k]@root[:,k].T)) for k in range(3)])
            full=(nx[:,None]==3)&(bands[None]==3)
            pair=np.where(full,.65*d[0]+.25*d[1]+.10*d[2],.70*d[0]+.30*d[1]).T
            starts=np.concatenate([[0],np.cumsum(self.counts[rows])[:-1]])
            best=np.empty(len(rows))
            for n in np.unique(self.counts[rows]):        # median of the closest third, as in appearance()
                group=np.flatnonzero(self.counts[rows]==n)
                block=np.sort(pair[starts[group][:,None]+np.arange(n)].reshape(len(group),-1),1)
                best[group]=np.median(block[:,:max(1,block.shape[1]//3)],1)
            same=self.number[rows]==a["original_bib"] if a["original_bib"] else np.zeros(len(rows),bool)
            # Body parts can lower the distance to .85 of the clothing distance at most.
            keep[rows[.85*(best-.001)>np.where(same,.45,.30)]]=False
        return [self.rows[i] for i in np.flatnonzero(keep)]


def corroborate(links):
    votes=defaultdict(lambda:defaultdict(set))
    for p in links:
        if p["status"]=="needs_consensus":
            x,y=p["a"],p["b"]
            unknown,known=(x,y) if y["original_bib"] else (y,x)
            votes[unknown["event_id"]][known["original_bib"]].add(known["station"])
    for p in links:
        if p["status"]=="needs_consensus":
            x,y=p["a"],p["b"]
            group=votes[(x if not x["original_bib"] else y)["event_id"]]
            p["status"]="accepted" if len(group)==1 and len(next(iter(group.values())))>=2 else "pending"


def compare(left,right,clock_aligned,exclude_anchor=None):
    eligible=lambda r:not r.get("attached_to") and not r["duplicate_of_event"] and r["identity_source"] not in ("same_number_conflict","duplicate_time_unknown")
    left=[r for r in left if eligible(r)]
    right=[r for r in right if eligible(r)]
    anchors=[]
    if clock_aligned:
        numbered=defaultdict(list)
        for b in right:
            if b["measured"] and b["original_bib"]:
                numbered[b["original_bib"]].append(b)
        for a in left:
            for b in numbered.get(a["original_bib"],()):
                t=elapsed(a,b)
                if a["event_id"]!=exclude_anchor and a["measured"] and b["measured"] and a["original_bib"] and a["original_bib"]==b["original_bib"] and t is not None and t>0 and appearance(a,b)<=.40:
                    anchors.append((a,t))
    pairs=[]
    travel_window,finder=_windows(anchors),_Finder(right,clock_aligned)
    for a in left:
        nearby,minutes=travel_window(a)
        typical=median(nearby) if len(nearby)>=6 else None
        for b in finder.candidates(a,None if typical is None else nearby[0]-180,None if typical is None else nearby[-1]+180):
            if not a["measured"] and not b["measured"]:
                continue
            t=elapsed(a,b)
            if clock_aligned and (t is None or t<=0):
                continue
            # Outside the anchored travel-time window the pair is dropped below anyway; skip the costly features.
            if typical is not None and t is not None and not nearby[0]-180<=t<=nearby[-1]+180:
                continue
            an,bn=a["original_bib"],b["original_bib"]
            conflict=bool(an and bn and an!=bn)
            same=bool(an and an==bn)
            confirmed=an or bn
            unknown=b if an else a
            supported=bool(confirmed and confirmed in unknown["candidates"] and len(unknown["support"].get(confirmed,()))>=2)
            distance=appearance(a,b)
            # Body parts can lower the distance to .85 of its value at most, so this pair is dropped below anyway.
            if np.isfinite(distance) and .85*distance>(.45 if same else .30 if supported else .25):
                continue
            parts=part_match(a,b)
            partial_only=not np.isfinite(distance)
            if parts and partial_only:
                distance=parts["distance"]+.09
            elif parts:
                distance=.85*distance+.15*parts["distance"]
            if distance>(.45 if same else .30 if supported else .25):
                continue
            partial=bool(confirmed and partial_support(unknown,confirmed))
            # An isolated single read can corroborate an established bib only with
            # a tight time match, multiple independent colour samples and no rival.
            single=bool(confirmed and unknown["candidates"]=={confirmed}
                        and unknown["support"].get(confirmed) and typical is not None
                        and abs(t-typical)<=60 and distance<=.14
                        and min(len(a["clean_frames"]),len(b["clean_frames"]))>=2)
            sim=similarity(a,b)
            deep=bool(confirmed and not conflict and not same and sim is not None and sim>=.89
                and distance<=.16 and typical is not None and abs(t-typical)<=55
                and not (unknown["candidates"]-{confirmed})
                and not unknown.get("duplicate_of_event"))
            rivals=unknown["candidates"]-{confirmed}
            weak=bool(not conflict and not same and confirmed and len(rivals)==1 and
                      len(unknown["candidates"])==1 and len(unknown["support"].get(next(iter(rivals)),()))==1
                      and sim is not None and sim>=.93 and distance<=.12 and not partial_only
                      and typical is not None and abs(t-typical)<=35
                      and min(len(a["clean_frames"]),len(b["clean_frames"]))>=2)
            observed_pair=a["measured"] and b["measured"]
            if typical is not None and not nearby[0]-180<=t<=nearby[-1]+180:
                continue
            evidence="confirmed_bib_conflict" if conflict else "both_confirmed" if same else "candidate_supported" if supported else "single_corroborated" if single else "partial_candidate" if partial else "appearance_only"
            # An unverified clock or insufficient anchors cannot establish a new identity.
            acceptable=not conflict and clock_aligned and (same or (supported and typical is not None))
            acceptable=acceptable or (clock_aligned and not conflict and (single or deep))
            if deep and not (supported or single):
                evidence="osnet_clothing_clock"
            if weak:
                evidence="weak_ocr_requires_two_stations"
                acceptable=True
            if partial_only and not same:
                acceptable=bool(acceptable and supported and parts and len(parts["parts"])>=2
                                and parts["cosine"]>=.90 and parts["distance"]<=.12)
            if not same and confirmed and any(len(unknown["support"].get(n,()))>=2 for n in rivals):
                acceptable=False
            if sim is not None and sim<.6 and not same:
                acceptable=False
            if not observed_pair:
                acceptable=acceptable and distance<=.22
                # Untimed sightings can receive identity but cannot sponsor a race result.
                if not ((a["measured"] and an) or (b["measured"] and bn)):
                    acceptable=False
            score=distance+(.04 if not observed_pair else 0)-(.12 if same else .04 if supported else .015 if partial else 0)
            if typical is not None:
                score+=.12*abs(t-typical)/max(55,nearby[-1]-nearby[0])
            if sim is not None:
                score+=.25*(.8-sim)
            if parts:
                score+=.08*(.8-parts["cosine"])
            pairs.append(dict(a=a,b=b,cosine=sim,parts=parts,minutes=minutes,weak=weak,score=score,distance=distance,elapsed=t,evidence=evidence,acceptable=acceptable,anchors=len(nearby)))
    by_a,by_b=defaultdict(list),defaultdict(list)
    for p in sorted(pairs,key=lambda p:(p["score"],p["a"]["event_id"],p["b"]["event_id"])):
        by_a[p["a"]["event_id"]].append(p)
        by_b[p["b"]["event_id"]].append(p)
    for p in pairs:
        a,b=by_a[p["a"]["event_id"]],by_b[p["b"]["event_id"]]
        reciprocal=a[0] is p and b[0] is p
        minimum=.065 if p["weak"] or p["evidence"]=="osnet_clothing_clock" else .025
        margin=all(len(options)==1 or options[1]["score"]-options[0]["score"]>=minimum for options in (a,b))
        p["status"]=("needs_consensus" if p["weak"] else "accepted") if reciprocal and margin and p["acceptable"] else "pending"
    return pairs


def local_pair(a,b):
    """Two ordered fragments on the same camera timeline."""
    if a is b or a["station"]!=b["station"]:
        return None
    left=a.get("segment",{}).get("last",[])
    right=b.get("segment",{}).get("first",[])
    if len(left)<3 or len(right)<3:
        return None
    offset=0.
    if a["source_file"]!=b["source_file"]:
        ca,cb=a["recovery"],b["recovery"]
        if not (a.get("recording") and b.get("recording") and ca.get("size")
                and a["segment"].get("tail") and b["segment"].get("head")
                and all(ca.get(k)==cb.get(k) for k in ("line","bounds","direction","size","fps"))):
            return None
        offset=(b["recording"]-a["recording"]).total_seconds()
        if offset<=0 or abs(offset-ca["end"])>2 or ca["end"]-left[-1][0]>3 or right[0][0]>=3:
            return None
    gap=right[0][0]+offset-left[-1][0]
    sim=similarity(a,b)
    if not 0<gap<=2 or sim is None or sim<.88 or appearance(a,b)>.18:
        return None
    def xy(o):
        l,t,r,y=o[2]
        return np.array([(l+r)/2,y])
    heights=[o[2][3]-o[2][1] for o in (left[-1],right[0])]
    if min(heights)<55 or min(heights)<.75*max(heights):
        return None
    velocities=[(xy(seq[-1])-xy(seq[0]))/max(.001,seq[-1][0]-seq[0][0]) for seq in (left,right)]
    delta=xy(right[0])-xy(left[-1])
    if any(v@delta<0 for v in velocities) or velocities[0]@velocities[1]<=0:
        return None
    error=np.linalg.norm(delta-gap*np.mean(velocities,axis=0))/min(heights)
    if error>.30:
        return None
    return dict(offset=offset,cosine=round(sim,4),gap=round(gap,4),error=round(float(error),4))


def join_boundaries(rows):
    """Join reciprocal, unambiguous tail/head pairs. Retain the original event clock."""
    tails=[r for r in rows if r["segment"].get("tail") and not r["duplicate_of_event"]]
    heads=[r for r in rows if r["segment"].get("head") and not r["duplicate_of_event"]]
    proposals=[]
    for a in tails:
        for b in heads:
            if a["source_file"]==b["source_file"] or (a["measured"] and b["measured"]):
                continue
            proof=local_pair(a,b)
            if proof:
                proposals.append((a,b,proof))
    for a,b,proof in proposals:
        ids={a["event_id"],b["event_id"]}
        if sum(x["event_id"] in ids or y["event_id"] in ids for x,y,_ in proposals)!=1:
            continue
        numbers={r["original_bib"] for r in (a,b) if r["original_bib"]}
        if len(numbers)>1 or (numbers and any(r["candidates"]-numbers for r in (a,b))):
            continue
        owner=b if b["measured"] else a
        if not a["measured"] and not b["measured"]:
            cfg=a["recovery"]
            gate=Gate(cfg["line"],cfg["bounds"],cfg["direction"],cfg["fps"])
            offset=proof["offset"]
            shifted=[(o[0]+offset,round((o[0]+offset)*gate.fps),*o[2:]) for o in b["segment"]["head"]]
            bridge(gate,a["segment"]["tail"]+shifted,True)
            if not gate.result:
                continue
            sec=gate.result["mat_time"]
            if sec>=offset:
                owner=b
                sec-=offset
            elif sec>=cfg["end"]:
                continue
            apply_time(owner,gate,sec,"boundary_rts",offset if owner is b else 0)
        other=b if owner is a else a
        owner["recovery_source"]=other["event_id"]
        owner["recovery_proof"]=json.dumps(proof)
        other["attached_to"]=owner["event_id"]
        if numbers and not owner["original_bib"]:
            owner["resolved_bib"]=owner["original_bib"]=next(iter(numbers))
            owner["identity_source"]="boundary_bib"
        owner["candidates"].update(other["candidates"])
        for key,samples in other["support"].items():
            owner["support"].setdefault(key,set()).update((other["event_id"],v) for v in samples)
        owner["profiles"].extend(other["profiles"])
        owner["embeddings"].extend(other["embeddings"])


def apply_time(row,gate,sec,source,offset=0):
    if row["measured"]:
        return
    row["previous_diagnostics"]=json.dumps({k:row.get(k,"") for k in
        ("issue_codes","review_reason","timing_grade","estimate_sec","estimate_clock","crossing_candidates")})
    clock=at(row.get("recording"),sec)
    candidates=[dict(c) for c in gate.candidates]
    if offset:
        for c in candidates:
            c["seconds"]-=offset
            c["interval"]=[t-offset for t in c["interval"]]
            for key in ("before","after"):
                c[key]-=round(offset*gate.fps)
    row.update(issue_codes="",review_reason="",estimate_sec="",estimate_clock="",
               first_mat_time_sec=f"{sec:.2f}",time=clock,reference_time=clock,
               measured=True,timing_grade="B",timing_evidence=source,
               crossing_candidates=json.dumps(candidates),
               time_confirmed_sec=gate.result["confirmed_at"]-offset)


def recover_station(rows):
    proposals=[]
    for target in rows:
        if target["measured"] or target.get("attached_to") or target["identity_source"] not in ("observed","cross_station_backfill"):
            continue
        config=target.get("recovery",{})
        if not config or not target["resolved_bib"]:
            continue
        number=target["resolved_bib"]
        if any(r["measured"] and r["resolved_bib"]==number for r in rows):
            continue
        local=Gate(config["line"],config["bounds"],config["direction"],config["fps"])
        bridge(local,target["segment"].get("nearby",[]),True)
        if local.result:
            proposals.append((target,target,dict(source="same_track"),local))
            continue
        for prior in rows:
            if prior["source_file"]!=target["source_file"] or prior.get("attached_to") or prior["resolved_bib"] or prior["duplicate_of_event"] or prior.get("linked_events") or prior["candidates"]-{number}:
                continue
            proof=local_pair(prior,target)
            if not proof:
                continue
            gate=Gate(config["line"],config["bounds"],config["direction"],config["fps"])
            if not prior["measured"]:
                obs=prior["segment"]["last"]+target["segment"]["first"]
                bridge(gate,obs,True)
                if not gate.result:
                    continue
            proposals.append((prior,target,proof,gate))
    for prior,target,proof,gate in proposals:
        if sum(p is prior or t is target or t["resolved_bib"]==target["resolved_bib"] for p,t,_,_ in proposals)!=1:
            continue
        # Keep the original measured event (and original clock) as canonical.
        if prior["measured"]:
            prior["resolved_bib"]=target["resolved_bib"]
            prior["identity_source"]=target["identity_source"]
            if target["identity_source"]=="observed":
                prior["original_bib"]=prior["resolved_bib"]
                prior["identity_source"]="local_bib"
            prior["linked_events"]=target.get("linked_events","")
            canonical,fragment=prior,target
        else:
            canonical,fragment=target,prior
            apply_time(target,gate,gate.result["mat_time"],"cross_station_local_rts"
                       if target["identity_source"]=="cross_station_backfill" else "same_station_rts")
        canonical["recovery_source"]=fragment["event_id"]
        canonical["recovery_proof"]=json.dumps(proof)
        if fragment is not canonical:
            fragment["attached_to"]=canonical["event_id"]


def reconcile(config,output):
    groups=load(config,output)
    if config.get("global",{}).get("simulate_recovery",True):
        from simulation import evaluate
        evaluate(config,groups,output)
    for rows in groups.values():
        for row in rows:
            row["raw_bib"]=row["original_bib"]
        join_boundaries(rows)
        recover_station(rows)
        deduplicate(rows)
    rows=[r for station in config["stations"] for r in groups[station["id"]]]
    order=[s["id"] for s in config["stations"]]
    links=[]
    for left,right in combinations(order,2):
        links.extend(compare(groups[left],groups[right],config["race"].get("clock_aligned",False)))
    corroborate(links)
    components={r["event_id"]:{r["event_id"]} for r in rows}
    by_id={r["event_id"]:r for r in rows}
    for link in sorted(links,key=lambda p:p["score"]):
        if link["status"]!="accepted":
            continue
        a,b=link["a"]["event_id"],link["b"]["event_id"]
        merged=components[a]|components[b]
        stations=[by_id[key]["station"] for key in merged]
        numbers={by_id[key]["original_bib"] for key in merged if by_id[key]["original_bib"]}
        if len(stations)!=len(set(stations)) or len(numbers)>1:
            link["status"]="component_conflict"
            continue
        if numbers:
            number=next(iter(numbers))
            reserved=False
            for other in rows:
                key=other["event_id"]
                if key in merged or not other["measured"] or other["duplicate_of_event"] or other["station"] not in stations:
                    continue
                if any(by_id[member]["original_bib"]==number for member in components[key]):
                    reserved=True
                    break
            if reserved:
                link["status"]="component_conflict"
                continue
        for key in merged:
            components[key]=merged
    # A competing component can invalidate one of the two independent sponsors.
    for r in rows:
        if r["original_bib"] or len(r["candidates"])!=1:
            continue
        group=components[r["event_id"]]
        sponsors={by_id[k]["station"] for k in group if by_id[k]["original_bib"]
                  and by_id[k]["original_bib"] not in r["candidates"] and by_id[k]["measured"]}
        if len(sponsors)==1:
            group.discard(r["event_id"])
            components[r["event_id"]]={r["event_id"]}
            for link in links:
                if link["status"]=="accepted" and (link["a"] is r or link["b"] is r):
                    link["status"]="insufficient_consensus"
    for r in rows:
        members=components[r["event_id"]]
        numbers={by_id[key]["original_bib"] for key in members if by_id[key]["original_bib"]}
        if len(numbers)==1 and not r["original_bib"] and len(members)>1:
            r["resolved_bib"]=next(iter(numbers))
            r["identity_source"]="cross_station_backfill"
        r["linked_events"]="|".join(sorted(members-{r["event_id"]}))
    for records in groups.values():
        recover_station(records)
    # Prevent the same confirmed identity from occupying two independently linked events at one station.
    for station in order:
        resolved=defaultdict(list)
        for r in groups[station]:
            if r["measured"] and r["resolved_bib"] and not r["duplicate_of_event"]:
                resolved[r["resolved_bib"]].append(r)
        for same in resolved.values():
            if len(same)>1:
                for r in same:
                    if r["identity_source"]=="cross_station_backfill":
                        r["resolved_bib"]=""
                        r["identity_source"]="cross_station_conflict"
                    else:
                        r["identity_source"]="same_number_conflict"
    settings=config.get("global",{})
    estimated=[]
    if settings.get("near_line_limit"):
        from near_line import fill
        for station in order:
            estimated+=fill(groups[station],at,settings["near_line_limit"],settings.get("near_line_min_prob",.999))
    if settings.get("appearance_margin"):
        from appearance_fill import fill as name_by_appearance
        named=name_by_appearance(groups,order,settings["appearance_margin"],settings.get("appearance_min",.75),settings.get("appearance_time_pad",90))
        print("Named by appearance at another station:",len(named))
    if any(r["mat"] for r in rows):
        # Last step on purpose: everything above compares runners by the time they reached the drawn line.
        from mat_time import correct
        print("Times moved to the mat:",correct(rows,at))
    link_rows=[dict(from_event=p["a"]["event_id"],to_event=p["b"]["event_id"],status=p["status"],evidence=p["evidence"],osnet_cosine=p["cosine"],window_minutes=p["minutes"],part_evidence=json.dumps(p["parts"]),
                    time_basis="crossings" if p["a"]["measured"] and p["b"]["measured"] else "sighting",
                   elapsed_sec=p["elapsed"],clothing_distance=round(p["distance"],4),score=round(p["score"],4),anchor_count=p["anchors"]) for p in links]
    csv_write(output/"cross_station_links.csv",link_rows,["from_event","to_event","status","evidence","time_basis","elapsed_sec","clothing_distance","score","anchor_count","osnet_cosine","window_minutes","part_evidence"])
    roster={}
    if (output/"bib_roster.csv").is_file():
        with (output/"bib_roster.csv").open(encoding="utf-8-sig",newline="") as stream:
            roster={r["bib"]:r for r in csv.DictReader(stream)}
    shown=lambda r:r["resolved_bib"] and r["measured"] and not r["duplicate_of_event"]
    seen_here={station:Counter(o["resolved_bib"] for o in groups[station] if shown(o)) for station in order}
    for r in rows:
        here=seen_here[r["station"]]
        r["candidate_conflicts"]="|".join(sorted(n for n in r["candidates"]
            if here[n]-bool(shown(r) and r["resolved_bib"]==n)>0))
        r["identity_status"]="conflict" if "conflict" in r["identity_source"] else "confirmed" if r["resolved_bib"] else "pending"
        r["absolute_time"]=r["time"].isoformat() if r["time"] else ""
        # What a timing chip would show: the camera clock and the drawn line run a fixed time behind (or ahead of) the mat.
        r["chip_time"]=at(r["time"],-r["clock_offset"]).isoformat() if r["time"] and r["clock_offset"] is not None else ""
        r["result_status"]="duplicate" if r["duplicate_of_event"] else "pending" if not r["resolved_bib"] or "conflict" in r["identity_source"] or r["identity_source"]=="duplicate_time_unknown" else "confirmed"
        if not r["measured"]:
            r["result_status"]="estimated_time" if r.get("timing_evidence")=="near_line" else "unmeasured"
        r["original_bib"]=r["raw_bib"]
        entry=roster.get(r["resolved_bib"].lstrip("#"),{}) if r["identity_status"]=="confirmed" else {}
        r.update({field:entry.get(field,"") for field in ("name","race","division")})
    fields=["event_id","previous_diagnostics","join_evidence","recovery_source","recovery_proof","attached_to","station","source_file","runner_track_id","first_mat_time_sec","line_time_sec","absolute_time","chip_time","original_bib","resolved_bib","identity_source","bib_source","reader_prob","result_status","name","race","division","all_bib_candidates","partial_candidates","duplicate_of_event","linked_events","identity_status","candidate_conflicts","timing_grade","time_confirmed_sec",
        "first_seen_sec","last_seen_sec","nearest_sec","estimate_sec","estimate_clock","fit_error_sec","residual_px",
        "masked_error_sec","review_reason","decision_method","recheck_frames","first_read_sec","first_provisional_sec","edge_tolerance","issue_codes","digit_support","joined_segments","rejected_positions","stage_counts","timing_evidence","crossing_candidates"]
    csv_write(output/"passage_events.csv",rows,fields)
    csv_write(output/"race_results.csv",[r for r in rows if r["measured"] or r["result_status"]=="estimated_time"],fields)
    print(f"Race reconciliation: {sum(r['measured'] for r in rows)} measured events, {len(estimated)} estimated near the line, {sum(r['identity_source']=='cross_station_backfill' and not r.get('attached_to') for r in rows)} backfills")
