"""Offline crossing calculation from recorded positions, without model inference."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def crossing_events(points, line, direction, max_gap, fps=30.):
    from gate import Gate
    gate=Gate(line,(line[0],line[2]),direction,fps,max_gap)
    observations=[]
    times={}
    for row in points:
        times[row["frame"]]=row["seconds"]
        sample=(row["seconds"],row["frame"],row["box"],row["ever_moving"],
                row.get("crowded",False),row.get("ankle"))
        observations.append(sample)
        gate.observe(*sample)
        if gate.result:
            break
    gate.recover(observations)
    from recovery import bridge
    bridge(gate,observations)
    if gate.result:
        c=next(c for c in gate.candidates if c["reason"] in ("accepted","stable_bracket","rts_bracket"))
        yield dict(track_id=row["track_id"],crossing_sec=round(c["seconds"],4),
                   before_frame=c["before"],after_frame=c["after"],crossing_x=round(c["x"],2),
                   gap_sec=round(times[c["after"]]-times[c["before"]],4),timing_grade=c["grade"],
                   edge_tolerance=c["edge"])



def vote_results(path, minimum, ratio, margin):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            counts=Counter()
            weights=Counter()
            for bib,weight in row.get("groups",{}).values():
                counts[bib]+=1
                weights[bib]+=float(weight)
            ranked=sorted(weights,key=lambda k:(weights[k],counts[k]),reverse=True)
            best=ranked[0] if ranked else ""
            rival=weights[ranked[1]] if len(ranked)>1 else 0
            confirmed=bool(best and counts[best]>=minimum and counts[best]/sum(counts.values())>=ratio and weights[best]>=margin*rival)
            if row.get("competing_candidates") or (row.get("final_bib") and row["final_bib"]!=best):
                confirmed=False
            yield dict(track_id=row["track_id"],candidate=best,vote_count=counts[best],
                       replay_confirmed=confirmed,original_bib=row.get("final_bib",""),original_confirmed=row.get("final_confirmed",False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tracks",type=Path)
    parser.add_argument("--kind",choices=("timing","votes"),default="timing")
    parser.add_argument("--line",help="pixel endpoints x1,y1,x2,y2")
    parser.add_argument("--direction",choices=("up","down"))
    parser.add_argument("--max-gap",type=float,default=.4)
    parser.add_argument("--minimum-votes",type=int,default=2)
    parser.add_argument("--vote-ratio",type=float,default=.60)
    parser.add_argument("--weight-margin",type=float,default=1.5)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.kind=="votes":
        with args.output.open("x",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["track_id","candidate","vote_count","replay_confirmed","original_bib","original_confirmed"])
            writer.writeheader()
            writer.writerows(vote_results(args.tracks,args.minimum_votes,args.vote_ratio,args.weight_margin))
        return
    if not args.line or not args.direction:
        parser.error("Timing replay requires --line and --direction")
    meta=args.tracks.with_name(args.tracks.name.removesuffix("_tracks.jsonl")+"_meta.json")
    config=json.loads(meta.read_text(encoding="utf8")) if meta.exists() else {}
    aliases=config.get("aliases",{})
    groups=defaultdict(list)
    with args.tracks.open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            pid=row["track_id"].removeprefix("P")
            row["track_id"]="P"+str(aliases.get(pid,pid))
            groups[row["track_id"]].append(row)
    results=[]
    for points in groups.values():
        points.sort(key=lambda r:r["seconds"])
        first=next(crossing_events(points,list(map(float,args.line.split(","))),args.direction,args.max_gap,config.get("fps",30.)),None)
        if first:
            results.append(first)
    with args.output.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["track_id","crossing_sec","before_frame","after_frame","crossing_x","gap_sec","timing_grade","edge_tolerance"])
        writer.writeheader()
        writer.writerows(sorted(results,key=lambda r:r["crossing_sec"]))


if __name__=="__main__":
    main()
