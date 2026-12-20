"""Read-only holdouts against recorded events. No video or reference-label claims."""
from collections import defaultdict
import numpy as np
from gate import Gate
from recovery import bridge
from cross_station import compare, corroborate, csv_write, local_pair


def evaluate(config,groups,output):
    trials=[]
    def record(row,case,expected,actual,error=None):
        trials.append(dict(station=row["station"],event=row["event_id"],scenario=case,
            expected=expected,actual=actual or "",outcome="miss" if not actual else
            "matched" if expected==actual else "mismatch",abs_error_sec=error))
    measured={}
    for station,rows in groups.items():
        measured[station]=[r for r in rows if r["measured"] and r.get("timing_grade")=="A"]
        for row in measured[station]:
            obs=row["segment"].get("nearby",[])
            if len(obs)<6:
                continue
            cfg=row["recovery"]
            sec=float(row["first_mat_time_sec"])
            for duration in (.1,.3,.5,.8,1.,2.):
                kept=[o for o in obs if abs(o[0]-sec)>=duration/2-1e-8]
                gate=Gate(cfg["line"],cfg["bounds"],cfg["direction"],cfg["fps"])
                bridge(gate,kept,True)
                pred=gate.result and gate.result["mat_time"]
                record(row,f"mask_{duration:.1f}s","crossing","crossing" if pred is not None else "",
                       None if pred is None else abs(pred-sec))
    for station,rows in measured.items():
        # Independent samples for the two halves; distractors use the same clip.
        halves=[]
        for r in rows:
            obs=r["segment"].get("nearby",[])
            sec=float(r["first_mat_time_sec"])
            left=[o for o in obs if o[0]<sec-.1][-6:]
            right=[o for o in obs if o[0]>sec+.1][:6]
            vectors,profiles=r["embeddings"],r["profiles"]
            if min(len(left),len(right))<3 or len(vectors)<4 or len(profiles)<2:
                continue
            halves.append((dict(r,segment=dict(last=left),embeddings=vectors[:2],profiles=profiles[:1]),
                           dict(r,segment=dict(first=right),embeddings=vectors[-2:],profiles=profiles[-1:])))
        for a,b in halves:
            hits=[p["event_id"] for p,_ in halves if p["source_file"]==b["source_file"] and local_pair(p,b)]
            record(b,"split_id",a["event_id"],hits[0] if len(hits)==1 else "")
    # Bounded sample with real competing candidates, no target bib in the anchors.
    if config["race"].get("clock_aligned",False):
        order=[s["id"] for s in config["stations"]]
        for i,station in enumerate(order[:-1]):
            following=[measured[k] for k in order[i+1:]]
            common={r["original_bib"] for group in following for r in group if r["original_bib"]}
            eligible=[r for r in measured[station] if r["original_bib"] in common and r["time"] is not None]
            for row in eligible[::max(1,(len(eligible)+11)//12)]:
                truth=row["original_bib"]
                wrong=next((r["original_bib"] for r in eligible if r["original_bib"]!=truth),None)
                nearby=sorted((r for r in eligible if r is not row),
                              key=lambda r:abs((r["time"]-row["time"]).total_seconds()))[:16]
                for case in ("missing_bib","wrong_bib"):
                    if case=="wrong_bib" and not wrong:
                        continue
                    fake=case=="wrong_bib"
                    probe=dict(row,original_bib="",resolved_bib="",identity_source="unknown",
                               candidates={wrong} if fake else set(),support={wrong:{1}} if fake else {},
                               partial_candidates="")
                    links=[]
                    for group in following:
                        ids={r["original_bib"] for r in nearby}|{truth,wrong}
                        cohort=[r for r in group if r["original_bib"] in ids]
                        links.extend(p for p in compare([probe]+nearby,cohort,True,row["event_id"])
                                     if p["a"] is probe)
                    corroborate(links)
                    answers={p["b"]["original_bib"] for p in links if p["status"]=="accepted"}
                    record(row,case,truth,next(iter(answers)) if len(answers)==1 else "")
    summary=[]
    buckets=defaultdict(list)
    for t in trials:
        buckets[t["station"],t["scenario"]].append(t)
    for (station,case),data in sorted(buckets.items()):
        errors=[t["abs_error_sec"] for t in data if t["abs_error_sec"] is not None]
        success=sum(t["outcome"]=="matched" for t in data)
        summary.append(dict(station=station,scenario=case,total=len(data),recovered=success,
            rate=success/len(data),false_matches=sum(t["outcome"]=="mismatch" for t in data),
            mae_sec=np.mean(errors) if errors else "",median_sec=np.median(errors) if errors else "",
            p95_sec=np.percentile(errors,95) if errors else ""))
    csv_write(output/"simulation_trials.csv",trials,"station event scenario expected actual outcome abs_error_sec".split())
    csv_write(output/"simulation_summary.csv",summary,"station scenario total recovered rate false_matches mae_sec median_sec p95_sec".split())
