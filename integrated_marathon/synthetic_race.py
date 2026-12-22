"""Builds a tiny finished run on disk (synthetic runners only) so finish() can be tested end to end."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

import os
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

LINE = [100., 500., 500., 500.]
FPS = 30.
LOOKS = np.linalg.qr(np.random.default_rng(3).normal(size=(64, 64)))[0]
COLUMNS = ["event_id", "checkpoint", "runner_track_id", "first_mat_time_sec", "timing_grade", "bib_number", "bib_candidate",
           "source_file", "all_bib_candidates", "partial_candidates", "outfit_descriptors", "nearest_sec", "timing_evidence"]


def track(cross, speed=.8, last=3., look=0):
    """Feet reach the line at `cross` seconds; the track ends `last` seconds after that (negative = before the line)."""
    seen = [[cross + i / FPS, round((cross + i / FPS) * FPS), [250, 300 + 200 * speed * i / FPS, 350, 500 + 200 * speed * i / FPS], True, False, None]
            for i in range(-90, int(last * FPS))]
    vector = LOOKS[look].tolist()
    return dict(first=seen[:3], last=seen[-3:], head=[], tail=[], nearby=seen, embeddings=[vector, vector], parts={})


def lp(number, confidence=.99999):
    table = np.full((5, 10), np.log((1 - confidence) / 9))
    for i, c in enumerate(number[:5]):
        table[i, int(c)] = np.log(confidence)
    return table.tolist()


def write_clip(output, station, name, people, reader=True, line=LINE):
    """people: list of dict(id, bib, sec, grade, track, read)."""
    folder = Path(output) / station / name
    folder.mkdir(parents=True)
    stem = f"{name}_run"
    rows = []
    for p in people:
        rows.append(dict(event_id=f"{station}:{name}.mp4:{p['id']}", checkpoint=station, runner_track_id=p["id"],
                         first_mat_time_sec="" if p.get("sec") is None else f"{p['sec']:.2f}", timing_grade=p.get("grade", "A" if p.get("sec") is not None else "D"),
                         bib_number=p.get("bib", ""), bib_candidate=p.get("bib", ""), source_file=f"{name}.mp4", all_bib_candidates=p.get("bib", ""),
                         partial_candidates="", outfit_descriptors="[]", nearest_sec=p.get("sec") or 1., timing_evidence=""))
    with open(folder / f"{stem}_passage_events.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    (folder / "recovery.json").write_text(json.dumps(dict(line=line, bounds=[100., 500.], direction="down", fps=FPS, size=[1280, 720], start=0., end=300.,
                                                          tracks={p["id"]: p["track"] for p in people if "track" in p})), encoding="utf-8")
    (folder / f"{stem}_vote_groups.jsonl").write_text("", encoding="utf-8")
    if reader:
        with open(folder / f"{stem}_reader.jsonl", "w", encoding="utf-8") as f:
            for p in people:
                if p.get("read"):
                    f.write(json.dumps(dict(track_id=p["id"], n=10, lp=lp(p["read"]))) + "\n")
    return folder


def config(stations, **settings):
    """stations: {id: [(clip name, start time)]}"""
    camera = dict(line=[.08, .69, .39, .69], direction="down", confirmed=True)
    return {"global": dict(simulate_recovery=False, **settings), "race": {"clock_aligned": True, "roster": "roster.csv"},
            "stations": [dict(id=s, camera=dict(camera), videos=[dict(path=f"{n}.mp4", start_time=t) for n, t in clips]) for s, clips in stations.items()]}


def write_roster(output, bibs):
    with open(Path(output) / "bib_roster.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bib", "name", "race", "division"]); w.writeheader(); w.writerows(dict(bib=b, name="", race="", division="") for b in bibs)


def table(output, name="passage_events.csv"):
    with open(Path(output) / name, encoding="utf-8-sig", newline="") as f:
        return {r["event_id"]: r for r in csv.DictReader(f)}
