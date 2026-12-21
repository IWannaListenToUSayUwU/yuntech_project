"""Combine PaddleOCR votes with the race-specific bib reader (bib_reader.py) for each clip.

Runs after every clip finished and before cross-station reconciliation. It only edits the per-clip
*_passage_events.csv (the original is kept as *_passage_events.ocr.csv), so it can be replayed
offline on downloaded diagnostics with different rules, without the GPU.

Rules (global settings, all optional):
  reader_min_prob       reader probability needed to give a number to an event OCR left empty (0.9)
  reader_override_prob  reader probability needed to replace a different OCR number (1.1 = never);
                        the number must also win against the whole roster, not only the allowed leads
  reader_leads          {station: [allowed first digits]} restricts candidates to runners of
                        the categories passing that checkpoint
Within one clip a number is given to one event only; OCR-confirmed numbers keep priority.
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np


def roster_numbers(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return sorted({row["bib"].strip() for row in csv.DictReader(f) if row.get("bib", "").strip().isdigit()})


def best_number(lp, numbers):
    """5x10 digit log-probabilities -> (most likely roster number, its probability among the candidates)."""
    if not numbers:
        return "", 0.0
    lp = np.asarray(lp, float)
    digits = np.array([[int(c) for c in n] for n in numbers])
    if digits.shape[1] != lp.shape[0]:
        return "", 0.0
    z = lp[np.arange(lp.shape[0]), digits].sum(1)
    p = np.exp(z - z.max()); p /= p.sum(); j = int(p.argmax())
    return numbers[j], float(p[j])


def ocr_hints(row):
    """Full candidates and partial strings OCR saw for this runner (#10316|#40316, 0316|031)."""
    full = [c.lstrip("#") for c in (row.get("all_bib_candidates") or "").split("|") if c.strip("#").isdigit()]
    part = [p for p in (row.get("partial_candidates") or "").split("|") if p.isdigit() and len(p) >= 3]
    return full, part


def fuse_clip(folder, numbers, min_prob=.9, override_prob=1.1, leads=None, order="time", hint_prob=1.1, dup_gap=None):
    events = list(folder.glob("*_passage_events.csv"))
    readers = list(folder.glob("*_reader.jsonl"))
    if len(events) != 1 or len(readers) != 1:
        return dict(skipped=str(folder))
    original = events[0].with_name(events[0].name.replace("_passage_events.csv", "_passage_events.ocr.csv"))
    if not original.is_file():
        shutil.copy(events[0], original)
    with open(original, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f); fields = list(reader.fieldnames); rows = list(reader)
    candidates = [n for n in numbers if not leads or n[0] in leads]
    reads, lps = {}, {}
    for line in open(readers[0], encoding="utf-8"):
        item = json.loads(line)
        lps[item["track_id"]] = item["lp"]
        reads[item["track_id"]] = best_number(item["lp"], candidates) + (item["n"], best_number(item["lp"], numbers))
    if hint_prob <= 1:
        # Reader unsure: keep only roster numbers matching what OCR partly read, then ask the reader again.
        for row in rows:
            track = row["runner_track_id"]
            if row.get("bib_number") or track not in reads or reads[track][1] >= min_prob:
                continue
            full, part = ocr_hints(row)
            if not full and not part:
                continue
            narrowed = [n for n in candidates if n in full or any(p in n for p in part)]
            number, prob = best_number(lps[track], narrowed)
            if number and prob >= hint_prob:
                reads[track] = (number, max(prob, min_prob), reads[track][2], (number, max(prob, min_prob)))
    for extra in ("reader_bib", "reader_prob", "reader_crops", "bib_source"):
        if extra not in fields:
            fields.append(extra)
    stats = dict(filled=0, overridden=0, agreed=0, disagreed=0, duplicate=0)
    used = {r["bib_number"] for r in rows if r.get("bib_number")}
    given = {}   # number -> crossing times already carrying it in this clip
    for r in rows:
        if r.get("bib_number") and r.get("first_mat_time_sec"):
            given.setdefault(r["bib_number"], []).append(float(r["first_mat_time_sec"]))

    def by_time(row):
        t = row.get("first_mat_time_sec")
        return (0, float(t)) if t else (1, 0.0)

    def by_evidence(row):
        number, prob, crops, _ = reads.get(row["runner_track_id"], ("", 0.0, 0, ("", 0.0)))
        grade = {"A": 0, "B": 1, "C": 2}.get(row.get("timing_grade", ""), 3)
        key = {"prob": (-prob, -crops), "crops": (-crops, -prob), "grade": (grade, -prob)}[order]
        return (0 if row.get("bib_number") else 1, *key)

    for row in sorted(rows, key=by_time if order == "time" else by_evidence):
        number, prob, crops, overall = reads.get(row["runner_track_id"], ("", 0.0, 0, ("", 0.0)))
        row.update(reader_bib=number, reader_prob=round(prob, 4), reader_crops=crops, bib_source="ocr" if row.get("bib_number") else "")
        if not number:
            continue
        current = row.get("bib_number", "").lstrip("#")
        if current:
            if current == number:
                stats["agreed"] += 1
                continue
            stats["disagreed"] += 1
            if prob < override_prob or overall[0] != number or overall[1] < override_prob:
                continue
        elif prob < min_prob:
            continue
        if "#" + number in used:
            t = row.get("first_mat_time_sec")
            far = dup_gap is not None and t and all(abs(float(t) - x) > dup_gap for x in given.get("#" + number, []))
            if not far or prob < min_prob:
                stats["duplicate"] += 1
                continue
        if row.get("first_mat_time_sec"):
            given.setdefault("#" + number, []).append(float(row["first_mat_time_sec"]))
        if current:
            used.discard("#" + current); stats["overridden"] += 1
        else:
            stats["filled"] += 1
        row["bib_number"] = "#" + number
        row["bib_source"] = "reader"
        used.add("#" + number)
    with open(events[0], "w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields); out.writeheader(); out.writerows(rows)
    return stats


def fuse(config, output, roster):
    """Apply the reader to every clip of a finished run; returns per-clip statistics."""
    g = config.get("global", {})
    if not g.get("reader"):
        return {}
    numbers = roster_numbers(roster)
    report = {}
    for station in config["stations"]:
        leads = (g.get("reader_leads") or {}).get(station["id"])
        for clip in station["videos"]:
            folder = Path(output) / station["id"] / Path(clip["path"]).stem
            report[f"{station['id']}/{folder.name}"] = fuse_clip(
                folder, numbers, g.get("reader_min_prob", .9), g.get("reader_override_prob", 1.1), leads,
                g.get("reader_order", "time"), g.get("reader_hint_prob", 1.1), g.get("reader_dup_gap"))
    (Path(output) / "reader_fusion.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
