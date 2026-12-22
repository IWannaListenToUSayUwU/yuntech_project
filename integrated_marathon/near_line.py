"""Give a time to runners whose number was read but whose crossing was never confirmed.

A crowded gate often breaks a track just before or after the line, so the number is known and the time is not.
When such a runner was seen close enough to the line, the moment of the closest approach becomes the time.
It stays marked as an estimate: timing_grade "C", timing_evidence "near_line", result_status "estimated_time".

Global settings (off unless near_line_limit is set):
  near_line_limit     largest distance between the feet and the line, in body heights (0.5)
  near_line_min_prob  reader probability the number needs (0.999); without a reader the OCR-confirmed number is enough
"""
import json
import math


NEARBY = 5      # seconds; a rejected crossing further away belongs to another moment


def distance(box, line):
    """Feet to the line segment (not its extension), in body heights."""
    x, y = (box[0] + box[2]) / 2, box[3]
    dx, dy = line[2] - line[0], line[3] - line[1]
    along = max(0., min(1., ((x - line[0]) * dx + (y - line[1]) * dy) / max(1e-9, dx * dx + dy * dy)))
    return math.hypot(x - line[0] - along * dx, y - line[1] - along * dy) / max(20., box[3] - box[1])


def closest(segment, line):
    """(distance, seconds) of the closest approach kept in recovery.json, or None."""
    seen = {}
    for part in ("first", "last", "head", "tail", "nearby"):
        for observation in segment.get(part) or ():
            seen[observation[0]] = observation[2]
    return min(((distance(box, line), seconds) for seconds, box in seen.items()), default=None)


def certain(row, min_prob):
    if not float(row.get("reader_prob") or 0):       # no reader, or it never read this runner
        return row.get("bib_source", "ocr") in ("", "ocr") and row["identity_source"] != "cross_station_backfill"
    return row.get("reader_bib", "") == row["resolved_bib"].lstrip("#") and float(row["reader_prob"]) >= min_prob


def fill(rows, at, limit, min_prob=.999):
    """rows: every event of one station after reconciliation. Returns the events that received a time."""
    timed = {r["resolved_bib"] for r in rows if r["measured"] and r["resolved_bib"]}
    best = {}
    for row in rows:
        number, line = row["resolved_bib"], row.get("recovery", {}).get("line")
        if (row["measured"] or not number or number in timed or not line or row.get("attached_to")
                or row["duplicate_of_event"] or "conflict" in row["identity_source"] or not certain(row, min_prob)):
            continue
        found = closest(row["segment"], line)
        if found and found[0] <= limit and (number not in best or found < best[number][0]):
            best[number] = (found, row)
    for (_, seconds), row in best.values():
        # The gate saw a crossing but could not confirm it (beside the gate, gap, ...): its moment beats the closest approach.
        seen = [c["seconds"] for c in json.loads(row.get("crossing_candidates") or "[]") if abs(c["seconds"] - seconds) <= NEARBY]
        seconds = min(seen, key=lambda t: abs(t - seconds), default=seconds)
        row["first_mat_time_sec"] = f"{seconds:.2f}"
        row["time"] = at(row.get("recording"), seconds)
        row["timing_grade"], row["timing_evidence"] = "C", "near_line"
    return [row for _, row in best.values()]
