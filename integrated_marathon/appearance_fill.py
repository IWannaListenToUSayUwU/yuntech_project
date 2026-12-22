"""Name unnumbered crossings by finding the same runner at another checkpoint: appearance plus plausible travel time.

A runner whose bib is hidden here was often read elsewhere. For every crossing without a number, runners read at other
stations and still missing here are compared by their OSNet appearance vectors. Only those who could have arrived at
that moment take part: the allowed travel time comes from runners of the same category read at both stations.
A match counts only when it is clearly better than the second choice, in both directions.

Global settings (off unless appearance_margin is set):
  appearance_margin      lead over the second choice, cosine similarity (0.06)
  appearance_min         lowest similarity accepted (0.75)
  appearance_time_pad    seconds added to both ends of the travel-time window (90)
"""
from collections import defaultdict

import numpy as np

ENOUGH = 5          # runners needed to know how long a leg takes
SAME_TIME = 300     # seconds; prefer travel times of runners who passed about the same time


def vector(row):
    values = np.asarray(row.get("embeddings") or [], float)
    if values.size == 0:
        return None
    mean = values.mean(0)
    return mean / max(1e-9, np.linalg.norm(mean))


ENOUGH_TWINS = 50   # runners read at two stations needed before the comparison is tuned to this race


def tune(vectors, station, known, floor=.5):
    """Compare what separates runners in this race, not what separates cameras.

    Every station's average look is subtracted, then directions in which one and the same runner (read at two
    stations by the system itself) changes a lot are scaled down. Too few such runners: vectors stay as they are."""
    twins = [list(seen.values()) for seen in known.values() if len(seen) > 1]
    if len(twins) < ENOUGH_TWINS:
        return vectors, False
    unit = lambda v: v / max(1e-9, np.linalg.norm(v))
    usable = {k: v for k, v in vectors.items() if v is not None}
    middle = {s: np.mean([v for k, v in usable.items() if station[k] == s], axis=0) for s in {station[k] for k in usable}}
    usable = {k: unit(v - middle[station[k]]) for k, v in usable.items()}
    change = []
    for rows in twins:
        x = np.array([usable[id(r)] for r in rows]); change.append(x - x.mean(0))
    change = np.concatenate(change)
    spread = change.T @ change / len(change)
    spread += np.trace(spread) / len(spread) * floor * np.eye(len(spread))
    values, axes = np.linalg.eigh(spread)
    scale = axes / np.sqrt(values)
    return {k: None if v is None else unit(usable[k] @ scale) for k, v in vectors.items()}, True


def fill(groups, order, margin, minimum=.75, pad=90, tuned_margin=.12, tuned_minimum=.55):
    """groups: station -> events after reconciliation. Returns the crossings that received a number."""
    timed = [r for s in order for r in groups[s] if r.get("time") is not None and r.get("first_mat_time_sec") and not r["duplicate_of_event"]]
    if not timed:
        return []
    start = min(r["time"] for r in timed)
    seconds = {id(r): (r["time"] - start).total_seconds() for r in timed}
    vectors = {id(r): vector(r) for r in timed}
    known, taken = defaultdict(dict), defaultdict(set)
    for r in timed:
        if r["resolved_bib"]:
            taken[r["station"]].add(r["resolved_bib"])
            if vectors[id(r)] is not None and "conflict" not in r["identity_source"]:
                known[r["resolved_bib"]].setdefault(r["station"], r)
    vectors, tuned = tune(vectors, {id(r): r["station"] for r in timed}, known)
    if tuned:
        margin, minimum = tuned_margin, tuned_minimum
    category = lambda number: number.lstrip("#")[:1]
    legs = defaultdict(list)          # (from, to, category) -> [(time at from, seconds travelled)]
    for number, seen in known.items():
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if a in seen and b in seen and seconds[id(seen[b])] > seconds[id(seen[a])]:
                    ta, tb = seconds[id(seen[a])], seconds[id(seen[b])]
                    legs[a, b, category(number)].append((ta, tb - ta)); legs[b, a, category(number)].append((tb, ta - tb))

    windows = {}

    def arrivals(number, station):
        """[(earliest, latest)] this runner can reach the station, one pair per checkpoint already seen; None = unknown."""
        if (number, station) not in windows:
            spans = []
            for other, row in known[number].items():
                samples, there = legs[other, station, category(number)], seconds[id(row)]
                close = [d for when, d in samples if abs(when - there) <= SAME_TIME]
                travel = close if len(close) >= ENOUGH else [d for _, d in samples]
                if len(travel) < ENOUGH:
                    spans = None
                    break
                low, high = np.quantile(travel, [.02, .98])
                spans.append((there + low - pad, there + high + pad))
            windows[number, station] = spans
        return windows[number, station]

    def possible(number, station, t):
        spans = arrivals(number, station)
        return spans is not None and all(low <= t <= high for low, high in spans)

    choices, wanted = [], defaultdict(list)
    for r in timed:
        if r["resolved_bib"] or r["identity_source"] == "cross_station_conflict" or vectors[id(r)] is None:
            continue
        scores = sorted(((max(float(vectors[id(row)] @ vectors[id(r)]) for row in seen.values()), number)
                         for number, seen in known.items()
                         if number not in taken[r["station"]] and possible(number, r["station"], seconds[id(r)])), reverse=True)
        if scores:
            choices.append((r, scores))
            for score, number in scores[:5]:
                wanted[r["station"], number].append((score, id(r)))
    filled = []
    for r, scores in choices:
        score, number = scores[0]
        rivals = sorted(wanted[r["station"], number], reverse=True)
        if (score < minimum or len(scores) > 1 and score - scores[1][0] < margin
                or rivals[0][1] != id(r) or len(rivals) > 1 and score - rivals[1][0] < margin):
            continue
        r["resolved_bib"], r["identity_source"] = number, "cross_station_appearance"
        r["linked_events"] = "|".join(row["event_id"] for row in known[number].values())
        filled.append(r)
    return filled
