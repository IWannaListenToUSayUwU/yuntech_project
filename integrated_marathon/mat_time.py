"""Move each crossing time from the drawn line to the place of the real timing mat.

When the line was not drawn exactly on the mat, a runner passes one a moment before the other. That gap is short for
fast runners and several seconds for walkers, so one fixed clock offset cannot remove it. Here the time comes from the
runner's own track: the moment the feet are `before_line` body heights in front of the line. Most stored tracks do not
reach back that far; then the runner's own speed near the line gives the missing part.

Per camera (off unless set):  "mat": {"before_line": 0.85, "usual_gap": 1.7, "shift": 0.0}
  before_line  distance from the mat to the line in body heights, along the running direction (negative: after the line)
  usual_gap    median seconds from the mat to the line, used when a track is too short to measure it
  shift        seconds added to every time of this camera, e.g. to keep an existing clock offset valid
"""
import numpy as np

EARLIEST, LATEST = 3.5, 2.5       # never move a time further than this, seconds
SLOWEST = .12                     # body heights per second; standing people would otherwise give endless corrections


def track(segment, line, direction):
    """(seconds, signed distance to the line in pixels, body height) of every kept observation, oldest first."""
    seen = {}
    for part in ("first", "last", "head", "tail", "nearby"):
        for observation in segment.get(part) or ():
            seen[observation[0]] = observation[2]
    if len(seen) < 6:
        return None
    seconds = np.array(sorted(seen))
    box = np.array([seen[t] for t in seconds], float)
    x = (box[:, 0] + box[:, 2]) / 2
    y = line[1] + (line[3] - line[1]) * (x - line[0]) / (line[2] - line[0])
    return seconds, (1 if direction == "down" else -1) * (box[:, 3] - y), np.maximum(20, box[:, 3] - box[:, 1])


def visible(path, around):
    """The part of the path to trust: without gaps, and from where the runner stopped being hidden.

    A runner behind others has a box that ends at the hips and jumps to the feet once visible. Read across that jump,
    the feet seem to reach the mat at that very moment, which is seconds late.
    """
    seconds, distance, height = path
    i = int(np.argmin(np.abs(seconds - around)))
    start, stop = i, i + 1
    while start and seconds[start] - seconds[start - 1] <= 1:
        start -= 1
    while stop < len(seconds) and seconds[stop] - seconds[stop - 1] <= 1:
        stop += 1
    seconds, distance, height = (v[start:stop] for v in path)
    clear = 0
    for i in range(1, len(seconds)):
        if seconds[i] > around + .3:
            break
        if height[i] > 1.25 * height[(seconds >= seconds[i] - .15) & (seconds <= seconds[i])].min():
            clear = i
    while clear and clear + 1 < len(seconds) and seconds[clear + 1] - seconds[clear] < .12 and height[clear + 1] > 1.02 * height[clear]:
        clear += 1
    return seconds[clear:], distance[clear:], height[clear:]


def mat_seconds(path, around, before_line):
    """Seconds at which the feet reach the mat, or None when the track is too short or not moving forward."""
    seconds, distance, height = path
    near = np.abs(seconds - around) <= 1
    if near.sum() < 5:
        return None
    body = distance / np.median(height[near])
    width = max(3, int(.2 / max(1e-3, np.median(np.diff(seconds))))) | 1
    smooth = np.convolve(np.pad(body, width // 2, mode="edge"), np.ones(width) / width, "valid") if len(body) >= width else body
    found = None
    for i in range(1, len(seconds)):
        if seconds[i] - seconds[i - 1] <= 1 and smooth[i - 1] < -before_line <= smooth[i]:
            t = seconds[i - 1] + (seconds[i] - seconds[i - 1]) * (-before_line - smooth[i - 1]) / (smooth[i] - smooth[i - 1])
            if found is None or abs(t - around) < abs(found - around):
                found = t
    if found is None or not -EARLIEST <= found - around <= LATEST:
        # The track does not reach the mat: continue with the speed measured near the line.
        if seconds[near][-1] - seconds[near][0] < .35:
            return None
        speed = np.polyfit(seconds[near], body[near], 1)[0]
        if speed <= 0:
            return None
        i = np.argmin(np.abs(seconds - around))
        found = seconds[i] - (smooth[i] + before_line) / max(SLOWEST, speed)
    return float(min(around + LATEST, max(around - EARLIEST, found)))


def correct(rows, at):
    """rows: events of one station that carry a time. Returns how many were moved."""
    moved = 0
    for row in rows:
        mat, recovery = row.get("mat"), row.get("recovery") or {}
        if not mat or not row.get("first_mat_time_sec") or not recovery.get("line"):
            continue
        path = track(row["segment"], recovery["line"], recovery["direction"])
        around = float(row["first_mat_time_sec"])
        seconds = None
        if path and "before_line" in mat:
            path = visible(path, around)
            seconds = mat_seconds(path, max(around, path[0][0]), mat["before_line"])
            if seconds is not None:
                seconds = min(around + LATEST, max(around - EARLIEST, seconds))
        row["line_time_sec"] = row["first_mat_time_sec"]
        # Without a usable track the camera's usual gap is still better than none.
        seconds = (around - mat.get("usual_gap", 0) if seconds is None else seconds) + mat.get("shift", 0)
        row["first_mat_time_sec"], row["time"] = f"{seconds:.2f}", at(row.get("recording"), seconds)
        moved += 1
    return moved
