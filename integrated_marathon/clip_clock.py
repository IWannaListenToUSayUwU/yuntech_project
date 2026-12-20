"""Camera-local wall time from the recording filename, independent of processing start."""
from datetime import datetime, timedelta
from pathlib import Path
import re


def recording_start(path, fallback=None):
    match = re.search(r"(?:^|_)([0-9]{8}_[0-9]{6})$", Path(path).stem)
    if match:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    return datetime.fromisoformat(fallback) if fallback else None


def at(start, seconds):
    if start is None or seconds in ("", None):
        return None
    return start + timedelta(seconds=float(f"{float(seconds):.2f}"))


def timestamp(start, seconds):
    value = at(start, seconds)
    return value.isoformat(timespec="milliseconds") if value else ""


def clock(start, seconds):
    value = at(start, seconds)
    return value.strftime("%H:%M:%S.%f")[:-4] if value else ""
