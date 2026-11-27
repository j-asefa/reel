"""Per-device observations shared by live alerts and saved-run reports."""
from __future__ import annotations

import math
import threading


def reading(line: str):
    if not line.startswith("gpu "):
        return None
    parts = line[4:].split(",")
    try:
        index, util = int(parts[0]), float(parts[1])
        if index < 0 or not math.isfinite(util) or not 0 <= util <= 100:
            return None
    except (ValueError, IndexError):
        return None
    return index, util


class GPUs:
    """Only consecutive fresh observations establish idle time. Gaps are unknown.

    Live callers use monotonic time; historical callers use recorded arrival times.
    One lock protects stream callbacks from the watch loop's snapshots.
    """
    def __init__(self, threshold=5.0, stale=30.0):
        self.threshold, self.stale = threshold, stale
        self.devices = {}
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            for d in self.devices.values():
                d.update(since=None, last=None, alerted=False)

    def feed(self, line, at):
        sample = reading(line)
        if sample is None:
            # An explicit unavailable value invalidates this device immediately.
            if line.startswith("gpu "):
                try:
                    index = int(line[4:].split(",")[0])
                except ValueError:
                    return
                with self.lock:
                    if index in self.devices:
                        self.devices[index].update(last=None, since=None, alerted=False)
            return
        index, util = sample
        with self.lock:
            d = self.devices.setdefault(index, dict(last=None, since=None, util=None,
                                                    idle=0.0, longest=0.0, alerted=False))
            gap = at - d["last"] if d["last"] is not None else None
            if gap is None or not 0 <= gap <= self.stale:
                d.update(since=None, alerted=False)
            elif d["util"] <= self.threshold:
                d["idle"] += gap
                if d["since"] is not None:
                    d["longest"] = max(d["longest"], at - d["since"])
            if util > self.threshold:
                d.update(since=None, alerted=False)
            elif d["since"] is None:
                d["since"] = at
            if d["since"] is not None:
                d["longest"] = max(d["longest"], at - d["since"])
            d.update(last=at, util=util)

    def snapshot(self, at, count=None, alert_seconds=None):
        with self.lock:
            rows, alerts = [], []
            # Expected devices absent from telemetry remain explicitly unknown.
            ids = set(self.devices) | set(range(count or 0))
            for index in sorted(ids):
                d = self.devices.get(index)
                fresh = d is not None and d["last"] is not None and 0 <= at - d["last"] <= self.stale
                duration = d["last"] - d["since"] if fresh and d["since"] is not None else None
                row = dict(index=index, utilization=d["util"] if fresh else None,
                           sample_age_seconds=at - d["last"] if fresh else None,
                           state="unknown" if not fresh else "idle" if duration is not None else "busy",
                           idle_seconds=duration, observed_idle_seconds=d["idle"] if d else 0,
                           longest_idle_seconds=d["longest"] if d else 0)
                rows.append(row)
                if alert_seconds and duration is not None and duration >= alert_seconds and not d["alerted"]:
                    d["alerted"] = True
                    alerts.append(dict(row))
            return rows, alerts


def historical(path, threshold=5.0, stale=30.0):
    from .summary import parse_time
    tracker = GPUs(threshold, stale)
    last = 0
    if path.exists():
        with path.open(errors="replace") as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                stamp, _, text = line.rstrip().partition(" ")
                if "== stream " in text:
                    tracker.reset()
                t = parse_time(stamp)
                if t:
                    last = t.timestamp()
                    tracker.feed(text, last)
    return tracker.snapshot(last)[0]
