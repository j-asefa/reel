"""Durable watch identity and clocks. No provider tokens or SSH keys are stored."""
from __future__ import annotations

import fcntl
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .providers import ProviderError

_append_lock = threading.Lock()


def _repair_tail(f):
    """Discard only an incomplete final record, including after a short write."""
    end = f.seek(0, os.SEEK_END)
    if not end:
        return
    f.seek(end - 1)
    if f.read(1) == b"\n":
        return
    offset = end
    while offset:
        start = max(0, offset - 65536)
        f.seek(start)
        block = f.read(offset - start)
        newline = block.rfind(b"\n")
        if newline >= 0:
            f.truncate(start + newline + 1)
            os.fsync(f.fileno())
            return
        offset = start
    f.truncate(0)
    os.fsync(f.fileno())


def read_rows(path: Path) -> list[dict]:
    """A killed writer may leave one incomplete final line, never a corrupt middle."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        if not line.endswith("\n") and i == len(lines) - 1:
            break
        if line.strip():
            rows.append(json.loads(line))
    return rows


@contextmanager
def locked(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProviderError(f"another watcher owns {out}") from exc
        # Repair only a torn final append; complete history is never removed.
        for name in ("events.jsonl", "probes.jsonl"):
            path = out / name
            if path.exists():
                with _append_lock, path.open("rb+", buffering=0) as f:
                    _repair_tail(f)
        yield


def append(path: Path, row: dict) -> None:
    data = (json.dumps(row, allow_nan=False) + "\n").encode()
    # The heartbeat and guard share this journal. A failed optional append must
    # not combine with the next safety record into a corrupt complete line.
    with _append_lock, path.open("ab+", buffering=0) as f:
        _repair_tail(f)
        start = f.seek(0, os.SEEK_END)
        try:
            if f.write(data) != len(data):
                raise OSError("short event append")
            os.fsync(f.fileno())
        except OSError:
            f.truncate(start)
            os.fsync(f.fileno())
            raise


def save_json(path: Path, data: dict) -> None:
    """Replace a checkpoint only after its contents and directory are synced."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


class State:
    def __init__(self, out: Path, identity: dict, policy: dict):
        self.path = out / "watch.json"
        self.resumed = self.path.exists()
        if self.resumed:
            try:
                self.data = json.loads(self.path.read_text())
                d = self.data
                if d["version"] != 1 or d["identity"] != identity:
                    raise ValueError("watch directory belongs to a different rental/provider or state version")
                saved_policy = dict(d["policy"])
                for opt_key in ("hang_seconds", "active_boot_grace"):
                    saved_policy.setdefault(opt_key, None)
                # Resolve a previously unknown price without moving any clock or limit.
                if d.get("rate") is None and saved_policy.get("rate_usd_per_hour") is None:
                    saved_policy["rate_usd_per_hour"] = policy["rate_usd_per_hour"]
                initial_policy = None
                if isinstance(d.get("initial_policy"), dict):
                    initial_policy = dict(d["initial_policy"])
                    for opt_key in ("hang_seconds", "active_boot_grace"):
                        initial_policy.setdefault(opt_key, None)
                    if d.get("rate") is None and initial_policy.get("rate_usd_per_hour") is None:
                        initial_policy["rate_usd_per_hour"] = policy["rate_usd_per_hour"]
                if saved_policy != policy and not (d.get("extensions") and initial_policy == policy):
                    raise ValueError("resume with the same safety options; refusing to reset or change saved limits")
                d["policy"] = saved_policy
                d.setdefault("extensions", [])
                d.setdefault("last_control_id", None)
                for key in ("started", "elapsed", "saved_wall", "saved_mono", "billed_from"):
                    if not isinstance(d[key], (int, float)) or not math.isfinite(d[key]):
                        raise ValueError(f"invalid saved {key}")
                if d["elapsed"] < 0:
                    raise ValueError("invalid saved elapsed time")
                for key in ("seen_ok", "requested", "finished"):
                    if type(d[key]) is not bool:
                        raise ValueError(f"invalid saved {key}")
                if d["pending"] not in (None, "unreachable", "boot_ssh_unreachable", "deadline", "budget", "idle", "hang", "external"):
                    raise ValueError("invalid saved termination reason")
                if d["rate"] is not None and (not isinstance(d["rate"], (int, float))
                                              or not math.isfinite(d["rate"]) or d["rate"] < 0):
                    raise ValueError("invalid saved hourly rate")
                if d["rental"] is not None and (not isinstance(d["rental"], dict)
                                               or d["rental"].get("rental_id") != identity["rental"]):
                    raise ValueError("invalid saved rental")
            except (ValueError, KeyError, TypeError) as exc:
                raise ProviderError(f"cannot resume {self.path}: {exc}; saved state was not reset") from exc
        else:
            stamp = time.time()
            self.data = dict(version=1, identity=identity, policy=policy, started=stamp,
                             elapsed=0.0, saved_wall=stamp, saved_mono=time.monotonic(), boot_id=boot_id(),
                             billed_from=stamp, seen_ok=False, pending=None, requested=False,
                             finished=False, rate=None, rental=None, extensions=[], last_control_id=None)
            # Released versions wrote events but no checkpoint. Keep their original clock.
            events = read_rows(out / "events.jsonl")
            start = next((e for e in events if e.get("event") == "started"), None)
            if start:
                from .summary import parse_time
                rental = start.get("rental", {})
                if start.get("provider") != identity["provider"] or rental.get("rental_id") != identity["rental"]:
                    raise ProviderError("existing events belong to a different rental/provider")
                for name in ("budget_usd", "rate_usd_per_hour", "idle_seconds", "idle_util", "grace", "terminate", "interval"):
                    if name in start and start[name] != policy[name]:
                        # A discovered hourly price is metadata, not a CLI override.
                        if name != "rate_usd_per_hour" or policy[name] is not None:
                            raise ProviderError(f"resume existing events with the same {name}")
                began = parse_time(start.get("at"))
                if began is None:
                    raise ProviderError("existing events have no valid watch start; refusing to reset limits")
                billed = parse_time(rental.get("started_at")) or began
                last_term = next((e for e in reversed(events) if e.get("event") == "terminate"), None)
                self.data.update(started=began.timestamp(), elapsed=max(0, stamp - began.timestamp()),
                                 billed_from=min(billed.timestamp(), began.timestamp()), rental=rental,
                                 rate=start.get("rate_usd_per_hour"),
                                 seen_ok=any(e.get("event") == "first_greeting" for e in events),
                                 pending="external" if last_term else None, requested=bool(last_term))
                self.resumed = True
            elif events or (out / "probes.jsonl").exists():
                raise ProviderError("existing logs have no watch start; refusing to reset limits")
            self.save()

    def elapsed(self) -> float:
        d = self.data
        elapsed = max(d["elapsed"], time.time() - d["started"])
        if d.get("boot_id") is not None and d["boot_id"] == boot_id():
            elapsed = max(elapsed, d["elapsed"] + time.monotonic() - d["saved_mono"])
        else:
            elapsed = max(elapsed, d["elapsed"] + max(0, time.time() - d["saved_wall"]))
        return elapsed

    def save(self) -> None:
        d = self.data
        d.update(elapsed=self.elapsed(), saved_wall=time.time(), saved_mono=time.monotonic(), boot_id=boot_id())
        save_json(self.path, d)
