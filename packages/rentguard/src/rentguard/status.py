"""Local fleet visibility. Never dispatches termination; its only provider call is the read-only
refresh of an ended watch's last state."""
from __future__ import annotations

import json
import math
import os
import socket
import time
from pathlib import Path

from . import summary


def write(out: Path, row: dict):
    temp = out / "status.tmp"
    with temp.open("w") as f:
        json.dump(row, f, allow_nan=False)
        f.write("\n")
    os.replace(temp, out / "status.json")


def process_token(pid):
    """Linux process birth identity; PID alone can be reused after a crash."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def process_ended(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] in ("Z", "X")
    except (OSError, IndexError):
        return False


def watcher(row):
    if row.get("phase") == "ended":
        return "stopped"
    if row.get("watcher_host") != socket.gethostname():
        return "unknown (other host or legacy watch)"
    pid = row.get("watcher_pid")
    if type(pid) is not int or pid <= 0:
        return "unknown (no process identity)"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "stopped"
    except PermissionError:
        return "unknown (process inaccessible)"
    except (ValueError, OverflowError):
        return "unknown (invalid process identity)"
    if process_ended(pid):
        return "stopped"
    if row.get("watcher_token") is not None and process_token(pid) != row["watcher_token"]:
        return "stopped"
    return "running"


def directories(paths):
    found = set()
    for path in paths:
        path = Path(path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"not a directory: {path}")
        if (path / "events.jsonl").exists() or (path / "status.json").exists():
            found.add(path)
        else:
            found.update(f.parent for f in path.glob("**/events.jsonl"))
            found.update(f.parent for f in path.glob("**/status.json"))
    return sorted(found)


def validate(row):
    """A damaged or newer snapshot must not hide the rest of the fleet."""
    if not isinstance(row, dict) or row.get("schema") != "rentguard.status/v1":
        raise ValueError("unsupported status snapshot")
    for key in ("provider", "rental_id", "provider_state", "phase"):
        if not isinstance(row.get(key), str):
            raise ValueError(f"invalid status field: {key}")
    def number(obj, key, nullable=False):
        if key not in obj:
            raise ValueError(f"missing status field: {key}")
        value = obj.get(key)
        if nullable and value is None:
            return
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid status number: {key}")
    for key in ("updated_at", "stale_after_seconds", "gpu_stale_seconds"):
        number(row, key)
    for key in ("estimated_usd", "rate_usd_per_hour", "idle_alert_seconds", "last_job_output_at"):
        number(row, key, nullable=True)
    for key in ("provider_observed_at", "guard_checked_at", "guard_stale_seconds"):
        if key in row:
            number(row, key, nullable=True)
    count = row.get("gpu_count")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("invalid GPU count")
    for key in ("provider_error", "termination_result", "outcome", "note"):
        if row.get(key) is not None and not isinstance(row[key], str):
            raise ValueError(f"invalid status field: {key}")
    stopped = row.get("streams_stopped", [])
    if not isinstance(stopped, list) or not all(isinstance(x, str) for x in stopped):
        raise ValueError("invalid stopped-stream list")
    if not isinstance(row.get("gpus"), list):
        raise ValueError("invalid GPU list")
    for g in row["gpus"]:
        if not isinstance(g, dict) or g.get("state") not in ("unknown", "idle", "busy"):
            raise ValueError("invalid GPU observation")
        number(g, "index")
        for key in ("utilization", "idle_seconds", "sample_age_seconds"):
            number(g, key, nullable=True)


def fleet(paths, at=None):
    at = time.time() if at is None else at
    rows = []
    for path in directories(paths):
        try:
            if (path / "status.json").exists():
                row = json.loads((path / "status.json").read_text())
                validate(row)
                age = at - row["updated_at"]
                row["watcher"] = watcher(row)
                row["observation_age_seconds"] = max(0, age)
                stale = age < 0 or age > row["stale_after_seconds"] or row["watcher"] != "running"
                for g in row["gpus"]:
                    sample_age = g.get("sample_age_seconds")
                    if (stale or row["phase"] == "ended" or sample_age is None
                            or sample_age + max(0, age) > row["gpu_stale_seconds"]):
                        g.update(state="unknown", utilization=None, idle_seconds=None)
                if row["watcher"] == "running" and stale:
                    row["watcher"] = "running, observations stale"
                checked = row.get("guard_checked_at")
                guard_stale = row.get("guard_stale_seconds")
                if (row["watcher"] == "running" and row["phase"] == "watching"
                        and checked is not None and guard_stale is not None
                        and (at < checked or at - checked > guard_stale)):
                    row["watcher"] = "running, protection checks stale"
            else:
                # Old watches remain readable. Their history cannot establish live health.
                rec = summary.build(path)
                row = dict(provider=rec["provider"], rental_id=rec["rental_id"], name=rec["name"],
                           gpu_count=rec["gpu_count"], phase=rec["outcome"], watcher="unknown (legacy watch)",
                           provider_state="unknown", estimated_usd=rec["usd"]["total"],
                           rate_usd_per_hour=rec["rate_usd_per_hour"], gpus=[],
                           last_job_output_at=None, idle_alert_seconds=None,
                           note="legacy watch: no live snapshot; use report for recorded GPU idle time")
            row["directory"] = str(path)
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            rows.append(dict(directory=str(path), error=str(exc)))
    return rows


TERMINAL = ("terminated", "preempted")


def refresh(rows, make_provider, at=None):
    """Re-read the provider state of ended watches whose last recorded state was not terminal.

    A watch ends while Lambda still says "terminating"; nobody updates the snapshot
    afterwards. This is a read-only provider GET; nothing is dispatched. The result is
    saved back into the snapshot so later calls do not ask again.
    """
    at = time.time() if at is None else at
    for r in rows:
        if "error" in r or r.get("phase") != "ended" or str(r["provider_state"]).lower() in TERMINAL:
            continue
        try:
            current = make_provider(r["provider"]).state(r["rental_id"])
        except Exception as exc:  # token missing, network down, unknown provider: keep the old reading
            r["provider_refresh_error"] = f"{type(exc).__name__}: {exc}"
            continue
        if current.rental_id != r["rental_id"]:
            continue
        r["provider_state"] = "terminated" if current.terminated_at else current.state
        r["provider_observed_at"] = at
        try:
            path = Path(r["directory"]) / "status.json"
            saved = json.loads(path.read_text())
            if saved.get("phase") == "ended":
                saved.update(provider_state=r["provider_state"], provider_observed_at=at)
                write(path.parent, saved)
        except (OSError, ValueError):
            pass


def duration(seconds):
    return "unknown" if seconds is None else f"{max(0, seconds) / 60:.1f}m"


def render(rows, at=None):
    at = time.time() if at is None else at
    if not rows:
        return "No watched rentals found. Pass watch directories or a parent directory."
    lines = []
    for r in rows:
        if "error" in r:
            lines.append(f"{r['directory']}: unreadable: {r['error']}")
            continue
        cost = r.get("estimated_usd")
        cost = "unknown" if cost is None else f"${cost:.2f}"
        lines.append(f"{r['provider']} {r['rental_id']} ({r.get('name') or '-'}) | watcher {r['watcher']} | "
                     f"{r['phase']} | last provider state {r['provider_state']} | estimated spend {cost}")
        if r.get("provider_refresh_error"):
            lines.append("  Provider state not refreshed: " + r["provider_refresh_error"])
        if r.get("provider_error"):
            lines.append("  Provider read/confirmation error: " + r["provider_error"])
        observed = r.get("provider_observed_at")
        checked = r.get("guard_checked_at")
        lines.append(f"  Last provider observation: {duration(at - observed) if observed is not None else 'unknown'}; "
                     f"last safety check: {duration(at - checked) if checked is not None else 'unknown'} ago")
        eff = r.get("effective_limits")
        if isinstance(eff, dict):
            parts = []
            if eff.get("max_seconds") is not None:
                parts.append(f"{eff['max_seconds'] / 60:g}m")
            if eff.get("budget_usd") is not None:
                parts.append(f"${eff['budget_usd']:g}")
            if eff.get("hang_seconds") is not None:
                parts.append(f"hang {eff['hang_seconds'] / 60:g}m")
            if parts:
                ext_list = r.get("extensions") if isinstance(r.get("extensions"), list) else []
                ext_n = r.get("extension_count") if isinstance(r.get("extension_count"), int) else len(ext_list)
                ext_note = ""
                if ext_n:
                    reasons = [str(e.get("reason") or "").strip() for e in ext_list if isinstance(e, dict) and e.get("reason")]
                    ext_note = f" | extended {ext_n}x" + (f" ({'; '.join(reasons)})" if reasons else "")
                lines.append(f"  Effective limits: {' / '.join(parts)}{ext_note}")
        if r.get("termination_result"):
            lines.append("  Shutdown: " + r["termination_result"])
        if r.get("outcome"):
            lines.append("  Watch outcome: " + r["outcome"])
        if r.get("streams_stopped"):
            lines.append("  WARNING: log stream(s) stopped for good after the restart limit: "
                         + ", ".join(r["streams_stopped"]) + "; their evidence is incomplete "
                         "(a GPU reading of 'unknown' can mean this). Check the SSH key.")
        count = r.get("gpu_count")
        rate = r.get("rate_usd_per_hour")
        threshold = r.get("idle_alert_seconds")
        for g in r["gpus"]:
            seconds = g["idle_seconds"]
            alert = " ALERT" if threshold and seconds is not None and seconds >= threshold else ""
            util = "unknown" if g["utilization"] is None else f"{g['utilization']:g}%"
            share = rate * seconds / 3600 / count if rate is not None and count and seconds is not None else None
            money = f"; attributed idle cost ~${share:.2f}" if share is not None else ""
            lines.append(f"  GPU {g['index']}: {g['state']} {util}; idle {duration(seconds)}{money}{alert}")
        t = r.get("last_job_output_at")
        lines.append(f"  Last job-log output: {duration(at - t)} ago" if t is not None
                     else "  Last job-log output: unknown (use --follow on the watcher)")
        if r.get("note"):
            lines.append("  " + r["note"])
        lines.append("  " + r["directory"])
    lines.append("Costs are estimates. Per-GPU cost divides the rental rate equally; idle does not prove a job finished.")
    return "\n".join(lines)
