"""Turn a watch directory into an incident record and a credit request.

Every statement in the report is an observation with a time. The report names
kernel-log patterns it recognises but does not claim a root cause.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .streams import tail
from .state import read_rows

# (label, pattern). Labels describe what the log line says, not why it happened.
SIGNATURES = [
    ("disk write errors on the VM's virtual disk", re.compile(r"I/O error, dev [a-z]+\d*, sector \d+ op 0x1:\(WRITE\)")),
    ("disk read errors on the VM's virtual disk", re.compile(r"I/O error, dev [a-z]+\d*, sector \d+ op 0x0:\(READ\)")),
    ("filesystem remounted read-only", re.compile(r"Remounting filesystem read-only")),
    ("filesystem journal aborted", re.compile(r"Aborting journal on device")),
    ("NVIDIA Xid error", re.compile(r"NVRM: Xid")),
    ("GPU fell off the bus", re.compile(r"fallen off the bus", re.I)),
    ("out-of-memory kill", re.compile(r"Out of memory: Killed process|oom-kill", re.I)),
    ("kernel panic", re.compile(r"Kernel panic", re.I)),
    ("CPU soft lockup or hung task", re.compile(r"soft lockup|blocked for more than \d+ seconds")),
]


def find_signatures(kernel_lines: list[str]) -> list[dict]:
    found = []
    for label, pattern in SIGNATURES:
        hits = [line for line in kernel_lines if pattern.search(line)]
        if hits:
            found.append({"label": label, "count": len(hits), "first": hits[0]})
    return found


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _money(cents_per_hour: int | None, seconds: float | None) -> float | None:
    if cents_per_hour is None or seconds is None or seconds < 0:
        return None
    return round(cents_per_hour / 100 * seconds / 3600, 2)


def build(out: Path) -> dict:
    """Read probes.jsonl, events.jsonl and the stream logs in ``out`` and return the record."""
    probes = read_rows(out / "probes.jsonl")
    events_path = out / "events.jsonl"
    events = read_rows(events_path)
    start_event = next((e for e in events if e.get("event") == "started"), {})
    rental = dict(start_event.get("rental", {}))
    for event in events:
        if event.get("event") == "rental_observed":
            rental.update({k: v for k, v in event["rental"].items() if v is not None})

    last_ok = next((p for p in reversed(probes) if p["probe"]["kind"] == "ok"), None)
    # the outage is the trailing run of failed probes
    trailing = []
    for p in reversed(probes):
        if p["probe"]["kind"] == "ok":
            break
        trailing.append(p)
    trailing.reverse()
    first_fail = trailing[0] if trailing else None
    terminate = next((e for e in reversed(events) if e.get("event") == "terminate"), None)
    ended = next((e for e in reversed(events) if e.get("event") == "ended"), None)

    end_time = _parse((ended or terminate or {}).get("at")) or _parse(probes[-1]["at"] if probes else None)
    # Some providers report no start time; then the total is counted from when the watch began.
    started = _parse(rental.get("started_at")) or _parse(start_event.get("at"))
    rate = rental.get("cost_per_hour_cents")
    # Unreachable time is counted from the last good probe: the failure happened somewhere
    # between that probe and the first failed one, so this is the upper bound.
    lost_from = _parse(last_ok["at"]) if last_ok and first_fail else None
    lost_seconds = (end_time - lost_from).total_seconds() if end_time and lost_from else None
    total_seconds = (end_time - started).total_seconds() if end_time and started else None

    kernel_all = tail(out / "kernel.log", 100000)
    record = {
        "schema": "rentguard.incident/v1",
        "provider": start_event.get("provider"),
        "rental": rental,
        "watch_started": start_event.get("at"),
        "total_counted_from": "provider start time" if rental.get("started_at") else "watch start",
        "outcome": (ended or {}).get("outcome", "unknown"),
        "probes": len(probes),
        "last_ok_probe": last_ok["at"] if last_ok else None,
        "first_failed_probe": first_fail["at"] if first_fail else None,
        "failure_kinds": sorted({p["probe"]["kind"] for p in trailing}),
        "failure_detail": first_fail["probe"]["detail"] if first_fail else None,
        "provider_states_during_outage": sorted({str(p.get("provider_state")) for p in trailing}),
        "terminate": terminate,
        "ended_at": end_time.strftime("%Y-%m-%dT%H:%M:%SZ") if end_time else None,
        "seconds_total": round(total_seconds) if total_seconds is not None else None,
        "seconds_unreachable_upper_bound": round(lost_seconds) if lost_seconds is not None else None,
        "billed_total_usd": _money(rate, total_seconds),
        "billed_unreachable_usd_upper_bound": _money(rate, lost_seconds),
        "kernel_signatures": find_signatures(kernel_all),
        "kernel_tail": tail(out / "kernel.log", 15),
        "gpu_tail": tail(out / "gpu.log", 12),
    }
    return record


def render(rec: dict) -> str:
    r = rec["rental"]
    rate = r.get("cost_per_hour_cents")
    lines = [
        f"# Rental {r.get('rental_id')} " + ("became unreachable" if rec["last_ok_probe"] else "never became reachable"),
        "",
        "Recorded by rentguard. Times are UTC. Each line is an observation from this machine.",
        "",
        "## Rental",
        "",
        f"- Provider: {rec.get('provider')}",
        f"- Rental ID: {r.get('rental_id')}" + (f" (instance name {r['name']})" if r.get("name") else ""),
        f"- Type and region: {r.get('gpu_type')} x{r.get('gpu_count')}, {r.get('region')}",
        f"- SSH endpoint: {r.get('host')}:{r.get('port')}",
        f"- Started: {r.get('started_at') or 'not reported by the provider'} (watch began {rec.get('watch_started')})",
        f"- Rate: {'$%.2f/h' % (rate / 100) if rate is not None else 'unknown'}",
        "",
        "## What was observed",
        "",
        f"- Last probe that received an SSH greeting: {rec['last_ok_probe']}",
        f"- First failed probe: {rec['first_failed_probe']} ({rec['failure_detail']})",
        f"- Failure kinds seen until the end: {', '.join(rec['failure_kinds']) or 'none'}",
        f"- Provider API state during the outage: {', '.join(rec['provider_states_during_outage']) or 'not recorded'}",
    ]
    t = rec.get("terminate")
    if t:
        lines.append(f"- Termination check at {t['at']}: {t['result']}"
                     + (f" ({t['detail']})" if t.get("detail") else "")
                     + (f" (provider state afterwards: {t['state_after']})" if t.get("state_after") else ""))
    lines += ["", "## Kernel log"]
    if rec["kernel_signatures"]:
        lines += ["", "Recognised patterns (what the lines say, not a diagnosis):", ""]
        lines += [f"- {s['label']}: {s['count']} line(s), first `{s['first']}`" for s in rec["kernel_signatures"]]
    if rec["kernel_tail"]:
        lines += ["", "Last lines received before the stream ended:", "", "```", *rec["kernel_tail"], "```"]
    else:
        lines += ["", "No kernel lines were captured."]
    if rec["gpu_tail"]:
        lines += ["", "## Last system and GPU readings", "", "```", *rec["gpu_tail"], "```"]
    lines += ["", "## Money", ""]
    if rec["billed_total_usd"] is not None:
        lines.append(f"- Whole rental, counted from the {rec.get('total_counted_from', 'provider start time')}: "
                     f"{rec['seconds_total']} s, about ${rec['billed_total_usd']:.2f}")
    if rec["billed_unreachable_usd_upper_bound"] is not None:
        lines.append(f"- From the last good probe to the end: {rec['seconds_unreachable_upper_bound']} s, "
                     f"about ${rec['billed_unreachable_usd_upper_bound']:.2f}")
    lines.append("- These are computed from times and the hourly rate; the provider's invoice is authoritative.")
    return "\n".join(lines) + "\n"


def write(out: Path) -> dict:
    rec = build(out)
    (out / "incident.json").write_text(json.dumps(rec, indent=2) + "\n")
    (out / "incident.md").write_text(render(rec))
    return rec
