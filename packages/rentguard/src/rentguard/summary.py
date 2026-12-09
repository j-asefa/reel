"""A summary for every watched rental: where the billed time and money went.

Billed time is split into boot (before the first SSH greeting), unreachable
(after it), and the rest, of which some was spent with every GPU idle. All
figures come from this machine's own probes and the streamed GPU readings, and
money is time multiplied by the hourly rate; the provider's invoice is
authoritative.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .incident import SIGNATURES
from .state import read_rows
from .telemetry import historical

MAX_SAMPLE_GAP = 30.0     # seconds one GPU reading may stand for
NEAR_FULL = 0.97          # a GPU whose memory reached this share of the card is reported as full

# Lines in a job's own log that say why it stopped. Labels describe the line, not the cause.
JOB_SIGNATURES = [
    ("GPU out of memory in the job", re.compile(r"CUDA out of memory|OutOfMemoryError|CUDA error: out of memory")),
    ("Python traceback in the job", re.compile(r"Traceback \(most recent call last\)")),
    ("process killed", re.compile(r"(^|\s)Killed(\s|$)")),
    ("disk full", re.compile(r"No space left on device")),
    ("CUDA error in the job", re.compile(r"RuntimeError: CUDA error(?!: out of memory)")),
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def gpu_util(line: str) -> float | None:
    """Utilisation (%) from a ``gpu <index>, <util>, ...`` reading, else None."""
    if not line.startswith("gpu "):
        return None
    parts = [x.strip() for x in line[4:].split(",")]
    try:
        int(parts[0])
        return float(parts[1])
    except (IndexError, ValueError):
        return None


def gpu_memory(line: str) -> tuple[str, float, float | None] | None:
    """(index, used MiB, total MiB or None) from a GPU reading. Older logs carry no total."""
    if gpu_util(line) is None:
        return None
    parts = [x.strip() for x in line[4:].split(",")]
    try:
        used = float(parts[2])
    except (IndexError, ValueError):
        return None
    try:
        total = float(parts[7])
    except (IndexError, ValueError):
        total = None
    return parts[0], used, total


def _rows(path: Path) -> list[tuple[int, str, str]]:
    """(line number, arrival time, text) for each recorded line, without rentguard's own markers."""
    if not path.exists():
        return []
    rows = []
    for n, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        stamp, _, text = raw.partition(" ")
        if "== stream ended" not in text and "== stream restarted" not in text:
            rows.append((n, stamp, text))
    return rows


def _matches(rows, signatures, source: str) -> list[dict]:
    found = []
    for label, pattern in signatures:
        hits = [(n, stamp, text) for n, stamp, text in rows if pattern.search(text)]
        if hits:
            n, stamp, text = hits[0]
            found.append({"label": label, "count": len(hits), "first": text, "at": stamp, "source": f"{source}:{n}"})
    return found


def _jsonl(path: Path) -> list[dict]:
    return read_rows(path)


def _gpu_samples(rows) -> list[tuple[datetime, float]]:
    """(time, highest utilisation across GPUs) for each reading that included GPU lines."""
    samples: list[tuple[datetime, float]] = []
    when, peak = None, None
    for _, stamp, text in rows:
        if text.startswith("sys "):
            if when and peak is not None:
                samples.append((when, peak))
            when, peak = parse_time(stamp), None
        else:
            util = gpu_util(text)
            if util is not None:
                peak = util if peak is None else max(peak, util)
                when = when or parse_time(stamp)
    if when and peak is not None:
        samples.append((when, peak))
    return samples


def _gpu_peaks(rows) -> list[dict]:
    """Per GPU: the highest memory use seen, when, and the card's size when the log has it."""
    peaks: dict[str, dict] = {}
    for n, stamp, text in rows:
        m = gpu_memory(text)
        if not m:
            continue
        index, used, total = m
        cur = peaks.setdefault(index, {"gpu": index, "peak_mib": -1.0, "total_mib": None})
        if total:
            cur["total_mib"] = total
        if used > cur["peak_mib"]:
            cur.update(peak_mib=used, at=stamp, source=f"gpu.log:{n}")
    out = sorted(peaks.values(), key=lambda p: (len(p["gpu"]), p["gpu"]))
    for p in out:
        p["share"] = round(p["peak_mib"] / p["total_mib"], 3) if p["total_mib"] else None
    return out


HEALTH_REASONS = (("thermal", "throttled for heat (software)"), ("hw_thermal", "throttled for heat (hardware)"),
                  ("power_cap", "held at its power cap"), ("power_brake", "power-braked by the hardware"))
HIGH_FAN = 95.0  # percent


def gpu_health(line: str) -> dict | None:
    """One ``gpuh`` reading: corrected ECC, SM clock, max SM clock, fan and throttle reasons."""
    if not line.startswith("gpuh "):
        return None
    parts = [x.strip() for x in line[5:].split(",")]
    if len(parts) < 9:
        return None
    try:
        index = int(parts[0])
    except ValueError:
        return None

    def num(x):
        try:
            v = float(x)
        except ValueError:
            return None
        return v if math.isfinite(v) and v >= 0 else None

    def flag(x):
        return True if x == "Active" else False if x == "Not Active" else None

    return {"index": index, "ecc_corrected": num(parts[1]), "sm_mhz": num(parts[2]), "max_sm_mhz": num(parts[3]),
            "fan": num(parts[4]), **{name: flag(parts[5 + i]) for i, (name, _) in enumerate(HEALTH_REASONS)}}


def _gpu_health(rows, stale: float = 30.0) -> list[dict]:
    """Per GPU: time under each throttle reason, corrected-ECC growth, lowest clock and peak fan.

    Throttle time counts only between consecutive readings no more than ``stale`` seconds apart,
    so a gap in the log is never counted as throttling.
    """
    devices: dict[int, dict] = {}
    for n, stamp, text in rows:
        h = gpu_health(text)
        t = parse_time(stamp)
        if h is None or t is None:
            continue
        d = devices.setdefault(h["index"], {"gpu": h["index"], "last": None, "prev": None,
                                            **{r: {"seconds": 0.0, "first": None, "source": None, "min_sm_mhz": None}
                                               for r, _ in HEALTH_REASONS},
                                            "ecc_first": None, "ecc_last": None, "ecc_rise": None,
                                            "min_sm_mhz": None, "max_sm_mhz": None, "peak_fan": None,
                                            "fan_at": None, "fan_source": None})
        gap = (t - d["last"]).total_seconds() if d["last"] else None
        for r, _ in HEALTH_REASONS:
            if h[r]:
                cur = d[r]
                if cur["first"] is None:
                    cur.update(first=stamp, source=f"gpu.log:{n}")
                if h["sm_mhz"] is not None:
                    cur["min_sm_mhz"] = h["sm_mhz"] if cur["min_sm_mhz"] is None else min(cur["min_sm_mhz"],
                                                                                         h["sm_mhz"])
                if gap is not None and 0 <= gap <= stale and d["prev"] and d["prev"][r]:
                    cur["seconds"] += gap
        ecc = h["ecc_corrected"]
        if ecc is not None:
            if d["ecc_first"] is None:
                d["ecc_first"] = ecc
            elif d["ecc_rise"] is None and d["ecc_last"] is not None and ecc > d["ecc_last"]:
                d["ecc_rise"] = {"at": stamp, "source": f"gpu.log:{n}", "from": d["ecc_last"], "to": ecc}
            d["ecc_last"] = ecc
        if h["sm_mhz"] is not None:
            d["min_sm_mhz"] = h["sm_mhz"] if d["min_sm_mhz"] is None else min(d["min_sm_mhz"], h["sm_mhz"])
        if h["max_sm_mhz"]:
            d["max_sm_mhz"] = h["max_sm_mhz"]
        if h["fan"] is not None and (d["peak_fan"] is None or h["fan"] > d["peak_fan"]):
            d.update(peak_fan=h["fan"], fan_at=stamp, fan_source=f"gpu.log:{n}")
        d["last"], d["prev"] = t, h
    out = []
    for index in sorted(devices):
        d = devices[index]
        d.pop("last"), d.pop("prev")
        for r, _ in HEALTH_REASONS:
            d[r]["seconds"] = round(d[r]["seconds"], 1)
        out.append(d)
    return out


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f} GB"


def _findings(first, probes, terminate, ended, faults, job_faults, peaks, health=()) -> list[dict]:
    """Dated observations in time order, each citing where it was read. No conclusions."""
    out = []

    def add(at, what, source):
        if at:
            out.append({"at": at, "what": what, "source": source})

    if first:
        add(first["at"], "first SSH greeting; the machine was usable from here", "events.jsonl")
    trailing = []
    for i in range(len(probes) - 1, -1, -1):
        if probes[i]["probe"]["kind"] == "ok":
            break
        trailing.append(i)
    if trailing and first and (ended or {}).get("outcome") != "rental_ended":
        i = trailing[-1]
        if i > 0:
            add(probes[i - 1]["at"], "last probe that received an SSH greeting", f"probes.jsonl:{i}")
        states = sorted({str(probes[j].get("provider_state")) for j in trailing})
        add(probes[i]["at"], f"first failed probe ({probes[i]['probe']['detail']}); no greeting from here on, "
            f"while the provider's API said: {', '.join(states)}", f"probes.jsonl:{i + 1}")
    for f in faults:
        add(f["at"], f"kernel log: {f['label']} ({f['count']} line(s)), first: {f['first'][:200]}", f["source"])
    for f in job_faults:
        add(f["at"], f"job log: {f['label']} ({f['count']} line(s)), first: {f['first'][:200]}", f["source"])
    for p in peaks:
        if p["total_mib"]:
            full = "; the card was full" if p["share"] >= NEAR_FULL else ""
            add(p.get("at"), f"GPU {p['gpu']} memory peaked at {_gb(p['peak_mib'])} of {_gb(p['total_mib'])} "
                f"({p['share']:.0%}){full}", p.get("source"))
        else:
            add(p.get("at"), f"GPU {p['gpu']} memory peaked at {_gb(p['peak_mib'])} (card size not recorded)", p.get("source"))
    for g in health:
        for r, words in HEALTH_REASONS:
            cur = g[r]
            if cur["first"]:
                clock = (f"; SM clock as low as {cur['min_sm_mhz']:g} of {g['max_sm_mhz']:g} MHz meanwhile"
                         if cur["min_sm_mhz"] is not None and g["max_sm_mhz"] else "")
                add(cur["first"], f"GPU {g['gpu']} {words} for {_mins(cur['seconds'])} in total{clock}",
                    cur["source"])
        rise = g["ecc_rise"]
        if rise:
            add(rise["at"], f"GPU {g['gpu']} corrected memory (ECC) errors rose from {rise['from']:g} to "
                f"{rise['to']:g}; {g['ecc_last']:g} by the last reading", rise["source"])
        if g["peak_fan"] is not None and g["peak_fan"] >= HIGH_FAN:
            add(g["fan_at"], f"GPU {g['gpu']} fan reached {g['peak_fan']:g}%", g["fan_source"])
    if terminate:
        add(terminate["at"], f"termination check ({terminate['reason']}): {terminate['result']}"
            + (f" ({terminate['detail']})" if terminate.get("detail") else ""),
            "events.jsonl")
    if ended:
        add(ended["at"], f"watch ended: {ended['outcome']}", "events.jsonl")
    return sorted(out, key=lambda f: parse_time(f["at"]) or datetime.min.replace(tzinfo=timezone.utc))


def build(out: Path) -> dict:
    events, probes = _jsonl(out / "events.jsonl"), _jsonl(out / "probes.jsonl")
    start_event = next((e for e in events if e.get("event") == "started"), {})
    rental = dict(start_event.get("rental", {}))
    for event in events:
        if event.get("event") == "rental_observed":
            rental.update({k: v for k, v in event["rental"].items() if v is not None})
    ended = next((e for e in reversed(events) if e.get("event") == "ended"), None)
    resumed = next((i for i in range(len(events) - 1, -1, -1) if events[i].get("event") == "resumed"), -1)
    if resumed >= 0 and not any(e.get("event") == "ended" for e in events[resumed:]):
        ended = None
    terminate = next((e for e in reversed(events) if e.get("event") == "terminate"), None)
    first = next((e for e in events if e.get("event") == "first_greeting"), None)

    provider_start = parse_time(rental.get("started_at"))
    start = provider_start or parse_time(start_event.get("at"))
    end = parse_time(ended["at"]) if ended else max(
        (t for t in [*(parse_time(e.get("at")) for e in events),
                     parse_time(probes[-1]["at"]) if probes else None] if t), default=None)
    total = max((end - start).total_seconds(), 0.0) if start and end else None
    first_at = parse_time(first["at"]) if first else None

    boot = None
    if total is not None:
        boot = min(max((first_at - start).total_seconds(), 0.0), total) if first_at else total

    # Unreachable time after boot: each failed probe accounts for the time since the probe before it.
    unreachable = 0.0
    if first_at:
        prev = first_at
        for p in probes:
            t = parse_time(p["at"])
            if not t or t <= first_at:
                continue
            if p["probe"]["kind"] != "ok":
                unreachable += (t - prev).total_seconds()
            prev = t
        if probes and probes[-1]["probe"]["kind"] != "ok" and end and end > prev:
            unreachable += (end - prev).total_seconds()

    idle_util = start_event.get("idle_util", 5.0)
    gpu_rows = _rows(out / "gpu.log")
    samples = _gpu_samples(gpu_rows)
    idle = observed = 0.0
    for (t0, util), (t1, _) in zip(samples, samples[1:]):
        span = min(max((t1 - t0).total_seconds(), 0.0), MAX_SAMPLE_GAP)
        observed += span
        if util <= idle_util:
            idle += span

    rate = start_event.get("rate_usd_per_hour")
    if rate is None and rental.get("cost_per_hour_cents") is not None:
        rate = rental["cost_per_hour_cents"] / 100

    def usd(seconds):
        return None if rate is None or seconds is None else round(rate * seconds / 3600, 2)

    usable = None if total is None else max(total - (boot or 0.0) - unreachable, 0.0)
    faults = _matches(_rows(out / "kernel.log"), SIGNATURES, "kernel.log")
    job_faults = []
    for name, remote in (start_event.get("follow") or {}).items():
        job_faults += _matches(_rows(out / f"{name}.log"), JOB_SIGNATURES, f"{name}.log")
    peaks = _gpu_peaks(gpu_rows)
    health = _gpu_health(gpu_rows, start_event.get("gpu_stale_seconds", 30))
    rec = {
        "schema": "rentguard.summary/v1",
        "provider": start_event.get("provider"),
        "rental_id": rental.get("rental_id"), "name": rental.get("name"),
        "gpu_type": rental.get("gpu_type"), "gpu_count": rental.get("gpu_count"), "region": rental.get("region"),
        "rate_usd_per_hour": rate,
        "counted_from": "provider start time" if provider_start else "watch start",
        "started": start.strftime("%Y-%m-%dT%H:%M:%SZ") if start else None,
        "ended": end.strftime("%Y-%m-%dT%H:%M:%SZ") if end else None,
        "outcome": (ended or {}).get("outcome", "still running"),
        "terminated_by_rentguard": (terminate or {}).get("result"),
        "termination_in_progress": (terminate or {}).get("result") == "in_progress",
        "billing_may_continue": (ended or {}).get("exit_code") == 3 or (ended is None and
            bool(terminate) and terminate.get("result") not in ("confirmed", "in_progress")),
        "seconds": {"total": _r(total), "boot": _r(boot), "unreachable": _r(unreachable), "usable": _r(usable),
                    "gpu_observed": _r(observed), "gpu_idle": _r(idle)},
        "usd": {"total": usd(total), "boot": usd(boot), "unreachable": usd(unreachable), "gpu_idle": usd(idle)},
        "idle_util_percent": idle_util,
        "faults": faults,
        "job_faults": job_faults,
        "gpu_memory": peaks,
        "gpu_health": health,
        "gpu_idle_by_device": historical(out / "gpu.log", idle_util, start_event.get("gpu_stale_seconds", 30)),
        "followed": start_event.get("follow") or {},
        "findings": _findings(first, probes, terminate, ended, faults, job_faults, peaks, health),
        "budget_usd": start_event.get("budget_usd"),
    }
    count = rental.get("gpu_count")
    for gpu in rec["gpu_idle_by_device"]:
        gpu["attributed_idle_usd"] = (round(rate * gpu["observed_idle_seconds"] / 3600 / count, 2)
                                      if rate is not None and count else None)
    rec["idle_alerts"] = [e for e in events if e.get("event") == "gpu_idle_alert"]
    rec["streams_stopped"] = sorted({e["stream"] for e in events if e.get("event") == "stream_stopped"})
    ext_events = [e for e in events if e.get("event") == "extended"]
    rec["extensions"] = ext_events
    rec["extension_count"] = len(ext_events)
    if ext_events:
        last_new = ext_events[-1].get("new") or {}
        if last_new.get("budget_usd") is not None:
            rec["budget_usd"] = last_new["budget_usd"]
    rec["line"] = line(rec)
    return rec


def _r(x):
    return None if x is None else round(x)


def _mins(seconds) -> str:
    if seconds is None:
        return "unknown"
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def _part(label: str, seconds, dollars) -> str:
    if not seconds:
        return f"{label} 0"
    return f"{label} {_mins(seconds)}" + (f" (${dollars:.2f})" if dollars is not None else "")


def line(rec: dict) -> str:
    s, u = rec["seconds"], rec["usd"]
    who = " ".join(str(x) for x in (rec["provider"], rec["rental_id"], rec["gpu_type"]) if x)
    cost = f", about ${u['total']:.2f}" if u["total"] is not None else ""
    gpu = _part("GPUs idle", s["gpu_idle"], u["gpu_idle"]) if s["gpu_observed"] else "GPU use not recorded"
    labels = [f["label"] for f in rec["faults"] + rec.get("job_faults", [])]
    labels += [f"GPU {p['gpu']} memory full" for p in rec.get("gpu_memory", []) if (p.get("share") or 0) >= NEAR_FULL]
    for g in rec.get("gpu_health", []):
        if g["thermal"]["first"] or g["hw_thermal"]["first"]:
            labels.append(f"GPU {g['gpu']} throttled for heat")
        if g["ecc_rise"]:
            labels.append(f"GPU {g['gpu']} corrected ECC errors rising")
    faults = ", ".join(labels) or ("no faults in the logs" if rec.get("followed") else "no faults in the kernel log")
    verb = "has run" if rec["outcome"] == "still running" else "ran"
    return (f"rentguard: {who} {verb} {_mins(s['total'])}{cost}; {_part('boot', s['boot'], u['boot'])}; "
            f"{_part('unreachable', s['unreachable'], u['unreachable'])}; {gpu}; {faults}; "
            + ("still running" if rec["outcome"] == "still running" else f"ended: {rec['outcome']}")
            + ("; shutdown in progress; terminal state not yet observed" if rec.get("termination_in_progress") else "")
            + ("; WARNING: termination NOT CONFIRMED; rental may still be billing" if rec.get("billing_may_continue") else "")
            + (f"; WARNING: log stream(s) {', '.join(rec['streams_stopped'])} stopped for good; evidence incomplete"
               if rec.get("streams_stopped") else ""))


def render(rec: dict) -> str:
    s, u = rec["seconds"], rec["usd"]

    def row(label, seconds, dollars, note=""):
        money = f"${dollars:.2f}" if dollars is not None else "unknown"
        return f"| {label} | {_mins(seconds)} | {money} | {note} |"

    rate = rec["rate_usd_per_hour"]
    out = [
        f"# Rental {rec['rental_id']}: run summary",
        "",
        f"- Provider: {rec['provider']}; {rec['gpu_type']} x{rec['gpu_count']}, {rec['region']}",
        f"- Rate: {'$%.2f/h' % rate if rate is not None else 'unknown'}",
        f"- Counted from the {rec['counted_from']}: {rec['started']} to {rec['ended']} (UTC)",
        f"- Ended: {rec['outcome']}"
        + (f"; termination by rentguard: {rec['terminated_by_rentguard']}" if rec["terminated_by_rentguard"] else ""),
        "",
        "| Billed time | Length | Money | How it was measured |",
        "| --- | --- | --- | --- |",
        row("Total", s["total"], u["total"]),
        row("Boot", s["boot"], u["boot"], "until the first SSH greeting"),
        row("Unreachable", s["unreachable"], u["unreachable"], "failed probes after boot"),
        row("Every GPU idle", s["gpu_idle"], u["gpu_idle"],
            f"utilisation at or below {rec['idle_util_percent']:g}%, over {_mins(s['gpu_observed'])} of readings"
            if s["gpu_observed"] else "no GPU readings were recorded"),
        "",
        "## What happened",
        "",
        "Observations in time order (UTC), each with the file and line it was read from.",
        "",
        *[f"- {f['at']} {f['what']} [{f['source']}]" for f in rec["findings"]],
        "",
        "Kernel log: " + ("; ".join(f"{f['label']} ({f['count']} line(s))" for f in rec["faults"]) or "no recognised fault lines") + ".",
        *(["Job logs (" + ", ".join(f"{k}.log follows {v}" for k, v in rec["followed"].items()) + "): "
           + ("; ".join(f"{f['label']} ({f['count']} line(s))" for f in rec["job_faults"]) or "no recognised fault lines") + "."]
          if rec["followed"] else ["Job logs: none were followed (use --follow)."]),
        "",
        *([f"WARNING: the {', '.join(rec['streams_stopped'])} log stream(s) hit the restart limit and stopped "
           "for good; the logs above are incomplete from that point (see `stream_stopped` in events.jsonl)."]
          if rec.get("streams_stopped") else []),
        "",
        "Money is time multiplied by the hourly rate. The provider's invoice is authoritative.",
    ]
    health = rec.get("gpu_health", [])
    if health:
        def secs(x):
            return _mins(x["seconds"]) if x["first"] else "none"

        def opt(v, unit=""):
            return "not reported" if v is None else f"{v:g}{unit}"

        out += ["", "## GPU health", "",
                "From `nvidia-smi` every 5 s. Throttle time counts only between consecutive readings.", "",
                "| GPU | Heat throttling (sw / hw) | Power cap / brake | Corrected ECC (first to last) "
                "| Lowest SM clock | Peak fan |",
                "| --- | --- | --- | --- | --- | --- |"]
        for g in health:
            ecc = ("not reported" if g["ecc_first"] is None
                   else f"{g['ecc_first']:g} to {g['ecc_last']:g}")
            clock = (opt(g["min_sm_mhz"], " MHz") + (f" of {g['max_sm_mhz']:g}" if g["max_sm_mhz"] else ""))
            out.append(f"| {g['gpu']} | {secs(g['thermal'])} / {secs(g['hw_thermal'])} | "
                       f"{secs(g['power_cap'])} / {secs(g['power_brake'])} | {ecc} | {clock} | "
                       f"{opt(g['peak_fan'], '%')} |")
    devices = rec.get("gpu_idle_by_device", [])
    if devices:
        out += ["", "## Per-GPU idle time", "",
                "Recorded utilisation only; gaps are unknown. Attributed cost splits the rental rate equally.", "",
                "| GPU | Observed idle | Longest idle episode | Attributed idle cost |",
                "| --- | --- | --- | --- |"]
        for g in devices:
            cost = g.get("attributed_idle_usd")
            money = "unknown" if cost is None else f"${cost:.2f}"
            out.append(f"| {g['index']} | {_mins(g['observed_idle_seconds'])} | "
                       f"{_mins(g['longest_idle_seconds'])} | {money} |")
    return "\n".join(out) + "\n"


_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SSH_IP_ENDPOINT = re.compile(r"\b[A-Za-z0-9_.-]+@(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_SSH_V6_ENDPOINT = re.compile(r"\b[A-Za-z0-9_.-]+@\[[0-9a-fA-F:]+\](?::\d+)?\b")
_BEARER = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+")
_SSH_KEY_FLAG = re.compile(r"(-i\s+)(\S+)")


def redact_text(text: str, *, rental_id: str | None = None, host: str | None = None,
                port: int | None = None, user: str | None = None, key: str | None = None,
                home: str | None = None) -> str:
    """Scrub rental IDs, SSH endpoints, IPs, key paths, Bearer tokens, and local $HOME from logs/reports."""
    out = text
    out = _BEARER.sub("Bearer <REDACTED>", out)
    if key:
        out = out.replace(str(key), "<SSH_KEY>")
    out = _SSH_KEY_FLAG.sub(r"\1<SSH_KEY>", out)
    if host:
        if user and port:
            out = out.replace(f"{user}@{host}:{port}", "<SSH_ENDPOINT>")
        if user:
            out = out.replace(f"{user}@{host}", "<SSH_ENDPOINT>")
        if port:
            out = out.replace(f"{host}:{port}", "<HOST>:<PORT>")
        out = out.replace(host, "<HOST>")
    out = _SSH_IP_ENDPOINT.sub("<SSH_ENDPOINT>", out)
    out = _SSH_V6_ENDPOINT.sub("<SSH_ENDPOINT>", out)
    out = _IPV4.sub("<IP>", out)
    if rental_id:
        out = out.replace(rental_id, "<RENTAL_ID>")
    home_str = home if home is not None else str(Path.home())
    if home_str and home_str != "/":
        out = out.replace(home_str, "<HOME>")
    return out


def _redaction_context(out: Path, rec: dict | None = None) -> dict:
    rental_id = (rec or {}).get("rental_id")
    host = port = user = None
    watch_json = out / "watch.json"
    if watch_json.exists():
        try:
            d = json.loads(watch_json.read_text())
            rental_id = rental_id or (d.get("identity") or {}).get("rental")
            r = d.get("rental") or {}
            host, port, user = r.get("host"), r.get("port"), r.get("user")
        except (OSError, ValueError):
            pass
    for ev in read_rows(out / "events.jsonl"):
        r = ev.get("rental")
        if isinstance(r, dict):
            rental_id = rental_id or r.get("rental_id")
            host = host or r.get("host")
            port = port or r.get("port")
            user = user or r.get("user")
    return {"rental_id": rental_id, "host": host, "port": port, "user": user}


def write_redacted(out: Path, rec: dict | None = None) -> dict:
    """Write summary-redacted.md and watch-redacted.log with host/IP/port/rental ID/key/$HOME scrubbed."""
    rec = rec if rec is not None else build(out)
    ctx = _redaction_context(out, rec)
    summary_md = redact_text(render(rec), **ctx)
    (out / "summary-redacted.md").write_text(summary_md)
    watcher_log = out / "watcher.log"
    if watcher_log.exists():
        raw_log = watcher_log.read_text(errors="replace")
    else:
        lines = []
        for ev in read_rows(out / "events.jsonl"):
            at = ev.get("at", "")
            kind = ev.get("event", "")
            parts = [p for p in (ev.get("outcome"), ev.get("reason"), ev.get("result"),
                                 ev.get("source"), ev.get("out"), ev.get("error")) if p]
            lines.append(" ".join([at, kind, *map(str, parts)]).strip())
        raw_log = "\n".join(lines) + ("\n" if lines else "")
    redacted_log = redact_text(raw_log, **ctx)
    (out / "watch-redacted.log").write_text(redacted_log)
    return {"line": redact_text(rec["line"], **ctx), "summary_md": summary_md, "watch_log": redacted_log}


def write(out: Path) -> dict:
    rec = build(out)
    (out / "summary.json").write_text(json.dumps(rec, indent=2) + "\n")
    (out / "summary.md").write_text(render(rec))
    write_redacted(out, rec)
    return rec


def stats(dirs: list[Path]) -> list[dict]:
    """Group finished runs by provider, machine type and region."""
    files: list[Path] = []
    for d in dirs:
        files += [d / "summary.json"] if (d / "summary.json").exists() else sorted(d.glob("*/summary.json"))
    groups: dict[tuple, list[dict]] = {}
    for f in files:
        rec = json.loads(f.read_text())
        if rec["seconds"]["total"]:
            groups.setdefault((rec["provider"], rec["gpu_type"], rec["gpu_count"], rec["region"]), []).append(rec)
    rows = []
    for (provider, gpu_type, gpu_count, region), recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        total = sum(r["seconds"]["total"] for r in recs)
        usable = sum(r["seconds"]["usable"] or 0 for r in recs)
        observed = sum(r["seconds"]["gpu_observed"] or 0 for r in recs)
        idle = sum(r["seconds"]["gpu_idle"] or 0 for r in recs)
        rates = [r["rate_usd_per_hour"] for r in recs if r["rate_usd_per_hour"] is not None]
        rate = statistics.mean(rates) if rates else None
        share = usable / total if total else None
        rows.append({
            "provider": provider, "gpu_type": gpu_type, "gpu_count": gpu_count, "region": region,
            "runs": len(recs), "hours": round(total / 3600, 2),
            "runs_with_outage": sum(1 for r in recs if r["outcome"] in ("unreachable", "boot_ssh_unreachable")),
            "runs_with_faults": sum(1 for r in recs if r["faults"]),
            "median_boot_seconds": round(statistics.median(r["seconds"]["boot"] or 0 for r in recs)),
            "usable_share": round(share, 3) if share is not None else None,
            "gpu_idle_share": round(idle / observed, 3) if observed else None,
            "list_usd_per_gpu_hour": round(rate / gpu_count, 2) if rate and gpu_count else None,
            "effective_usd_per_usable_gpu_hour": round(rate / gpu_count / share, 2) if rate and gpu_count and share else None,
        })
    return rows


def render_stats(rows: list[dict]) -> str:
    if not rows:
        return "No finished runs with a summary.json were found.\n"

    def fmt(x, pattern="{}"):
        return "n/a" if x is None else pattern.format(x)

    out = ["| Provider | Machine | Region | Runs | Hours | Outages | Faults | Median boot | Usable | GPUs idle | List $/GPU-h | Effective $/usable GPU-h |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| {r['provider']} | {r['gpu_type']} x{r['gpu_count']} | {r['region']} | {r['runs']} | {r['hours']} | "
                   f"{r['runs_with_outage']} | {r['runs_with_faults']} | {r['median_boot_seconds']} s | "
                   f"{fmt(r['usable_share'], '{:.0%}')} | {fmt(r['gpu_idle_share'], '{:.0%}')} | "
                   f"{fmt(r['list_usd_per_gpu_hour'], '${:.2f}')} | {fmt(r['effective_usd_per_usable_gpu_hour'], '${:.2f}')} |")
    n = sum(r["runs"] for r in rows)
    out += ["", f"From {n} run(s) recorded on this machine. Usable = billed time minus boot and unreachable time. "
                "A handful of runs says little about a provider."]
    return "\n".join(out) + "\n"
