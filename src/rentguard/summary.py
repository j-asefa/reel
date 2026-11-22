"""A summary for every watched rental: where the billed time and money went.

Billed time is split into boot (before the first SSH greeting), unreachable
(after it), and the rest, of which some was spent with every GPU idle. All
figures come from this machine's own probes and the streamed GPU readings, and
money is time multiplied by the hourly rate; the provider's invoice is
authoritative.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .incident import find_signatures
from .streams import tail

MAX_SAMPLE_GAP = 30.0     # seconds one GPU reading may stand for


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


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _gpu_samples(path: Path) -> list[tuple[datetime, float]]:
    """(time, highest utilisation across GPUs) for each reading that included GPU lines."""
    samples: list[tuple[datetime, float]] = []
    when, peak = None, None
    for row in tail(path, 10_000_000):
        stamp, _, text = row.partition(" ")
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


def build(out: Path) -> dict:
    events, probes = _jsonl(out / "events.jsonl"), _jsonl(out / "probes.jsonl")
    start_event = next((e for e in events if e.get("event") == "started"), {})
    rental = start_event.get("rental", {})
    ended = next((e for e in reversed(events) if e.get("event") == "ended"), None)
    terminate = next((e for e in reversed(events) if e.get("event") == "terminate"), None)
    first = next((e for e in events if e.get("event") == "first_greeting"), None)

    provider_start = parse_time(rental.get("started_at"))
    start = provider_start or parse_time(start_event.get("at"))
    end = parse_time((terminate or ended or {}).get("at")) or (parse_time(probes[-1]["at"]) if probes else None)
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
    samples = _gpu_samples(out / "gpu.log")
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
    faults = find_signatures(tail(out / "kernel.log", 10_000_000))
    rec = {
        "schema": "rentguard.summary/v1",
        "provider": start_event.get("provider"),
        "rental_id": rental.get("rental_id"), "name": rental.get("name"),
        "gpu_type": rental.get("gpu_type"), "gpu_count": rental.get("gpu_count"), "region": rental.get("region"),
        "rate_usd_per_hour": rate,
        "counted_from": "provider start time" if provider_start else "watch start",
        "started": start.strftime("%Y-%m-%dT%H:%M:%SZ") if start else None,
        "ended": end.strftime("%Y-%m-%dT%H:%M:%SZ") if end else None,
        "outcome": (ended or {}).get("outcome", "unknown"),
        "terminated_by_rentguard": (terminate or {}).get("result"),
        "seconds": {"total": _r(total), "boot": _r(boot), "unreachable": _r(unreachable), "usable": _r(usable),
                    "gpu_observed": _r(observed), "gpu_idle": _r(idle)},
        "usd": {"total": usd(total), "boot": usd(boot), "unreachable": usd(unreachable), "gpu_idle": usd(idle)},
        "idle_util_percent": idle_util,
        "faults": faults,
        "budget_usd": start_event.get("budget_usd"),
    }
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
    faults = ", ".join(f["label"] for f in rec["faults"]) or "no faults in the kernel log"
    return (f"rentguard: {who} ran {_mins(s['total'])}{cost}; {_part('boot', s['boot'], u['boot'])}; "
            f"{_part('unreachable', s['unreachable'], u['unreachable'])}; {gpu}; {faults}; ended: {rec['outcome']}")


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
        "Kernel log: " + ("; ".join(f"{f['label']} ({f['count']} line(s))" for f in rec["faults"]) or "no recognised fault lines") + ".",
        "",
        "Money is time multiplied by the hourly rate. The provider's invoice is authoritative.",
    ]
    return "\n".join(out) + "\n"


def write(out: Path) -> dict:
    rec = build(out)
    (out / "summary.json").write_text(json.dumps(rec, indent=2) + "\n")
    (out / "summary.md").write_text(render(rec))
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
            "runs_with_outage": sum(1 for r in recs if r["outcome"] == "unreachable"),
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
