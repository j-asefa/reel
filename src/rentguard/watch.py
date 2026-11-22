"""The watch loop: probe, record, and terminate a rental that stops answering."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import incident, summary
from .probe import probe
from .providers import ProviderError
from .streams import DEFAULT_STREAMS, Stream, follow_streams, now, ssh_argv

EXIT_ENDED = 0            # the rental ended without an outage being seen
EXIT_UNREACHABLE = 2      # outage seen; rental terminated (or left alone with --no-terminate)
EXIT_NOT_CONFIRMED = 3    # outage or deadline, and termination could not be confirmed
EXIT_DEADLINE = 4         # deadline reached; rental terminated
EXIT_BUDGET = 5           # dollar budget reached; rental terminated
EXIT_IDLE = 6             # GPUs idle for the set time; rental terminated

# "terminating" counts: someone else ended the rental, and its SSH going away is not an outage.
ENDED_STATES = ("terminated", "terminating", "preempted")
REASONS = {"unreachable": "ssh unreachable", "deadline": "time limit reached",
           "budget": "budget reached", "idle": "GPUs idle"}


@dataclass
class Config:
    rental_id: str
    out: Path
    interval: float = 20.0          # seconds between probes
    grace: float = 150.0            # seconds unreachable before terminating
    # The same, before the machine has answered for the first time. Lambda took over 10 minutes to boot
    # on 2026-11-22, and a 600 s default terminated four machines that were still starting.
    boot_grace: float = 1800.0
    probe_timeout: float = 8.0
    max_seconds: float | None = None
    budget_usd: float | None = None         # terminate before the rental has cost this much
    rate_usd_per_hour: float | None = None  # overrides the provider's price
    idle_seconds: float | None = None       # terminate when every GPU has been idle this long
    idle_util: float = 5.0                  # a GPU at or below this utilisation (%) counts as idle
    gpu_stale_seconds: float = 30.0         # GPU readings older than this say nothing about idleness
    terminate: bool = True
    key: str | None = None
    streams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STREAMS))
    stream_argv: object = None      # test hook: (name, remote_command) -> argv
    follow: list[str] = field(default_factory=list)   # remote job log files to record


def _append(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _terminate(provider, rental_id: str, reason: str, attempts: int = 3) -> dict:
    """Ask the provider to terminate and confirm by reading the state back.

    Termination is safe to repeat: asking twice cannot rent or bill anything.
    """
    error = None
    for attempt in range(1, attempts + 1):
        try:
            provider.terminate(rental_id, reason)
            error = None
        except ProviderError as exc:
            error = str(exc)
        try:
            state = provider.state(rental_id)
            if state.terminated_at or state.state.lower() in ("terminated", "terminating"):
                return {"event": "terminate", "at": now(), "reason": reason, "attempts": attempt,
                        "result": "confirmed", "state_after": state.state}
        except ProviderError as exc:
            error = error or str(exc)
        time.sleep(min(2 * attempt, 5))
    return {"event": "terminate", "at": now(), "reason": reason, "attempts": attempts,
            "result": f"NOT CONFIRMED ({error or 'provider still reports the rental as running'})"}


def _say(message) -> None:
    print(message, flush=True)       # the log is usually a file someone is tailing


def watch(provider, cfg: Config, log=_say) -> int:
    cfg.out.mkdir(parents=True, exist_ok=True)
    job_streams = follow_streams(cfg.follow)
    cfg.streams = {**cfg.streams, **job_streams}
    probes, events = cfg.out / "probes.jsonl", cfg.out / "events.jsonl"
    rental = provider.state(cfg.rental_id)
    rate = cfg.rate_usd_per_hour
    if rate is None and rental.cost_per_hour_cents is not None:
        rate = rental.cost_per_hour_cents / 100
    if cfg.budget_usd is not None and rate is None:
        raise ProviderError("--budget needs an hourly price, and the provider reports none; pass --rate")
    if cfg.idle_seconds is not None and "gpu" not in cfg.streams:
        raise ProviderError("--idle-minutes needs the GPU log stream; remove --no-streams")
    waited = time.monotonic()
    while not (rental.host and rental.port):     # still being provisioned
        if rental.terminated_at or rental.state.lower() == "terminated":
            raise ProviderError(f"rental {cfg.rental_id} is already terminated")
        if time.monotonic() - waited >= cfg.boot_grace:
            raise ProviderError(f"rental {cfg.rental_id} has no SSH endpoint after "
                                f"{cfg.boot_grace:.0f} s (state {rental.state}); it was not terminated")
        time.sleep(min(cfg.interval, 10))
        rental = provider.state(cfg.rental_id)
    _append(events, {"event": "started", "at": now(), "provider": provider.name, "rental": rental.as_dict(),
                     "interval": cfg.interval, "grace": cfg.grace, "terminate": cfg.terminate,
                     "rate_usd_per_hour": rate, "budget_usd": cfg.budget_usd,
                     "idle_seconds": cfg.idle_seconds, "idle_util": cfg.idle_util,
                     "follow": dict(zip(job_streams, cfg.follow))})
    # Billing is counted from the provider's start time when it reports one, else from now.
    billed_from = summary.parse_time(rental.started_at) or summary.utcnow()
    log(f"watching {rental.rental_id} at {rental.host}:{rental.port}; "
        f"{'terminates' if cfg.terminate else 'reports'} after {cfg.grace:.0f} s without an SSH greeting "
        f"({cfg.boot_grace:.0f} s while it has not yet answered)")

    streams = []
    idle = {"busy_at": None, "reading_at": None}    # monotonic times of the last busy and last GPU reading

    def on_gpu_line(line: str) -> None:
        util = summary.gpu_util(line)
        if util is None:
            return
        t = time.monotonic()
        idle["reading_at"] = t
        if util > cfg.idle_util or idle["busy_at"] is None:
            idle["busy_at"] = t                      # the idle clock starts at the first reading

    def start_streams() -> None:
        for name, remote in cfg.streams.items():
            argv = cfg.stream_argv(name, remote) if cfg.stream_argv else ssh_argv(
                rental.host, rental.port, rental.user or "root", cfg.key, remote)
            stream = Stream(name, argv, cfg.out / f"{name}.log", on_line=on_gpu_line if name == "gpu" else None)
            stream.start()
            streams.append(stream)

    started = time.monotonic()
    lost_since = None
    seen_ok = False                 # a machine that is still booting gets boot_grace, not grace
    outcome, code = "stopped", EXIT_ENDED
    try:
        while True:
            p = probe(rental.host, rental.port, cfg.probe_timeout)
            try:
                current = provider.state(cfg.rental_id)
                provider_state = current.state
            except ProviderError as exc:
                current, provider_state = None, f"api_error: {exc}"
            _append(probes, {"at": now(), "probe": p.as_dict(), "provider_state": provider_state})

            if current and (current.terminated_at or current.state.lower() in ENDED_STATES):
                outcome = "rental_ended"
                break
            if p.ok:
                lost_since = None
                if not seen_ok:
                    seen_ok = True
                    _append(events, {"event": "first_greeting", "at": now()})
                    start_streams()
            else:
                lost_since = lost_since if lost_since is not None else time.monotonic() - p.seconds
                elapsed = time.monotonic() - lost_since
                log(f"{now()} no SSH greeting for {elapsed:.0f} s ({p.kind}); provider says {provider_state}")
                if elapsed >= (cfg.grace if seen_ok else cfg.boot_grace):
                    outcome, code = "unreachable", EXIT_UNREACHABLE
                    break
            if cfg.max_seconds is not None and time.monotonic() - started >= cfg.max_seconds:
                outcome, code = "deadline", EXIT_DEADLINE
                break
            if cfg.budget_usd is not None:
                # Stop one probe early, so the bill cannot pass the budget while we sleep.
                ahead = (summary.utcnow() - billed_from).total_seconds() + cfg.interval + cfg.probe_timeout
                if rate * ahead / 3600 >= cfg.budget_usd:
                    outcome, code = "budget", EXIT_BUDGET
                    break
            if cfg.idle_seconds is not None and idle["busy_at"] is not None:
                t = time.monotonic()
                fresh = t - idle["reading_at"] <= cfg.gpu_stale_seconds        # no readings is not "idle"
                if fresh and t - idle["busy_at"] >= cfg.idle_seconds:
                    outcome, code = "idle", EXIT_IDLE
                    break
            time.sleep(cfg.interval)
    except KeyboardInterrupt:
        outcome = "stopped_by_user"         # the user's choice; the rental is left running
    finally:
        if outcome in REASONS and cfg.terminate:
            t = _terminate(provider, cfg.rental_id, f"rentguard: {REASONS[outcome]}")
            _append(events, t)
            log(f"{now()} terminate {cfg.rental_id}: {t['result']}")
            if t["result"] != "confirmed":
                code = EXIT_NOT_CONFIRMED
                log(f"WARNING: {cfg.rental_id} may still be running and billing. Check the provider's console.")
        for s in streams:
            s.stop()
        _append(events, {"event": "ended", "at": now(), "outcome": outcome})
        if outcome == "unreachable":
            incident.write(cfg.out)
            log(f"incident written to {cfg.out / 'incident.md'}")
        log(summary.write(cfg.out)["line"])
    return code
