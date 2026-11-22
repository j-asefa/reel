"""Watch one rental from provisioning through confirmed termination."""
from __future__ import annotations

import math
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import incident, summary
from .probe import ProbeResult, probe
from .providers import ProviderError, RentalState
from .state import State, append, locked, read_rows
from .streams import DEFAULT_STREAMS, Stream, follow_streams, now, ssh_argv

EXIT_ENDED = 0
EXIT_UNREACHABLE = 2
EXIT_NOT_CONFIRMED = 3
EXIT_DEADLINE = 4
EXIT_BUDGET = 5
EXIT_IDLE = 6
EXIT_INTERRUPTED = 130

TERMINATE_RETRY_DELAY = 1.0
STREAM_RESTART_BACKOFF = 5.0
STREAM_MAX_STARTS = 4  # initial start plus three retries per stream per watch process

ENDED_STATES = ("terminated", "preempted")
REASONS = {"unreachable": "ssh unreachable", "deadline": "time limit reached",
           "budget": "budget reached", "idle": "GPUs idle", "external": "termination observed elsewhere"}
CODES = {"unreachable": EXIT_UNREACHABLE, "deadline": EXIT_DEADLINE,
         "budget": EXIT_BUDGET, "idle": EXIT_IDLE, "external": EXIT_ENDED}


@dataclass
class Config:
    rental_id: str
    out: Path
    interval: float = 20.0
    grace: float = 150.0
    boot_grace: float = 1800.0
    probe_timeout: float = 8.0
    max_seconds: float | None = None
    budget_usd: float | None = None
    rate_usd_per_hour: float | None = None
    idle_seconds: float | None = None
    idle_util: float = 5.0
    gpu_stale_seconds: float = 30.0
    confirm_seconds: float = 120.0
    confirm_interval: float = 5.0
    terminate: bool = True
    key: str | None = None
    streams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STREAMS))
    stream_argv: object = None
    follow: list[str] = field(default_factory=list)

    def policy(self) -> dict:
        names = ("interval", "grace", "boot_grace", "probe_timeout", "max_seconds", "budget_usd",
                 "rate_usd_per_hour", "idle_seconds", "idle_util", "gpu_stale_seconds", "terminate")
        return {name: getattr(self, name) for name in names}

    def validate(self) -> None:
        for name in (*self.policy(), "confirm_seconds", "confirm_interval"):
            value = getattr(self, name)
            if name == "terminate" or value is None:
                continue
            if not math.isfinite(value) or (value < 0 if name == "idle_util" else value <= 0):
                raise ValueError(f"{name} must be finite and {'nonnegative' if name == 'idle_util' else 'positive'}")
        if self.idle_util > 100:
            raise ValueError("idle_util must be at most 100")
        if self.idle_seconds is not None and "gpu" not in self.streams:
            raise ProviderError("--idle-minutes needs the GPU log stream; remove --no-streams")


def _say(message) -> None:
    print(message, flush=True)


def _ended(rental: RentalState) -> bool:
    return bool(rental.terminated_at or rental.state.lower() in ENDED_STATES)


def _in_progress(state: State, *, waited: float = 0) -> dict:
    return {"event": "terminate", "at": now(), "reason": REASONS[state.data["pending"]],
            "result": "in_progress", "detail": f"provider says terminating; not terminal after {waited:g} s",
            "state_after": "terminating", "requested_by_rentguard": state.data["requested"]}


def _confirm(provider, cfg: Config, state: State, log) -> dict:
    """Reconcile saved intent without replay; bound retries to this invocation.

    Retries require a fresh read of the same rental still running. A crash after
    saving intent (even before dispatch) disables all sends on resume.
    """
    d = state.data
    reason = REASONS[d["pending"]]
    deadline = time.monotonic() + cfg.confirm_seconds
    may_send = not d["requested"] and d["pending"] != "external"
    attempts, retry_at = 0, 0.0
    last_state, error = "unknown", None
    while True:
        identity_ok = True
        try:
            rental = provider.state(cfg.rental_id)
            if rental.rental_id != cfg.rental_id:
                identity_ok = False
                raise ProviderError("provider returned a different rental identity")
            last_state = rental.state
            error = None
            if _ended(rental):
                result = {"event": "terminate", "at": now(), "reason": reason, "result": "confirmed",
                          "state_after": last_state, "requested_by_rentguard": d["requested"]}
                d.update(finished=True, confirmation=result)
                state.save()
                return result
            if last_state.lower() == "terminating" and not d["requested"]:
                d["pending"] = "external"
                state.save()
            if last_state.lower() == "terminating" and d["pending"] == "external":
                return _in_progress(state)
        except ProviderError as exc:
            error = str(exc)
        t = time.monotonic()
        if (may_send and identity_ok and attempts < 3 and t < deadline
                and last_state.lower() != "terminating"
                and (attempts == 0 or (error is None and t >= retry_at))):
            # Only this invocation can retry; persist intent before every dispatch.
            d["requested"] = True
            state.save()
            attempts += 1
            append(cfg.out / "events.jsonl", {"event": "termination_requested", "at": now(),
                                            "reason": reason, "attempt": attempts})
            log(f"termination requested for {cfg.rental_id} (attempt {attempts}); waiting for a terminal provider state")
            try:
                provider.terminate(cfg.rental_id, f"rentguard: {reason}")
            except ProviderError as exc:
                error = str(exc)
                log(f"termination response uncertain: {error}; checking state before any retry")
            # Space requests by at least one confirmation poll, including after errors.
            retry_at = time.monotonic() + max(TERMINATE_RETRY_DELAY, cfg.confirm_interval)
            continue
        left = deadline - time.monotonic()
        if left <= 0:
            if error is None and last_state.lower() == "terminating":
                return _in_progress(state, waited=cfg.confirm_seconds)
            return {"event": "terminate", "at": now(), "reason": reason,
                    "result": f"NOT CONFIRMED ({error or 'provider state: ' + last_state})",
                    "state_after": last_state, "requested_by_rentguard": d["requested"]}
        time.sleep(min(cfg.confirm_interval, left))


def watch(provider, cfg: Config, log=_say) -> int:
    cfg.validate()
    with locked(cfg.out):
        old_handler = None
        if threading.current_thread() is threading.main_thread():
            def interrupted(signum, frame):
                raise KeyboardInterrupt
            old_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            return _watch(provider, cfg, log)
        finally:
            if old_handler is not None:
                signal.signal(signal.SIGTERM, old_handler)


def _watch(provider, cfg: Config, log) -> int:
    job_streams = follow_streams(cfg.follow)
    commands = {**cfg.streams, **job_streams}
    probes, events = cfg.out / "probes.jsonl", cfg.out / "events.jsonl"
    state = State(cfg.out, {"provider": provider.name, "rental": cfg.rental_id,
                            "api_base": getattr(provider, "api_base", None)}, cfg.policy())
    d = state.data
    rental = RentalState(**d["rental"]) if d["rental"] else RentalState(cfg.rental_id, "unknown")
    previous_events = read_rows(events)
    read_rows(probes)  # refuse corrupt complete records before any external effect
    if state.resumed and previous_events:
        append(events, {"event": "resumed", "at": now()})
        log(f"resuming {cfg.rental_id}; original time and budget accounting retained")
    if not any(e.get("event") == "started" for e in previous_events):
        append(events, {"event": "started", "at": datetime.fromtimestamp(d["started"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "provider": provider.name, "rental": rental.as_dict(), **cfg.policy(),
                        "follow": dict(zip(job_streams, cfg.follow))})
    if d["finished"]:
        if d.get("confirmation"):
            append(events, d["confirmation"])
        append(events, {"event": "ended", "at": now(), "outcome": "rental_ended", "exit_code": EXIT_ENDED})
        log(f"{cfg.rental_id}: termination was already confirmed; no request sent")
        log(summary.write(cfg.out)["line"])
        return EXIT_ENDED
    if cfg.rate_usd_per_hour is not None:
        d["rate"] = cfg.rate_usd_per_hour
    state.save()

    streams = {}
    stream_starts = {name: 0 for name in commands}
    restart_at = {}
    # An existing log means this is a reconnect, including a whole-process resume.
    recorded = {name for name in commands if (cfg.out / f"{name}.log").exists()}
    restart_commands = follow_streams(cfg.follow, restart=True)
    idle = {"busy_at": None, "reading_at": None}
    lost_since = None  # no observations while stopped; require fresh consecutive failures
    outcome, code = "stopped", EXIT_ENDED
    stream_endpoint = None

    def stop_streams():
        nonlocal stream_endpoint
        for stream in streams.values():
            stream.stop()
        streams.clear()
        stream_endpoint = None
        idle.update(busy_at=None, reading_at=None)

    def on_gpu_line(line):
        util = summary.gpu_util(line)
        if util is None:
            return
        t = time.monotonic()
        if (idle["reading_at"] is None or t - idle["reading_at"] > cfg.gpu_stale_seconds
                or util > cfg.idle_util or idle["busy_at"] is None):
            idle["busy_at"] = t
        idle["reading_at"] = t

    def start_streams():
        nonlocal stream_endpoint
        endpoint = (rental.host, rental.port, rental.user)
        if endpoint != stream_endpoint:
            stop_streams()
            stream_endpoint = endpoint
        for name, remote in commands.items():
            stream = streams.get(name)
            if stream is not None:
                if stream.proc.poll() is None:
                    continue
                stream.stop()
                del streams[name]
                if name == "gpu":
                    idle.update(busy_at=None, reading_at=None)
                restart_at[name] = time.monotonic() + STREAM_RESTART_BACKOFF * 2 ** (stream_starts[name] - 1)
                if stream_starts[name] >= STREAM_MAX_STARTS:
                    log(f"{name} stream stopped; restart limit reached")
                continue
            if stream_starts[name] >= STREAM_MAX_STARTS or time.monotonic() < restart_at.get(name, 0):
                continue
            path = cfg.out / f"{name}.log"
            if name in recorded:
                remote = restart_commands.get(name, remote)
                with path.open("a") as out:
                    out.write(f"{now()} == stream restarted; lines may be missing or repeated\n")
            argv = cfg.stream_argv(name, remote) if cfg.stream_argv else ssh_argv(
                rental.host, rental.port, rental.user or "root", cfg.key, remote)
            stream = Stream(name, argv, path, on_line=on_gpu_line if name == "gpu" else None)
            stream.start()
            streams[name] = stream
            stream_starts[name] += 1
            recorded.add(name)

    def limit():
        elapsed = state.elapsed()
        if cfg.max_seconds is not None and elapsed >= cfg.max_seconds:
            return "deadline"
        if cfg.budget_usd is not None and d["rate"] is not None:
            # A request is sent early, but API latency and provider billing remain outside our control.
            ahead = max(0, d["started"] - d["billed_from"]) + elapsed + cfg.interval + cfg.probe_timeout
            if d["rate"] * ahead / 3600 >= cfg.budget_usd:
                return "budget"
        return None

    try:
        while True:
            if d["pending"]:
                outcome = d["pending"]
                break
            due = limit()
            if due:
                outcome = due
                break
            known_state = False
            try:
                current = provider.state(cfg.rental_id)
                if current.rental_id != cfg.rental_id:
                    raise ProviderError("provider returned a different rental identity")
                provider_state = current.state
                known_state = True
                rental = current
                if current.as_dict() != d["rental"]:
                    d["rental"] = current.as_dict()
                    append(events, {"event": "rental_observed", "at": now(), "rental": d["rental"]})
                if d["rate"] is None and rental.cost_per_hour_cents is not None:
                    d["rate"] = rental.cost_per_hour_cents / 100
                began = summary.parse_time(rental.started_at)
                if began:
                    d["billed_from"] = min(d["billed_from"], began.timestamp())
                state.save()
                if _ended(rental):
                    d["finished"] = True
                    state.save()
                    outcome = "rental_ended"
                    break
                if rental.state.lower() == "terminating":
                    d["pending"] = "external"
                    state.save()
                    append(events, _in_progress(state))
                    outcome = "rental_ended"
                    break
            except ProviderError as exc:
                provider_state = f"api_error: {exc}"
                log(provider_state)
            if known_state and cfg.budget_usd is not None and d["rate"] is None:
                raise ProviderError("--budget needs an hourly price; pass --rate. Rental may still be billing.")
            due = limit()
            if due:
                outcome = due
                break
            # The same loop covers provisioning, API failures and an accessible machine.
            if rental.host and rental.port:
                p = probe(rental.host, rental.port, cfg.probe_timeout)
            else:
                p = ProbeResult("no_endpoint", "provider has not supplied an SSH endpoint", 0)
            append(probes, {"at": now(), "probe": p.as_dict(), "provider_state": provider_state})
            if p.ok:
                lost_since = None
                if not d["seen_ok"]:
                    d["seen_ok"] = True
                    append(events, {"event": "first_greeting", "at": now()})
                start_streams()
            else:
                lost_since = lost_since if lost_since is not None else time.monotonic() - p.seconds
                gap = time.monotonic() - lost_since if d["seen_ok"] else state.elapsed()
                log(f"{now()} no SSH greeting for {gap:.0f} s ({p.kind}); provider says {provider_state}")
                if gap >= (cfg.grace if d["seen_ok"] else cfg.boot_grace):
                    outcome = "unreachable"
                    break
            state.save()
            due = limit()
            if due:
                outcome = due
                break
            if cfg.idle_seconds is not None and idle["busy_at"] is not None:
                t = time.monotonic()
                if t - idle["reading_at"] <= cfg.gpu_stale_seconds and t - idle["busy_at"] >= cfg.idle_seconds:
                    outcome = "idle"
                    break
            delay = cfg.interval
            if cfg.max_seconds is not None:
                delay = min(delay, max(0, cfg.max_seconds - state.elapsed()))
            if not d["seen_ok"]:
                delay = min(delay, max(0, cfg.boot_grace - state.elapsed()))
            time.sleep(delay)

        if outcome in REASONS:
            code = CODES[outcome]
            if cfg.terminate or outcome == "external":
                d["pending"] = d["pending"] or outcome
                state.save()
                result = _confirm(provider, cfg, state, log)
                append(events, result)
                outcome = d["pending"]
                code = CODES[outcome]
                log(f"terminate {cfg.rental_id}: {result['result']} {result.get('detail', '')}".rstrip())
                if result["result"] not in ("confirmed", "in_progress"):
                    code = EXIT_NOT_CONFIRMED
                    log(f"WARNING: {cfg.rental_id} may still be running and billing. Check the provider's console. "
                        "Restarting this watch will check confirmation without resending the request.")
                elif outcome == "external":
                    outcome = "rental_ended"
    except KeyboardInterrupt:
        outcome, code = "stopped_by_user", EXIT_INTERRUPTED
        log(f"watch interrupted for {cfg.rental_id}; rental left alone. Resume with the same command and output directory.")
    except Exception:
        outcome, code = "watch_failed", 1
        log(f"WARNING: protection stopped for {cfg.rental_id}; rental may still be billing.")
        raise
    finally:
        stop_streams()
        state.save()
        append(events, {"event": "ended", "at": now(), "outcome": outcome, "exit_code": code})
        if outcome == "unreachable":
            incident.write(cfg.out)
            log(f"incident written to {cfg.out / 'incident.md'}")
        log(summary.write(cfg.out)["line"])
    return code
