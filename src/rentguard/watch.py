"""The watch loop: probe, record, and terminate a rental that stops answering."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import incident
from .probe import probe
from .providers import ProviderError
from .streams import DEFAULT_STREAMS, Stream, now, ssh_argv

EXIT_ENDED = 0            # the rental ended without an outage being seen
EXIT_UNREACHABLE = 2      # outage seen; rental terminated (or left alone with --no-terminate)
EXIT_NOT_CONFIRMED = 3    # outage or deadline, and termination could not be confirmed
EXIT_DEADLINE = 4         # deadline reached; rental terminated


@dataclass
class Config:
    rental_id: str
    out: Path
    interval: float = 20.0          # seconds between probes
    grace: float = 150.0            # seconds unreachable before terminating
    boot_grace: float = 600.0       # the same, before the machine has answered for the first time
    probe_timeout: float = 8.0
    max_seconds: float | None = None
    terminate: bool = True
    key: str | None = None
    streams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STREAMS))
    stream_argv: object = None      # test hook: (name, remote_command) -> argv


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


def watch(provider, cfg: Config, log=print) -> int:
    cfg.out.mkdir(parents=True, exist_ok=True)
    probes, events = cfg.out / "probes.jsonl", cfg.out / "events.jsonl"
    rental = provider.state(cfg.rental_id)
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
                     "interval": cfg.interval, "grace": cfg.grace, "terminate": cfg.terminate})
    log(f"watching {rental.rental_id} at {rental.host}:{rental.port}; "
        f"{'terminates' if cfg.terminate else 'reports'} after {cfg.grace:.0f} s without an SSH greeting")

    streams = []

    def start_streams() -> None:
        for name, remote in cfg.streams.items():
            argv = cfg.stream_argv(name, remote) if cfg.stream_argv else ssh_argv(
                rental.host, rental.port, rental.user or "root", cfg.key, remote)
            stream = Stream(name, argv, cfg.out / f"{name}.log")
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

            if current and (current.terminated_at or current.state.lower() == "terminated"):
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
            time.sleep(cfg.interval)
    except KeyboardInterrupt:
        outcome = "stopped_by_user"         # the user's choice; the rental is left running
    finally:
        if outcome in ("unreachable", "deadline") and cfg.terminate:
            reason = "ssh unreachable" if outcome == "unreachable" else "time limit reached"
            t = _terminate(provider, cfg.rental_id, f"rentguard: {reason}")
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
    return code
