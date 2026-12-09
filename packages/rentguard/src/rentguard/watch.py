"""Watch one rental from provisioning through confirmed termination."""
from __future__ import annotations

import json
import math
import os
import queue
import shlex
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config, incident, status, summary
from .notify import Notifier
from .telemetry import GPUs
from .probe import ProbeResult, probe
from .providers import ProviderError, RentalState
from .state import State, append, locked, read_rows, save_json
from .streams import DEFAULT_STREAMS, Stream, follow_streams, now, safe_logger, ssh_argv

MAX_EXTENSIONS_PER_RENTAL = 3
MAX_HANG_MINUTES = 120.0

EXIT_ENDED = 0
EXIT_UNREACHABLE = 2
EXIT_NOT_CONFIRMED = 3
EXIT_DEADLINE = 4
EXIT_BUDGET = 5
EXIT_IDLE = 6
EXIT_HANG = 8
EXIT_BOOT_SSH_UNREACHABLE = 9
EXIT_INTERRUPTED = 130

TERMINATE_RETRY_DELAY = 1.0
STREAM_RESTART_BACKOFF = 5.0
STREAM_MAX_STARTS = 4  # initial start plus three retries per stream per watch process
STATUS_INTERVAL = 5.0

ENDED_STATES = ("terminated", "preempted")
REASONS = {"unreachable": "ssh unreachable",
           "boot_ssh_unreachable": "SSH never came up after rental became active",
           "deadline": "time limit reached",
           "budget": "budget reached", "idle": "GPUs idle", "hang": "no log or file progress",
           "external": "termination observed elsewhere"}
CODES = {"unreachable": EXIT_UNREACHABLE, "boot_ssh_unreachable": EXIT_BOOT_SSH_UNREACHABLE,
         "deadline": EXIT_DEADLINE, "budget": EXIT_BUDGET, "idle": EXIT_IDLE,
         "hang": EXIT_HANG, "external": EXIT_ENDED}


@dataclass
class Config:
    rental_id: str
    out: Path
    interval: float = 20.0
    grace: float = 150.0
    boot_grace: float = 1800.0
    active_boot_grace: float | None = None
    probe_timeout: float = 8.0
    max_seconds: float | None = None
    budget_usd: float | None = None
    rate_usd_per_hour: float | None = None
    idle_seconds: float | None = None
    idle_alert_seconds: float = 300.0
    idle_util: float = 5.0
    gpu_stale_seconds: float = 30.0
    hang_seconds: float | None = None
    progress_path: str | None = None
    progress_probe: object = None
    sync_source: str | None = None
    sync_out: Path | None = None
    sync_exclude: list[str] = field(default_factory=list)
    sync_timeout: float = 300.0
    sync_fn: object = None
    confirm_seconds: float = 120.0
    confirm_interval: float = 5.0
    terminate: bool = True
    key: str | None = None
    streams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STREAMS))
    stream_argv: object = None
    follow: list[str] = field(default_factory=list)
    notify: list[str] = field(default_factory=list)  # shell commands; not safety options, may change on resume

    def policy(self) -> dict:
        names = ("interval", "grace", "boot_grace", "active_boot_grace", "probe_timeout", "max_seconds", "budget_usd",
                 "rate_usd_per_hour", "idle_seconds", "idle_util", "gpu_stale_seconds", "hang_seconds", "terminate")
        return {name: getattr(self, name) for name in names}

    def validate(self) -> None:
        for name in (*self.policy(), "confirm_seconds", "confirm_interval", "idle_alert_seconds", "sync_timeout"):
            value = getattr(self, name)
            if name == "terminate" or value is None:
                continue
            nonnegative = name in ("idle_util", "idle_alert_seconds")
            if not math.isfinite(value) or (value < 0 if nonnegative else value <= 0):
                raise ValueError(f"{name} must be finite and {'nonnegative' if nonnegative else 'positive'}")
        if self.idle_util > 100:
            raise ValueError("idle_util must be at most 100")
        if self.idle_seconds is not None and "gpu" not in self.streams:
            raise ProviderError("--idle-minutes needs the GPU log stream; remove --no-streams")
        if self.hang_seconds is not None and not (self.follow or self.progress_path or self.progress_probe):
            raise ProviderError("--hang-minutes needs --follow or --progress-path")
        if bool(self.sync_source) != bool(self.sync_out):
            raise ValueError("--sync-source and --sync-out must be given together")


def _say(message) -> None:
    print(message, flush=True)


def _ended(rental: RentalState, provider=None) -> bool:
    states = getattr(provider, "ended_states", ENDED_STATES)
    return bool(rental.terminated_at or rental.state.lower() in states)


def _in_progress(state: State, *, waited: float = 0) -> dict:
    return {"event": "terminate", "at": now(), "reason": REASONS[state.data["pending"]],
            "result": "in_progress", "detail": f"provider says terminating; not terminal after {waited:g} s",
            "state_after": "terminating", "requested_by_rentguard": state.data["requested"]}


def _remote_shell_path(path: str) -> str:
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _probe_progress(rental: RentalState, cfg: Config) -> tuple[str, str] | None:
    """Generic remote path progress probe: (file_count:bytes:max_mtime, log_lines), or None on error."""
    if cfg.progress_probe is not None:
        return cfg.progress_probe(rental, cfg)
    if not (cfg.progress_path and rental.host and rental.port):
        return None
    target = _remote_shell_path(cfg.progress_path)
    remote_cmd = (
        f"p={target}; "
        'if [ -d "$p" ]; then '
        '  find "$p" -type f -printf "%s %T@\\n" 2>/dev/null | '
        '    awk \'{c+=1; s+=$1; if($2>m)m=$2} END{printf "SIG=%d:%d:%.0f\\n", c, s, m}\'; '
        '  wc -l "$p"/*.log "$p"/*/*.log 2>/dev/null | tail -1 | awk \'{printf "LINES=%s\\n", $1}\'; '
        'elif [ -f "$p" ]; then '
        '  stat -c "SIG=1:%s:%Y" "$p" 2>/dev/null; '
        '  wc -l < "$p" 2>/dev/null | awk \'{printf "LINES=%s\\n", $1}\'; '
        'else echo "SIG=0:0:0"; fi'
    )
    argv = ssh_argv(rental.host, rental.port, rental.user or "root", cfg.key, remote_cmd,
                    known_hosts=cfg.out / "known_hosts")
    timeout = min(30.0, max(10.0, cfg.probe_timeout * 4))
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    kv = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
    return (kv.get("SIG", ""), kv.get("LINES", ""))


def _pre_terminate_sync(rental: RentalState, cfg: Config, events: Path, log) -> None:
    """Best-effort rsync of a caller-specified path before terminating. Failure never blocks termination."""
    assert cfg.sync_source and cfg.sync_out
    started = time.monotonic()
    log(f"pre-terminate sync: {cfg.sync_source} -> {cfg.sync_out}")
    try:
        append(events, {"event": "pre_terminate_sync", "at": now(),
                        "source": cfg.sync_source, "out": str(cfg.sync_out)})
    except OSError:
        pass
    ok, rc, err = False, None, None
    try:
        if cfg.sync_fn is not None:
            rc = cfg.sync_fn(rental, cfg)
            ok = (rc == 0 or rc is True)
            if isinstance(rc, bool):
                rc = 0 if rc else 1
        else:
            assert rental.host and rental.port
            cfg.sync_out.mkdir(parents=True, exist_ok=True)
            user = rental.user or "root"
            ssh = shlex.join(ssh_argv(rental.host, rental.port, user, cfg.key, "",
                                      known_hosts=cfg.out / "known_hosts")[:-2])
            address = f"[{rental.host}]" if ":" in rental.host else rental.host
            source = cfg.sync_source
            if source.startswith("~/"):
                source = source[2:]
            cmd = ["rsync", "-az", "--timeout=60", "--no-links", "-e", ssh]
            for pat in cfg.sync_exclude:
                cmd += ["--exclude", pat]
            cmd += [f"{user}@{address}:{source.rstrip('/')}/", str(cfg.sync_out) + "/"]
            res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                 timeout=cfg.sync_timeout)
            rc = res.returncode
            ok = rc == 0
            if not ok:
                err = (res.stderr or res.stdout or "").strip()[-300:] or f"rsync exit {rc}"
    except subprocess.TimeoutExpired:
        err = f"sync timed out after {cfg.sync_timeout:g} s"
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    elapsed = round(time.monotonic() - started, 2)
    row = {"event": "pre_terminate_sync_done", "at": now(), "ok": ok, "exit_code": rc, "seconds": elapsed}
    if err:
        row["error"] = err
    try:
        append(events, row)
    except OSError:
        pass
    if ok:
        log(f"pre-terminate sync finished in {elapsed:g} s")
    else:
        log(f"WARNING: pre-terminate sync failed ({err or f'exit {rc}'}); proceeding with termination anyway")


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
    not_listed_streak = 0
    while True:
        identity_ok = True
        try:
            rental = provider.state(cfg.rental_id)
            if rental.rental_id != cfg.rental_id:
                identity_ok = False
                raise ProviderError("provider returned a different rental identity")
            last_state = rental.state
            error = None
            if (d["requested"] and getattr(provider, "confirm_not_listed", False)
                    and last_state.lower() == "not_listed"):
                not_listed_streak += 1
            else:
                not_listed_streak = 0
            if _ended(rental, provider) or not_listed_streak >= 2:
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
            not_listed_streak = 0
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
        wake_event = threading.Event()
        old_term = None
        old_usr1 = None
        if threading.current_thread() is threading.main_thread():
            def interrupted(signum, frame):
                raise KeyboardInterrupt
            def wake(signum, frame):
                wake_event.set()
            old_term = signal.signal(signal.SIGTERM, interrupted)
            if hasattr(signal, "SIGUSR1"):
                old_usr1 = signal.signal(signal.SIGUSR1, wake)
        try:
            return _watch(provider, cfg, safe_logger(log), wake_event=wake_event)
        finally:
            if old_term is not None:
                signal.signal(signal.SIGTERM, old_term)
            if old_usr1 is not None and hasattr(signal, "SIGUSR1"):
                signal.signal(signal.SIGUSR1, old_usr1)


def _watch(provider, cfg: Config, log, wake_event: threading.Event | None = None) -> int:
    wake_event = wake_event if wake_event is not None else threading.Event()
    has_ssh = getattr(provider, "ssh", True)       # False for a container run: nothing to greet, nothing to stream
    job_streams = follow_streams(cfg.follow)
    commands = {**cfg.streams, **job_streams}
    probes, events = cfg.out / "probes.jsonl", cfg.out / "events.jsonl"
    notifier = Notifier(cfg.notify, cfg.out, provider.name, cfg.rental_id, log)
    state = State(cfg.out, {"provider": provider.name, "rental": cfg.rental_id,
                            "api_base": getattr(provider, "api_base", None)}, cfg.policy())
    d = state.data
    rental = RentalState(**d["rental"]) if d["rental"] else RentalState(cfg.rental_id, "unknown")
    previous_events = read_rows(events)
    read_rows(probes)  # refuse corrupt complete records before any external effect
    if state.resumed and previous_events:
        if d.get("extensions"):
            pol = d["policy"]
            cfg.max_seconds = pol.get("max_seconds")
            cfg.budget_usd = pol.get("budget_usd")
            cfg.hang_seconds = pol.get("hang_seconds")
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
    d["has_hang_source"] = bool(cfg.follow or cfg.progress_path or cfg.progress_probe)
    state.save()

    streams = {}
    stream_starts = {name: 0 for name in commands}
    restart_at = {}
    stopped_streams = []  # streams that hit the restart limit in this process
    # An existing log means this is a reconnect, including a whole-process resume.
    recorded = {name for name in commands if (cfg.out / f"{name}.log").exists()}
    restart_commands = follow_streams(cfg.follow, restart=True)
    gpu_status = GPUs(cfg.idle_util, cfg.gpu_stale_seconds)
    job_activity = {"at": None, "mono": None}
    last_progress_mono = time.monotonic() if d["seen_ok"] else None
    last_progress_sig = None
    progress_confirmed_unchanged = False
    active_since = None
    pending_alerts = queue.Queue()
    provider_observed_at = None
    provider_error = None
    guard_checked_at = time.time()
    idle_count_warned = False
    confirmation = None
    publish_lock = threading.Lock()
    heartbeat_stop = threading.Event()
    process_token = status.process_token(os.getpid())
    lost_since = None  # no observations while stopped; require fresh consecutive failures
    outcome, code = "stopped", EXIT_ENDED
    stream_endpoint = None

    def stop_streams():
        nonlocal stream_endpoint
        for stream in streams.values():
            stream.stop()
        streams.clear()
        stream_endpoint = None
        gpu_status.reset()

    def on_gpu_line(line):
        observed = time.monotonic()
        gpu_status.feed(line, observed)
        # Keep crossings even if a slow provider read outlasts this idle episode.
        for alert in gpu_status.snapshot(observed, alert_seconds=cfg.idle_alert_seconds)[1]:
            pending_alerts.put((now(), job_activity["at"], alert))

    def on_job_line(line):
        # Output is context, not a claim that the job progressed or completed.
        if line.strip() and not line.startswith("tail:"):
            job_activity["at"] = time.time()
            job_activity["mono"] = time.monotonic()

    def publish_snapshot(phase="watching"):
        rows, _ = gpu_status.snapshot(time.monotonic(), rental.gpu_count)
        elapsed = state.elapsed() + max(0, d["started"] - d["billed_from"])
        row = dict(schema="rentguard.status/v1", updated_at=time.time(),
                   watcher_pid=os.getpid(), watcher_token=process_token, watcher_host=socket.gethostname(),
                   stale_after_seconds=max(60, 2 * (cfg.interval + cfg.probe_timeout + 30)),
                   gpu_stale_seconds=cfg.gpu_stale_seconds,
                   provider=provider.name, rental_id=cfg.rental_id, name=rental.name,
                   gpu_count=rental.gpu_count,
                   provider_state=confirmation.get("state_after", rental.state) if confirmation else rental.state,
                   provider_observed_at=provider_observed_at, provider_error=provider_error,
                   guard_checked_at=guard_checked_at,
                   guard_stale_seconds=2 * (cfg.interval + cfg.probe_timeout + getattr(provider, "timeout", 30)),
                   phase=phase, outcome=outcome if phase == "ended" else None,
                   termination_result=confirmation.get("result") if confirmation else None,
                   rate_usd_per_hour=d["rate"],
                    estimated_usd=None if d["rate"] is None else round(d["rate"] * elapsed / 3600, 2),
                    gpus=rows, last_job_output_at=job_activity["at"], streams_stopped=list(stopped_streams),
                    idle_alert_seconds=cfg.idle_alert_seconds,
                    control_supported=True,
                    last_control_id=d.get("last_control_id"),
                    effective_limits={"max_seconds": cfg.max_seconds, "budget_usd": cfg.budget_usd,
                                      "hang_seconds": cfg.hang_seconds},
                    extension_count=len(d.get("extensions") or []),
                    extensions=[
                        {"at": e.get("at"), "reason": e.get("reason"),
                         "max_seconds": (e.get("new") or {}).get("max_seconds"),
                         "budget_usd": (e.get("new") or {}).get("budget_usd"),
                         "hang_seconds": (e.get("new") or {}).get("hang_seconds")}
                        for e in (d.get("extensions") or []) if isinstance(e, dict)
                    ],
                    note=("Idle shutdown unavailable: provider GPU count is unknown; deadline/budget checks still run."
                          if cfg.idle_seconds is not None and not rental.gpu_count else None))
        try:
            status.write(cfg.out, row)
        except OSError as exc:
            log(f"live status unavailable: {exc}")
        while True:
            try:
                observed_at, job_at, g = pending_alerts.get_nowait()
            except queue.Empty:
                break
            share = (d["rate"] * g["idle_seconds"] / 3600 / rental.gpu_count
                     if d["rate"] is not None and rental.gpu_count else None)
            event = dict(event="gpu_idle_alert", at=observed_at, rental_id=cfg.rental_id,
                         gpu=g["index"], idle_seconds=g["idle_seconds"], utilization=g["utilization"],
                         attributed_idle_usd=share, last_job_output_at=job_at)
            try:
                append(events, event)
            except OSError as exc:
                log(f"idle alert could not be saved: {exc}")
            cost = f"; attributed idle cost ~${share:.2f}" if share is not None else ""
            log(f"IDLE ALERT {cfg.rental_id}: at {observed_at}, GPU {g['index']} was at {g['utilization']:g}% for "
                f"{g['idle_seconds'] / 60:.1f} min{cost}; rental state {rental.state}. "
                "Check job progress; this alert does not request termination.")
            notifier.send("idle_alert", gpu=g["index"], idle_seconds=g["idle_seconds"],
                          utilization=g["utilization"], attributed_idle_usd=share, observed_at=observed_at,
                          message=f"GPU {g['index']} idle for {g['idle_seconds'] / 60:.1f} min; "
                                  "check job progress (no termination requested)")

    def publish(phase="watching"):
        # Visibility must never disable the deadline/budget protection path.
        with publish_lock:
            try:
                publish_snapshot(phase)
            except Exception as exc:
                log(f"live status/alerts unavailable: {type(exc).__name__}: {exc}")

    def heartbeat():
        while not heartbeat_stop.wait(STATUS_INTERVAL):
            publish("confirming shutdown" if d["pending"] else "watching")

    reporter = threading.Thread(target=heartbeat, name="rentguard-status", daemon=True)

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
                    gpu_status.reset()
                restart_at[name] = time.monotonic() + STREAM_RESTART_BACKOFF * 2 ** (stream_starts[name] - 1)
                if stream_starts[name] >= STREAM_MAX_STARTS:
                    log(f"{name} stream stopped; restart limit reached")
                    stopped_streams.append(name)
                    try:
                        append(events, {"event": "stream_stopped", "at": now(), "stream": name,
                                        "starts": stream_starts[name]})
                    except OSError as exc:
                        log(f"stream_stopped event could not be saved: {exc}")
                    notifier.send("stream_stopped", stream=name,
                                  message=f"the {name} log stream stopped for good after "
                                          f"{stream_starts[name]} starts; evidence from it is incomplete "
                                          "(check the SSH key and the machine)")
                continue
            if stream_starts[name] >= STREAM_MAX_STARTS or time.monotonic() < restart_at.get(name, 0):
                continue
            path = cfg.out / f"{name}.log"
            if name in recorded:
                remote = restart_commands.get(name, remote)
                with path.open("a") as out:
                    out.write(f"{now()} == stream restarted; lines may be missing or repeated\n")
            argv = cfg.stream_argv(name, remote) if cfg.stream_argv else ssh_argv(
                rental.host, rental.port, rental.user or "root", cfg.key, remote, known_hosts=cfg.out / "known_hosts")
            callback = on_gpu_line if name == "gpu" else on_job_line if name in job_streams else None
            stream = Stream(name, argv, path, on_line=callback)
            stream.start()
            streams[name] = stream
            stream_starts[name] += 1
            recorded.add(name)

    def _write_ack(request_id: str, ack_status: str, **extra) -> None:
        try:
            save_json(cfg.out / "control.ack.json", {"request_id": request_id, "status": ack_status, "at": now(), **extra})
        except OSError as exc:
            log(f"control ack write failed: {exc}")

    def _reject_pending_control(reason: str) -> None:
        ctrl_path = cfg.out / "control.json"
        if not ctrl_path.exists():
            return
        try:
            req = json.loads(ctrl_path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(req, dict):
            return
        rid = req.get("request_id")
        if not isinstance(rid, str) or rid == d.get("last_control_id"):
            return
        d["last_control_id"] = rid
        state.save()
        try:
            append(events, {"event": "extend_rejected", "at": now(), "request_id": rid, "reason": reason})
        except OSError:
            pass
        _write_ack(rid, "rejected", code="state", reason=reason)

    def _apply_control() -> bool:
        ctrl_path = cfg.out / "control.json"
        if not ctrl_path.exists():
            return False
        try:
            req = json.loads(ctrl_path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(req, dict):
            return False
        rid = req.get("request_id")
        if not isinstance(rid, str) or not rid or rid == d.get("last_control_id"):
            return False

        def reject(why: str, code_kind: str = "limit") -> bool:
            d["last_control_id"] = rid
            state.save()
            try:
                append(events, {"event": "extend_rejected", "at": now(), "request_id": rid, "reason": why})
            except OSError:
                pass
            _write_ack(rid, "rejected", code=code_kind, reason=why)
            log(f"extension {rid} rejected: {why}")
            return False

        if d["pending"] is not None or d["finished"]:
            return reject(f"rental is already terminating/ended ({d['pending'] or 'finished'})", code_kind="state")
        if req.get("schema") != "rentguard.control/v1":
            return reject("unsupported control schema", code_kind="state")
        pol_req = req.get("policy")
        if not isinstance(pol_req, dict) or not pol_req:
            return reject("empty control policy")
        unknown = set(pol_req) - {"max_seconds", "budget_usd", "hang_seconds"}
        if unknown:
            return reject(f"immutable or unknown control fields: {sorted(unknown)}")
        for k, v in pol_req.items():
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                return reject(f"{k} must be finite and positive (got {v!r})")
        if "hang_seconds" in pol_req and not d.get("has_hang_source"):
            return reject("cannot enable hang_seconds without --follow or --progress-path")

        old_vals = {"max_seconds": cfg.max_seconds, "budget_usd": cfg.budget_usd, "hang_seconds": cfg.hang_seconds}
        new_max_s = float(pol_req["max_seconds"]) if "max_seconds" in pol_req else cfg.max_seconds
        new_budget = float(pol_req["budget_usd"]) if "budget_usd" in pol_req else cfg.budget_usd
        new_hang_s = float(pol_req["hang_seconds"]) if "hang_seconds" in pol_req else cfg.hang_seconds
        new_vals = {"max_seconds": new_max_s, "budget_usd": new_budget, "hang_seconds": new_hang_s}

        try:
            owner_limits = config.load()["limits"]
        except ValueError as exc:
            return reject(f"invalid rentguard config: {exc}")

        elapsed_s = state.elapsed()
        billed_s = elapsed_s + max(0.0, d["started"] - d["billed_from"])
        spent_usd = (d["rate"] * billed_s / 3600.0) if d["rate"] is not None else 0.0
        if "max_seconds" in pol_req and new_max_s <= elapsed_s:
            return reject(f"new max_seconds ({new_max_s / 60:.1f}m) is at or below elapsed ({elapsed_s / 60:.1f}m)")
        if "budget_usd" in pol_req and d["rate"] is not None and new_budget <= spent_usd:
            return reject(f"new budget (${new_budget:g}) is at or below already spent (${spent_usd:.2f})")
        if new_max_s is not None and owner_limits.get("max_minutes") is not None:
            if new_max_s / 60.0 > float(owner_limits["max_minutes"]) + 1e-9:
                return reject(f"max_minutes ({new_max_s / 60:g}) exceeds ceiling {owner_limits['max_minutes']:g}")
        if new_budget is not None and owner_limits.get("max_budget_usd") is not None:
            if new_budget > float(owner_limits["max_budget_usd"]) + 1e-9:
                return reject(f"budget (${new_budget:g}) exceeds ceiling ${owner_limits['max_budget_usd']:g}")
        if "hang_seconds" in pol_req:
            max_hang = min(MAX_HANG_MINUTES, new_max_s / 60.0) if new_max_s is not None else MAX_HANG_MINUTES
            if new_hang_s / 60.0 > max_hang + 1e-9:
                return reject(f"hang_minutes ({new_hang_s / 60:g}) exceeds max allowed ({max_hang:g})")

        is_raise = any(
            new_vals[k] is not None and old_vals[k] is not None and float(new_vals[k]) > float(old_vals[k]) + 1e-6
            for k in ("max_seconds", "budget_usd", "hang_seconds")
        )
        exts = d.setdefault("extensions", [])
        prior_raises = sum(1 for e in exts if isinstance(e, dict) and e.get("raises", True))
        if is_raise and prior_raises >= MAX_EXTENSIONS_PER_RENTAL:
            return reject(f"already extended {prior_raises} times (maximum {MAX_EXTENSIONS_PER_RENTAL})")

        if "initial_policy" not in d:
            d["initial_policy"] = dict(d["policy"])
        cfg.max_seconds = new_max_s
        cfg.budget_usd = new_budget
        cfg.hang_seconds = new_hang_s
        d["policy"]["max_seconds"] = new_max_s
        d["policy"]["budget_usd"] = new_budget
        d["policy"]["hang_seconds"] = new_hang_s
        d["last_control_id"] = rid
        entry = {
            "at": now(),
            "request_id": rid,
            "old": old_vals,
            "new": new_vals,
            "raises": is_raise,
            "reason": str(req.get("reason") or "").strip()[:240],
            "requested_by": req.get("requested_by"),
            "ceilings": dict(owner_limits),
        }
        if isinstance(req.get("ceilings"), dict):
            entry["caller_ceilings"] = req["ceilings"]
        exts.append(entry)
        state.save()
        append(events, {"event": "extended", **entry})
        publish("watching")
        _write_ack(
            rid,
            "applied",
            old=old_vals,
            new=new_vals,
            effective=new_vals,
            extension_count=len(exts),
            raising_count=prior_raises + (1 if is_raise else 0),
        )
        log(f"extended {cfg.rental_id} ({rid}): {old_vals} -> {new_vals} (reason: {entry['reason']})")
        return True

    def limit():
        nonlocal guard_checked_at
        guard_checked_at = time.time()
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
        reporter.start()
        while True:
            _apply_control()
            publish()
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
                provider_observed_at, provider_error = time.time(), None
                if cfg.idle_seconds is not None and not rental.gpu_count and not idle_count_warned:
                    log("WARNING: idle shutdown unavailable until the provider reports a GPU count; "
                        "deadline/budget checks still run.")
                    idle_count_warned = True
                if current.as_dict() != d["rental"]:
                    d["rental"] = current.as_dict()
                    append(events, {"event": "rental_observed", "at": now(), "rental": d["rental"]})
                if d["rate"] is None and rental.cost_per_hour_cents is not None:
                    d["rate"] = rental.cost_per_hour_cents / 100
                began = summary.parse_time(rental.started_at)
                if began:
                    d["billed_from"] = min(d["billed_from"], began.timestamp())
                state.save()
                if _ended(rental, provider):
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
                provider_error = str(exc)
                provider_state = f"api_error: {exc}"
                log(provider_state)
            if known_state and cfg.budget_usd is not None and d["rate"] is None:
                raise ProviderError("--budget needs an hourly price; pass --rate. Rental may still be billing.")
            due = limit()
            if due:
                outcome = due
                break
            # The same loop covers provisioning, API failures and an accessible machine.
            ssh_ok_now = False
            if not has_ssh:
                # A container run (Modal) has nothing to greet: only the provider's state and the limits apply.
                append(probes, {"at": now(), "probe": {"kind": "no_ssh", "ok": None,
                                                       "detail": "this provider's runs have no SSH endpoint"},
                                "provider_state": provider_state})
            else:
                if rental.host and rental.port:
                    p = probe(rental.host, rental.port, cfg.probe_timeout)
                else:
                    p = ProbeResult("no_endpoint", "provider has not supplied an SSH endpoint", 0)
                append(probes, {"at": now(), "probe": p.as_dict(), "provider_state": provider_state})
                if p.ok:
                    ssh_ok_now = True
                    lost_since = None
                    active_since = None
                    if not d["seen_ok"]:
                        d["seen_ok"] = True
                        last_progress_mono = time.monotonic()
                        append(events, {"event": "first_greeting", "at": now()})
                    start_streams()
                else:
                    lost_since = lost_since if lost_since is not None else time.monotonic() - p.seconds
                    gap = time.monotonic() - lost_since if d["seen_ok"] else state.elapsed()
                    log(f"{now()} no SSH greeting for {gap:.0f} s ({p.kind}); provider says {provider_state}")
                    if not d["seen_ok"] and cfg.active_boot_grace is not None:
                        if rental.state.lower() in ("active", "running") and rental.host and rental.port:
                            active_since = active_since if active_since is not None else time.monotonic()
                            active_gap = time.monotonic() - active_since
                            if active_gap >= cfg.active_boot_grace:
                                log(f"{now()} SSH never came up after rental became active "
                                    f"({active_gap:.0f} s >= {cfg.active_boot_grace:g} s)")
                                outcome = "boot_ssh_unreachable"
                                break
                    if gap >= (cfg.grace if d["seen_ok"] else cfg.boot_grace):
                        outcome = "unreachable"
                        break
            state.save()
            publish()
            due = limit()
            if due:
                outcome = due
                break
            if has_ssh and d["seen_ok"] and (cfg.hang_seconds is not None or cfg.progress_path or cfg.progress_probe):
                if last_progress_mono is None:
                    last_progress_mono = time.monotonic()
                if job_activity["mono"] is not None and job_activity["mono"] > last_progress_mono:
                    last_progress_mono = job_activity["mono"]
                    progress_confirmed_unchanged = False
                uses_path_probe = bool(cfg.progress_path or cfg.progress_probe)
                if uses_path_probe and ssh_ok_now:
                    sig = _probe_progress(rental, cfg)
                    if sig is not None:
                        if last_progress_sig is None:
                            last_progress_sig = sig
                            last_progress_mono = time.monotonic()
                            progress_confirmed_unchanged = False
                        elif sig != last_progress_sig:
                            last_progress_sig = sig
                            last_progress_mono = time.monotonic()
                            progress_confirmed_unchanged = False
                        else:
                            progress_confirmed_unchanged = True
                if cfg.hang_seconds is not None and ssh_ok_now:
                    # Require positive evidence that the node is reachable and unchanged; SSH outages belong to unreachable.
                    follow_alive = any(name in streams and streams[name].proc.poll() is None for name in job_streams)
                    evidence_ok = (progress_confirmed_unchanged if uses_path_probe else follow_alive)
                    if evidence_ok and (time.monotonic() - last_progress_mono) >= cfg.hang_seconds:
                        log(f"{now()} no log or file progress for {time.monotonic() - last_progress_mono:.0f} s "
                            f"(limit {cfg.hang_seconds:g} s)")
                        outcome = "hang"
                        break
            if cfg.idle_seconds is not None and rental.gpu_count:
                rows, _ = gpu_status.snapshot(time.monotonic(), rental.gpu_count)
                if (len(rows) == rental.gpu_count and all(
                        r["idle_seconds"] is not None and r["idle_seconds"] >= cfg.idle_seconds for r in rows)):
                    outcome = "idle"
                    break
            delay = cfg.interval
            if cfg.max_seconds is not None:
                delay = min(delay, max(0, cfg.max_seconds - state.elapsed()))
            if has_ssh and not d["seen_ok"]:
                delay = min(delay, max(0, cfg.boot_grace - state.elapsed()))
                if cfg.active_boot_grace is not None and active_since is not None:
                    delay = min(delay, max(0, cfg.active_boot_grace - (time.monotonic() - active_since)))
            if has_ssh and d["seen_ok"] and cfg.hang_seconds is not None and last_progress_mono is not None:
                delay = min(delay, max(0, cfg.hang_seconds - (time.monotonic() - last_progress_mono)))
            sleep_end = time.monotonic() + delay
            while True:
                rem = sleep_end - time.monotonic()
                if rem <= 0:
                    break
                if wake_event.wait(min(rem, 2.0)):
                    wake_event.clear()
                    if _apply_control():
                        break
                elif (cfg.out / "control.json").exists() and _apply_control():
                    break

        if outcome in ("deadline", "budget", "idle", "hang"):
            notifier.send("limit_reached", reason=REASONS[outcome], terminate=cfg.terminate,
                          message=f"{REASONS[outcome]}; " + ("requesting termination" if cfg.terminate
                                                              else "record only, rental left running"))
        if outcome in REASONS:
            code = CODES[outcome]
            if cfg.terminate or outcome == "external":
                d["pending"] = d["pending"] or outcome
                state.save()
                publish("confirming shutdown")
                _reject_pending_control(f"rental is already terminating ({d['pending']})")
                if (cfg.terminate and not d["requested"] and outcome in ("deadline", "budget", "idle", "hang")
                        and cfg.sync_source and cfg.sync_out and rental.host and rental.port):
                    _pre_terminate_sync(rental, cfg, events, log)
                result = _confirm(provider, cfg, state, log)
                confirmation = result
                provider_error = None if result["result"] in ("confirmed", "in_progress") else result["result"]
                provider_observed_at = time.time() if result["result"] == "confirmed" else None
                append(events, result)
                outcome = d["pending"]
                code = CODES[outcome]
                log(f"terminate {cfg.rental_id}: {result['result']} {result.get('detail', '')}".rstrip())
                if result["result"] not in ("confirmed", "in_progress"):
                    code = EXIT_NOT_CONFIRMED
                    notifier.send("not_confirmed", result=result["result"],
                                  message="termination not confirmed; the rental may still be billing. "
                                          "Check the provider console.")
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
        heartbeat_stop.set()
        if reporter.ident is not None:
            reporter.join()
        stop_streams()
        _reject_pending_control(f"rental has ended ({outcome})")
        publish("ended")
        state.save()
        append(events, {"event": "ended", "at": now(), "outcome": outcome, "exit_code": code})
        if outcome in ("unreachable", "boot_ssh_unreachable"):
            incident.write(cfg.out)
            log(f"incident written to {cfg.out / 'incident.md'}")
            notifier.send("unreachable", incident=str(cfg.out / "incident.md"),
                          message=(REASONS[outcome] if outcome == "boot_ssh_unreachable"
                                   else "rental stopped answering SSH") + "; incident written")
        line = summary.write(cfg.out)["line"]
        log(line)
        notifier.send("ended", outcome=outcome, exit_code=code, line=line, summary=str(cfg.out / "summary.md"))
        notifier.drain()
    return code
