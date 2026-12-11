"""Start a watch that outlives the agent, shell or terminal that asked for it.

The watcher runs as its own process: a transient ``systemd --user`` unit when a
user manager is reachable (restarted after a crash), otherwise a new session.
Limits are checked here, under one lock, so two agents starting watches at the
same time cannot both squeeze under the account total.
"""
from __future__ import annotations

import fcntl
import getpass
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import config, notify as notify_lib, state as state_lib, status
from .providers import ProviderError

MAX_EXTENSIONS_PER_RENTAL = 3
MAX_HANG_MINUTES = 120.0

SECRET_VARS = ("LAMBDA_API_KEY", "HYPERBOLIC_API_TOKEN", "HYPERBOLIC_API_KEY")
PASSED_VARS = ("PYTHONPATH", "RENTGUARD_HOME", "RENTGUARD_CONFIG", "LAMBDA_ENV", "HYPERBOLIC_ENV", "PATH",
               *notify_lib.DESKTOP_VARS, "RENTGUARD_MODAL")
# Normal watch outcomes; only a crash (exit 1) or a signal restarts the unit.
FINAL_EXITS = "0 2 3 4 5 6 8 9 130"


class LimitError(ValueError):
    """A start refused by the owner's limits."""


def unit_name(provider: str, rental: str) -> str:
    return "rentguard-" + re.sub(r"[^A-Za-z0-9_.-]", "_", f"{provider}-{rental}")


def directory(provider: str, rental: str) -> Path:
    return config.watches_dir() / unit_name(provider, rental)[len("rentguard-"):]


def snapshot(path: Path) -> dict | None:
    try:
        row = json.loads((path / "status.json").read_text())
        status.validate(row)
        return row
    except (OSError, ValueError):
        return None


def running(path: Path) -> bool:
    row = snapshot(path)
    return row is not None and status.watcher(row) == "running"


def active() -> list[dict]:
    """Running watches under RENTGUARD_HOME with their committed budgets."""
    rows = []
    root = config.watches_dir()
    if not root.is_dir():
        return rows
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        row = snapshot(path)
        if row is None or status.watcher(row) != "running":
            continue
        try:
            policy = json.loads((path / "watch.json").read_text())["policy"]
            budget = policy.get("budget_usd")
        except (OSError, ValueError, KeyError, TypeError):
            budget = None
        rows.append({"directory": str(path), "provider": row["provider"], "rental_id": row["rental_id"],
                     "budget_usd": budget})
    return rows


def check_limits(limits: dict, budget, max_minutes, watches: list[dict]) -> float:
    """Return committed budget including this rental, or raise LimitError."""
    cfg_path = config.path()
    if budget is None:
        raise LimitError(f"no budget: pass --budget or set limits.default_budget_usd in {cfg_path}")
    if max_minutes is None:
        raise LimitError(f"no time limit: pass --max-minutes or set limits.default_max_minutes in {cfg_path}")
    if limits.get("max_budget_usd") is not None and budget > limits["max_budget_usd"]:
        raise LimitError(
            f"budget ${budget:g} is above the per-rental ceiling ${limits['max_budget_usd']:g} "
            f"(limits.max_budget_usd in {cfg_path}; only the owner may raise it there)")
    if limits.get("max_minutes") is not None and max_minutes > limits["max_minutes"]:
        raise LimitError(
            f"{max_minutes:g} minutes is above the per-rental ceiling {limits['max_minutes']:g} "
            f"(limits.max_minutes in {cfg_path}; only the owner may raise it there)")
    if limits.get("max_rentals") is not None and len(watches) + 1 > limits["max_rentals"]:
        raise LimitError(
            f"{len(watches)} watched rentals already running; the limit is {limits['max_rentals']} "
            f"(limits.max_rentals in {cfg_path}; only the owner may raise it there)")
    committed = sum(w["budget_usd"] or 0 for w in watches) + budget
    if limits.get("total_budget_usd") is not None and committed > limits["total_budget_usd"]:
        raise LimitError(
            f"running watches commit ${committed - budget:g}; adding ${budget:g} exceeds the "
            f"account total ${limits['total_budget_usd']:g} "
            f"(limits.total_budget_usd in {cfg_path}; only the owner may raise it there)")
    return committed


@contextmanager
def start_lock():
    config.home().mkdir(parents=True, exist_ok=True)
    with (config.home() / "start.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def systemd_available() -> bool:
    if not shutil.which("systemd-run"):
        return False
    try:
        return subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True,
                              timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def choose_supervisor(requested: str) -> str:
    secret = [v for v in SECRET_VARS if os.environ.get(v)]
    if requested == "systemd":
        if secret:
            raise ProviderError(f"{secret[0]} is set in the environment, which a systemd unit does not inherit; "
                                "use --env-file or --supervisor session")
        if not systemd_available():
            raise ProviderError("no systemd user manager reachable; use --supervisor session")
        return "systemd"
    if requested == "session" or secret:
        return "session"
    return "systemd" if systemd_available() else "session"


def systemd_argv(unit: str, log: Path, argv: list[str]) -> list[str]:
    cmd = ["systemd-run", "--user", "--collect", "--quiet", "--unit", unit, "--working-directory", os.getcwd(),
           "-p", "Restart=on-failure", "-p", "RestartSec=30", "-p", f"RestartPreventExitStatus={FINAL_EXITS}",
           "-p", "StartLimitIntervalSec=900", "-p", "StartLimitBurst=4",
           "-p", f"StandardOutput=append:{log}", "-p", f"StandardError=append:{log}"]
    for var in PASSED_VARS:
        if os.environ.get(var):
            cmd += ["--setenv", f"{var}={os.environ[var]}"]
    return cmd + ["--", *argv]


def tail(path: Path, lines: int = 15) -> str:
    try:
        return "".join(path.read_text(errors="replace").splitlines(keepends=True)[-lines:])
    except OSError:
        return ""


def spawn(argv: list[str], out: Path, unit: str, supervisor: str, wait_seconds: float) -> dict:
    """Launch the watcher and wait until it has published live status."""
    out.mkdir(parents=True, exist_ok=True)
    log = out / "watcher.log"
    launched = time.time()
    proc = None
    if supervisor == "systemd":
        res = subprocess.run(systemd_argv(unit, log, argv), capture_output=True, text=True, timeout=30)
        if res.returncode:
            raise ProviderError(f"systemd-run failed: {(res.stderr or res.stdout).strip()}")
    else:
        with log.open("a") as f:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        row = snapshot(out)
        if row is not None and row["updated_at"] >= launched - 1:
            if row["phase"] == "ended":
                return {"pid": row.get("watcher_pid"), "phase": "ended", "outcome": row.get("outcome")}
            if status.watcher(row) == "running" and (proc is None or row.get("watcher_pid") == proc.pid):
                return {"pid": row["watcher_pid"], "phase": row["phase"]}
        if proc is not None and proc.poll() is not None:
            raise ProviderError(f"watcher exited with code {proc.returncode} before it started watching:\n"
                                + tail(log))
        if supervisor == "systemd":
            state = subprocess.run(["systemctl", "--user", "is-failed", unit], capture_output=True, text=True)
            if state.stdout.strip() == "failed":
                raise ProviderError("watcher unit failed before it started watching:\n" + tail(log))
        time.sleep(0.2)
    if supervisor == "systemd":
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    elif proc is not None and proc.poll() is None:
        proc.terminate()
    raise ProviderError(f"watcher did not report live status within {wait_seconds:g} s; stopped it:\n" + tail(log))


def start(provider, *, rental: str, watch_args: list[str], budget=None, max_minutes=None, rate=None,
          notify=None, terminate: bool = True, supervisor: str = "auto", wait_seconds: float = 30.0,
          python: str | None = None) -> dict:
    """Check limits, then launch ``rentguard watch`` detached. Returns a JSON-able record."""
    cfg = config.load()
    limits = cfg["limits"]
    budget_explicit = budget is not None
    budget = budget if budget_explicit else limits.get("default_budget_usd")
    max_minutes = max_minutes if max_minutes is not None else limits.get("default_max_minutes")
    # The owner's command and the starting agent's own both run; desktop when there is neither.
    notify = notify_lib.commands(cfg["notify"], notify)
    if not notify and notify_lib.desktop_available():
        notify = [notify_lib.DESKTOP]
    out = directory(provider.name, rental)
    with start_lock():
        if running(out):
            raise LimitError(f"{provider.name} {rental} is already watched ({out})")
        watches = active()
        committed = check_limits(limits, budget, max_minutes, watches)
        current = provider.state(rental)
        if current.rental_id != rental:
            raise ProviderError("provider returned a different rental identity")
        ended = getattr(provider, "ended_states", ("terminated", "preempted"))
        if current.terminated_at or current.state.lower() in ended:
            raise LimitError(f"{provider.name} {rental} has already ended ({current.state})")
        known_rate = rate if rate is not None else (
            current.cost_per_hour_cents / 100 if current.cost_per_hour_cents is not None else None)
        if known_rate is None:
            raise LimitError("the provider reports no hourly price, so the budget cannot be enforced; pass --rate")
        if not budget_explicit and known_rate > 0:
            covered_min = (float(budget) / float(known_rate)) * 60.0
            min_expected = min(float(max_minutes), 60.0)
            if covered_min < min_expected:
                ceiling = limits.get("max_budget_usd")
                ceiling_note = (f"; ceiling limits.max_budget_usd=${ceiling:g} in {config.path()}"
                                if ceiling is not None else "")
                raise LimitError(
                    f"default_budget_usd (${float(budget):g} from {config.path()}) covers only "
                    f"{covered_min:.1f} minutes at ${float(known_rate):g}/h; pass --budget explicitly "
                    f"for this GPU{ceiling_note}")
        argv = [python or sys.executable, "-m", "rentguard", "watch", "--provider", provider.name,
                f"--rental={rental}", "--out", str(out), "--budget", repr(float(budget)),
                "--max-minutes", repr(float(max_minutes)), *watch_args]
        if rate is not None:
            argv += ["--rate", repr(float(rate))]
        for cmd in notify:
            argv += ["--notify", cmd]
        if not terminate:
            argv.append("--no-terminate")
        chosen = choose_supervisor(supervisor)
        unit = unit_name(provider.name, rental)
        started = spawn(argv, out, unit, chosen, wait_seconds)
    record = {"provider": provider.name, "rental": rental, "name": current.name, "directory": str(out),
              "supervisor": chosen, "unit": unit if chosen == "systemd" else None, **started,
              "budget_usd": float(budget), "max_minutes": float(max_minutes), "rate_usd_per_hour": known_rate,
              "committed_budget_usd": round(committed, 2),
              "protection": "terminate" if terminate else "record_only", "notify": len(notify),
              "desktop_notifications": notify_lib.DESKTOP in notify}
    if not notify:
        record["notify_warning"] = ("no notifications configured and no desktop: alerts are only saved in "
                                    "events.jsonl and watcher.log; pass --notify")
    if not terminate:
        record["warning"] = ("record only: rentguard will not end this rental at the budget or time limit; "
                             "you must terminate it yourself")
    return record


def raising_extension_count(extensions: list[dict] | None) -> int:
    """Count extensions that raised at least one limit."""
    n = 0
    for e in extensions or []:
        if not isinstance(e, dict):
            continue
        if "raises" in e:
            if e["raises"]:
                n += 1
        else:
            old, new = e.get("old") or {}, e.get("new") or {}
            if any(
                new.get(k) is not None and old.get(k) is not None and float(new[k]) > float(old[k]) + 1e-6
                for k in ("max_seconds", "budget_usd", "hang_seconds")
            ):
                n += 1
    return n


def _elapsed_from_watch_data(d: dict) -> float:
    elapsed = max(float(d.get("elapsed") or 0.0), time.time() - float(d["started"]))
    if d.get("boot_id") is not None and d.get("boot_id") == state_lib.boot_id():
        elapsed = max(elapsed, float(d.get("elapsed") or 0.0) + time.monotonic() - float(d["saved_mono"]))
    else:
        elapsed = max(elapsed, float(d.get("elapsed") or 0.0) + max(0.0, time.time() - float(d["saved_wall"])))
    return elapsed


def _current_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USER") or str(os.getuid())


def _nudge_watcher(row: dict) -> None:
    if row.get("watcher_host") != socket.gethostname():
        return
    pid = row.get("watcher_pid")
    if type(pid) is not int or pid <= 0 or pid == os.getpid():
        return
    if row.get("watcher_token") is not None and status.process_token(pid) != row["watcher_token"]:
        return
    try:
        os.kill(pid, signal.SIGUSR1)
    except OSError:
        pass


def extend(*, out: Path, max_minutes: float | None = None, budget: float | None = None,
           hang_minutes: float | None = None, reason: str, wait_seconds: float = 15.0,
           via: str = "cli") -> dict:
    """Apply new absolute limits to a running watcher under owner ceilings, waiting for ack."""
    out = Path(out).expanduser().resolve()
    reason_clean = (reason or "").strip()
    if not reason_clean:
        raise ValueError("--reason is required and must be non-empty")
    if len(reason_clean) > 240:
        raise ValueError("--reason must be at most 240 characters")
    if max_minutes is None and budget is None and hang_minutes is None:
        raise ValueError("pass at least one of --max-minutes, --budget, --hang-minutes")
    for name, val in (("max_minutes", max_minutes), ("budget", budget), ("hang_minutes", hang_minutes)):
        if val is not None and (not math.isfinite(val) or val <= 0):
            raise LimitError(f"{name} must be finite and positive (cannot disable a limit with {val!r})")
    if not math.isfinite(wait_seconds) or wait_seconds <= 0:
        raise ValueError("--wait-seconds must be finite and positive")

    cfg = config.load()
    limits = cfg["limits"]
    cfg_path = config.path()

    with start_lock():
        row = snapshot(out)
        if row is None:
            raise ProviderError(f"no valid live status snapshot in {out}")
        wstate = status.watcher(row)
        if wstate != "running":
            raise ProviderError(f"watcher in {out} is not running ({wstate}); cannot extend")
        if row.get("phase") != "watching":
            raise ProviderError(
                f"watcher in {out} is already terminating/ended (phase={row.get('phase')!r}); extension not applied"
            )
        if not row.get("control_supported"):
            raise ProviderError(
                f"running watcher (pid {row.get('watcher_pid')}) was started by an older rentguard version "
                "that does not support live extend; old limits remain in force"
            )
        watch_path = out / "watch.json"
        try:
            d = json.loads(watch_path.read_text())
        except (OSError, ValueError) as exc:
            raise ProviderError(f"cannot read {watch_path}: {exc}") from exc
        if d.get("pending") is not None or d.get("finished"):
            raise ProviderError(
                f"rental is already terminating/ended (pending={d.get('pending')!r}, finished={d.get('finished')!r}); "
                "extension not applied"
            )
        pol = d.get("policy") or {}
        old_max_s = pol.get("max_seconds")
        old_budget = pol.get("budget_usd")
        old_hang_s = pol.get("hang_seconds")

        new_max_s = float(max_minutes) * 60.0 if max_minutes is not None else old_max_s
        new_budget = float(budget) if budget is not None else old_budget
        new_hang_s = float(hang_minutes) * 60.0 if hang_minutes is not None else old_hang_s

        if hang_minutes is not None and old_hang_s is None and not d.get("has_hang_source"):
            raise LimitError("cannot enable --hang-minutes on a watch started without --follow or --progress-path")

        def _same(a, b) -> bool:
            if a is None and b is None:
                return True
            if a is None or b is None:
                return False
            return abs(float(a) - float(b)) <= 1e-6

        old_dict = {"max_seconds": old_max_s, "budget_usd": old_budget, "hang_seconds": old_hang_s}
        new_dict = {"max_seconds": new_max_s, "budget_usd": new_budget, "hang_seconds": new_hang_s}
        exts = list(d.get("extensions") or [])
        if _same(old_max_s, new_max_s) and _same(old_budget, new_budget) and _same(old_hang_s, new_hang_s):
            return {
                "applied": True,
                "idempotent": True,
                "watch_dir": str(out),
                "rental_id": row["rental_id"],
                "old": old_dict,
                "new": new_dict,
                "effective": old_dict,
                "extension_count": len(exts),
                "raising_count": raising_extension_count(exts),
                "reason": reason_clean,
                "ceilings": limits,
            }

        is_raise = any(
            new_dict[k] is not None and old_dict[k] is not None and float(new_dict[k]) > float(old_dict[k]) + 1e-6
            for k in ("max_seconds", "budget_usd", "hang_seconds")
        )
        prior_raises = raising_extension_count(exts)
        if is_raise and prior_raises >= MAX_EXTENSIONS_PER_RENTAL:
            raise LimitError(
                f"rental already used {prior_raises} raising extensions (maximum is {MAX_EXTENSIONS_PER_RENTAL} per rental)"
            )

        elapsed_s = _elapsed_from_watch_data(d)
        billed_elapsed_s = elapsed_s + max(0.0, float(d["started"]) - float(d["billed_from"]))
        rate = d.get("rate")
        already_spent = (float(rate) * billed_elapsed_s / 3600.0) if rate is not None else 0.0

        # Refuse lowering below already-elapsed time or already-spent USD (never terminate by side effect).
        if max_minutes is not None and new_max_s <= elapsed_s:
            raise LimitError(
                f"new max_minutes ({max_minutes:g} min) is at or below already-elapsed time "
                f"({elapsed_s / 60:.1f} min); use terminate to stop a running rental"
            )
        if budget is not None and rate is not None and new_budget <= already_spent:
            raise LimitError(
                f"new budget (${new_budget:g}) is at or below already-spent amount "
                f"(${already_spent:.2f}); use terminate to stop a running rental"
            )

        # Enforce owner ceilings.
        if new_max_s is not None and limits.get("max_minutes") is not None:
            if new_max_s / 60.0 > float(limits["max_minutes"]) + 1e-9:
                raise LimitError(
                    f"{new_max_s / 60.0:g} minutes is above the per-rental ceiling {limits['max_minutes']:g} "
                    f"(limits.max_minutes in {cfg_path}; only the owner may raise it there)"
                )
        if new_budget is not None and limits.get("max_budget_usd") is not None:
            if new_budget > float(limits["max_budget_usd"]) + 1e-9:
                raise LimitError(
                    f"budget ${new_budget:g} is above the per-rental ceiling ${limits['max_budget_usd']:g} "
                    f"(limits.max_budget_usd in {cfg_path}; only the owner may raise it there)"
                )
        if hang_minutes is not None:
            max_hang_allowed = min(MAX_HANG_MINUTES, new_max_s / 60.0) if new_max_s is not None else MAX_HANG_MINUTES
            if float(hang_minutes) > max_hang_allowed + 1e-9:
                raise LimitError(
                    f"hang_minutes ({hang_minutes:g} min) exceeds maximum allowed ({max_hang_allowed:g} min; "
                    f"capped at min(MAX_HANG_MINUTES={MAX_HANG_MINUTES:g}, max_minutes))"
                )

        other_watches = [w for w in active() if Path(w["directory"]).resolve() != out]
        other_committed = sum(float(w["budget_usd"] or 0.0) for w in other_watches)
        this_committed = max(float(new_budget or 0.0), already_spent)
        if limits.get("total_budget_usd") is not None:
            if other_committed + this_committed > float(limits["total_budget_usd"]) + 1e-9:
                raise LimitError(
                    f"other running watches commit ${other_committed:g}; this rental's commitment "
                    f"${this_committed:.2f} (budget ${new_budget or 0:g}, already spent ${already_spent:.2f}) "
                    f"exceeds the account total ${limits['total_budget_usd']:g} "
                    f"(limits.total_budget_usd in {cfg_path}; only the owner may raise it there)"
                )

        ceilings_checked = {
            "max_minutes": limits.get("max_minutes"),
            "max_budget_usd": limits.get("max_budget_usd"),
            "total_budget_usd": limits.get("total_budget_usd"),
            "committed_other_usd": round(other_committed, 4),
            "already_spent_usd": round(already_spent, 4),
            "max_hang_minutes": MAX_HANG_MINUTES,
        }
        request_id = "ext-" + uuid.uuid4().hex[:12]
        req_policy = {}
        if max_minutes is not None:
            req_policy["max_seconds"] = new_max_s
        if budget is not None:
            req_policy["budget_usd"] = new_budget
        if hang_minutes is not None:
            req_policy["hang_seconds"] = new_hang_s
        control = {
            "schema": "rentguard.control/v1",
            "request_id": request_id,
            "requested_at": time.time(),
            "requested_by": {"uid": os.getuid(), "user": _current_user(), "pid": os.getpid(), "via": via},
            "reason": reason_clean,
            "raises": is_raise,
            "policy": req_policy,
            "ceilings": ceilings_checked,
        }
        state_lib.save_json(out / "control.json", control)
        _nudge_watcher(row)

        ack_path = out / "control.ack.json"
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if ack_path.exists():
                try:
                    ack = json.loads(ack_path.read_text())
                except (OSError, ValueError):
                    ack = {}
                if isinstance(ack, dict) and ack.get("request_id") == request_id:
                    if ack.get("status") == "applied":
                        return {
                            "applied": True,
                            "idempotent": False,
                            "request_id": request_id,
                            "watch_dir": str(out),
                            "rental_id": row["rental_id"],
                            "old": ack.get("old", old_dict),
                            "new": ack.get("new", new_dict),
                            "effective": ack.get("effective", new_dict),
                            "extension_count": ack.get("extension_count", len(exts) + 1),
                            "raising_count": ack.get("raising_count", prior_raises + (1 if is_raise else 0)),
                            "reason": reason_clean,
                            "ceilings": ceilings_checked,
                        }
                    why = str(ack.get("reason") or "watcher rejected extension")
                    if ack.get("code") == "limit":
                        raise LimitError(why)
                    raise ProviderError(why)
            cur = snapshot(out)
            if cur is None or status.watcher(cur) != "running" or cur.get("phase") != "watching":
                phase = cur.get("phase") if cur else "missing"
                raise ProviderError(
                    f"watcher is no longer watching (phase={phase!r}); extension not applied"
                )
            time.sleep(0.1)
        raise ProviderError(
            f"watcher did not acknowledge extension within {wait_seconds:g} s; old limits remain in force"
        )


def detach(argv: list[str], out: Path, unit: str, supervisor: str) -> dict:
    """Run a long-lived helper (the attach loop) under the same supervision as watches."""
    out.mkdir(parents=True, exist_ok=True)
    log = out / "attach.log"
    if supervisor == "systemd":
        res = subprocess.run(systemd_argv(unit, log, argv), capture_output=True, text=True, timeout=30)
        if res.returncode:
            raise ProviderError(f"systemd-run failed: {(res.stderr or res.stdout).strip()}")
        return {"supervisor": "systemd", "unit": unit, "log": str(log)}
    with log.open("a") as f:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True)
    time.sleep(1.0)
    if proc.poll() is not None:
        raise ProviderError(f"attach loop exited with code {proc.returncode}:\n" + tail(log))
    return {"supervisor": "session", "pid": proc.pid, "log": str(log)}
