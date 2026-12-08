"""Start a watch that outlives the agent, shell or terminal that asked for it.

The watcher runs as its own process: a transient ``systemd --user`` unit when a
user manager is reachable (restarted after a crash), otherwise a new session.
Limits are checked here, under one lock, so two agents starting watches at the
same time cannot both squeeze under the account total.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import config, notify as notify_lib, status
from .providers import ProviderError

SECRET_VARS = ("LAMBDA_API_KEY", "HYPERBOLIC_API_TOKEN", "HYPERBOLIC_API_KEY")
PASSED_VARS = ("PYTHONPATH", "RENTGUARD_HOME", "RENTGUARD_CONFIG", "LAMBDA_ENV", "HYPERBOLIC_ENV", "PATH",
               *notify_lib.DESKTOP_VARS, "RENTGUARD_MODAL")
# Normal watch outcomes; only a crash (exit 1) or a signal restarts the unit.
FINAL_EXITS = "0 2 3 4 5 6 8 130"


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
        if current.terminated_at or current.state.lower() in (
                "terminated", "preempted", "stopped", "cancelled", "canceled", "deleted", "expired"):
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
                "--rental", rental, "--out", str(out), "--budget", repr(float(budget)),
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
