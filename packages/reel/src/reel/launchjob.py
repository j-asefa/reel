"""Drives one rented training run from this machine: launch, copy the records back, tear down.

    python -m reel.launchjob PLAN.json

The machine is torn down in every ending this process lives to see: the run finished, ``max_hours`` passed, the
estimated spend reached the budget, the launch failed, or this job was cancelled. If this process is itself killed
outright, the rental's own limits still apply (the run is under ``timeout`` and the cluster is launched with
autodown when idle), and ``terminate`` tears it down by name.

``launch.json`` in the run directory says what happened, and is rewritten as it goes.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

from . import mirror, track
from .runs import ReelError

GUARDED = ("lambda",)        # the providers `rentguard attach` can watch
GONE = "the machine is gone: it was torn down from outside this job (terminate, or the provider)"
RENTGUARD_ATTACH_TIMEOUT_S = 180.0   # 3 min after `sky launch` (~9 x 20s poll cycles) before unattached guard fails closed
GUARD_FAIL_COPY_TIMEOUT_S = 60       # bounded final sync before teardown when guard fails mid-run


def build_hyperbolic_start_argv(
    binary: str,
    rental_id: str,
    ssh_key: str,
    budget: float,
    max_minutes: int,
    rate: float,
    local_run_dir: str,
    log: str,
    hang_minutes: Optional[float] = None,
) -> list[str]:
    """Single source of truth for Hyperbolic `rentguard start` argv and its preflight flag list."""
    argv = [
        binary, "start",
        "--provider", "hyperbolic",
        f"--rental={rental_id}",
        "--key", ssh_key,
        "--budget", str(budget),
        "--max-minutes", str(max_minutes),
        "--rate", str(rate),
        "--active-boot-grace", "600",
        "--sync-source", "~/reel_run",
        "--sync-out", str(local_run_dir),
        "--follow", log,
    ]
    if hang_minutes:
        argv += ["--hang-minutes", str(float(hang_minutes) + 2.0), "--progress-path", "~/reel_run"]
    return argv


def build_lambda_attach_argv(
    binary: str,
    cloud: str,
    cluster: str,
    max_hours: float,
    key_path: Optional[str] = None,
) -> list[str]:
    """Single source of truth for Lambda `rentguard attach` argv and its preflight flag list."""
    argv = [
        binary, "attach",
        "--provider", str(cloud).lower(),
        f"--name-prefix={cluster}",
        "--every", "20",
        "--until-gone",
        "--give-up-after", str(round(float(max_hours) * 60 + 15, 1)),
        "--follow", "~/sky_logs/*/tasks/*.log",
    ]
    if key_path:
        argv += ["--key", str(key_path)]
    return argv


def build_rentguard_extend_argv(
    binary: str,
    watch_dir: str,
    *,
    max_minutes: Optional[float] = None,
    budget: Optional[float] = None,
    hang_minutes: Optional[float] = None,
    reason: str = "",
    wait_seconds: float = 15.0,
    via: str = "reel",
) -> list[str]:
    """Single source of truth for `rentguard extend` argv and its preflight flag list."""
    argv = [binary, "extend", "--dir", str(watch_dir), "--reason", reason,
            "--wait-seconds", str(wait_seconds), "--via", via]
    if max_minutes is not None:
        argv += ["--max-minutes", str(max_minutes)]
    if budget is not None:
        argv += ["--budget", str(budget)]
    if hang_minutes is not None:
        argv += ["--hang-minutes", str(hang_minutes)]
    return argv


def _flags_from_argv(argv: Iterable[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for token in list(argv)[2:]:
        if token.startswith("--"):
            flag = token.split("=", 1)[0]
            if flag not in seen:
                seen.append(flag)
    return tuple(seen)


def hyperbolic_required_flags(hang_minutes: Optional[float]) -> tuple[str, ...]:
    return _flags_from_argv(
        build_hyperbolic_start_argv(
            "rentguard", "R", "key", 1.0, 60, 1.0, "/tmp", "~/reel_job.log",
            hang_minutes=10.0 if hang_minutes else None,
        )
    )


def lambda_required_flags(include_key: bool = True) -> tuple[str, ...]:
    return _flags_from_argv(
        build_lambda_attach_argv(
            "rentguard", "lambda", "reel-0", 1.0,
            key_path="sky-key" if include_key else None,
        )
    )


def extend_required_flags() -> tuple[str, ...]:
    return _flags_from_argv(
        build_rentguard_extend_argv(
            "rentguard", "/tmp/w", max_minutes=60.0, budget=10.0, hang_minutes=15.0,
            reason="check", wait_seconds=15.0, via="reel",
        )
    )


HYPERBOLIC_START_FLAGS: tuple[str, ...] = hyperbolic_required_flags(None)
HYPERBOLIC_HANG_FLAGS: tuple[str, ...] = tuple(
    f for f in hyperbolic_required_flags(10.0) if f not in HYPERBOLIC_START_FLAGS
)
LAMBDA_ATTACH_FLAGS: tuple[str, ...] = lambda_required_flags(include_key=True)
RENTGUARD_EXTEND_FLAGS: tuple[str, ...] = extend_required_flags()

_FLAG_RE = re.compile(r"--[a-z0-9][a-z0-9-]*")
_FIX_HINT = (
    "do not prepend other environments to PATH; invoke ~/.local/bin/reel, "
    "set REEL_RENTGUARD to a compatible rentguard binary, or re-run ./install.sh --pin origin/main"
)


def _is_exec_file(p: Path) -> bool:
    try:
        return p.is_file() and os.access(p, os.X_OK)
    except OSError:
        return False


def _same_file(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except OSError:
        return a == b


def _managed_install_rentguard_bins() -> list[Path]:
    cands: list[Path] = []
    env_inst = os.environ.get("REEL_INSTALLED")
    if env_inst:
        cands.append(Path(env_inst).expanduser().parent / "bin" / "rentguard")
    prefix_parent = Path(sys.prefix).parent
    if (prefix_parent / "INSTALLED").is_file():
        cands.append(prefix_parent / "bin" / "rentguard")
    return cands


def _is_managed_install_rentguard(binary: Optional[str]) -> bool:
    if not binary:
        return False
    return any(_same_file(binary, str(c)) for c in _managed_install_rentguard_bins() if _is_exec_file(c))


def pinned_install_rentguard() -> Optional[tuple[str, str]]:
    """Return (bin_path, short_commit) if $REEL_HOME/INSTALLED (default ~/.reel/INSTALLED) is a pinned install."""
    home_dir = Path(os.environ.get("REEL_HOME") or "~/.reel").expanduser()
    inst = home_dir / "INSTALLED"
    rg_bin = home_dir / "bin" / "rentguard"
    if not (inst.is_file() and _is_exec_file(rg_bin)):
        return None
    meta: dict[str, str] = {}
    try:
        for line in inst.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    except OSError:
        return None
    if meta.get("mode") != "pinned":
        return None
    commit = meta.get("short_commit") or (meta.get("commit") or "unknown")[:7]
    return str(rg_bin), commit


def is_pinned_rentguard_version(version: Optional[str]) -> bool:
    return bool(version and "(pinned " in version)


def is_editable_rentguard_version(version: Optional[str]) -> bool:
    return bool(version and "(editable " in version)


def allow_unpinned_rentguard() -> bool:
    return os.environ.get("REEL_ALLOW_UNPINNED_RENTGUARD") == "1"


def install_rentguard_bin() -> Optional[str]:
    """Return the `rentguard` belonging to the same installation or venv as the running `reel`, if any."""
    candidates = list(_managed_install_rentguard_bins())
    candidates.append(Path(sys.executable).parent / "rentguard")

    for cand in candidates:
        if _is_exec_file(cand):
            return str(cand)
    return None


def probe_rentguard_version(binary: Optional[str], timeout: float = 10.0) -> Optional[str]:
    """Read `<binary> --version` (first non-empty line), or None if unavailable."""
    if not binary:
        return None
    try:
        out = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    for line in ((out.stdout or "") + "\n" + (out.stderr or "")).splitlines():
        s = line.strip()
        if s:
            return s
    return None


def resolve_rentguard(probe: bool = True) -> dict:
    """Resolve `rentguard` deterministically: REEL_RENTGUARD -> this installation/venv -> PATH (with warning)."""
    install_path = install_rentguard_bin()
    install_is_managed = _is_managed_install_rentguard(install_path)
    path_first = shutil.which("rentguard")
    env_raw = os.environ.get("REEL_RENTGUARD")

    path: Optional[str] = None
    source = "missing"
    warning: Optional[str] = None

    if env_raw is not None and env_raw.strip() != "":
        val = env_raw.strip()
        if val.lower() == "off":
            path = None
            source = "disabled"
        else:
            expanded = os.path.expanduser(val)
            path = (shutil.which(expanded) or expanded) if os.sep not in expanded else expanded
            source = "env"
    elif install_path is not None:
        path = install_path
        source = "install" if install_is_managed else "venv"
    elif path_first is not None:
        path = path_first
        source = "path"
        warning = (
            f"rentguard was not found in this reel installation; falling back to PATH binary {path_first} "
            "(set REEL_RENTGUARD or run ./install.sh to pin it)"
        )

    path_shadow: Optional[str] = None
    shadow_warning: Optional[str] = None
    if install_path and install_is_managed and path_first and not _same_file(path_first, install_path):
        path_shadow = path_first
        shadow_warning = (
            f"a different rentguard appears earlier on PATH ({path_first}) than this installation's own "
            f"({install_path}); reel uses {path or 'none'}, not the PATH copy — do not prepend other "
            "environments to PATH (use REEL_SKY / REEL_RENTGUARD)"
        )

    version = probe_rentguard_version(path) if probe else None
    pinned = is_pinned_rentguard_version(version) if probe else None
    unpinned_allowed = allow_unpinned_rentguard()
    unpinned_warning: Optional[str] = None
    pinned_info = pinned_install_rentguard() if (probe and path and not pinned) else None
    if probe and path and not pinned:
        ver_label = version or "unknown version"
        if pinned_info is not None:
            pin_bin, pin_sha = pinned_info
            hint = (f"a pinned install exists at {pin_bin} ({pin_sha}); invoke ~/.local/bin/reel "
                    f"or point REEL_RENTGUARD at {pin_bin}")
        else:
            hint = "run ./install.sh --pin origin/main from ~/projects/reel and invoke ~/.local/bin/reel"
        override_note = " (allowed via REEL_ALLOW_UNPINNED_RENTGUARD=1)" if unpinned_allowed else ""
        unpinned_warning = (
            f"resolved rentguard at {path} [{source}] is not a pinned build ({ver_label}){override_note}; {hint}"
        )

    return {
        "path": path,
        "source": source,
        "version": version,
        "pinned": pinned,
        "unpinned_allowed": unpinned_allowed,
        "unpinned_warning": unpinned_warning,
        "warning": warning,
        "install_path": install_path,
        "path_first": path_first,
        "path_shadow": path_shadow,
        "shadow_warning": shadow_warning,
    }


def rentguard_bin(sky: str = "") -> Optional[str]:
    """Return the resolved `rentguard` path (or None).

    Intentionally ignores `sky`'s directory so an older `rentguard` in a SkyPilot venv
    cannot silently shadow the pinned installation.
    """
    del sky
    return resolve_rentguard(probe=False)["path"]


def check_rentguard_compatibility(
    binary: Optional[str],
    subcommand: str,
    required_flags: Iterable[str],
    version: Optional[str] = None,
    cloud: str = "",
    source: str = "",
    timeout: float = 15.0,
) -> dict:
    """Verify `<binary> <subcommand> --help` succeeds and lists every flag reel will pass."""
    req = tuple(required_flags)
    where = f" for {cloud} launches" if cloud else ""
    if not binary:
        why = (
            f"rentguard is disabled via REEL_RENTGUARD=off and is required{where}"
            if source == "disabled"
            else f"rentguard was not found and is required{where}"
        )
        return {
            "ok": False,
            "binary": binary,
            "version": version,
            "subcommand": subcommand,
            "missing_flags": list(req),
            "error": why,
            "fix": _FIX_HINT,
        }
    p = Path(binary)
    if not _is_exec_file(p):
        return {
            "ok": False,
            "binary": binary,
            "version": version,
            "subcommand": subcommand,
            "missing_flags": list(req),
            "error": f"rentguard at {binary} does not exist or is not executable",
            "fix": _FIX_HINT,
        }
    try:
        out = subprocess.run(
            [binary, subcommand, "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {
            "ok": False,
            "binary": binary,
            "version": version,
            "subcommand": subcommand,
            "missing_flags": list(req),
            "error": f"could not run `{binary} {subcommand} --help` ({type(e).__name__}: {e})",
            "fix": _FIX_HINT,
        }
    text = (out.stdout or "") + "\n" + (out.stderr or "")
    if out.returncode != 0:
        tail = text.strip().splitlines()[-1] if text.strip() else f"exit {out.returncode}"
        return {
            "ok": False,
            "binary": binary,
            "version": version,
            "subcommand": subcommand,
            "missing_flags": list(req),
            "error": f"`{binary} {subcommand} --help` exited {out.returncode} ({tail[:160]})",
            "fix": _FIX_HINT,
        }
    found = set(_FLAG_RE.findall(text))
    missing = [f for f in req if f not in found]
    if missing:
        ver_note = f" ({version})" if version else ""
        return {
            "ok": False,
            "binary": binary,
            "version": version,
            "subcommand": subcommand,
            "missing_flags": missing,
            "error": (
                f"rentguard at {binary}{ver_note} is incompatible with this reel: "
                f"`{subcommand} --help` is missing required flag(s): {', '.join(missing)}"
            ),
            "fix": _FIX_HINT,
        }
    return {
        "ok": True,
        "binary": binary,
        "version": version,
        "subcommand": subcommand,
        "missing_flags": [],
        "error": None,
        "fix": None,
    }


def require_compatible_rentguard(
    subcommand: str,
    required_flags: Iterable[str],
    cloud: str,
) -> dict:
    """Resolve `rentguard` and raise `ReelError` before renting if missing, incompatible, or unpinned."""
    res = resolve_rentguard()
    chk = check_rentguard_compatibility(
        res["path"],
        subcommand,
        required_flags,
        version=res["version"],
        cloud=cloud,
        source=res["source"],
    )
    res["compatibility"] = chk
    if not chk["ok"]:
        raise ReelError(f"{chk['error']}; nothing was rented. Fix: {chk['fix']}")
    if not res.get("pinned"):
        editable_only = is_editable_rentguard_version(res.get("version")) and pinned_install_rentguard() is None
        if not editable_only and not res.get("unpinned_allowed"):
            ver_label = res.get("version") or "unpinned"
            pinned_info = pinned_install_rentguard()
            if pinned_info is not None:
                pin_bin, pin_sha = pinned_info
                fix = (f"invoke ~/.local/bin/reel or set REEL_RENTGUARD={pin_bin} (pinned {pin_sha}); "
                       "for dev/testing only, set REEL_ALLOW_UNPINNED_RENTGUARD=1")
            else:
                fix = ("run ./install.sh --pin origin/main from ~/projects/reel and invoke ~/.local/bin/reel; "
                       "for dev/testing only, set REEL_ALLOW_UNPINNED_RENTGUARD=1")
            raise ReelError(
                f"rentguard at {res['path']} [{res['source']}] is not a pinned build ({ver_label}); "
                f"nothing was rented. Fix: {fix}"
            )
    return res


def rentguard_watch(cluster: str):
    """``(directory, status)`` of rentguard's watch of this cluster's machine, or ``(None, None)``. rentguard names
    a watch by the provider's rental id; its status carries the machine's name, which starts with the cluster's."""
    home = Path(os.environ.get("RENTGUARD_HOME") or "~/.local/state/rentguard").expanduser() / "watches"
    try:
        found = sorted(home.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    except OSError:
        return None, None
    for path in found:
        try:
            status = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if str(status.get("name") or "").startswith(cluster):
            return str(path.parent), status
    return None, None


def slurm_logs(cluster: str, local: Path) -> str:
    """What the setup and the job printed, from the log files SkyPilot keeps in the launch's home on the cluster."""
    kept = local / "remote-logs"
    code, err = mirror.rsync(f"{cluster}:.sky_clusters/{cluster}-*/sky_logs/*/tasks", kept, True, timeout=120)
    if code != 0:
        return f"\n(the job's log files could not be copied from the cluster: {err})\n"
    return "".join(f"\n== {p.name}\n{p.read_text(errors='replace')}" for p in sorted(kept.glob("*.log")))


def main(argv=None) -> int:
    plan = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    sky = os.environ.get("REEL_SKY", "sky")
    local, cluster = Path(plan["local_run_dir"]), plan["cluster"]
    from . import preflight as _pf
    pf_doc = plan.get("preflight") if isinstance(plan.get("preflight"), dict) else {}
    smoke_rec = _pf.smoke_summary(pf_doc.get("smoke"), preflight_skipped=bool(pf_doc.get("skipped")))
    status = {"format": "reel.launch/1", "cluster": cluster, "cloud": plan["cloud"], "gpu": plan["gpu"],
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None,
              "ending": None, "teardown": None,
              "rentguard_bin": plan.get("rentguard_bin"), "rentguard_version": plan.get("rentguard_version"),
              "rentguard_source": plan.get("rentguard_source"),
              "rentguard_warnings": list(plan.get("rentguard_warnings") or []),
              "rentguard_unpinned_allowed": bool(plan.get("rentguard_unpinned_allowed")),
              "smoke": smoke_rec}
    stopping = {"now": False}

    def write():
        tmp = local / "launch.json.tmp"
        tmp.write_text(json.dumps(status, indent=1) + "\n")
        os.replace(tmp, local / "launch.json")

    def stop(signum, frame):
        stopping["now"] = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    write()
    code = 1
    guard = None
    guard_log = None
    launched = False
    try:
        # rentguard watches the machine from here, in processes of its own that outlive this one: if this job is
        # killed, the owner's limits in rentguard's configuration still end the rental. It is started before the
        # launch so the minutes a machine spends booting are watched too.
        guarded_cloud = (not plan.get("infra")) and str(plan["cloud"]).lower() in GUARDED
        if guarded_cloud:
            res = resolve_rentguard()
            rg = res["path"]
            rg_ver = res["version"]
            rg_src = res["source"]
            if rg and plan.get("rentguard_bin") and _same_file(rg, plan["rentguard_bin"]) and plan.get("rentguard_source"):
                rg_src = plan["rentguard_source"]
            if not rg and plan.get("rentguard_bin") and rg_src != "disabled":
                rg = plan["rentguard_bin"]
                rg_ver = plan.get("rentguard_version") or probe_rentguard_version(rg)
                rg_src = plan.get("rentguard_source") or "plan"
            for w in (res.get("warning"), res.get("unpinned_warning")):
                if w:
                    print(f"reel: warning: {w}", file=sys.stderr, flush=True)
            status.update(rentguard_bin=rg, rentguard_version=rg_ver, rentguard_source=rg_src)
            chk = check_rentguard_compatibility(
                rg, "attach", LAMBDA_ATTACH_FLAGS, version=rg_ver, cloud=str(plan["cloud"]), source=rg_src
            )
            if not chk["ok"]:
                status.update(
                    rentguard=f"did not start: {chk['error']}",
                    state="failed",
                    ending=f"rentguard failed pre-launch check ({chk['error']}); nothing was rented",
                )
                write()
                return 1
            keys = sorted(Path("~/.sky/clients").expanduser().glob("*/ssh/sky-key"), key=lambda p: p.stat().st_mtime)
            # The loop ends itself once the cluster's machine is gone, or if none ever appears: it must not go on
            # asking the provider for this name after a launch job that was killed could no longer stop it.
            cmd = build_lambda_attach_argv(
                rg, str(plan["cloud"]), cluster, float(plan["max_hours"]),
                key_path=str(keys[-1]) if keys else None,
            )
            guard_log = open(local / "rentguard-attach.log", "ab")
            guard = subprocess.Popen(cmd, stdout=guard_log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            status["rentguard"] = "attaching"
            write()
            time.sleep(0.1)
            if guard.poll() is not None:
                where, _ = rentguard_watch(cluster)
                if not where:
                    status.update(
                        rentguard=f"did not start: rentguard attach exited {guard.returncode} before launch (see rentguard-attach.log)",
                        state="failed",
                        ending=(
                            f"rentguard failed to start before launch (attach exited {guard.returncode}); "
                            "nothing was rented"
                        ),
                    )
                    write()
                    return 1
        elif plan.get("infra"):                                 # a Slurm cluster of the owner's: there is no rental
            status["rentguard"] = (f"nothing is rented on Slurm; the allocation's own time limit ({plan.get('slurm_time')}) "
                                   "ends it if this job cannot")
        else:
            rg = rentguard_bin(sky)
            status["rentguard"] = ("not installed here" if not rg else
                                   f"rentguard cannot attach to {plan['cloud']} rentals; only this job's limits apply")
        write()
        down_when_idle = (["--down", "--idle-minutes-to-autostop", str(plan["idle_minutes_to_autodown"])]
                          if plan.get("autodown", True) else [])
        status["autodown"] = bool(down_when_idle)
        # Variables the caller asked to pass (a tracker's key, say): SkyPilot takes each value from this process's
        # environment and keeps it out of its logs. Only the names are in the plan.
        secrets = [x for name in plan.get("pass_env") or [] for x in ("--secret", name)]
        launched = True
        up = subprocess.run([sky, "launch", "-y", "-c", cluster, "--detach-run", *down_when_idle, *secrets,
                             str(local / "task.yaml")])
        if up.returncode != 0:
            status.update(state="failed", ending=f"sky launch exited {up.returncode}")
            return 1
        attach_timeout_s = float(plan.get("rentguard_attach_timeout_s", RENTGUARD_ATTACH_TIMEOUT_S))
        attach_deadline = time.monotonic() + attach_timeout_s
        if guard is not None:
            where, watched = rentguard_watch(cluster)
            if where:
                status.update(rentguard="watching", rentguard_watch_dir=where, rentguard_rental_id=watched.get("rental_id"))
            elif guard.poll() is not None:
                status.update(
                    rentguard=f"did not watch: rentguard attach exited {guard.returncode} (see rentguard-attach.log)",
                    state="failed",
                    ending=(
                        f"rentguard failed to watch the rental (attach exited {guard.returncode}); "
                        "ending rental immediately"
                    ),
                )
                write()
                return 1
        status.update(state="training", training_unix=time.time())
        write()

        def remote_job() -> str:
            """"active", "succeeded", "failed", "gone" or "unknown", from `sky queue`: has the job on the machine
            stopped by itself, and how? "gone": SkyPilot no longer knows the cluster, so something else tore it
            down (`terminate`, or the provider)."""
            try:
                out = subprocess.run([sky, "queue", cluster], capture_output=True, text=True, timeout=90)
            except (OSError, subprocess.SubprocessError):
                return "unknown"
            if "ClusterDoesNotExist" in (out.stdout or "") + (out.stderr or ""):
                return "gone"                                   # it says so with exit code 0 (SkyPilot 0.14.3)
            if out.returncode != 0:
                return "unknown"
            words = set(out.stdout.split())
            if words & {"RUNNING", "PENDING", "SETTING_UP", "INIT"}:
                return "active"
            if words & {"FAILED", "FAILED_SETUP", "FAILED_DRIVER", "CANCELLED"}:
                return "failed"
            return "succeeded" if "SUCCEEDED" in words else "unknown"

        # A probe's job is over when its command exits: the record it was given already says the run finished.
        by_exit, skip = plan.get("until") == "exit", tuple(plan.get("exclude") or ())

        guard_failed = {"now": False}

        def over():
            hours = (time.time() - status["started_unix"]) / 3600
            status["estimated_usd"] = round(hours * plan["usd_per_hour"], 4)
            watched = None
            if guard is not None:
                where, watched = rentguard_watch(cluster)
                if where:
                    status.update(rentguard="watching", rentguard_watch_dir=where, rentguard_rental_id=watched.get("rental_id"))
                elif guard.poll() is not None and status.get("rentguard") != "watching":
                    status["rentguard"] = (
                        f"did not watch: rentguard attach exited {guard.returncode} without watching the machine "
                        "(see rentguard-attach.log)"
                    )
                    status["ending"] = (
                        f"rentguard failed to watch the rental (attach exited {guard.returncode}); ending rental immediately"
                    )
                    guard_failed["now"] = True
                    write()
                    return True
                elif status.get("rentguard") != "watching" and time.monotonic() >= attach_deadline:
                    status["rentguard"] = (
                        f"did not attach within {attach_timeout_s:g} s (see rentguard-attach.log)"
                    )
                    status["ending"] = (
                        f"rentguard failed to attach within {attach_timeout_s:g} s of launch; ending rental immediately"
                    )
                    guard_failed["now"] = True
                    write()
                    return True
            write()
            if watched and watched.get("phase") == "ended" and not stopping["now"]:
                # "rental_ended" is rentguard noticing that the rental is over, not ending it: seen on Lambda, where
                # `terminate` ended a run and this record said rentguard had
                status["ending"] = (GONE + "; rentguard saw the rental end" if watched.get("outcome") == "rental_ended"
                                    else f"rentguard ended the rental ({watched.get('outcome')})")
                return True
            if stopping["now"]:
                status["ending"] = "cancelled"
            elif hours >= plan["max_hours"]:
                status["ending"] = f"max_hours ({plan['max_hours']}) reached"
            elif status["estimated_usd"] >= plan["budget_usd"]:
                status["ending"] = f"the estimated spend reached the budget of ${plan['budget_usd']}"
            elif by_exit:
                result = remote_job()
                if result in ("succeeded", "failed"):
                    status.update(job_result=result, ending=f"the job on the machine {result}")
                elif result == "gone":
                    status["ending"] = GONE
            elif mirror.state(local) not in ("finished", "aborted"):
                result = remote_job()
                if result == "gone":
                    # Found by calling terminate on a real launch: this job went on "training" until max_hours,
                    # copying from a machine that was no longer there.
                    status["ending"] = GONE
                elif result in ("succeeded", "failed"):
                    # The job on the machine is over. Copy once more before judging: it may have finished just now.
                    mirror.copy(plan["remote"], local, plan.get("weights"))
                    if mirror.state(local) not in ("finished", "aborted"):
                        # it exited without closing a record: it failed in setup, or before training began
                        status["ending"] = "the job on the machine ended without a finished run"
            return status["ending"] is not None
        ended = mirror.loop(plan["remote"], local, float(plan.get("copy_every_s", 20.0)), plan.get("weights"),
                            plan["max_hours"] * 3600 + 600, stop=over, until_exit=by_exit, exclude=skip)
        if status["ending"] is None:
            status["ending"] = f"the run's record says {ended}" if ended in ("finished", "aborted") else f"copying ended: {ended}"
        if guard_failed["now"]:
            copy_timeout = int(plan.get("guard_fail_copy_timeout_s", GUARD_FAIL_COPY_TIMEOUT_S))
            try:
                rc, err = mirror.copy(plan["remote"], local, plan.get("weights"), exclude=skip, final=True, timeout=copy_timeout)
                status["final_copy"] = "ok" if rc == 0 else f"failed (rsync exit {rc}: {err[-120:]})"
            except (OSError, subprocess.SubprocessError) as e:
                status["final_copy"] = f"failed ({type(e).__name__}: {e})"
            status["state"] = "failed"
            code = 1
        else:
            mirror.copy(plan["remote"], local, plan.get("weights"), exclude=skip, final=True)   # one last copy before the machine goes
            if plan.get("deliver"):                                  # a probe of a run already here
                status["delivered"] = mirror.deliver(plan, local) if status.get("job_result") == "succeeded" else []
                ended = "finished" if "run.json" in status["delivered"] else "stopped"
            elif by_exit:                                            # a training run, with or without a probe after it
                finished, note = mirror.outcome(local, status.get("job_result") == "succeeded", bool(plan.get("record_expected")))
                if note:
                    status["note"] = note
                ended = "finished" if finished else "stopped"
                status["probed"] = (local / "run.json").is_file()
                status["snapshots_here"] = len(list((local / "spool").glob("*.safetensors")))
            status["state"] = "done" if ended == "finished" else "stopped"
            code = 0 if ended == "finished" else 1
    finally:
        if guard is not None:                                   # the loop that looks for machines; its watches go on
            guard.terminate()
        if guard_log is not None:
            try:
                guard_log.close()
            except OSError:
                pass
        if launched:
            try:                                                    # what the job on the machine printed, before it is gone
                logs = subprocess.run([sky, "logs", cluster, "--no-follow"], capture_output=True, text=True, timeout=180)
                text = (logs.stdout or "") + (logs.stderr or "")
                if plan.get("infra"):
                    # On Slurm `sky logs --no-follow` prints nothing for a job that has ended (seen on SkyPilot 0.14.3),
                    # and teardown removes the files: so read the job's own log files from the shared home.
                    text += slurm_logs(cluster, local)
                (local / "remote-job.log").write_text(mirror.scrub(text, plan.get("pass_env")))
            except (OSError, subprocess.SubprocessError) as e:
                (local / "remote-job.log").write_text(f"could not fetch the job's log: {e}\n")
            for attempt in range(3):
                down = subprocess.run([sky, "down", "-y", cluster])
                status["teardown"] = "ok" if down.returncode == 0 else f"sky down exited {down.returncode} (attempt {attempt + 1})"
                if down.returncode == 0:
                    break
                time.sleep(10)
        else:
            status["teardown"] = "nothing was rented"
        hours = (time.time() - status["started_unix"]) / 3600
        status.update(ended_unix=time.time(), estimated_usd=round(hours * plan["usd_per_hour"], 4))
        if status["state"] in ("launching", "training"):
            status["state"] = "failed"
        write()
        track.at_end(local, plan, status, write)                # the record and the machine half, to the team's tracker
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
