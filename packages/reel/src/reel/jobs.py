"""Long jobs: probes, follows, exports, training runs and anything else that takes minutes or hours.

The rules (packages/reel/docs/mcp-design.md, section 4):

* a start call returns at once; the job row is written, with the caller's ``request_id`` and arguments, before any
  process starts, so a repeated call returns the first job and never starts a second one;
* the command runs under ``reel.jobwrap`` in its own session; a job is finished only by its exit file;
* at most one job of a class (``probe``: probe, follow, export; ``train``; ``mirror``) holds a run directory, and a
  job whose state is not known still holds it;
* after a restart nothing is started again: jobs are resolved from their exit file, their process or the lock.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

from . import shapes as S
from .index import Index
from .jobwrap import lock_state, proc_start
from .runs import ReelError

CLASS = {"probe": "probe", "follow": "probe", "export": "probe", "replies": "probe", "train": "train", "mirror": "mirror",
         "launch": "launch", "terminate": "launch"}
LOCK = {"probe": "probe.lock", "train": "train.lock", "mirror": "mirror.lock", "launch": "-"}
HOLDING = ("queued", "running", "unknown")


def _effective_limits(run_dir: Path) -> Optional[dict]:
    """Read current effective limits and extension history for a launch run_dir."""
    def _read_json(p: Path):
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    rec = _read_json(run_dir / "launch.json")
    plan = _read_json(run_dir / "launch-plan.json")
    lim = _read_json(run_dir / "limits.json")
    if not isinstance(rec, dict) and not isinstance(plan, dict):
        return None
    rec = rec if isinstance(rec, dict) else {}
    plan = plan if isinstance(plan, dict) else {}
    lim = lim if isinstance(lim, dict) else {}
    exts = []
    ext_path = run_dir / "extensions.jsonl"
    if ext_path.is_file():
        try:
            for line in ext_path.read_text().splitlines():
                if line.strip():
                    exts.append(json.loads(line))
        except (OSError, ValueError):
            pass
    if not exts and isinstance(rec.get("extensions"), list):
        exts = rec["extensions"]
    return {
        "max_hours": lim.get("max_hours", rec.get("max_hours", plan.get("max_hours"))),
        "budget_usd": lim.get("budget_usd", rec.get("budget_usd", plan.get("budget_usd"))),
        "hang_minutes": lim.get("hang_minutes", rec.get("hang_minutes", plan.get("hang_minutes"))),
        "remote_timeout_s": plan.get("remote_timeout_s"),
        "original_limits": rec.get("original_limits") or {
            "max_hours": plan.get("max_hours"),
            "budget_usd": plan.get("budget_usd"),
            "hang_minutes": plan.get("hang_minutes"),
        },
        "extension_count": len(exts),
        "extensions": [
            {"at": e.get("at"), "reason": e.get("reason"), "old": e.get("old"), "new": e.get("new")}
            for e in exts if isinstance(e, dict)
        ],
    }


def _shape(row: dict, tail: bool = False) -> S.Job:
    log = Path(row["run_dir"]) / f"job-{row['job_id']}.log"
    last = None
    if tail:
        try:
            last = log.read_text(errors="replace").splitlines()[-15:]
        except OSError:
            last = None
    eff = _effective_limits(Path(row["run_dir"])) if row["kind"] == "launch" else None
    return S.Job(job_id=row["job_id"], kind=row["kind"], state=row["state"], run_id=row["run_id"], run_dir=row["run_dir"],
                 request_id=row["request_id"], created_at=row["created_unix"], ended_at=row["ended_unix"],
                 exit_code=row["exit_code"], note=row["note"], caveats=row["caveats"], log=str(log), log_tail=last,
                 effective_limits=eff)


def resolve(index: Index, row: dict) -> dict:
    """Bring one job row up to date from what is on disk and in the process table. Never starts anything."""
    if row["state"] not in HOLDING:
        return row
    run_dir = Path(row["run_dir"])
    done = None
    try:
        done = json.loads((run_dir / f"job-{row['job_id']}.exit").read_text())
    except (OSError, ValueError):
        pass
    if done is not None:
        cancelled = done.get("note") == "cancelled" or row.get("note") == "cancel requested"
        state = "cancelled" if cancelled else ("done" if done["exit_code"] == 0 else "failed")
        index.update_job(row["job_id"], state=state, exit_code=done["exit_code"], ended_unix=done.get("ended_unix"),
                         note=done.get("note") or row.get("note"))
    elif row["pid"]:
        alive = proc_start(row["pid"]) == row["pstart"]
        if alive and row["state"] != "running":
            index.update_job(row["job_id"], state="running")
        elif not alive:
            index.update_job(row["job_id"], state="failed", ended_unix=time.time(),
                             note="its process is gone and it left no exit file")
    else:                                                       # the server died between the spawn and writing the pid
        lock_name = LOCK[CLASS[row["kind"]]]
        state, lock = lock_state(run_dir / lock_name) if lock_name != "-" else ("free", {})
        if state == "live" and lock.get("job_id") == row["job_id"]:
            index.update_job(row["job_id"], state="running", pid=lock.get("pid"), pstart=lock.get("pstart"))
        elif time.time() - row["created_unix"] > 15:
            index.update_job(row["job_id"], state="failed", ended_unix=time.time(), note="it never started")
    return index.job(job_id=row["job_id"])


def refresh(index: Index) -> list[dict]:
    """Resolve every job that could still be running. Returns the ones that just reached an end."""
    ended = []
    for row in index.jobs(states=HOLDING):
        now = resolve(index, row)
        if now["state"] not in HOLDING:
            ended.append(now)
    return ended


def start(index: Index, kind: str, run_dir: str, command: list[str], request_id: str, args: dict,
          run_id: Optional[str] = None, caveats: Optional[list[str]] = None, env: Optional[dict] = None,
          cwd: Optional[str] = None) -> S.Job:
    if not request_id or len(request_id) > 200:
        raise ReelError("request_id is required: any string you choose, the same one if you repeat this call")
    earlier = index.job(request_id=request_id)
    if earlier is not None:
        if earlier["kind"] != kind or earlier["args"] != json.loads(json.dumps(args, sort_keys=True)):
            raise ReelError(f"request_id {request_id!r} was already used for a {earlier['kind']} job with other arguments "
                            f"(job {earlier['job_id']}); use a new request_id for a new job")
        return _shape(resolve(index, earlier))
    refresh(index)
    cls = CLASS[kind]
    if cls != "launch":
        for other in index.jobs(run_dir=str(run_dir), states=HOLDING):
            if CLASS[other["kind"]] == cls:
                raise ReelError(f"job {other['job_id']} ({other['kind']}, {other['state']}) already holds this run; wait for "
                                "it, cancel it, or check job_status if its state is unknown")
        lock = Path(run_dir) / LOCK[cls]
        state, held = lock_state(lock) if lock.parent.exists() else ("free", {})
        if state == "live":
            raise ReelError(f"{lock} is held by job {held.get('job_id')} (process {held.get('pid')}), which this server did "
                            "not start; wait for it to finish")
        if state == "foreign":
            raise ReelError(f"{lock} was taken on another machine ({held.get('host')}), where the job may still be running. "
                            "If it is not, remove that file and call again")
    job_id = "j_" + uuid.uuid4().hex[:10]
    index.add_job(job_id=job_id, request_id=request_id, kind=kind, run_id=run_id, run_dir=str(run_dir), args=args,
                  command=command, state="queued", created_unix=time.time(), caveats=caveats or [])
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    wrapped = [sys.executable, "-m", "reel.jobwrap", job_id, str(run_dir), LOCK[cls], "--", *command]
    child = subprocess.Popen(wrapped, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env={**os.environ, **(env or {})}, cwd=cwd or str(run_dir))
    index.update_job(job_id, state="running", pid=child.pid, pstart=proc_start(child.pid))
    _reap(child)
    return _shape(index.job(job_id=job_id))


def _reap(child) -> None:
    """Collect the wrapper when it exits, so it does not linger as a zombie that still looks alive."""
    import threading
    threading.Thread(target=child.wait, daemon=True).start()


def status(index: Index, job_id: str) -> S.Job:
    row = index.job(job_id=job_id)
    if row is None:
        raise ReelError(f"no job {job_id!r}")
    return _shape(resolve(index, row), tail=True)


def cancel(index: Index, job_id: str) -> S.Job:
    row = index.job(job_id=job_id)
    if row is None:
        raise ReelError(f"no job {job_id!r}")
    row = resolve(index, row)
    if row["state"] in HOLDING and row["pid"] and proc_start(row["pid"]) == row["pstart"]:
        index.update_job(job_id, note="cancel requested")
        try:
            os.killpg(row["pid"], signal.SIGTERM)                # the wrapper passes it on and writes the exit file
        except (ProcessLookupError, PermissionError):
            pass
        for _ in range(50):
            time.sleep(0.1)
            row = resolve(index, index.job(job_id=job_id))
            if row["state"] not in HOLDING:
                break
    return _shape(index.job(job_id=job_id), tail=True)


def for_run(index: Index, run_dir: str) -> list[dict]:
    return [{"job_id": j["job_id"], "kind": j["kind"], "state": j["state"]} for j in
            (resolve(index, r) for r in index.jobs(run_dir=str(run_dir))) if j["state"] in HOLDING]
