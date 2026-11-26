"""Runs one command as a reel job, in its own session, so it outlives the server that started it.

    python -m reel.jobwrap JOB_ID RUN_DIR LOCK_NAME -- COMMAND...

It takes the run directory's lock (when LOCK_NAME is not "-"), runs the command with its output in
``job-<id>.log``, writes its exit status to ``job-<id>.exit`` and removes the lock. The exit file is the only
proof that a job ended: the server resolves a job by it, or by this process being alive.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def proc_start(pid: int):
    """When a process started, as an opaque string that differs for a reused pid; None when there is no such process."""
    try:
        with open(f"/proc/{pid}/stat") as f:                     # Linux: field 22, after the parenthesised name
            return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        pass
    try:                                                        # macOS and others
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def read_lock(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def lock_state(path: Path) -> tuple[str, dict]:
    """``("free" | "live" | "stale" | "foreign", lock)``. Stale: it names this host and no such process exists.
    Foreign: it names another host, where the job may be alive; it is never replaced automatically."""
    lock = read_lock(path)
    if lock is None:
        return ("free" if not path.exists() else "stale"), {}
    if lock.get("host") != socket.gethostname():
        return "foreign", lock
    alive = lock.get("pid") and proc_start(int(lock["pid"])) == lock.get("pstart")
    return ("live" if alive else "stale"), lock


def take_lock(path: Path, job_id: str) -> None:
    me = {"job_id": job_id, "host": socket.gethostname(), "pid": os.getpid(), "pstart": proc_start(os.getpid()),
          "taken_unix": time.time()}
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                json.dump(me, f)
            return
        except FileExistsError:
            state, lock = lock_state(path)
            if state == "stale":
                path.unlink(missing_ok=True)
                continue
            raise SystemExit(f"{path} is held by job {lock.get('job_id')} on {lock.get('host')} ({state})")
    raise SystemExit(f"could not take {path}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    job_id, run_dir, lock_name = argv[:3]
    command = argv[argv.index("--") + 1:]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = None if lock_name == "-" else run_dir / lock_name
    exit_file, log = run_dir / f"job-{job_id}.exit", run_dir / f"job-{job_id}.log"
    code, note = 1, None
    try:
        if lock is not None:
            take_lock(lock, job_id)
        with open(log, "ab") as out:
            child = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

            def stop(signum, frame):                            # a cancel: pass it on, then report it
                nonlocal note
                note = "cancelled"
                child.terminate()
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            code = child.wait()
    except SystemExit as e:
        note, code = str(e), 75
    except OSError as e:
        note, code = f"could not start: {e}", 127
    finally:
        tmp = exit_file.with_name(exit_file.name + ".tmp")
        tmp.write_text(json.dumps({"job_id": job_id, "exit_code": code, "ended_unix": time.time(), "note": note}) + "\n")
        os.replace(tmp, exit_file)
        if lock is not None and (read_lock(lock) or {}).get("job_id") == job_id:
            lock.unlink(missing_ok=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
