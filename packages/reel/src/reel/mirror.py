"""Copy a run directory from another machine to this one while it trains.

    python -m reel.mirror REMOTE LOCAL [--every 15] [--weights] [--max-seconds N]

REMOTE is anything rsync takes (``host:path/to/run``, or a local path). The small records come every round. Which
snapshot files come is a policy (``wanted``): they are the bulk of the bytes, a few megabytes each for a LoRA
adapter and the size of the model for a full fine-tune.
It stops when the copied record says the run finished or was aborted and one more round has brought nothing new,
or after ``--max-seconds``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

SSH = "ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new"


WEIGHTS_CAP = 2 * 1024 ** 3          # "auto" brings every snapshot home while the whole run's stay under this
POLICIES = ("auto", "all", "ends", "none")


def policy(value) -> str:
    """The weights setting of a plan as a policy. Plans written before there were policies hold true or false."""
    if value is True:
        return "all"
    if value in (False, None):
        return "none"
    return value


def snapshots(local: Path) -> list:
    """The snapshots the copied record lists: ``{"step", "file", "bytes", ...}`` in order."""
    rows = []
    try:
        for line in (local / "spool" / "index.jsonl").read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return [r for r in rows if r.get("file")]


def expected_bytes(local: Path) -> int:
    """What every snapshot of this run will come to, from the record: the ones written so far, or, when the record
    says how many there will be, that many times the size of one."""
    rows = snapshots(local)
    so_far = sum(int(r.get("bytes") or 0) for r in rows)
    try:
        m = json.loads((local / "spool" / "spool.json").read_text())
        planned = int(m["total_steps"]) // int(m["every"]) + 1
        return max(so_far, planned * int(m.get("trainable_bytes") or (rows[0]["bytes"] if rows else 0)))
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return so_far


def wanted(local: Path, how: str, final: bool = False, cap: int = WEIGHTS_CAP):
    """Which snapshot files to copy, from the record already copied: ``True`` for all of them, ``False`` for none,
    or a list of names. ``auto`` is all of them while the run's snapshots stay under ``cap`` and otherwise the two
    ends; ``ends`` is the first snapshot, and the last once the run is over (``final``)."""
    if how == "all":
        return True
    if how == "none":
        return False
    if how == "auto" and expected_bytes(local) <= cap:
        return True
    rows = snapshots(local)
    names = [rows[0]["file"]] if rows else []
    if final and rows and rows[-1]["file"] not in names:
        names.append(rows[-1]["file"])
    return names


def rsync(remote: str, local: Path, weights, timeout: int = 600, ssh: Optional[str] = None,
          exclude: tuple = ()) -> tuple[int, str]:
    """``weights``: true for every snapshot, false for none, or the names of the ones to bring."""
    local.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-az", "--timeout=60", "-e", ssh or SSH, "--exclude", "trainer/", "--exclude", "job-*", "--exclude", "*.lock"]
    for pattern in exclude:
        cmd += ["--exclude", pattern]
    if isinstance(weights, (list, tuple)):
        for name in weights:
            cmd += ["--include", name]
        cmd += ["--exclude", "*.safetensors"]
    elif not weights:
        cmd += ["--exclude", "*.safetensors"]
    out = subprocess.run(cmd + [remote.rstrip("/") + "/", str(local) + "/"], capture_output=True, text=True, timeout=timeout)
    return out.returncode, (out.stderr or "").strip()[-300:]


def copy(remote: str, local: Path, how, ssh: Optional[str] = None, exclude: tuple = (), final: bool = False,
         timeout: Optional[int] = None) -> tuple[int, str]:
    """One round: the records, then the snapshots the policy asks for given what the records now say."""
    how = policy(how)
    code, err = rsync(remote, local, False, timeout=timeout if timeout is not None else 600, ssh=ssh, exclude=exclude)
    want = wanted(local, how, final) if how != "none" else False
    if code == 0 and want:
        code, err = rsync(remote, local, want, timeout=timeout if timeout is not None else 3600, ssh=ssh, exclude=exclude)
    return code, err


def close_record(local: Path, teardown: str, by: str = "terminate") -> bool:
    """A launch record that still says it is running, after the machine was ended from outside (its launch job
    was killed, so it never wrote an ending): say what ended it. Returns whether anything was changed."""
    path = local / "launch.json"
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if record.get("ended_unix") is not None or record.get("state") not in ("launching", "training"):
        return False
    record.update(state="stopped", ending=f"ended by {by}, after the launch job was gone", teardown=teardown, ended_unix=time.time())
    tmp = local / f"launch.json.{os.getpid()}.tmp"                # the launch job may be writing the record too
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)
    return True


def scrub(text: str, names) -> str:
    """``text`` with the value of every passed variable replaced by its name. What a job prints comes back here as
    ``remote-job.log``, which the agent and the page read: a script that prints its environment, or a library that
    logs the key it was given, must not bring a passed key back with it. Values under eight characters are left:
    they are settings (a project name), and replacing a short string everywhere would damage the log."""
    for name in names or []:
        value = os.environ.get(str(name)) or ""
        if len(value) >= 8:
            text = text.replace(value, f"[{name}: hidden by reel]")
    return text


def state(local: Path):
    for name in ("spool.json", "weights.json"):
        try:
            return json.loads((local / "spool" / name).read_text()).get("state")
        except (OSError, ValueError):
            continue
    return None


def outcome(local: Path, exited_ok: bool, record_expected: bool = False) -> tuple:
    """``(finished, note)`` for a launch whose job has ended. A run with a circuitreel record is finished when the
    record says so. A script that keeps no record at all (a measurement, an evaluation, anything that is not a
    watched training run) is judged by its exit code: exit 0 is a finished job, and the note says nothing was
    recorded, so nobody reads "done" as "a training run was checked".

    ``record_expected``: the launch asked for something that needs a record (a template, which always keeps one, or
    a probe after the run). Then exit 0 without a record is not a finished launch: a training script that died
    before circuitreel wrote anything and still exited 0 must not read as done."""
    recorded = state(local)
    if recorded == "finished":
        return True, None
    if recorded is None and exited_ok and record_expected:
        return False, ("the script exited 0 but kept no circuitreel record, and this launch expected one (a template, or "
                       'a probe after the run). For a script that is not a watched training run, launch with probe="none"')
    if recorded is None and exited_ok:
        return True, ("the script exited 0 and kept no circuitreel record, so there is no run to check or probe; "
                      "what it wrote to $REEL_RUN_DIR is in the launch folder")
    return False, None


def fingerprint(local: Path) -> tuple:
    """What has arrived of the run's record. Only the spool counts: this machine writes its own files beside it."""
    spool = local / "spool"
    return tuple(sorted((str(p.relative_to(local)), p.stat().st_size) for p in spool.rglob("*") if p.is_file()))


def deliver(plan: dict, local: Path) -> list:
    """Copy what a job on another machine produced (a probe's record) from where it was mirrored to where it
    belongs. Returns the names that arrived."""
    wanted = plan.get("deliver") or {}
    done = []
    for name in wanted.get("files", []):
        if (local / name).is_file():
            Path(wanted["to"]).mkdir(parents=True, exist_ok=True)
            shutil.copy2(local / name, Path(wanted["to"]) / name)
            done.append(name)
    return done


def loop(remote: str, local: Path, every: float, weights, max_seconds: float, log=print, stop=lambda: False,
         until_exit: bool = False, exclude: tuple = ()) -> str:
    """``until_exit``: the record does not say when this job is over (a probe of a finished run), so only ``stop``,
    which watches the job itself, ends the loop."""
    start, last, settled = time.time(), None, 0
    while True:
        code, err = copy(remote, local, weights, exclude=exclude)
        now = fingerprint(local)
        log(f"{time.strftime('%H:%M:%S')} rsync exit {code}, {len(now)} files" + (f", {err}" if code else ""), flush=True)
        settled = settled + 1 if (now == last and code == 0) else 0
        last = now
        if not until_exit and state(local) in ("finished", "aborted") and settled >= 1:
            return state(local)
        if stop():
            return "stopped"
        if max_seconds and time.time() - start > max_seconds:
            return "timeout"
        time.sleep(every)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reel.mirror")
    ap.add_argument("remote")
    ap.add_argument("local")
    ap.add_argument("--every", type=float, default=15.0)
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    a = ap.parse_args(argv)
    print("mirror ended:", loop(a.remote, Path(a.local), a.every, a.weights, a.max_seconds), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
