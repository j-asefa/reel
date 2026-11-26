"""Copy a run directory from another machine to this one while it trains.

    python -m reel.mirror REMOTE LOCAL [--every 15] [--weights] [--max-seconds N]

REMOTE is anything rsync takes (``host:path/to/run``, or a local path). The small records come every round; the
snapshot files only with ``--weights``, newest first, since they are what following needs and the bulk of the bytes.
It stops when the copied record says the run finished or was aborted and one more round has brought nothing new,
or after ``--max-seconds``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

SSH = "ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new"


def rsync(remote: str, local: Path, weights: bool, timeout: int = 600, ssh: Optional[str] = None) -> tuple[int, str]:
    local.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-az", "--timeout=60", "-e", ssh or SSH, "--exclude", "trainer/", "--exclude", "job-*", "--exclude", "*.lock"]
    if not weights:
        cmd += ["--exclude", "*.safetensors"]
    out = subprocess.run(cmd + [remote.rstrip("/") + "/", str(local) + "/"], capture_output=True, text=True, timeout=timeout)
    return out.returncode, (out.stderr or "").strip()[-300:]


def state(local: Path):
    for name in ("spool.json", "weights.json"):
        try:
            return json.loads((local / "spool" / name).read_text()).get("state")
        except (OSError, ValueError):
            continue
    return None


def fingerprint(local: Path) -> tuple:
    """What has arrived of the run's record. Only the spool counts: this machine writes its own files beside it."""
    spool = local / "spool"
    return tuple(sorted((str(p.relative_to(local)), p.stat().st_size) for p in spool.rglob("*") if p.is_file()))


def loop(remote: str, local: Path, every: float, weights: bool, max_seconds: float, log=print, stop=lambda: False) -> str:
    start, last, settled = time.time(), None, 0
    while True:
        code, err = rsync(remote, local, weights)
        now = fingerprint(local)
        log(f"{time.strftime('%H:%M:%S')} rsync exit {code}, {len(now)} files" + (f", {err}" if code else ""), flush=True)
        settled = settled + 1 if (now == last and code == 0) else 0
        last = now
        if state(local) in ("finished", "aborted") and settled >= 1:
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
