"""Long-lived evidence streams from the rented machine.

Each stream is one ssh process running a command that never ends. Every line is
written locally with the time it arrived, so the evidence survives the machine
dying. When a stream ends, a marker line records when and with what exit code.
"""
from __future__ import annotations

import re
import shlex
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

# root where there is passwordless sudo (Lambda logs in as ubuntu), else whatever the user may read
KERNEL = "sudo -n dmesg -wT 2>/dev/null || dmesg -wT 2>/dev/null || journalctl -kf 2>&1"

# Health readings go on their own `gpuh` line, from a separate query: a driver that
# rejects one of these fields must not cost the utilisation and memory readings.
# Newer drivers name throttle reasons clocks_event_reasons; older ones clocks_throttle_reasons.
HEALTH_FIELDS = ("index,ecc.errors.corrected.volatile.total,clocks.sm,clocks.max.sm,fan.speed,"
                 "{r}.sw_thermal_slowdown,{r}.hw_thermal_slowdown,{r}.sw_power_cap,{r}.hw_power_brake_slowdown")
GPU_HEALTH = (
    '(nvidia-smi --query-gpu=' + HEALTH_FIELDS.format(r="clocks_event_reasons")
    + ' --format=csv,noheader,nounits 2>/dev/null || nvidia-smi --query-gpu='
    + HEALTH_FIELDS.format(r="clocks_throttle_reasons")
    + ' --format=csv,noheader,nounits 2>/dev/null) | sed "s/^/gpuh /"; '
)

GPU = (
    'while true; do '
    'echo "sys load $(cut -d" " -f1-3 /proc/loadavg)'
    ' | mem_avail_mb $(awk \'/MemAvailable/{print int($2/1024)}\' /proc/meminfo)'
    ' | root $(df -h / | awk \'NR==2{print $3"/"$2}\')"; '
    'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw,'
    'ecc.errors.uncorrected.volatile.total,retired_pages.pending,memory.total '
    '--format=csv,noheader,nounits 2>&1 | sed "s/^/gpu /"; '
    + GPU_HEALTH +
    'sleep 5; done'
)

DEFAULT_STREAMS = {"kernel": KERNEL, "gpu": GPU}


GLOB_CHARS = set("*?[")
SAFE_PATTERN = re.compile(r"^[A-Za-z0-9_./~*?\[\]@%+=:,-]+$")


def follow_command(remote_path: str, *, restart: bool = False) -> str:
    """Remote command that prints a file from its start and keeps following it.

    ``tail -F`` waits for a file that does not exist yet and survives it being replaced.
    A pattern (``*``, ``?``, ``[]``) is re-expanded every 5 s, so files that appear later
    are picked up; each line is then prefixed with the file it came from.
    """
    count = "0" if restart else "+1"
    if GLOB_CHARS & set(remote_path):
        if not SAFE_PATTERN.match(remote_path):
            raise ValueError(f"--follow pattern {remote_path!r} may only contain letters, digits and _ . / ~ * ? [ ] @ % + = : , -")
        pattern = '"$HOME"/' + remote_path[2:] if remote_path.startswith("~/") else remote_path
        return ('seen=" "; while true; do for f in ' + pattern + '; do [ -f "$f" ] || continue; '
                'case "$seen" in *" $f "*) ;; *) seen="$seen$f "; '
                f'(tail -n {count} -F "$f" 2>&1 | sed -u "s|^|$f: |") & ;; esac; done; sleep 5; done')
    if remote_path.startswith("~/"):
        target = '"$HOME"/' + shlex.quote(remote_path[2:])
    else:
        target = shlex.quote(remote_path)
    return f"tail -n {count} -F {target} 2>&1"


def follow_streams(remote_paths: list[str], *, restart: bool = False) -> dict[str, str]:
    """Stream names for followed job logs: job, job2, job3, ..."""
    return {("job" if i == 0 else f"job{i + 1}"): follow_command(path, restart=restart) for i, path in enumerate(remote_paths)}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_logger(log):
    """Losing a terminal/pipe must not disable rental protection."""
    def emit(message):
        try:
            log(message)
        except (OSError, ValueError):
            pass
    return emit


def ssh_argv(host: str, port: int, user: str, key: str | None, remote_command: str,
             known_hosts: Path | None = None) -> list[str]:
    """ssh to a rented machine. ``known_hosts`` keeps the host key per watch directory: providers reuse
    addresses across rentals, so a key remembered in the user's known_hosts from an earlier rental makes
    strict checking refuse the new machine and silently empties the record. The first key seen for this
    rental is trusted (accept-new) and must stay the same for the rest of it."""
    argv = ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            "-o", "StrictHostKeyChecking=accept-new"]
    if known_hosts is not None:
        argv += ["-o", f"UserKnownHostsFile={known_hosts}"]
    if key:
        argv += ["-i", key]
    return argv + [f"{user}@{host}", remote_command]


class Stream:
    """Runs ``argv`` and appends its output to ``path``, one timestamped line at a time."""

    def __init__(self, name: str, argv: list[str], path: Path, on_line=None):
        self.name, self.argv, self.path, self.on_line = name, argv, path, on_line
        self.proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        self._thread = threading.Thread(target=self._pump, name=f"stream-{self.name}", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        assert self.proc and self.proc.stdout
        with self.path.open("a", buffering=1) as out:
            for line in self.proc.stdout:
                out.write(f"{now()} {line.rstrip()}\n")
                if self.on_line:
                    self.on_line(line.rstrip())
            code = self.proc.wait()
            self.proc.stdout.close()
            out.write(f"{now()} == stream ended (exit {code})\n")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._thread:
            self._thread.join(timeout=5)


def tail(path: Path, lines: int, skip_markers: bool = True) -> list[str]:
    if not path.exists():
        return []
    rows = path.read_text(errors="replace").splitlines()
    if skip_markers:
        rows = [r for r in rows if "== stream ended" not in r and "== stream restarted" not in r]
    return rows[-lines:]
