"""Tell someone (usually an agent) that a watch needs attention.

Each command runs through the shell with one JSON event on stdin (a single line ending in a newline) and
``RENTGUARD_EVENT`` / ``RENTGUARD_DIR`` / ``RENTGUARD_EVENT_ID`` in its
environment. A watch can have several: the owner's configured command and the
one the starting agent passed for its own harness. The word ``desktop`` means a
desktop notification (``notify-send`` or macOS ``osascript``). Each event is sent
once per command and its result recorded in ``events.jsonl``; a slow or failing
command never delays the guard.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .state import append, read_rows
from .streams import now

KINDS = ("idle_alert", "limit_reached", "unreachable", "not_confirmed", "ended", "attach_refused",
         "stream_stopped")
TIMEOUT = 30.0
DESKTOP = "desktop"
# Non-secret variables a desktop notification needs, passed to supervised watchers.
DESKTOP_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR")


def desktop_available(env=None) -> bool:
    env = os.environ if env is None else env
    if sys.platform == "darwin":
        return shutil.which("osascript") is not None
    return shutil.which("notify-send") is not None and any(env.get(v) for v in DESKTOP_VARS[:3])


def desktop_message(title: str, body: str, urgent: bool = False, app: str = "rentguard") -> list[str]:
    """The command that shows one desktop notification on this machine."""
    if sys.platform == "darwin":
        quote = lambda t: '"' + t.replace("\\", "\\\\").replace('"', '\\"') + '"'
        return ["osascript", "-e", f"display notification {quote(body)} with title {quote(title)}"]
    return ["notify-send", f"--app-name={app}", f"--urgency={'critical' if urgent else 'normal'}", title, body]


def desktop_argv(event: dict) -> list[str]:
    title = f"rentguard: {event['kind'].replace('_', ' ')}"
    body = f"{event['provider']} {event['rental_id']}: {event.get('message') or event.get('line') or ''}".strip()
    return desktop_message(title, body, urgent=event["kind"] not in ("idle_alert", "ended"))


def commands(*sources) -> list[str]:
    """Merge command lists or strings, dropping blanks and duplicates, keeping order."""
    out = []
    for src in sources:
        for cmd in ([src] if isinstance(src, str) else (src or [])):
            if cmd and cmd.strip() and cmd not in out:
                out.append(cmd)
    return out


class Notifier:
    def __init__(self, command, out: Path, provider: str, rental: str, log=print):
        self.commands = commands(command)
        self.out, self.provider, self.rental, self.log = out, provider, rental, log
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        events = out / "events.jsonl"
        # Continue the sequence across restarts so ids stay unique and stable.
        self._seq = sum(1 for e in read_rows(events) if e.get("event") == "notify_queued") if events.exists() else 0

    def send(self, kind: str, **fields) -> str | None:
        if not self.commands:
            return None
        assert kind in KINDS, kind
        with self._lock:
            self._seq += 1
            event_id = f"{self.provider}:{self.rental}:{self._seq}"
            event = {"schema": "rentguard.notify/v1", "id": event_id, "kind": kind, "at": now(),
                     "provider": self.provider, "rental_id": self.rental, "directory": str(self.out), **fields}
            try:
                append(self.out / "events.jsonl", {"event": "notify_queued", "at": event["at"], "id": event_id,
                                                   "kind": kind})
            except OSError as exc:
                self.log(f"notification {event_id} not recorded: {exc}")
            threads = [threading.Thread(target=self._run, args=(event, i, cmd), daemon=True,
                                        name=f"rentguard-notify-{self._seq}-{i}")
                       for i, cmd in enumerate(self.commands)]
            self._threads.extend(threads)
        for t in threads:
            t.start()
        return event_id

    def _run(self, event: dict, index: int, command: str) -> None:
        env = {**os.environ, "RENTGUARD_EVENT": event["kind"], "RENTGUARD_DIR": str(self.out),
               "RENTGUARD_EVENT_ID": event["id"]}
        started = time.monotonic()
        try:
            desktop = command == DESKTOP
            res = subprocess.run(desktop_argv(event) if desktop else command, shell=not desktop,
                                 input=json.dumps(event, allow_nan=False) + "\n", text=True,
                                 capture_output=True, timeout=TIMEOUT, env=env, start_new_session=True)
            row = {"event": "notify_sent" if res.returncode == 0 else "notify_failed", "exit_code": res.returncode}
            if res.returncode:
                row["stderr"] = (res.stderr or "")[-500:]
        except subprocess.TimeoutExpired:
            row = {"event": "notify_failed", "error": f"timed out after {TIMEOUT:g} s"}
        except OSError as exc:
            row = {"event": "notify_failed", "error": str(exc)}
        row.update(at=now(), id=event["id"], kind=event["kind"], command=index,
                   seconds=round(time.monotonic() - started, 2))
        try:
            append(self.out / "events.jsonl", row)
        except OSError:
            pass
        if row["event"] == "notify_failed":
            self.log(f"notification {event['id']} ({event['kind']}) failed: {row.get('error') or row.get('stderr', '')}")

    def drain(self, seconds: float | None = None) -> None:
        """Wait (bounded) for queued notifications, e.g. the final ``ended`` one."""
        deadline = time.monotonic() + (TIMEOUT if seconds is None else seconds)
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(max(0, deadline - time.monotonic()))
