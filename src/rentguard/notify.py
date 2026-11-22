"""Tell someone (usually an agent) that a watch needs attention.

The owner's command runs through the shell with one JSON event on stdin and
``RENTGUARD_EVENT`` / ``RENTGUARD_DIR`` / ``RENTGUARD_EVENT_ID`` in its
environment. Each event is sent once and its result recorded in
``events.jsonl``; a slow or failing command never delays the guard.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .state import append, read_rows
from .streams import now

KINDS = ("idle_alert", "limit_reached", "unreachable", "not_confirmed", "ended", "attach_refused")
TIMEOUT = 30.0


class Notifier:
    def __init__(self, command: str | None, out: Path, provider: str, rental: str, log=print,
                 origin: str | None = None):
        self.command, self.out, self.provider, self.rental, self.log = command, out, provider, rental, log
        self.origin = origin  # who started the watch (free text), so the receiver can route the alert
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        events = out / "events.jsonl"
        # Continue the sequence across restarts so ids stay unique and stable.
        self._seq = sum(1 for e in read_rows(events) if e.get("event") == "notify_queued") if events.exists() else 0

    def send(self, kind: str, **fields) -> str | None:
        if not self.command:
            return None
        assert kind in KINDS, kind
        with self._lock:
            self._seq += 1
            event_id = f"{self.provider}:{self.rental}:{self._seq}"
            event = {"schema": "rentguard.notify/v1", "id": event_id, "kind": kind, "at": now(),
                     "provider": self.provider, "rental_id": self.rental, "origin": self.origin,
                     "directory": str(self.out), **fields}
            try:
                append(self.out / "events.jsonl", {"event": "notify_queued", "at": event["at"], "id": event_id,
                                                   "kind": kind})
            except OSError as exc:
                self.log(f"notification {event_id} not recorded: {exc}")
            t = threading.Thread(target=self._run, args=(event,), name=f"rentguard-notify-{self._seq}", daemon=True)
            self._threads.append(t)
        t.start()
        return event_id

    def _run(self, event: dict) -> None:
        env = {**os.environ, "RENTGUARD_EVENT": event["kind"], "RENTGUARD_DIR": str(self.out),
               "RENTGUARD_EVENT_ID": event["id"]}
        started = time.monotonic()
        try:
            res = subprocess.run(self.command, shell=True, input=json.dumps(event, allow_nan=False), text=True,
                                 capture_output=True, timeout=TIMEOUT, env=env, start_new_session=True)
            row = {"event": "notify_sent" if res.returncode == 0 else "notify_failed", "exit_code": res.returncode}
            if res.returncode:
                row["stderr"] = (res.stderr or "")[-500:]
        except subprocess.TimeoutExpired:
            row = {"event": "notify_failed", "error": f"timed out after {TIMEOUT:g} s"}
        except OSError as exc:
            row = {"event": "notify_failed", "error": str(exc)}
        row.update(at=now(), id=event["id"], kind=event["kind"], seconds=round(time.monotonic() - started, 2))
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
