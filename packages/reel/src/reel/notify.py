"""Tell the person at this machine when a run needs them: it finished, it stopped without finishing, it went
quiet, a check found something, or a rental was ended. Read from reel's own event stream, so a run is told the
same way wherever it trained. The desktop notification itself is rentguard's (``notify-send`` or macOS
``osascript``); a ``REEL_NOTIFY`` command, if set, is run with the notice as JSON on stdin (for a phone or chat)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Callable, Optional

from rentguard import notify as desktop

from . import events
from .index import Index

ENDS = ("termination_requested", "terminate", "limit_reached")


def notice(event: dict, name: str = "") -> Optional[dict]:
    """What to tell about one event, or None for the many that need nobody."""
    kind, data, who = event["kind"], event.get("data") or {}, name or "A run"
    if kind == "run_finished":
        return {"title": f"{who} finished training", "body": f"last step {data.get('last_step')}", "urgent": False}
    if kind == "run_aborted":
        return {"title": f"{who} stopped without finishing", "body": "Open it to see where it stopped and why.", "urgent": True}
    if kind == "run_stalled":
        return {"title": f"{who} has gone quiet", "body": event["summary"].split(": ", 1)[-1], "urgent": True}
    if kind == "finding" and event.get("severity") == "warning":
        return {"title": f"{who}: a check found a problem", "body": str(data.get("id")), "urgent": True}
    if kind == "job_finished" and data.get("state") == "failed":
        return {"title": f"{who}: the {data.get('kind')} job failed", "body": f"exit code {data.get('exit_code')}", "urgent": True}
    if kind == "job_finished" and data.get("kind") in ("probe", "export") and data.get("state") == "done":
        return {"title": f"{who}: the {data['kind']} is done", "body": "", "urgent": False}
    if event.get("source") == "rentguard" and kind in ENDS:
        return {"title": f"{who}: the rental is being ended", "body": event["summary"], "urgent": True}
    return None


def since(index: Index, after_seq: Optional[int], limit: int = 200) -> dict:
    """Notices after ``after_seq``. With none given: nothing, and where the stream is now, so that opening the
    app does not replay every run that ever finished."""
    events.sync(index)
    if after_seq is None:
        return {"schema": "reel.notices/1", "notices": [], "next_seq": index.last_seq()}
    rows, out = index.events_after(after_seq, None, None, limit), []
    names = {}
    for e in rows:
        rid = e.get("run_id")
        if rid and rid not in names:
            names[rid] = (index.get_run(rid) or {}).get("name") or ""
        n = notice(e, names.get(rid, ""))
        if n:
            out.append({**n, "seq": e["seq"], "run_id": rid, "kind": e["kind"]})
    return {"schema": "reel.notices/1", "notices": out, "next_seq": rows[-1]["seq"] if rows else after_seq}


def send(n: dict, run=subprocess.run, env=None) -> list[str]:
    """Show one notice; returns the ways it went out. A notification that fails never stops the app."""
    env, went = os.environ if env is None else env, []
    if desktop.desktop_available(env):
        try:
            run(desktop.desktop_message(n["title"], n["body"], n["urgent"], app="Reel"), timeout=10, check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            went.append("desktop")
        except (OSError, subprocess.SubprocessError):
            pass
    command = env.get("REEL_NOTIFY")
    if command:
        try:
            run(command, shell=True, input=json.dumps(n) + "\n", text=True, timeout=30, check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            went.append("command")
        except (OSError, subprocess.SubprocessError):
            pass
    return went


def watch(open_index: Callable[[], Index], stop: threading.Event, every_s: float = 5.0, send=send) -> None:
    """Send each new notice once, until ``stop``. Starts from where the stream is now."""
    index = open_index()
    seq = since(index, None)["next_seq"]
    while not stop.wait(every_s):
        try:
            got = since(index, seq)
        except Exception:                                       # a record caught mid-write: the next round reads it
            continue
        for n in got["notices"]:
            send(n)
        seq = got["next_seq"]


def start(open_index: Callable[[], Index]) -> threading.Event:
    stop = threading.Event()
    threading.Thread(target=watch, args=(open_index, stop), daemon=True).start()
    return stop
