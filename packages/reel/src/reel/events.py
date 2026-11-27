"""One ordered stream of what happened, read from the tools' own files each time someone asks.

``sync`` looks at every registered run and adds any event not yet in the index. An event's ``id`` is a hash of
what it is (not of when it was seen), so reading the same files twice, or rebuilding the index, never duplicates
one. The caller holds the cursor: ``wait(after_seq=...)``.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import jobs, runs, shapes as S
from .index import Index


def _id(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _iso(text) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _newest_write(spool: Path) -> Optional[float]:
    times = []
    for name in ("index.jsonl", "loss.jsonl", "trainer_log.jsonl", "spool.json", "weights.json"):
        try:
            times.append((spool / name).stat().st_mtime)
        except OSError:
            pass
    return max(times) if times else None


def _run_events(index: Index, row: dict, now: float) -> None:
    try:
        run_dir, spool, kind, manifest = runs.locate(row["path"])
    except runs.ReelError:
        return
    rid = row["run_id"]

    def add(kind_, key, at, summary, data=None, severity="info", source="circuitreel"):
        index.add_event(_id(rid, kind_, key), at, rid, source, kind_, severity, summary, data or {})

    add("run_started", "", manifest.get("created_unix"), f"{row['name']}: recording started",
        {"kind": kind, "total_steps": manifest.get("total_steps")})
    if kind == "spool":
        for r in runs._rows(spool / "index.jsonl"):
            add("snapshot", r["step"], r.get("taken_unix"), f"snapshot at step {r['step']}", {"step": r["step"]})
    else:
        try:
            for c in sorted(Path(manifest.get("checkpoint_dir") or "").iterdir()):
                m, f = runs.CHECKPOINT.match(c.name), c / "adapter_model.safetensors"
                if m and f.exists():
                    add("snapshot", int(m.group(1)), f.stat().st_mtime, f"checkpoint at step {m.group(1)}",
                        {"step": int(m.group(1)), "at_is_file_time": True})
        except OSError:
            pass
    try:
        from circuitreel.checks import input_checks
        for f in input_checks(runs._records(spool)):
            add("finding", f["id"], None, f"{f['severity']}: {f['id']}", {"id": f["id"], "evidence": f.get("evidence") or {}},
                severity="warning" if f["severity"] == "warning" else "info")
    except Exception:                                           # a record caught mid-write: the next sync reads it
        pass
    for name in ("run.json", "run.live.json"):
        run = runs._json(run_dir / name)
        if not run or "steps" not in run:
            continue
        which = (run.get("run") or {}).get("created_utc") or (run.get("run") or {}).get("id") or ""
        mode = "answers" if (run.get("probe") or {}).get("measurement") == "answers_only" else "full"
        rows = (run.get("answer_summary") or {}).get("rows") or []
        for step in run["steps"]:
            acc = {r["group"]: r.get("accuracy") for r in rows if r["step"] == step}
            add("probe_result", f"{which}|{mode}|{step}", None, f"probed step {step} ({mode})",
                {"step": int(step), "mode": mode, "accuracy": acc})
    state = manifest.get("state")
    if state == "finished":
        add("run_finished", "", manifest.get("closed_unix"), f"{row['name']}: training finished",
            {"last_step": manifest.get("last_step") or manifest.get("total_steps")})
    elif state == "aborted":
        add("run_aborted", "", manifest.get("closed_unix"), f"{row['name']}: the run ended without finishing", {},
            severity="warning")
    elif state == "running":
        newest = _newest_write(spool)
        if newest is not None and now - newest > row["stall_after_s"]:
            add("run_stalled", int(newest), newest + row["stall_after_s"],
                f"{row['name']}: nothing written for {int(now - newest)} s while its record says running",
                {"last_write_at": newest, "stall_after_s": row["stall_after_s"]}, severity="warning")
            for j in index.jobs(run_dir=str(run_dir), states=("running",)):     # a follow has nothing left to follow
                if j["kind"] == "follow" and now - newest > 2 * row["stall_after_s"]:
                    jobs.cancel(index, j["job_id"])
    link = row.get("rental") or {}
    if link.get("watch_dir"):
        for n, e in enumerate(runs._rows(Path(link["watch_dir"]) / "events.jsonl")):
            name = str(e.get("event"))
            if name.startswith("notify") or name == "rental_observed":
                continue
            severity = "warning" if name in ("gpu_idle_alert", "termination_requested", "terminate") else "info"
            detail = e.get("reason") or e.get("outcome") or e.get("message") or ""
            index.add_event(_id(link.get("rental_id"), "rentguard", n, name), _iso(e.get("at")), rid, "rentguard", name,
                            severity, f"rental {link.get('rental_id')}: {name}" + (f" ({detail})" if detail else ""),
                            {k: v for k, v in e.items() if k not in ("event", "at", "rental") and not isinstance(v, (dict, list))})


def sync(index: Index) -> None:
    now = time.time()
    jobs.refresh(index)
    for ended in index.jobs(states=("done", "failed", "cancelled")):      # however the end was noticed, it is told once
        index.add_event(_id(ended["job_id"], "job_finished"), ended["ended_unix"], ended["run_id"], "reel", "job_finished",
                        "info" if ended["state"] == "done" else "warning",
                        f"{ended['kind']} job {ended['job_id']} {ended['state']}",
                        {"job_id": ended["job_id"], "kind": ended["kind"], "state": ended["state"], "exit_code": ended["exit_code"]})
    for job in index.jobs():                                    # a training job's run registers itself once it exists
        if job["kind"] in ("train", "launch") and job["run_id"] is None:
            try:
                reg = runs.register_run(index, job["run_dir"])
                index.update_job(job["job_id"], run_id=reg.run_id)
            except runs.ReelError:
                pass
    for job in index.jobs():                                    # a launch that rentguard watched: link its watch
        if job["kind"] == "launch" and job["run_id"]:
            row, launched = index.get_run(job["run_id"]), runs._json(Path(job["run_dir"]) / "launch.json") or {}
            watch = launched.get("rentguard_watch_dir")
            if row and watch and (row.get("rental") or {}).get("watch_dir") != watch:
                index.put_run(row["run_id"], row["name"], row["kind"], row["path"], row["id_source"],
                              {"provider": launched.get("cloud"), "rental_id": launched.get("rentguard_rental_id") or launched.get("cluster"),
                               "watch_dir": watch}, row["stall_after_s"])
    for row in index.runs():
        _run_events(index, row, now)


def wait(index: Index, after_seq: Optional[int] = None, run_id: Optional[str] = None, kinds: Optional[list[str]] = None,
         timeout_s: float = 30.0, limit: int = 100, sleep=time.sleep) -> S.Events:
    """Events after ``after_seq``, waiting up to ``timeout_s`` for one. ``after_seq=None`` returns none and tells the
    caller where the stream is now, to start listening from."""
    if not 0 <= timeout_s <= 60:
        raise runs.ReelError("timeout_s must be between 0 and 60")
    if run_id is not None and index.get_run(run_id) is None:
        raise runs.ReelError(f"no run with id {run_id!r} is registered here")
    sync(index)
    if after_seq is None:
        return S.Events(as_of=time.time(), epoch=index.epoch, events=[], next_seq=index.last_seq())
    deadline = time.monotonic() + timeout_s
    while True:
        rows = index.events_after(after_seq, run_id, kinds, limit)
        if rows or time.monotonic() >= deadline:
            return S.Events(as_of=time.time(), epoch=index.epoch, events=[S.Event(**r) for r in rows],
                            next_seq=rows[-1]["seq"] if rows else max(after_seq, 0))
        sleep(min(1.0, max(0.05, deadline - time.monotonic())))
        sync(index)
