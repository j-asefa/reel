"""Sending a run to the experiment tracker a team already uses (Weights & Biases, MLflow, Trackio).

reel does not replace the tracker. What a run's training process logged there stays as it is; this adds what the
tracker would otherwise not have: circuitreel's record of the run (how it ended, which code, the input checks, the
first batch's counts: built and sent by ``circuitreel.integrations.trackers``) and the machine half that only reel
knows (where it ran, for how long, what it cost, how the machine ended).

A run reaches a tracker in one of two ways. Its training process had a tracker run open: circuitreel noted which
(``spool/trackers.json``) and the record goes into that same run. Or it had none, as on a rented machine that was
given no tracker key: then a new tracker run is started from this machine, with the rows the trainer logged, and
``tracked.json`` beside the spool remembers it, so asking again writes to the same tracker run and never starts
a second one.

Tracker credentials are this machine's own (``WANDB_API_KEY``, ``MLFLOW_TRACKING_URI``, ...). Nothing here is sent
anywhere unless a tracker is named by the run, by the call or by ``REEL_TRACKER``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

from . import runs, shapes as S
from .index import Index
from .runs import ReelError

TRACKED = "tracked.json"
KINDS = ("wandb", "mlflow", "trackio")


def machine_section(machine: Optional[dict]) -> Optional[dict]:
    """The machine half of a run as a section of circuitreel's record: numbers, short words and readable lines.
    ``machine`` is ``run_status``'s (rentguard's view, or reel's launch record)."""
    if not machine:
        return None
    launch = machine.get("launch") or (machine if machine.get("source") == "reel.launch" else {})
    cost = machine.get("estimated_usd") if machine.get("estimated_usd") is not None else launch.get("estimated_usd")
    rate = machine.get("rate_usd_per_hour") or launch.get("usd_per_hour")
    started, ended = launch.get("started_unix"), launch.get("ended_unix")
    minutes = round((ended - started) / 60, 2) if started and ended else None
    scalars = {"cost_usd": cost, "usd_per_hour": rate, "machine_minutes": minutes}
    tags = {"provider": machine.get("provider") or launch.get("cloud"), "gpu": launch.get("gpu"), "cluster": launch.get("cluster"),
            "machine_state": machine.get("phase") or launch.get("state"), "ending": machine.get("outcome") or launch.get("ending"),
            "teardown": launch.get("teardown")}
    lines = []
    if tags["provider"]:
        lines.append(f"ran on {tags['provider']}" + (f", {tags['gpu']}" if tags["gpu"] else "")
                     + (f", for {minutes} minutes" if minutes is not None else ""))
    if cost is not None:
        lines.append("nothing was rented (your own cluster), so no cost" if not rate else
                     f"estimated cost ${cost} at ${rate} an hour (a list-price estimate, not the provider's bill)")
    if tags["ending"]:
        lines.append(f"the machine's part ended: {tags['ending']}" + (f"; teardown {tags['teardown']}" if tags["teardown"] else ""))
    return {"scalars": {k: v for k, v in scalars.items() if v is not None},
            "tags": {k: str(v) for k, v in tags.items() if v is not None}, "lines": lines}


def _tracked(run_dir: Path) -> list:
    doc = runs._json(run_dir / TRACKED) or {}
    return [r for r in doc.get("trackers", []) if isinstance(r, dict) and r.get("tracker") in KINDS]


def references(run_dir: Path) -> list:
    """Every tracker run this run is known to be in: those its training process logged to, then those started
    from here. Each says which, under ``"by"``."""
    from circuitreel.integrations import trackers as T
    return ([{**r, "by": "the training process"} for r in T.read_references(run_dir)]
            + [{**r, "by": "reel"} for r in _tracked(run_dir)])


def _same(ref: dict, tracker: str, project: Optional[str], tracking_uri: Optional[str]) -> bool:
    from circuitreel.integrations.trackers import without_login
    return (ref.get("tracker") == tracker and (project is None or ref.get("project") == project)    # a reference holds no login
            and (tracking_uri is None or ref.get("tracking_uri") == without_login(tracking_uri)))


def send(run_dir: Path, machine: Optional[dict], tracker: Optional[str] = None, project: Optional[str] = None,
         tracking_uri: Optional[str] = None) -> dict:
    """Send the record of the run in ``run_dir``. ``tracker`` None: to the tracker runs it is already in (its
    own, and any started from here). Named: to that tracker, into the run started there earlier for the same
    project and address if there is one, else into a new one that also gets the trainer's logged rows.
    ``{"record", "sent", "failed", "created"}``."""
    from circuitreel.integrations import trackers as T
    section = machine_section(machine)
    extra = {"reel": section} if section else None
    if tracker is not None and tracker not in KINDS:
        raise ReelError(f"tracker is one of {', '.join(KINDS)}")
    if tracker is not None and tracker != "mlflow" and tracking_uri:
        raise ReelError("tracking_uri is MLflow's address; W&B and Trackio find theirs from this machine's environment")
    mine = _tracked(run_dir)
    record, sent, failed, created = None, [], [], False

    def one(ref: dict, sink) -> None:
        nonlocal record
        out = T.send_record(run_dir, sinks=[sink], extra=extra)
        record = out["record"]
        T.finish(sink)
        (sent if out["sent"] else failed).append(ref if out["sent"] else {"tracker": ref["tracker"], "error": out["failed"][0]["error"]})

    if tracker is None:
        out = T.send_record(run_dir, extra=extra)                # the training process's own tracker runs
        record, sent, failed = out["record"], list(out["sent"]), list(out["failed"])
        targets = mine
    else:
        targets = [r for r in mine if _same(r, tracker, project, tracking_uri)]
    for ref in targets:
        try:
            # the address as the caller gave it, login and all; the stored reference has none
            one(ref, T.sink_for({**ref, "tracking_uri": tracking_uri} if tracker is not None and tracking_uri else ref))
        except ReelError:
            raise
        except Exception as e:                                   # noqa: BLE001  a tracker that cannot be reached is reported
            failed.append({"tracker": ref["tracker"], "error": f"{type(e).__name__}: {e}"})
    if tracker is not None and not targets:
        try:
            sink, created = T.open_sink(tracker, run_dir, project=project, tracking_uri=tracking_uri)
            if created:
                T.send_rows(run_dir, sink)
            ref = {**(sink.reference() or {"tracker": tracker}), "started_unix": time.time()}
            if project and not ref.get("project"):               # MLflow's reference names the experiment by id
                ref["project"] = project
            runs._atomic(run_dir / TRACKED, {"format": "reel.tracked/1", "trackers": mine + [ref]})   # before sending: once only
            one(ref, sink)
        except ReelError:
            raise
        except Exception as e:                                   # noqa: BLE001
            failed.append({"tracker": tracker, "error": f"{type(e).__name__}: {e}"})
    if record is None:
        record = T.run_record(run_dir, extra)
    return {"record": record, "sent": sent, "failed": failed, "created": created}


def condition_folders(index: Index, target: str) -> list:
    """The folders that hold an experiment's condition records: ``target`` is the request_id of a launch, of a launch
    on several machines (every machine's folder), or a folder on this machine."""
    from . import jobs, orchestrate
    try:
        group = orchestrate.launch_group(index, target)
        found = [Path(r["folder"]) for r in group["launches"] if r["folder"]]
    except ReelError:
        row = index.job(request_id=target)
        found = [Path(row["run_dir"])] if row else ([Path(target).expanduser()] if Path(target).expanduser().is_dir() else [])
    if not found:
        raise ReelError(f"{target!r} is not the request_id of a launch here, nor a folder on this machine")
    return found


def conditions(index: Index, target: str, tracker: Optional[str] = None, project: Optional[str] = None, name: Optional[str] = None,
               tracking_uri: Optional[str] = None) -> dict:
    """circuitreel's check of an experiment's conditions (were they run alike: decoding, machines, code), over the
    folders of a launch, and with ``tracker`` every answer sent there as one run to read and filter."""
    from circuitreel import conditions as C
    folders = condition_folders(index, target)
    if tracker is not None and tracker not in KINDS:
        raise ReelError(f"tracker is one of {', '.join(KINDS)}")
    try:
        report = C.check(folders if len(folders) > 1 else folders[0])
    except ValueError as e:
        raise ReelError(f"{e}. A script writes them with circuitreel.conditions.record into $REEL_RUN_DIR") from e
    out = {"schema": "reel.conditions/1", "as_of": time.time(), "folders": [str(f) for f in folders], "check": report, "sent": None, "failed": None}
    if tracker is not None:
        try:
            out["sent"] = C.send(folders if len(folders) > 1 else folders[0], tracker, project, name or target, tracking_uri)
        except ValueError as e:
            raise ReelError(str(e)) from e
        except Exception as e:                                   # noqa: BLE001  a tracker that cannot be reached is reported
            out["failed"] = {"tracker": tracker, "error": f"{type(e).__name__}: {e}"}
    return out


def send_to_tracker(index: Index, run_id: str, tracker: Optional[str] = None, project: Optional[str] = None,
                    tracking_uri: Optional[str] = None) -> S.Tracked:
    row, run_dir, _, _, _ = runs._open(index, run_id)
    if tracker is None and not references(run_dir):
        raise ReelError("this run is in no tracker yet: its training process had none open and none was started from "
                        'here. Name one: tracker="mlflow", "wandb" or "trackio" (with project, and tracking_uri for MLflow)')
    machine = runs._machine(run_dir, row["rental"], index)
    out = send(run_dir, machine, tracker, project, tracking_uri)
    checks = out["record"]["input_checks"]
    return S.Tracked(run_id=run_id, as_of=time.time(), sent=out["sent"], failed=out["failed"], created=out["created"],
                     state=out["record"].get("state"), warnings=[f["id"] for f in checks["warnings"]],
                     notes=[f["id"] for f in checks["notes"]], not_checked=len(checks["not_checked"]),
                     machine=machine_section(machine))


def after_launch(run_dir: Path, launch: dict) -> Optional[dict]:
    """Called by a launch job when its run has ended: send the record, with the launch as the machine half, to the
    run's own tracker runs, and to ``REEL_TRACKER`` when the owner set one (``mlflow``, ``wandb`` or ``trackio``;
    project from ``REEL_TRACKER_PROJECT``). None when no tracker is named anywhere, which sends nothing."""
    machine = {"source": "reel.launch", **launch}
    named = (os.environ.get("REEL_TRACKER") or "").strip().lower() or None
    have = references(run_dir)
    if not have and not named:
        return None
    out = {"sent": [], "failed": []}
    if have:
        got = send(run_dir, machine)
        out["sent"] += got["sent"]
        out["failed"] += got["failed"]
    if named and not any(r["tracker"] == named for r in have):
        got = send(run_dir, machine, named, os.environ.get("REEL_TRACKER_PROJECT") or None)
        out["sent"] += got["sent"]
        out["failed"] += got["failed"]
    return out


def at_end(run_dir: Path, plan: dict, status: dict, write) -> None:
    """The last thing a launch job does, for every way of launching: ``after_launch``, with its outcome kept in
    the launch record under ``tracker``. A tracker must never fail a launch, so nothing here raises."""
    if plan.get("task") == "probe":                              # a probe of a finished run: the run was sent before
        return
    try:
        status["tracker"] = after_launch(run_dir, status)
    except Exception as e:                                       # noqa: BLE001
        status["tracker"] = {"sent": [], "failed": [{"tracker": "?", "error": f"{type(e).__name__}: {e}"}]}
    write()
