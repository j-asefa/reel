"""Runs: registering them, and reading what circuitreel recorded. Plain functions that return the shapes in
``reel.shapes``; the MCP server and (later) the app's HTTP API both call these.

Three kinds of directory exist (packages/reel/docs/mcp-design.md):

* a **spool run** has ``spool/spool.json`` and circuitreel's own snapshots;
* a **checkpoint run** has ``spool/weights.json`` and points at the Trainer's ``checkpoint-N`` folders;
* an **unwatched run** is a Trainer output directory never recorded with ``watch``. It is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Optional

from . import shapes as S
from .index import Index

SPOOL_MANIFEST, WEIGHTS_RECORD, ID_FILE = "spool.json", "weights.json", "run_id.json"
CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


class ReelError(ValueError):
    """Something the caller can act on. The message is shown to the agent as it is."""


# ------------------------------------------------------------------ files
def _json(path: Path) -> Optional[dict]:
    """A JSON file, or None when it is absent or caught mid-write."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _rows(path: Path) -> list[dict]:
    """The complete lines of a JSON-lines file. A last line still being appended is left out."""
    try:
        text = path.read_text()
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            break
    return out


def _atomic(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ locating and identity
def locate(path) -> tuple[Path, Path, str, dict]:
    """``(run_dir, spool, kind, manifest)`` for a run directory or its spool; raises ``ReelError`` for anything else."""
    p = Path(path).expanduser()
    if not p.is_dir():
        raise ReelError(f"{p} is not a directory on this machine")
    for run_dir, spool in ((p, p / "spool"), (p.parent, p)):
        for name, kind in ((SPOOL_MANIFEST, "spool"), (WEIGHTS_RECORD, "checkpoint")):
            if (spool / name).exists():
                manifest = _json(spool / name)
                if manifest is None:
                    raise ReelError(f"{spool / name} could not be read; if the run is just starting, try again")
                return run_dir.resolve(), spool.resolve(), kind, manifest
    if any(CHECKPOINT.match(c.name) for c in p.iterdir() if c.is_dir()):
        raise ReelError(
            f"{p} holds a Trainer's checkpoints but was not recorded with circuitreel.watch, so there is no record of "
            "the trainer's base model and this server does not take it yet. Probe it directly with "
            "`circuitreel probe --checkpoints DIR --dtype ...`.")
    raise ReelError(f"{p} is not a circuitreel run directory: no spool/{SPOOL_MANIFEST} or spool/{WEIGHTS_RECORD} in it")


def identity(spool: Path, kind: str, manifest: dict, assign: bool = True) -> tuple[Optional[str], str]:
    """``(run_id, source)``. ``manifest``: written by ``watch``. ``derived``: from the creation time and frozen-weight
    fingerprint that every ``spool.json`` has, so copies on other machines derive the same id. ``assigned``: a
    ``weights.json`` written before ``watch`` recorded an id has nothing unique in it, so the id is made here and
    kept in ``spool/run_id.json``, which copies made afterwards carry."""
    if manifest.get("run_id"):
        return str(manifest["run_id"]), "manifest"
    if kind == "spool" and manifest.get("created_unix") is not None and manifest.get("base_fingerprint"):
        key = f"{manifest['created_unix']!r}|{manifest['base_fingerprint']}"
        return hashlib.sha256(key.encode()).hexdigest()[:12], "derived"
    kept = _json(spool / ID_FILE)
    if kept and kept.get("run_id"):
        return str(kept["run_id"]), "assigned"
    if not assign:
        return None, "assigned"
    run_id = uuid.uuid4().hex[:12]
    _atomic(spool / ID_FILE, {"format": "reel.run_id/1", "run_id": run_id, "assigned_unix": time.time(),
                              "why": "this run's record was written before circuitreel recorded a run id"})
    return run_id, "assigned"


# ------------------------------------------------------------------ reading a run
def _training(spool: Path, kind: str, manifest: dict) -> S.Training:
    t = S.Training(state=manifest.get("state"), total_steps=manifest.get("total_steps"),
                   trainer_host=manifest.get("trainer_host"), trainer_device=manifest.get("trainer_device"),
                   code=manifest.get("code"))
    losses = _rows(spool / "loss.jsonl")
    if losses:
        t.step, t.loss, t.loss_at = losses[-1].get("step"), losses[-1].get("loss"), losses[-1].get("unix")
    if kind == "spool":
        index = _rows(spool / "index.jsonl")
        if index:
            t.last_snapshot_step, t.last_snapshot_at = index[-1].get("step"), index[-1].get("taken_unix")
            t.last_snapshot_at_source = "recorded" if t.last_snapshot_at is not None else None
    else:
        newest = _newest_checkpoint(manifest.get("checkpoint_dir"))
        if newest:
            t.last_snapshot_step, t.last_snapshot_at, t.last_snapshot_at_source = newest[0], newest[1], "file_time"
    if t.step is None:
        t.step = t.last_snapshot_step if t.last_snapshot_step is not None else manifest.get("last_step")
    return t


def _newest_checkpoint(checkpoint_dir) -> Optional[tuple[int, float]]:
    """The highest finished ``checkpoint-N`` under the Trainer's output directory, when that directory is visible
    here (the record holds the training machine's path), with its adapter file's modification time."""
    try:
        d = Path(checkpoint_dir)
        found = []
        for c in d.iterdir():
            m = CHECKPOINT.match(c.name)
            f = c / "adapter_model.safetensors"
            if m and f.exists():
                found.append((int(m.group(1)), f.stat().st_mtime))
        return max(found) if found else None
    except (OSError, TypeError):
        return None


def _probe(path: Path) -> Optional[S.Probe]:
    """One probe record as the reply shape. ``run.json`` is the last probe that finished; ``run.live.json`` is the
    record so far of one that is running, or that stopped partway and has not been replaced by the next probe."""
    run = _json(path)
    if not run or "steps" not in run:
        return None
    probe, info = run.get("probe") or {}, run.get("run") or {}
    measurement = probe.get("measurement")
    if measurement is None:                                      # a record from before the field existed
        measurement = "answers_only" if not (run.get("interventions") or {}).get("list") else "interventions"
    steps = [int(s) for s in run["steps"]]
    rows = ((run.get("answer_summary") or {}).get("rows")) or []
    newest = max((r["step"] for r in rows), default=None)
    groups = [S.ProbeGroup(**{k: r.get(k) for k in S.ProbeGroup.model_fields}) for r in rows if r["step"] == newest]
    kept = info.get("retention") or None
    return S.Probe(state=(run.get("status") or {}).get("state"), mode="answers" if measurement == "answers_only" else "full",
                   steps=steps[-200:], groups=groups,
                   chat_retention=S.ChatRetention(**{k: kept.get(k) for k in S.ChatRetention.model_fields}) if kept else None)


def _records(spool: Path) -> dict:
    from circuitreel.offline import read_training_records
    return read_training_records(spool)


def _summary(row: dict) -> S.RunSummary:
    try:
        _, spool, kind, manifest = locate(row["path"])
        t = _training(spool, kind, manifest)
        return S.RunSummary(run_id=row["run_id"], name=row["name"], kind=kind, state=t.state, step=t.step,
                            total_steps=t.total_steps, path=row["path"])
    except ReelError:
        return S.RunSummary(run_id=row["run_id"], name=row["name"], kind=row["kind"], path=row["path"], available=False)


def _open(index: Index, run_id: str) -> tuple[dict, Path, Path, str, dict]:
    row = index.get_run(run_id)
    if row is None:
        raise ReelError(f"no run with id {run_id!r} is registered here; list_runs shows the ones that are")
    try:
        run_dir, spool, kind, manifest = locate(row["path"])
    except ReelError as e:
        raise ReelError(f"run {run_id} was registered at {row['path']}, which can no longer be read ({e}). "
                        "Register it again from where it is now.") from e
    return row, run_dir, spool, kind, manifest


# ------------------------------------------------------------------ the tools
def register_run(index: Index, path: str, name: Optional[str] = None, rental: Optional[dict] = None,
                 stall_after_s: float = 600.0) -> S.Registered:
    run_dir, spool, kind, manifest = locate(path)
    if rental is not None and not rental.get("rental_id"):
        raise ReelError('rental needs a "rental_id" (and usually a "provider" and rentguard\'s "watch_dir")')
    if stall_after_s <= 0:
        raise ReelError("stall_after_s must be positive")
    run_id, source = identity(spool, kind, manifest)
    before = index.get_run(run_id)
    link = rental or (before or {}).get("rental") or manifest.get("rental")
    known = index.put_run(run_id, name or (before or {}).get("name") or run_dir.name, kind, str(run_dir), source,
                          link, stall_after_s)
    return S.Registered(as_of=time.time(), run_id=run_id, id_source=source, already_registered=known,
                        run=_summary(index.get_run(run_id)))


def list_runs(index: Index, state: Optional[str] = None) -> S.RunList:
    runs = [_summary(r) for r in index.runs()]
    if state is not None:
        runs = [r for r in runs if r.state == state]
    return S.RunList(as_of=time.time(), runs=runs)


def run_status(index: Index, run_id: str) -> S.RunStatus:
    row, run_dir, spool, kind, manifest = _open(index, run_id)
    from circuitreel.checks import input_checks
    fired = input_checks(_records(spool))
    held = _jobs(index, run_dir)
    live = _probe(run_dir / "run.live.json")
    if live is not None:                                        # whose is it: a job of this server, or nobody we know
        live.job_state = next((j["state"] for j in held if j["kind"] in ("probe", "follow")), None)
    return S.RunStatus(run_id=run_id, name=row["name"], kind=kind, as_of=time.time(),
                       training=_training(spool, kind, manifest),
                       findings=S.FindingCounts(warnings=sum(f["severity"] == "warning" for f in fired),
                                                notes=sum(f["severity"] == "note" for f in fired)),
                       probe=_probe(run_dir / "run.json"), probe_in_progress=live,
                       rental=S.Rental(**row["rental"]) if row["rental"] else None,
                       machine=_machine(run_dir, row["rental"], index), trackers=_trackers(run_dir), jobs=held)


def probe_curve(index: Index, run_id: str, record: str = "newest") -> S.ProbeCurve:
    """Per probe group, accuracy and log-probability at every probed step: the curve of what the run learned and
    kept. ``record``: "finished" (the last finished probe), "in_progress" (a probe still running or stopped partway)
    or "newest" (the in-progress one when there is one)."""
    if record not in ("newest", "finished", "in_progress"):
        raise ReelError('record is "newest", "finished" or "in_progress"')
    _, run_dir, _, _, _ = _open(index, run_id)
    order = {"newest": ["in_progress", "finished"], "finished": ["finished"], "in_progress": ["in_progress"]}[record]
    for which in order:
        run = _json(run_dir / ("run.live.json" if which == "in_progress" else "run.json"))
        if not run or "steps" not in run:
            continue
        groups: dict[str, dict] = {}
        for r in sorted(((run.get("answer_summary") or {}).get("rows")) or [], key=lambda r: r["step"]):
            g = groups.setdefault(r["group"], {"steps": [], "accuracy": [], "logprob": [], "retention": []})
            g["steps"].append(int(r["step"]))
            for k in ("accuracy", "logprob", "retention"):
                g[k].append(r.get(k))
        measurement = (run.get("probe") or {}).get("measurement")
        return S.ProbeCurve(run_id=run_id, as_of=time.time(), record=which,
                            mode="answers" if measurement == "answers_only" else "full",
                            groups={k: S.GroupCurve(**v) for k, v in groups.items()})
    return S.ProbeCurve(run_id=run_id, as_of=time.time(), record=None, groups={})


def _trackers(run_dir: Path) -> list[dict]:
    from . import track
    try:
        return track.references(run_dir)
    except Exception:                                            # noqa: BLE001  a damaged note of where a run is tracked
        return []


def _machine(run_dir: Path, rental: Optional[dict], index: Optional[Index] = None) -> Optional[dict]:
    from . import jobs, machine
    launch_job = None
    if index is not None:                                       # is the job that wrote launch.json still there?
        rows = [j for j in index.jobs(run_dir=str(run_dir)) if j["kind"] == "launch"]
        launch_job = jobs.resolve(index, rows[-1]) if rows else None
    return machine.view(run_dir, rental, launch_job)


def _jobs(index: Index, run_dir: Path) -> list[dict]:
    from . import jobs
    return jobs.for_run(index, str(run_dir))


def findings(index: Index, run_id: str) -> S.Findings:
    """The input checks on what the trainer was fed. Evidence is counts and token names: circuitreel's reader has
    already reduced the first batch and the dataset scan, so no training text passes through here."""
    _, _, spool, _, _ = _open(index, run_id)
    from circuitreel.checks import input_checks, not_checked
    records = _records(spool)
    return S.Findings(run_id=run_id, as_of=time.time(), findings=[S.Finding(**f) for f in input_checks(records)],
                      not_checked=not_checked(records), records=sorted(records))


def series(index: Index, run_id: str, names: list[str], from_step: Optional[int] = None, to_step: Optional[int] = None,
           max_points: int = 200) -> S.Series:
    """Numbers the trainer logged, by its own names (loss, learning_rate, grad_norm, eval_loss, ...), thinned
    evenly to ``max_points`` with the last point always kept."""
    if not 2 <= max_points <= 2000:
        raise ReelError("max_points must be between 2 and 2000")
    if not names:
        raise ReelError("name at least one series; available_names in any reply lists them")
    row, _, spool, _, _ = _open(index, run_id)
    rows = _rows(spool / "trainer_log.jsonl") or _rows(spool / "loss.jsonl")
    from . import machine
    gpu = machine.gpu_series(row["rental"])
    for g in _rows(spool / "grad_log.jsonl"):                   # per-layer gradient norms, as more named series
        extra = {"grad.total": g.get("total"), **{f"grad.layer_{k}": v for k, v in (g.get("layers") or {}).items()}}
        rows.append({"step": g["step"], "unix": g.get("unix"), **extra})
    rows.sort(key=lambda r: r["step"])
    available = sorted({k for r in rows for k in r if k not in ("step", "unix")}) + sorted(gpu)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise ReelError(f"not logged in this run: {', '.join(unknown)}. Logged: {', '.join(available) or 'nothing yet'}")
    out = {}
    timed_rows = [r for r in rows if r.get("unix") is not None]
    for name in [n for n in names if n in gpu]:                  # read off the rented machine by rentguard, by time
        pts = gpu[name]
        total = len(pts)
        if total > max_points:
            stride = (total - 1) / (max_points - 1)
            pts = [pts[round(i * stride)] for i in range(max_points)]
        steps = []
        for at, _ in pts:                                        # the training step being logged at that moment, if known
            before = [r["step"] for r in timed_rows if r["unix"] <= at]
            steps.append(int(before[-1]) if before else -1)
        out[name] = S.OneSeries(steps=steps if timed_rows else [], values=[v for _, v in pts], unix=[t for t, _ in pts],
                                total_points=total)
    for name in [n for n in names if n not in gpu]:
        pts = [r for r in rows if isinstance(r.get(name), (int, float)) and not isinstance(r.get(name), bool)
               and (from_step is None or r["step"] >= from_step) and (to_step is None or r["step"] <= to_step)]
        total = len(pts)
        if total > max_points:
            stride = (total - 1) / (max_points - 1)
            pts = [pts[round(i * stride)] for i in range(max_points)]
        timed = all(r.get("unix") is not None for r in pts) and bool(pts)
        out[name] = S.OneSeries(steps=[int(r["step"]) for r in pts], values=[float(r[name]) for r in pts],
                                unix=[float(r["unix"]) for r in pts] if timed else None, total_points=total)
    return S.Series(run_id=run_id, as_of=time.time(), series=out, available_names=available)
