"""Send circuitreel's per-step summary to experiment trackers.

Each sink gets ``on_probe(step, metrics)`` at every sampled step and
``on_export(run, files)`` once at the end. Metric names are prefixed with
``circuitreel/`` and match the dashboard panels:

    circuitreel/mean_p_target   circuitreel/mean_logprob   circuitreel/mean_margin
    circuitreel/probes_correct  circuitreel/answer_attention/L1H3
    circuitreel/delta_margin/<kind>/<target>    e.g. delta_margin/mean/L1H3,
        delta_margin/zero/layer_L1, delta_margin/mean/answer_top4, .../random4
    circuitreel/delta_logprob/<kind>/<target>   the same interventions in log P
    circuitreel/<eval_fn scalar>   (e.g. circuitreel/heldout_accuracy)

Steps are the recorder's optimiser steps. Trackers only store and plot these; the
causal measurement happens in the recorder. The tracker libraries are imported
lazily, so circuitreel itself stays torch-only.

The same sinks also carry the record ``watch`` keeps of a fine-tune (``on_record``): how the run ended, which
code trained, the input checks and what they could not check, and the counts of the first batch and of the
training set. ``run_record(run_dir)`` builds it from the run directory and ``send_record`` hands it to the
trackers the run was logging to (or to the ones you name). It holds counts and messages only: no token ids and
no training text, whatever ``watch(batch=...)`` kept on disk.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

PREFIX = "circuitreel/"
RECORD_FORMAT = "circuitreel.run_record/1"
TRACKERS = "trackers.json"          # in the spool: which tracker runs this training run was logging to
TRACKERS_FORMAT = "circuitreel.trackers/1"
KINDS = ("wandb", "mlflow", "trackio")


def _flat(metrics: dict) -> dict:
    return {PREFIX + k: float(v) for k, v in metrics.items() if v is not None}


class Sink:
    """Base class: override what you need."""

    def on_probe(self, step: int, metrics: dict) -> None:
        pass

    def on_export(self, run: dict, files: dict) -> None:
        pass

    def on_record(self, record: dict) -> None:
        """The record of a fine-tune (``run_record``). Called more than once per run: after the first batch,
        and again when the run ends. A sink writes the latest and raises each alert once."""
        pass

    def log(self, step: int, metrics: dict) -> None:
        """Numbers under their own names, with no prefix: the trainer's logged rows, when a run is sent to a
        tracker it was not logging to."""
        pass

    def reference(self) -> Optional[dict]:
        """What finds this tracker run again from another process (kept in the spool's ``trackers.json``)."""
        return None

    def _new_alerts(self, record: dict) -> list:
        seen = self.__dict__.setdefault("_alerted", set())
        out = [a for a in alerts(record) if a["id"] not in seen]
        seen.update(a["id"] for a in out)
        return out


class WandbSink(Sink):
    """Log to Weights & Biases. Uses ``run`` or the active ``wandb.run``.

    circuitreel metrics get their own x-axis (``circuitreel/step``), so they never
    fight with the step counter of your own ``wandb.log`` calls. On export the
    dashboard is logged as ``wandb.Html`` and the record plus HTML files are
    saved as one artifact of type ``circuitreel-run``.
    """

    def __init__(self, run=None, log_html: bool = True, artifact: bool = True):
        import wandb
        self._wandb = wandb
        self.run = run or wandb.run
        if self.run is None:
            raise RuntimeError("WandbSink needs an active run: call wandb.init() first or pass run=")
        self.log_html, self.artifact = log_html, artifact
        self.run.define_metric(PREFIX + "step")
        self.run.define_metric(PREFIX + "*", step_metric=PREFIX + "step")

    def on_probe(self, step, metrics):
        self.run.log({PREFIX + "step": step, **_flat(metrics)})

    def on_export(self, run, files):
        if self.log_html and "dashboard" in files:
            self.run.log({PREFIX + "step": run["steps"][-1],
                          PREFIX + "dashboard": self._wandb.Html(Path(files["dashboard"]).read_text(encoding="utf-8"), inject=False)})
        if self.artifact:
            art = self._wandb.Artifact(f"circuitreel-{run['run']['id']}", type="circuitreel-run",
                                       metadata={"format": run["format"], "version": run["version"],
                                                 "steps": len(run["steps"]), "prompts": len(run["prompts"])})
            for path in files.values():
                art.add_file(str(path))
            self.run.log_artifact(art)

    def on_record(self, record):
        """Summary values and a ``circuitreel`` config section (they show in the runs table and can be filtered
        on), the findings as a table, and one W&B alert per warning."""
        self.run.summary.update({**{k: v for k, v in scalars(record).items()}, **tags(record, sep="/")})
        self.run.config.update({"circuitreel": record_config(record)}, allow_val_change=True)
        rows = finding_rows(record)
        if rows != getattr(self, "_rows", None):
            self._rows = rows
            self.run.log({PREFIX + "input_checks": self._wandb.Table(columns=["severity", "id", "message"], data=rows)})
        for a in self._new_alerts(record):
            self.run.alert(title=a["title"], text=a["text"], level=self._wandb.AlertLevel.WARN)

    def log(self, step, metrics):
        self.run.log({k: v for k, v in metrics.items()}, step=step)

    def reference(self):
        r = self.run
        return {"tracker": "wandb", "run_id": r.id, "project": r.project, "entity": r.entity,
                "url": getattr(r, "url", None)}


class TrackioSink(Sink):
    """Log to Hugging Face Trackio (local by default). Call ``trackio.init()`` first."""

    def __init__(self, log_html: bool = True, artifact: bool = True):
        import trackio
        self._trackio = trackio
        self.log_html, self.artifact = log_html, artifact

    def on_probe(self, step, metrics):
        self._trackio.log(_flat(metrics), step=step)

    def on_export(self, run, files):
        if self.log_html and "dashboard" in files:
            self._trackio.log({PREFIX + "dashboard": self._trackio.Html(str(files["dashboard"]))}, step=run["steps"][-1])
        if self.artifact:
            art = self._trackio.Artifact(f"circuitreel-{run['run']['id']}", type="circuitreel-run")
            for path in files.values():
                art.add_file(str(path))
            self._trackio.log_artifact(art)

    def on_record(self, record):
        """The counts as metrics at the run's last step, the report as Markdown, and one Trackio alert per
        warning: alerts are what an agent polling Trackio reads, and Trackio raises none of its own when a
        run dies."""
        step = record.get("last_step") or 0
        self._trackio.log({**scalars(record), PREFIX + "record": self._trackio.Markdown(report(record))}, step=step)
        for a in self._new_alerts(record):
            level = self._trackio.AlertLevel.ERROR if a["id"] == "state:aborted" else self._trackio.AlertLevel.WARN
            self._trackio.alert(title=a["title"], text=a["text"], level=level)

    def log(self, step, metrics):
        self._trackio.log(dict(metrics), step=step)

    def reference(self):
        from trackio import context_vars
        run = context_vars.current_run.get()
        if run is None:
            return None
        space = context_vars.current_space_id.get() if hasattr(context_vars, "current_space_id") else None
        return {"tracker": "trackio", "project": getattr(run, "project", None), "run": getattr(run, "name", None),
                "space_id": space, "host": _host()}       # with no Space the run is on this machine's own disk


class MlflowSink(Sink):
    """Log to MLflow. Uses ``run_id`` or the active run (``mlflow.start_run()`` first, or let the Hugging Face
    Trainer's MLflow reporting start one).

    Everything goes through ``MlflowClient`` with the run's id, never the active run: so it still writes after
    the Trainer's MLflow callback has ended the run, and from another process or machine that has the tracking
    address. Metric names keep the ``circuitreel/`` prefix. On export the record and HTML files are logged as
    artifacts under ``circuitreel/``.
    """

    def __init__(self, run_id: Optional[str] = None, tracking_uri: Optional[str] = None, artifact: bool = True):
        import mlflow
        self._mlflow = mlflow
        self.client = mlflow.MlflowClient(tracking_uri=tracking_uri) if tracking_uri else mlflow.MlflowClient()
        self.tracking_uri = tracking_uri or mlflow.get_tracking_uri()
        if run_id is None:
            active = mlflow.active_run()
            if active is None:
                raise RuntimeError("MlflowSink needs a run: call mlflow.start_run() first or pass run_id=")
            run_id = active.info.run_id
        self.run_id, self.artifact = run_id, artifact

    def _metrics(self, step: int, metrics: dict) -> None:
        from mlflow.entities import Metric
        now = int(time.time() * 1000)
        batch = [Metric(str(k), float(v), now, int(step)) for k, v in metrics.items()]
        for i in range(0, len(batch), 1000):                # the most MLflow takes in one call
            self.client.log_batch(self.run_id, metrics=batch[i:i + 1000])

    def on_probe(self, step, metrics):
        self._metrics(step, _flat(metrics))

    def on_export(self, run, files):
        if self.artifact:
            for path in files.values():
                self.client.log_artifact(self.run_id, str(path), "circuitreel")

    def on_record(self, record):
        """Tags (``circuitreel.state`` and the rest: they can be searched on), the counts as metrics, and the
        record itself as ``circuitreel/record.json`` with a readable ``circuitreel/record.md`` beside it.
        MLflow has no alerts; ``circuitreel.input_check_warnings`` is the tag to search or sort by."""
        from mlflow.entities import RunTag
        self.client.log_batch(self.run_id, tags=[RunTag(k.replace("/", "."), str(v)[:5000])      # one call, not one per tag
                                                 for k, v in tags(record, sep=".").items()])
        self._metrics(record.get("last_step") or 0, scalars(record))
        self.client.log_dict(self.run_id, record, "circuitreel/record.json")
        self.client.log_text(self.run_id, report(record), "circuitreel/record.md")

    def log(self, step, metrics):
        self._metrics(step, metrics)

    def reference(self):
        info = self.client.get_run(self.run_id).info
        return {"tracker": "mlflow", "run_id": self.run_id, "tracking_uri": without_login(self.tracking_uri),
                "experiment_id": info.experiment_id, "host": _host()}


class TensorBoardSink(Sink):
    """Write scalars with a ``torch.utils.tensorboard.SummaryWriter`` (or a log dir).

    TensorBoard cannot embed HTML, so on export it records the paths of the
    dashboard and record as a text summary.
    """

    def __init__(self, writer_or_logdir):
        if isinstance(writer_or_logdir, (str, Path)):
            from torch.utils.tensorboard import SummaryWriter
            self.writer, self._own = SummaryWriter(str(writer_or_logdir)), True
        else:
            self.writer, self._own = writer_or_logdir, False

    def on_probe(self, step, metrics):
        for k, v in _flat(metrics).items():
            self.writer.add_scalar(k, v, step)
        self.writer.flush()

    def on_export(self, run, files):
        lines = [f"- **{k}**: `{Path(v).resolve()}`" for k, v in files.items()]
        self.writer.add_text(PREFIX + "files", "\n".join(lines), run["steps"][-1])
        self.writer.flush()
        if self._own:
            self.writer.close()

    def on_record(self, record):
        step = record.get("last_step") or 0
        for k, v in scalars(record).items():
            self.writer.add_scalar(k, v, step)
        self.writer.add_text(PREFIX + "record", report(record), step)
        self.writer.flush()

    def log(self, step, metrics):
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, step)
        self.writer.flush()


# ---------------------------------------------------------------------- the record of a fine-tune
def run_record(run_dir, extra: Optional[dict] = None) -> dict:
    """What ``watch`` knows about a run, in the form a tracker can hold: state and last step, the code and
    machine, the input checks with what they could not check, and the counts of the first batch and of the
    training set. Counts and messages only; no token ids and no training text.

    ``extra`` adds sections from whoever launched the run, by name: ``{"reel": {"scalars": {"cost_usd": 0.3},
    "tags": {"provider": "lambda"}, "lines": ["rented for 5.6 minutes"]}}``. Their scalars and tags are
    logged as ``reel/cost_usd`` and ``reel/provider``, not under ``circuitreel/``."""
    from ..checks import RULES, input_checks, not_checked
    from ..offline import WEIGHTS_RECORD, read_training_records, spool_dir
    from ..snapshots import INDEX, MANIFEST
    spool = spool_dir(run_dir)
    source = spool / (MANIFEST if (spool / MANIFEST).exists() else WEIGHTS_RECORD)
    manifest = json.loads(source.read_text())
    last = manifest.get("last_step")
    if last is None:                                     # a spool's manifest does not carry it: the files do
        steps = []
        for name in (INDEX, "trainer_log.jsonl"):
            try:
                steps += [json.loads(line).get("step") for line in (spool / name).read_text().splitlines() if line.strip()]
            except (OSError, ValueError):
                pass
        steps = [x for x in steps if isinstance(x, int)]
        last = max(steps) if steps else None
    records = read_training_records(spool)
    found = input_checks(records)
    record = {
        "format": RECORD_FORMAT, "run_id": manifest.get("run_id"), "state": manifest.get("state"),
        "last_step": last, "total_steps": manifest.get("total_steps"),
        "created_unix": manifest.get("created_unix"), "closed_unix": manifest.get("closed_unix"),
        "trainer_host": manifest.get("trainer_host"), "trainer_device": manifest.get("trainer_device"),
        "rental": manifest.get("rental"), "code": manifest.get("code"),
        "base_fingerprint": manifest.get("base_fingerprint_bytes") or manifest.get("base_fingerprint"),
        "weights": "checkpoints" if source.name == WEIGHTS_RECORD else "spool",
        "input_checks": {
            # before the first training batch has been seen the rules about it have nothing to read
            "ready": "first_batch" in records, "rules": len(RULES),
            "warnings": [f for f in found if f.get("severity") != "note"],
            "notes": [f for f in found if f.get("severity") == "note"],
            "not_checked": not_checked(records)},
        "first_batch": records.get("first_batch"), "dataset_scan": records.get("dataset_scan"),
        "sections": {},
    }
    for name, section in (extra or {}).items():
        record["sections"][str(name)] = {"scalars": dict(section.get("scalars") or {}), "tags": dict(section.get("tags") or {}),
                                         "lines": list(section.get("lines") or [])}
    return record


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def scalars(record: dict) -> dict:
    """The record's numbers, by the names a tracker logs them under."""
    checks, fb = record["input_checks"], record.get("first_batch") or {}
    out = {PREFIX + "input_check_warnings": len(checks["warnings"]), PREFIX + "input_check_notes": len(checks["notes"]),
           PREFIX + "input_checks_not_checked": len(checks["not_checked"])}
    for k in ("scored_fraction", "examples_without_targets"):
        if _number(fb.get(k)):
            out[PREFIX + "first_batch/" + k] = fb[k]
    if _number(record.get("last_step")):
        out[PREFIX + "last_step"] = record["last_step"]
    for name, section in record.get("sections", {}).items():
        out.update({f"{name}/{k}": v for k, v in section["scalars"].items() if _number(v)})
    return {k: float(v) for k, v in out.items()}


def tags(record: dict, sep: str = "/") -> dict:
    """The record's words: short strings a tracker can show in its runs table and filter on."""
    checks, code, rental = record["input_checks"], record.get("code") or {}, record.get("rental") or {}
    pre = PREFIX.rstrip("/") + sep
    out = {pre + "state": record.get("state"), pre + "run_id": record.get("run_id"),
           pre + "input_check_warnings": ", ".join(f["id"] for f in checks["warnings"]) or ("none" if checks["ready"] else "not checked yet"),
           pre + "git_commit": code.get("git_commit"), pre + "git_dirty_files": code.get("git_dirty_files"),
           pre + "base_fingerprint": record.get("base_fingerprint"), pre + "trainer_host": record.get("trainer_host"),
           pre + "rental": ":".join(str(x) for x in (rental.get("provider"), rental.get("rental_id")) if x) or None}
    for name, section in record.get("sections", {}).items():
        out.update({f"{name}{sep}{k}": v for k, v in section["tags"].items()})
    return {k: v for k, v in out.items() if v is not None}


def record_config(record: dict) -> dict:
    """The parts of the record that describe the run and do not change while it trains."""
    return {k: record.get(k) for k in ("run_id", "code", "rental", "base_fingerprint", "trainer_host", "trainer_device",
                                       "total_steps", "weights") if record.get(k) is not None}


def finding_rows(record: dict) -> list:
    checks = record["input_checks"]
    return ([["warning", f["id"], f["message"]] for f in checks["warnings"]]
            + [["note", f["id"], f["message"]] for f in checks["notes"]]
            + [["not checked", "", line] for line in checks["not_checked"]])


def alerts(record: dict) -> list:
    """What deserves a person's or an agent's attention: each input-check warning, and a run that ended without
    finishing. ``{"id", "title", "text"}``; sinks raise each id once."""
    out = [{"id": "check:" + f["id"], "title": f"circuitreel input check: {f['id']}", "text": f["message"]}
           for f in record["input_checks"]["warnings"]]
    if record.get("state") == "aborted":
        out.append({"id": "state:aborted", "title": "circuitreel: the run ended without finishing",
                    "text": "The training process exited before training reached its end. The last step recorded is "
                            f"{record.get('last_step')} of {record.get('total_steps')}."})
    return out


def report(record: dict) -> str:
    """The record as Markdown a person can read in a tracker."""
    from ..offline import batch_line, scan_line
    checks, code = record["input_checks"], record.get("code") or {}
    lines = ["# circuitreel run record", "",
             f"* **state**: {record.get('state')}, step {record.get('last_step')} of {record.get('total_steps')}",
             f"* **run id**: `{record.get('run_id')}`"]
    if code.get("git_commit"):
        dirty = code.get("git_dirty_files")
        lines.append(f"* **code**: `{code['git_commit'][:12]}` on {code.get('git_branch')}"
                     + (f", {dirty} modified file(s) not committed" if dirty else "") + (f", script {code['script']}" if code.get("script") else ""))
    else:
        lines.append("* **code**: not in a git repository, so no commit was recorded")
    lines.append(f"* **trained on**: {record.get('trainer_host')} ({record.get('trainer_device')})"
                 + (f", rental {record['rental'].get('provider')}:{record['rental'].get('rental_id')}" if record.get("rental") else ""))
    lines += ["", "## Input checks", ""]
    if not checks["ready"]:
        lines.append("The first training batch has not been recorded, so the rules that read it have not run.")
    elif not checks["warnings"] and not checks["notes"]:
        lines.append(f"None of the {checks['rules']} rules fired.")
    lines += [f"* **warning** `{f['id']}`: {f['message']}" for f in checks["warnings"]]
    lines += [f"* note `{f['id']}`: {f['message']}" for f in checks["notes"]]
    lines += [f"* not checked: {line}" for line in checks["not_checked"]]
    for title, key, fn in (("First batch", "first_batch", batch_line), ("Training set", "dataset_scan", scan_line)):
        if record.get(key):
            try:
                lines += ["", f"## {title}", "", fn(record[key])]
            except Exception:                              # noqa: BLE001  an older summary without a field the line needs
                pass
    for name, section in record.get("sections", {}).items():
        lines += ["", f"## {name}", ""] + [f"* {line}" for line in section["lines"]]
        lines += [f"* {k}: {v}" for k, v in {**section["tags"], **section["scalars"]}.items()]
    return "\n".join(lines) + "\n"


class random_state_kept:
    """Put the random generators training may draw from back as they were: Python's, NumPy's if it is loaded, and
    torch's on the CPU and every GPU. ``watch`` sends the record from inside the training process, and a tracker
    library that draws a random name there would otherwise shift what training draws next."""

    def __enter__(self):
        import random
        self._py = random.getstate()
        np = sys.modules.get("numpy")
        self._np = np.random.get_state() if np is not None else None
        torch = sys.modules.get("torch")
        self._torch = torch.get_rng_state() if torch is not None else None
        self._cuda = None
        if torch is not None and torch.cuda.is_available():
            try:
                self._cuda = torch.cuda.get_rng_state_all()
            except Exception:                              # noqa: BLE001
                pass
        return self

    def __exit__(self, *exc):
        import random
        random.setstate(self._py)
        if self._np is not None:
            sys.modules["numpy"].random.set_state(self._np)
        if self._torch is not None:
            sys.modules["torch"].set_rng_state(self._torch)
        if self._cuda is not None:
            sys.modules["torch"].cuda.set_rng_state_all(self._cuda)
        return False


# ---------------------------------------------------------------------- finding the trackers of a run
def active_sinks() -> list:
    """A sink for each tracker this process already has a run open in. Only looks at tracker libraries that are
    already imported, so it never loads one the training script did not."""
    out = []
    wandb = sys.modules.get("wandb")
    if wandb is not None and getattr(wandb, "run", None) is not None:
        out.append(WandbSink(wandb.run, log_html=False, artifact=False))
    mlflow = sys.modules.get("mlflow")
    if mlflow is not None and getattr(mlflow, "active_run", None) is not None and mlflow.active_run() is not None:
        out.append(MlflowSink(artifact=False))
    trackio = sys.modules.get("trackio")
    if trackio is not None:
        try:
            from trackio import context_vars
            if context_vars.current_run.get() is not None:
                out.append(TrackioSink(log_html=False, artifact=False))
        except Exception:                                  # noqa: BLE001  a Trackio without this module
            pass
    return out


def write_references(spool, sinks) -> list:
    """Keep where the run is tracked (``trackers.json`` in the spool), so the record can be sent again later
    from another process, and so whatever shows the run can link to its tracker page."""
    refs = [r for r in (s.reference() for s in sinks) if r]
    if refs:
        Path(spool, TRACKERS).write_text(json.dumps({"format": TRACKERS_FORMAT, "trackers": refs}, indent=1) + "\n")
    return refs


def read_references(run_dir) -> list:
    from ..offline import spool_dir
    try:
        doc = json.loads((spool_dir(run_dir) / TRACKERS).read_text())
    except (OSError, ValueError):
        return []
    return [r for r in doc.get("trackers", []) if isinstance(r, dict) and r.get("tracker") in KINDS]


def without_login(uri: Optional[str]) -> Optional[str]:
    """A tracking address with any ``user:password@`` taken out. References are kept in the run's record and
    shown to whoever reads the run, so they must not carry a login."""
    import re
    return re.sub(r"^([A-Za-z][A-Za-z0-9+.-]*://)[^/@]*@", r"\1", uri) if uri else uri


def _host() -> str:
    import socket
    return socket.gethostname()


def _elsewhere(ref: dict) -> Optional[str]:
    """Why a tracker run cannot be reached from this machine, when the reason is that it was written to the
    training machine's own disk: a Trackio run with no Space, or an MLflow store that is a file or a local
    database. None when it can be tried."""
    if not ref.get("host") or ref["host"] == _host():
        return None
    if ref.get("tracker") == "trackio" and not ref.get("space_id"):
        return f"this Trackio run was logged to the disk of {ref['host']}, not to a Space, so it cannot be reached from here"
    uri = str(ref.get("tracking_uri") or "")
    if ref.get("tracker") == "mlflow" and not uri.startswith(("http://", "https://", "databricks")):
        return f"this MLflow run is in a store on the disk of {ref['host']} ({uri or 'its default folder'}), so it cannot be reached from here"
    return None


def sink_for(ref: dict):
    """Open the tracker run a reference names, from this process. W&B and Trackio resume the run; MLflow needs
    no resuming. Raises what the tracker raises when the run cannot be reached from here (no key), and a plain
    sentence when the tracker run lives on the training machine's own disk."""
    kind = ref.get("tracker")
    why = _elsewhere(ref)
    if why:
        raise RuntimeError(why)
    if kind == "mlflow":
        import os
        uri, here = ref.get("tracking_uri"), os.environ.get("MLFLOW_TRACKING_URI")
        if here and without_login(here) == uri:          # the reference holds no login; this machine's own address may
            uri = here
        return MlflowSink(run_id=ref["run_id"], tracking_uri=uri, artifact=False)
    if kind == "wandb":
        import wandb
        run = wandb.init(id=ref["run_id"], project=ref.get("project"), entity=ref.get("entity"), resume="must")
        return WandbSink(run, log_html=False, artifact=False)
    if kind == "trackio":
        import trackio
        trackio.init(project=ref["project"], name=ref.get("run"), resume="must")
        return TrackioSink(log_html=False, artifact=False)
    raise ValueError(f"unknown tracker {kind!r}: expected one of {', '.join(KINDS)}")


def send_record(run_dir, sinks=None, extra: Optional[dict] = None) -> dict:
    """Build the run's record and hand it to trackers. ``sinks`` given: those. Otherwise the tracker runs the
    training run was logging to, read from the spool's ``trackers.json`` and reopened here.

    Returns ``{"record", "sent": [reference or sink name], "failed": [{"tracker", "error"}]}``. A tracker that
    cannot be reached is reported, not raised: the others still get the record."""
    record, sent, failed = run_record(run_dir, extra), [], []
    opened = []
    if sinks is None:
        for ref in read_references(run_dir):
            try:
                opened.append((ref, sink_for(ref)))
            except Exception as e:                         # noqa: BLE001
                failed.append({"tracker": ref.get("tracker"), "error": f"{type(e).__name__}: {e}"})
    else:
        opened = [(s.reference() or {"tracker": type(s).__name__}, s) for s in sinks]
    for ref, sink in opened:
        try:
            sink.on_record(record)
            if sinks is None:
                finish(sink)                               # opened here, so closed here
            sent.append(ref)
        except Exception as e:                             # noqa: BLE001
            failed.append({"tracker": ref.get("tracker"), "error": f"{type(e).__name__}: {e}"})
    return {"record": record, "sent": sent, "failed": failed}


def open_sink(kind: str, run_dir, run_id: Optional[str] = None, project: Optional[str] = None,
              tracking_uri: Optional[str] = None, name: Optional[str] = None) -> tuple:
    """``(sink, created)`` for a tracker named on the command line. With ``run_id`` (for Trackio, ``name``) an
    existing tracker run is reopened; without, a new one is started, named after the run directory."""
    name = name or Path(run_dir).resolve().name
    if kind == "mlflow":
        import mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        if run_id:
            return MlflowSink(run_id=run_id, tracking_uri=tracking_uri, artifact=False), False
        client = mlflow.MlflowClient()
        exp = client.get_experiment_by_name(project) if project else None
        exp_id = exp.experiment_id if exp else (client.create_experiment(project) if project else "0")
        run = client.create_run(exp_id, run_name=name)
        sink = MlflowSink(run_id=run.info.run_id, tracking_uri=tracking_uri, artifact=False)
        sink.created = True                                # finish() then marks it ended; a reopened run is left as it is
        return sink, True
    if kind == "wandb":
        import wandb
        run = wandb.init(project=project, id=run_id, name=None if run_id else name, resume="must" if run_id else None)
        return WandbSink(run, log_html=False, artifact=False), not run_id
    if kind == "trackio":
        import trackio
        if not project:
            raise ValueError("Trackio needs a project: --project NAME")
        trackio.init(project=project, name=name, resume="allow", embed=False)
        return TrackioSink(log_html=False, artifact=False), True
    raise ValueError(f"unknown tracker {kind!r}: expected one of {', '.join(KINDS)}")


def send_rows(run_dir, sink) -> int:
    """Log the rows the trainer logged (``trainer_log.jsonl``: loss, learning rate, your own ``log_metrics``) to a
    tracker run that was not there during training. Returns how many rows were sent."""
    from ..offline import TRAINER_LOG, spool_dir
    n = 0
    try:
        lines = (spool_dir(run_dir) / TRAINER_LOG).read_text().splitlines()
    except OSError:
        return 0
    by_step: dict = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        step = row.get("step")
        if isinstance(step, int):
            by_step.setdefault(step, {}).update({k: v for k, v in row.items() if k not in ("step", "unix") and _number(v)})
    for step in sorted(by_step):                           # in step order: W&B refuses a step that goes backwards
        if by_step[step]:
            sink.log(step, by_step[step])
            n += 1
    return n


def finish(sink) -> None:
    """Close a tracker run this process opened (``open_sink``, ``sink_for``), so what was logged is written out."""
    if isinstance(sink, WandbSink):
        sink.run.finish()
    elif isinstance(sink, TrackioSink):
        sink._trackio.finish()
    elif isinstance(sink, MlflowSink):
        if getattr(sink, "created", False):
            sink.client.set_terminated(sink.run_id)
