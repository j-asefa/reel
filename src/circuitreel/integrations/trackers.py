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
"""
from __future__ import annotations

from pathlib import Path

PREFIX = "circuitreel/"


def _flat(metrics: dict) -> dict:
    return {PREFIX + k: float(v) for k, v in metrics.items() if v is not None}


class Sink:
    """Base class: override what you need."""

    def on_probe(self, step: int, metrics: dict) -> None:
        pass

    def on_export(self, run: dict, files: dict) -> None:
        pass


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
