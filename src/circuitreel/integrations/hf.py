"""Hugging Face Trainer callback (needs `pip install transformers`).

The model must still contain ``AttentionTap`` capture points (see the README);
these callbacks only replace the three calls around the optimiser step.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..recorder import Recorder


def _outputs(out_dir, html: bool) -> dict:
    out = Path(out_dir)
    return {"json_path": out / "run.json", "dashboard": out / "dashboard.html",
            "html": out / "replay.html" if html else None}


from transformers import TrainerCallback as _HFBase


class HFCircuitreelCallback(_HFBase):
    """Hugging Face ``Trainer`` callback.

    ``Trainer(..., callbacks=[HFCircuitreelCallback(prompts, targets, every=10, out_dir="runs/x")])``

    * ``on_train_begin``: builds the Recorder (records step 0, live ``run.json``).
    * ``on_step_end``: runs after the optimiser and scheduler step; probes when
      ``state.global_step`` is a sampled step.
    * ``on_log``: the Trainer logs after ``on_step_end``, so the loss is attached to
      the probed step then (only when a logging step coincides with a sampled step).
    * ``on_train_end``: writes ``run.json``, ``dashboard.html`` and ``replay.html``.

    Probing is isolated (eval, no_grad, forked RNG), so the Trainer's trajectory is unchanged.
    """

    def __init__(self, prompts, targets, every: int, out_dir, replay: bool = True, **recorder_kwargs):
        self.prompts, self.targets, self.every = prompts, targets, every
        self.files = _outputs(out_dir, replay)
        self.kw = recorder_kwargs
        self.rec: Optional[Recorder] = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        kw = dict(self.kw)
        kw.setdefault("live_path", self.files["json_path"])
        kw.setdefault("total_steps", state.max_steps or None)
        self.rec = Recorder(model, self.prompts, self.targets, every=self.every, **kw)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.rec is not None and logs and "loss" in logs:
            self.rec.record_loss(state.global_step, logs["loss"])

    def on_step_end(self, args, state, control, **kwargs):
        self.rec.after_step(state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        if self.rec is not None:
            self.rec.export(self.files["json_path"], dashboard=self.files["dashboard"], html=self.files["html"])


class HFSnapshotCallback(_HFBase):
    """Write weight snapshots during a ``Trainer`` run, for ``circuitreel probe`` afterwards.

    ``circuitreel.watch(trainer, "runs/x")`` adds one. Nothing is probed during training: at
    each scheduled step the trainable weights are cloned and a background thread writes them
    to ``out_dir/spool``. Also written there: how to rebuild the model (``recipe.json``), the
    probe file if one was given, and every loss the Trainer logs (``loss.jsonl``).

    * ``on_train_begin``: opens the spool (snapshot of step 0) and writes the recipe.
    * ``on_step_end``: snapshots when ``state.global_step`` is a scheduled step.
    * ``on_log``: appends the logged loss with its step.
    * ``on_train_end``: flushes and marks the spool finished. A run that stops with an
      exception leaves the spool marked running; its snapshots can still be probed.

    Only the main process writes (``state.is_world_process_zero``)."""

    def __init__(self, out_dir, probes=None, snapshots: int = 10, every: Optional[int] = None):
        self.out_dir, self.spool = Path(out_dir), Path(out_dir) / "spool"
        self.probes, self.snapshots, self.every = probes, snapshots, every
        self.writer = None
        self.recipe = None
        if probes is not None and not Path(probes).exists():
            raise FileNotFoundError(f"probe file {probes} does not exist")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return
        import shutil

        from ..offline import PROBES, write_recipe
        from ..snapshots import SnapshotWriter
        model = getattr(model, "module", model)           # unwrap DataParallel / DDP
        schedule = {"every": self.every} if self.every else {"probes": self.snapshots}
        self.writer = SnapshotWriter(model, self.spool, total_steps=state.max_steps or None,
                                     run_info={"trainer": type(self).__module__, "max_steps": state.max_steps}, **schedule)
        tok = kwargs.get("processing_class") or kwargs.get("tokenizer")
        self.recipe = write_recipe(model, self.spool, tok)
        if self.probes is not None:
            shutil.copyfile(self.probes, self.spool / PROBES)

    def on_step_end(self, args, state, control, **kwargs):
        if self.writer is not None:
            self.writer.after_step(state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.writer is not None and logs and "loss" in logs:
            from ..offline import LOSSES
            with open(self.spool / LOSSES, "a") as f:
                f.write(json.dumps({"step": state.global_step, "loss": float(logs["loss"])}) + "\n")

    def on_train_end(self, args, state, control, **kwargs):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
