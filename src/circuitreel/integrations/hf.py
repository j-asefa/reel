"""Hugging Face Trainer callback (needs `pip install transformers`).

The model must still contain ``AttentionTap`` capture points (see the README);
these callbacks only replace the three calls around the optimiser step.
"""
from __future__ import annotations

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
