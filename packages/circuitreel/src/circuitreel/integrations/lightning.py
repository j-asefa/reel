"""PyTorch Lightning callback (needs `pip install lightning`).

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


try:
    from lightning.pytorch.callbacks import Callback as _PLBase
except ImportError:                       # standalone pytorch_lightning package
    from pytorch_lightning.callbacks import Callback as _PLBase


class LightningCircuitreelCallback(_PLBase):
    """PyTorch Lightning callback.

    ``Trainer(callbacks=[LightningCircuitreelCallback(prompts, targets, every=10, out_dir="runs/x")])``

    Probes in ``on_train_batch_end`` using ``trainer.global_step`` (optimiser
    steps, so gradient accumulation is respected). ``model`` defaults to the
    LightningModule; pass ``model=lambda pl_module: pl_module.net`` to probe a
    submodule. The loss is read from the training step's output when present.
    """

    def __init__(self, prompts, targets, every: int, out_dir, replay: bool = True, model=None, **recorder_kwargs):
        super().__init__()
        self.prompts, self.targets, self.every = prompts, targets, every
        self.files = _outputs(out_dir, replay)
        self.select = model
        self.kw = recorder_kwargs
        self.rec: Optional[Recorder] = None

    def on_train_start(self, trainer, pl_module):
        kw = dict(self.kw)
        kw.setdefault("live_path", self.files["json_path"])
        kw.setdefault("total_steps", trainer.max_steps if trainer.max_steps and trainer.max_steps > 0 else None)
        target = self.select(pl_module) if callable(self.select) else pl_module
        self.rec = Recorder(target, self.prompts, self.targets, every=self.every, **kw)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        self.rec.after_step(trainer.global_step, loss=loss)    # repeated steps are ignored

    def on_train_end(self, trainer, pl_module):
        if self.rec is not None:
            self.rec.export(self.files["json_path"], dashboard=self.files["dashboard"], html=self.files["html"])
