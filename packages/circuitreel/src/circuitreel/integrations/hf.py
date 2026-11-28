"""Hugging Face Trainer callback (needs `pip install transformers`).

The model must still contain ``AttentionTap`` capture points (see the README);
these callbacks only replace the three calls around the optimiser step.
"""
from __future__ import annotations

import json
import time
import warnings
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

    Three more records hold what the weights cannot give back afterwards: the training
    settings (``training.json``), every row the Trainer logs (``trainer_log.jsonl``: learning
    rate, gradient norm, evaluation metrics) and the first training batch as the model
    received it (``first_batch.json``; ``batch="counts"`` keeps no ids or text, ``"off"``
    nothing). Writing them never raises: a failure is a warning and training goes on.

    * ``on_train_begin``: writes the recipe and the settings, decides where the weights come
      from (``weights``: its own snapshots, or the Trainer's checkpoints with ``weights.json``),
      opens the spool (snapshot of step 0) when it writes snapshots, and puts a read-only hook
      on the model for its first training call.
    * ``on_step_end``: snapshots when ``state.global_step`` is a scheduled step.
    * ``on_log``: appends the logged row, and the loss with its step.
    * ``on_train_end``: flushes and marks the spool (or ``weights.json``) finished. A run that stops with an
      exception leaves the spool marked running; its snapshots can still be probed.

    Only the main process writes (``state.is_world_process_zero``)."""

    def __init__(self, out_dir, probes=None, snapshots: Optional[int] = None, every: Optional[int] = None,
                 batch: str = "full", answer_marker: Optional[str] = None, weights: str = "auto",
                 adaptive: Optional[float] = None, adaptive_window: int = 10, adaptive_max: int = 100,
                 grads: str = "layers", trackers="auto"):
        from ..offline import BATCH_MODES, WEIGHT_MODES
        if grads not in ("layers", "off"):
            raise ValueError(f'grads must be "layers" or "off", got {grads!r}')
        self.grads = grads
        if isinstance(trackers, str) and trackers not in ("auto", "off"):
            raise ValueError(f'trackers must be "auto", "off" or a list of sinks, got {trackers!r}')
        self.trackers, self._sinks = trackers, None
        if batch not in BATCH_MODES:
            raise ValueError(f"batch must be one of {BATCH_MODES}, got {batch!r}")
        if weights not in WEIGHT_MODES:
            raise ValueError(f"weights must be one of {WEIGHT_MODES}, got {weights!r}")
        if adaptive is not None and not adaptive > 0:
            raise ValueError("adaptive must be a positive relative change, for example 0.1")
        if weights == "checkpoints" and adaptive is not None:
            raise ValueError("adaptive adds circuitreel's own snapshots; with weights=\"checkpoints\" the Trainer's save_steps decides the steps")
        self.adaptive, self.adaptive_window, self.adaptive_max = adaptive, adaptive_window, adaptive_max
        self._loss_hook, self._losses, self._no_loss_warned = None, [], False
        if weights == "checkpoints" and (snapshots is not None or every is not None):
            raise ValueError("snapshots= and every= schedule circuitreel's own snapshots; with weights=\"checkpoints\" "
                             "the Trainer's save_steps decides the steps")
        self.out_dir, self.spool = Path(out_dir), Path(out_dir) / "spool"
        self.probes, self.snapshots, self.every, self.batch = probes, snapshots, every, batch
        self.answer_marker, self.weights = answer_marker, weights
        self.weights_used = None                          # "spool" or "checkpoints", decided when training starts
        self.writer = None
        self.recipe = None
        self.trainer = None                               # set by circuitreel.watch
        self._batch_hook = None
        if probes is not None and not Path(probes).exists():
            raise FileNotFoundError(f"probe file {probes} does not exist")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return
        import shutil

        from ..offline import PROBES, WEIGHTS_RECORD, choose_weights, write_recipe, write_weights_record
        from ..snapshots import MANIFEST, SnapshotWriter, SpoolError
        model = getattr(model, "module", model)           # unwrap DataParallel / DDP
        tok = kwargs.get("processing_class") or kwargs.get("tokenizer")
        for f in (MANIFEST, WEIGHTS_RECORD):                # refuse before anything of the earlier run is overwritten
            if (self.spool / f).exists():
                raise SpoolError(f"{self.spool} already holds a run ({f}); use a new directory for each run")
        self.spool.mkdir(parents=True, exist_ok=True)
        self.recipe = write_recipe(model, self.spool, tok)
        mode, why = choose_weights(self.weights, args, state, self.recipe,
                                   scheduled=self.snapshots is not None or self.every is not None or self.adaptive is not None)
        self.weights_used = mode
        if mode == "checkpoints":
            write_weights_record(model, self.spool, args, state, why)
            print(f"circuitreel: no separate snapshots; the record points at the Trainer's checkpoints in "
                  f"{args.output_dir} ({why})")
        else:
            schedule = {"every": self.every} if self.every else {"probes": self.snapshots or 10}
            self.writer = SnapshotWriter(model, self.spool, total_steps=state.max_steps or None,
                                         run_info={"trainer": type(self).__module__, "max_steps": state.max_steps,
                                                   "weights_why": why}, adaptive=self.adaptive,
                                         adaptive_window=self.adaptive_window, adaptive_max=self.adaptive_max, **schedule)
            if self.adaptive is not None:
                # the loss the trainer computes anyway, read from the model's own training output: no extra pass
                def keep_loss(module, args_, output):
                    if module.training:
                        loss = output.get("loss") if isinstance(output, dict) else getattr(output, "loss", None)
                        if loss is not None:
                            self._losses.append(loss.detach())
                self._loss_hook = model.register_forward_hook(keep_loss)
        if self.probes is not None:
            shutil.copyfile(self.probes, self.spool / PROBES)
        self._keep("the training settings", self._write_training, args, state, dict(kwargs, model=model))
        if self.batch != "off":
            self._keep("the first batch", self._arm_batch_hook, model, tok, args)
            self._keep("the dataset scan", self._write_scan, kwargs.get("train_dataloader"), tok, args)
        if self.batch == "off":                            # no first batch to wait for: the record is as full as it gets
            self._track()
        import atexit
        atexit.register(self._aborted)                    # undone in on_train_end: see _aborted

    def _track(self) -> None:
        """Send the run's record to the trackers this run logs to (see ``integrations.trackers``): once the
        first batch has been seen, so the input checks have something to read, and again when the run ends.
        A tracker that fails is a warning, like every other record."""
        if self.trackers == "off" or self.weights_used is None:
            return
        self._keep("the record for the trackers", self._send_record)

    def _send_record(self) -> None:
        from . import trackers as T
        if self._sinks is None:
            with T.random_state_kept():
                self._sinks = T.active_sinks() if self.trackers == "auto" else list(self.trackers)
                if self._sinks:
                    T.write_references(self.spool, self._sinks)
        if not self._sinks:
            return
        record = T.run_record(self.out_dir)
        with T.random_state_kept():                       # a tracker library drawing a random id must not move training
            for sink in self._sinks:
                self._keep(f"the record for {type(sink).__name__}", sink.on_record, record)

    def _aborted(self) -> None:
        """The process is exiting and training never reached its end (an exception, an out-of-memory error, Ctrl-C):
        say so in the record, which would otherwise read "running" for ever. A process that is killed outright, or a
        machine that goes away, never gets here; such a run still reads "running"."""
        try:
            if self.writer is not None:
                self.writer.close("aborted")
                self.writer = None
            elif self.weights_used == "checkpoints":
                from ..offline import close_weights_record
                close_weights_record(self.spool, None, "aborted")
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")           # a tracker already shut down is nothing to report now
                self._track()
        except Exception:                                 # noqa: BLE001  the interpreter is going down; nothing to tell
            pass

    @staticmethod
    def _keep(what: str, fn, *a) -> None:
        """Run a record writer; a failure is a warning, never an error in someone's training run."""
        try:
            fn(*a)
        except Exception as e:                           # noqa: BLE001
            import warnings
            warnings.warn(f"circuitreel: {what} could not be recorded ({type(e).__name__}: {e}); "
                          "training and snapshots are not affected", RuntimeWarning)

    def _write_training(self, args, state, kwargs) -> None:
        from ..offline import TRAINING, describe_setup, describe_training
        doc = describe_training(args, state, trainer=self.trainer, optimizer=kwargs.get("optimizer"),
                                lr_scheduler=kwargs.get("lr_scheduler"), train_dataloader=kwargs.get("train_dataloader"))
        if kwargs.get("model") is not None:
            tok = kwargs.get("processing_class") or kwargs.get("tokenizer")
            doc["model"] = describe_setup(kwargs["model"], tok, ((self.recipe or {}).get("base") or {}).get("name_or_path"))
        (self.spool / TRAINING).write_text(json.dumps(doc, indent=1) + "\n")

    def _write_scan(self, dataloader, tok, args) -> None:
        """Counts over the training set and a sample of its rows. Reads rows by index; draws from its own random
        generator, so the trainer's shuffling is untouched."""
        from ..offline import DATASET_SCAN, describe_dataset
        dataset = getattr(dataloader, "dataset", None)
        if dataset is None or not hasattr(dataset, "__len__"):
            return                                        # a streamed dataset has no rows to index
        doc = describe_dataset(dataset, tok, mode=self.batch, seed=int(getattr(args, "seed", 0) or 0))
        (self.spool / DATASET_SCAN).write_text(json.dumps(doc, indent=1) + "\n")

    def _arm_batch_hook(self, model, tok, args=None) -> None:
        """Record the arguments of the model's first call in training mode, then remove the hook.
        The hook returns nothing, so the call goes ahead with the arguments it was given."""
        from ..offline import FIRST_BATCH, answer_marker, describe_batch, stop_token_ids
        marker = answer_marker(tok, self.answer_marker)
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        stops = stop_token_ids(base, tok)
        limits = [v for v in (getattr(model, "max_seq_length", None), getattr(base, "max_seq_length", None),
                              getattr(args, "max_length", None), getattr(args, "max_seq_length", None))
                  if isinstance(v, int) and v > 0]
        limit = min(limits) if limits else None            # the length examples are cut to, where the run says

        def write(args, kwargs):
            doc = describe_batch(args, kwargs, tok, mode=self.batch, marker=marker, stops=stops, limit=limit)
            (self.spool / FIRST_BATCH).write_text(json.dumps(doc, indent=1) + "\n")

        def hook(module, args, kwargs):
            if not module.training:                       # an evaluation before the first step is not the batch
                return None
            self._drop_batch_hook()
            self._keep("the first batch", write, args, kwargs)
            self._track()
            return None

        self._batch_hook = model.register_forward_pre_hook(hook, with_kwargs=True)

    def _drop_batch_hook(self) -> None:
        if self._batch_hook is not None:
            self._batch_hook.remove()
            self._batch_hook = None

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        """Gradient norms per layer, at the steps the trainer logs: after any clipping, just before the optimiser
        uses them. Only read."""
        if self.grads == "off" or self.weights_used is None or model is None or not state.is_world_process_zero:
            return
        step, every = state.global_step + 1, getattr(args, "logging_steps", None)
        if not every or every < 1 or step % int(every):
            return
        self._keep("the gradient norms", self._write_grads, getattr(model, "module", model), step)

    def _write_grads(self, model, step: int) -> None:
        import re

        import torch
        from ..offline import GRAD_LOG
        squares: dict = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.requires_grad or p.grad is None:
                    continue
                m = re.search(r"\.(\d+)\.", name)             # the first number in the name is the layer's index
                key = m.group(1) if m else "other"
                sq = p.grad.detach().float().pow(2).sum()
                squares[key] = sq if key not in squares else squares[key] + sq
            if not squares:
                return
            layers = {k: float(v.sqrt().item()) for k, v in squares.items()}
            total = float(torch.stack(list(squares.values())).sum().sqrt().item())
        row = {"step": int(step), "unix": round(time.time(), 3), "total": total,
               "layers": {k: layers[k] for k in sorted(layers, key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0))}}
        with open(self.spool / GRAD_LOG, "a") as f:
            f.write(json.dumps(row) + "\n")

    def on_step_end(self, args, state, control, **kwargs):
        if self.writer is not None:
            loss = None
            if self.adaptive is not None:
                if self._losses:                          # several forward passes per step with gradient accumulation
                    import torch
                    loss = float(torch.stack([x.float().mean() for x in self._losses]).mean().item())
                    self._losses.clear()
                elif not self._no_loss_warned:
                    self._no_loss_warned = True
                    warnings.warn("circuitreel: adaptive snapshots need the model's training output to carry a loss; "
                                  "none was seen, so only the scheduled snapshots are written")
            self.writer.after_step(state.global_step, loss)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.weights_used is None or not logs:
            return
        from ..offline import LOSSES, TRAINER_LOG
        self._keep("a trainer log row", self._write_log_row, self.spool / TRAINER_LOG, state.global_step, logs)
        if "loss" in logs:
            with open(self.spool / LOSSES, "a") as f:
                f.write(json.dumps({"step": state.global_step, "loss": float(logs["loss"]), "unix": round(time.time(), 3)}) + "\n")

    @staticmethod
    def _write_log_row(path, step: int, logs: dict) -> None:
        """One trainer log row: its numbers, by the trainer's own names. Non-numbers are left out."""
        row = {"step": int(step)}
        for k, v in logs.items():
            if isinstance(v, bool) or k == "step":
                continue
            if hasattr(v, "item"):                        # a 0-d tensor or numpy scalar
                v = v.item()
            if isinstance(v, (int, float)):
                row[str(k)] = v
        row["unix"] = round(time.time(), 3)               # when the row was logged, on this machine's clock
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def on_train_end(self, args, state, control, **kwargs):
        self._drop_batch_hook()
        if self._loss_hook is not None:
            self._loss_hook.remove()
            self._loss_hook = None
        import atexit
        atexit.unregister(self._aborted)
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.weights_used == "checkpoints":
            from ..offline import close_weights_record
            self._keep("the end of the run", close_weights_record, self.spool, state)
        self._track()
