"""Probe off the training process: write weight snapshots during training, probe them elsewhere.

In-loop probing pauses training for every probe. This module moves the probes out:

* the trainer keeps a ``SnapshotWriter``. At each scheduled step it clones the trainable
  weights (a LoRA adapter: a few milliseconds) and a background thread writes them to a
  *spool* directory, one safetensors file per step;
* a ``SpoolProber`` holds its own copy of the model, loads each snapshot into it and runs an
  ordinary ``Recorder`` probe. It runs **after training** on the same machine, or **while
  training runs** on another GPU or machine that can see the spool directory.

    # trainer
    snap = SnapshotWriter(model, "runs/x/spool", probes=10, total_steps=steps)
    for step in range(1, steps + 1):
        ...; opt.step()
        snap.after_step(step, loss)
    snap.close()

    # prober (later, or on another GPU with follow=True)
    rec = Recorder(worker_model, prompts, targets, every=1, capture_initial=False, cost_budget=None)
    SpoolProber(worker_model, "runs/x/spool", rec).run(follow=False)
    rec.export("runs/x/run.json", dashboard="runs/x/dashboard.html")

The prober's model must be built the same way as the trainer's (same base weights, same
adapter configuration). Three checks raise instead of recording a wrong number: a
fingerprint of the frozen weights must match the trainer's, every snapshot must carry
exactly the model's trainable parameter names and shapes, and only files that were renamed
into place are ever read.

**One GPU means probe after training.** Following a live run from the GPU that is training
it would slow training as much as in-loop probing does, so ``run(follow=True)`` refuses
when the prober's model is on the trainer's GPU and the run has not finished.

Scope: any model whose trainable parameters are small enough to copy at the chosen schedule.
Built for LoRA adapters; a fully trainable model works but each snapshot is the whole model.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import socket
import struct
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch import nn

SPOOL_FORMAT = "circuitreel.spool/1"
MANIFEST, INDEX = "spool.json", "index.jsonl"


class SpoolError(RuntimeError):
    """The spool and the prober's model do not belong together; nothing was recorded."""


def _safetensors():
    try:
        from safetensors.torch import load_file, save_file
    except ImportError as e:                                    # pragma: no cover
        raise ImportError("circuitreel.snapshots needs the safetensors package (pip install safetensors)") from e
    return load_file, save_file


def trainable(model: nn.Module) -> dict:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def base_fingerprint(model: nn.Module, with_dtype: bool = True) -> str:
    """A cheap fingerprint of the frozen weights: every frozen parameter's name, shape and
    dtype, plus the float64 sum of its first and last 1024 elements. It catches a different
    base model, revision, precision or quantisation; it is not a hash of every weight.
    ``with_dtype=False`` leaves the dtype out, so a model whose frozen weights were cast to a
    wider type without changing their values has the same fingerprint. A parameter that has been
    offloaded (it sits on the ``meta`` device, as when a model does not fit the GPU) is recorded
    by name and shape only, so such a run's fingerprint will not match a fully loaded model's."""
    h = hashlib.sha256()
    n = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        if p.device.type == "meta":                              # offloaded by accelerate: there are no values to read
            edge = "offloaded"                                   # (a model too big for the GPU). Never fail training here.
        else:
            flat = p.detach().reshape(-1)
            edge = torch.cat([flat[:1024], flat[-1024:]])
            if edge.device.type == "mps":                       # MPS has no float64; other devices are left as they were,
                edge = edge.cpu()                                # so fingerprints already recorded on them do not change
            edge = edge.double().sum().item()
        h.update(f"{name}|{tuple(p.shape)}|{p.dtype if with_dtype else ''}|{edge!r}\n".encode())
        n += 1
    return f"{n}:{h.hexdigest()[:24]}"


RENTAL_ENV = "CIRCUITREEL_RENTAL"


def rental_from_env() -> Optional[dict]:
    """The rented machine this run is on, when whoever launched it said so: ``CIRCUITREEL_RENTAL=provider:rental_id``
    (for example ``lambda:0a1b2c``). ``{"provider", "rental_id"}``, or None when the variable is unset or empty.
    A value with no colon is kept as the rental id with no provider; one with no rental id is not recorded, with a
    warning."""
    raw = (os.environ.get(RENTAL_ENV) or "").strip()
    if not raw:
        return None
    provider, sep, rental = raw.partition(":")
    provider, rental = (provider.strip() or None, rental.strip()) if sep else (None, raw)
    if not rental:
        warnings.warn(f"circuitreel: {RENTAL_ENV}={raw!r} names no rental (expected provider:rental_id); none is recorded")
        return None
    return {"provider": provider, "rental_id": rental}


def describe_code() -> Optional[dict]:
    """Which code is training: the git commit, branch and number of modified tracked files of the repository the
    training script is in (or the working directory, when there is no script file), and the script's file name.
    None outside a git repository or when git cannot be run. No paths and no remote address are kept."""
    import sys
    script = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    where = script.resolve().parent if script is not None and script.is_file() else Path.cwd()
    code = code_of(where)
    if code is None:
        return None
    return {**code, "script": script.name if script is not None and script.is_file() else None}


def code_of(where) -> Optional[dict]:
    """The git commit, branch and number of modified tracked files of the repository ``where`` is in, or None outside
    a repository or when git cannot be run. No paths and no remote address are kept."""
    import subprocess

    def git(*args) -> Optional[str]:
        try:
            out = subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    if not commit:
        return None
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty_files": None if dirty is None else len([line for line in dirty.splitlines() if line.strip()])}


def run_identity(model: nn.Module) -> dict:
    """What tells one recorded run from another and says where it trained, written into ``spool.json`` and
    ``weights.json`` alike: a ``run_id`` that copies of the run directory keep, when it was created, the trainer's
    host name and device type (``cuda``, ``mps``, ``cpu``; None for a model with no parameters), and the rental
    from the environment. A run directory written before these fields existed has none of them."""
    try:
        device = next(model.parameters()).device.type
    except StopIteration:
        device = None
    try:
        code = describe_code()
    except Exception:                                     # noqa: BLE001  never an error in someone's training run
        code = None
    return {"run_id": uuid.uuid4().hex, "created_unix": time.time(), "trainer_host": socket.gethostname(),
            "trainer_device": device, "rental": rental_from_env(), "code": code}
def byte_fingerprint(model: nn.Module, with_dtype: bool = True) -> str:
    """The frozen weights' fingerprint that does not depend on the device: every frozen parameter's name,
    shape and dtype, plus a hash of the exact values of its first and last 1024 elements, read on the CPU as
    float64 and packed little-endian. The same weights give the same string on a CUDA GPU, an Apple GPU and a
    CPU, which ``base_fingerprint`` (a sum made on the model's device) does not promise. Widening a float is
    exact, so with ``with_dtype=False`` a model whose frozen weights were cast to a wider type has the same
    fingerprint. Like ``base_fingerprint`` it is not a hash of every weight, and an offloaded parameter is
    recorded by name and shape only."""
    h = hashlib.sha256()
    n = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        if p.device.type == "meta":
            edge = "offloaded"
        else:
            flat = p.detach().reshape(-1)
            vals = torch.cat([flat[:1024], flat[-1024:]]).cpu().double().tolist()
            edge = hashlib.sha256(struct.pack(f"<{len(vals)}d", *vals)).hexdigest()
        h.update(f"{name}|{tuple(p.shape)}|{p.dtype if with_dtype else ''}|{edge}\n".encode())
        n += 1
    return f"b1:{n}:{h.hexdigest()[:24]}"


def fingerprints(model: nn.Module) -> dict:
    """The four manifest fields that identify the frozen weights. The ``_bytes`` pair is what a prober compares;
    the older pair is still written so that a circuitreel without ``byte_fingerprint`` can read the run."""
    return {"base_fingerprint": base_fingerprint(model),
            "base_fingerprint_values": base_fingerprint(model, with_dtype=False),
            "base_fingerprint_bytes": byte_fingerprint(model),
            "base_fingerprint_bytes_values": byte_fingerprint(model, with_dtype=False)}


def frozen_weights_match(model: nn.Module, manifest: dict) -> tuple:
    """``(same, same_values, mine, theirs)`` for a prober's model against a run's manifest. A manifest with the
    byte fingerprint is compared by it; one written before it existed is compared by the older sum, as before.
    ``same_values`` is None when the manifest has no fingerprint without the dtype."""
    if manifest.get("base_fingerprint_bytes") is not None:
        full, values, fn = "base_fingerprint_bytes", "base_fingerprint_bytes_values", byte_fingerprint
    else:
        full, values, fn = "base_fingerprint", "base_fingerprint_values", base_fingerprint
    mine, theirs = fn(model), manifest[full]
    if mine == theirs:
        return True, True, mine, theirs
    same_values = None if manifest.get(values) is None else fn(model, with_dtype=False) == manifest[values]
    return False, same_values, mine, theirs


def gpu_identity(model: nn.Module) -> Optional[str]:
    """host + GPU uuid of the device holding the model, or None on CPU."""
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        return None
    if dev.type != "cuda":
        return None
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    uuid = getattr(torch.cuda.get_device_properties(idx), "uuid", None)
    return f"{socket.gethostname()}/{uuid or idx}"


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def step_file(step: int) -> str:
    return f"step-{int(step):09d}.safetensors"


class SnapshotWriter:
    """
    model : the model being trained. Its trainable parameters are what is written.
    spool : directory for the snapshots (created). On the training machine, a memory-backed
        path such as ``/dev/shm/...`` keeps the write off the disk.
    every / probes+total_steps : the schedule, as for ``Recorder``. Step 0 is always written
        (at construction, unless ``capture_initial=False``).
    steps : alternative to ``every`` and ``probes``: snapshot at exactly these steps (plus step 0),
        for example ``circuitreel.log_steps(total_steps)``.
    extra_steps : more steps to snapshot.
    background : write on a background thread (default). The training thread then only
        clones the tensors on their device. False writes inline (tests, debugging).
    max_pending : if this many snapshots are waiting to be written, ``after_step`` blocks
        until one is done, so a slow disk bounds memory instead of growing a queue silently.
    """

    def __init__(self, model: nn.Module, spool, every: Optional[int] = None, probes: Optional[int] = None,
                 total_steps: Optional[int] = None, extra_steps: Iterable[int] = (), capture_initial: bool = True,
                 background: bool = True, max_pending: int = 4, run_info: Optional[dict] = None,
                 steps: Optional[Iterable[int]] = None, adaptive: Optional[float] = None, adaptive_window: int = 10,
                 adaptive_max: int = 100):
        if adaptive is not None and not adaptive > 0:
            raise ValueError("adaptive must be a positive relative change, for example 0.1")
        # adaptive: also snapshot between scheduled steps when the smoothed training loss given to after_step has
        # moved by this share since the last snapshot. Nothing is computed for it: the loss is the trainer's own.
        self.adaptive = None if adaptive is None else float(adaptive)
        self.adaptive_window, self.adaptive_max = max(1, int(adaptive_window)), max(0, int(adaptive_max))
        self.adaptive_steps: list = []
        self._ema = self._ema_ref = self._ema_floor = None
        if steps is not None:
            if every is not None or probes is not None:
                raise ValueError("pass exactly one of every=, probes= or steps=")
            extra_steps = set(extra_steps) | {int(x) for x in steps if int(x) > 0}
            every = 1 << 62
        if (every is None) == (probes is None):
            raise ValueError("pass exactly one of every=, probes= or steps=")
        if probes is not None:
            if not total_steps:
                raise ValueError("probes= needs total_steps=")
            every = -(-int(total_steps) // int(probes))
        if every < 1:
            raise ValueError("every must be >= 1")
        self.model, self.every = model, int(every)
        self.total_steps = int(total_steps) if total_steps else None
        self.extra_steps = {int(s) for s in extra_steps} | ({self.total_steps} if self.total_steps else set())
        self.spool = Path(spool)
        self.spool.mkdir(parents=True, exist_ok=True)
        if (self.spool / MANIFEST).exists():
            raise SpoolError(f"{self.spool} already holds a spool; use a new directory for each run")
        self._params = trainable(model)
        if not self._params:
            raise ValueError("the model has no trainable parameters to snapshot")
        self._written: set = set()
        self._error: Optional[BaseException] = None
        self._index_lock = threading.Lock()
        self.manifest = {
            "format": SPOOL_FORMAT, "state": "running", "every": None if steps is not None else self.every,
            "total_steps": self.total_steps,
            **run_identity(model), **fingerprints(model),
            "trainable": {n: [list(p.shape), str(p.dtype)] for n, p in self._params.items()},
            "trainable_bytes": sum(p.numel() * p.element_size() for p in self._params.values()),
            "trainer_gpu": gpu_identity(model), "run": dict(run_info or {}),
        }
        _atomic_json(self.spool / MANIFEST, self.manifest)
        self._queue: Optional[queue.Queue] = queue.Queue(maxsize=max_pending) if background else None
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._drain, name="circuitreel-snapshots", daemon=True)
            self._thread.start()
        if capture_initial:
            self.snapshot(0)

    # ------------------------------------------------------------------ trainer side
    def after_step(self, step: int, loss=None) -> bool:
        """Call once after ``optimizer.step()``. Snapshots only on scheduled steps."""
        step = int(step)
        moved = self._loss_moved(loss)
        scheduled = step % self.every == 0 or step in self.extra_steps
        if step in self._written or not (scheduled or moved):
            return False
        if not scheduled:
            self.adaptive_steps.append(step)
        self.snapshot(step, loss)
        self._ema_ref = self._ema
        return True

    def _loss_moved(self, loss) -> bool:
        """Update the smoothed loss; whether it has moved by ``adaptive`` (relative) since the last snapshot."""
        if self.adaptive is None or loss is None:
            return False
        v = float(loss.detach().item() if torch.is_tensor(loss) else loss)
        if v != v:                                       # a NaN loss says nothing about movement
            return False
        if self._ema is None:
            self._ema, self._ema_floor = v, 0.05 * abs(v)
        else:
            a = 2.0 / (self.adaptive_window + 1)
            self._ema += a * (v - self._ema)
        if self._ema_ref is None:
            self._ema_ref = self._ema
            return False
        if len(self.adaptive_steps) >= self.adaptive_max:
            return False
        return abs(self._ema - self._ema_ref) >= self.adaptive * max(abs(self._ema_ref), self._ema_floor)

    def snapshot(self, step: int, loss=None) -> None:
        if self._error is not None:
            raise SpoolError("the snapshot writer thread failed") from self._error
        t0 = self._now()
        # the only work on the training thread: clone on the tensors' own device
        tensors = {n: p.detach().clone() for n, p in self._params.items()}
        loss_v = None if loss is None else float(loss.detach().item() if torch.is_tensor(loss) else loss)
        item = (int(step), tensors, loss_v, self._now() - t0, time.time())
        self._written.add(int(step))
        if self._queue is None:
            self._write(item)
        else:
            self._queue.put(item)                       # blocks when max_pending are waiting

    def close(self, state: str = "finished") -> None:
        """Flush pending snapshots and mark the spool finished. Call when training ends."""
        if self._queue is not None and self._thread is not None:
            self._queue.put(None)
            self._thread.join()
            self._thread = None
        if self._error is not None:
            raise SpoolError("the snapshot writer thread failed") from self._error
        self.manifest.update(state=state, closed_unix=time.time(), snapshots=len(self._written))
        if self.adaptive is not None:
            self.manifest["adaptive"] = {
                "signal": "the training loss given to after_step, smoothed (exponential mean)",
                "relative_change": self.adaptive, "window": self.adaptive_window, "max_extra_snapshots": self.adaptive_max,
                "steps": sorted(self.adaptive_steps),
                "meaning": "snapshots added between the scheduled ones because the smoothed training loss had moved by "
                           "relative_change since the last snapshot"}
        _atomic_json(self.spool / MANIFEST, self.manifest)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close("finished" if exc_type is None else "aborted")

    # ------------------------------------------------------------------ writer thread
    def _now(self) -> float:
        dev = next(iter(self._params.values())).device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._write(item)
            except BaseException as e:                  # surfaced on the training thread at the next call
                self._error = e
                return

    def _write(self, item) -> None:
        _, save_file = _safetensors()
        step, tensors, loss, clone_s, taken = item
        t0 = time.perf_counter()
        cpu = {n: t.to("cpu") for n, t in tensors.items()}
        path = self.spool / step_file(step)
        tmp = path.with_name(path.name + ".tmp")
        save_file(cpu, str(tmp), metadata={"step": str(step), "loss": "" if loss is None else repr(loss),
                                           "format": SPOOL_FORMAT})
        os.replace(tmp, path)                           # readers only ever see complete files
        row = {"step": step, "loss": loss, "file": path.name, "bytes": path.stat().st_size,
               "clone_s": clone_s, "write_s": time.perf_counter() - t0, "taken_unix": taken, "written_unix": time.time()}
        with self._index_lock, open(self.spool / INDEX, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()


# ---------------------------------------------------------------------- prober side
def read_spool(spool) -> tuple:
    """(manifest, rows) of a spool; rows are the complete index lines in file order."""
    spool = Path(spool)
    if not (spool / MANIFEST).exists():
        raise SpoolError(f"{spool} is not a circuitreel spool (no {MANIFEST})")
    manifest = json.loads((spool / MANIFEST).read_text())
    if manifest.get("format") != SPOOL_FORMAT:
        raise SpoolError(f"unsupported spool format {manifest.get('format')!r}")
    rows = []
    if (spool / INDEX).exists():
        for line in (spool / INDEX).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:                # a line still being appended
                break
    return manifest, rows


def refuse_same_gpu(trainer_gpu: Optional[str], prober_gpu: Optional[str], spool_state: str) -> Optional[str]:
    """The reason following is refused, or None. Following a *running* spool from the GPU
    that trains it is not offered: it would slow training like in-loop probing."""
    if spool_state == "running" and trainer_gpu is not None and trainer_gpu == prober_gpu:
        return ("the prober's model is on the GPU that is training this run. Probe after training "
                "(run(follow=False) once the writer has closed) or put the prober on another GPU or machine.")
    return None


class SpoolSource:
    """The snapshots of a spool directory. ``SpoolProber`` reads weights through a source, so
    another layout (``circuitreel.checkpoints``: a Trainer's ``checkpoint-N`` directories) can
    be probed by the same code. A source has ``path``, ``read()`` -> (manifest, rows),
    ``available(row)`` and ``tensors(row, device)`` -> {trainable parameter name: tensor}."""

    def __init__(self, spool):
        self.path = Path(spool)

    def read(self) -> tuple:
        return read_spool(self.path)

    def available(self, row: dict) -> bool:
        return (self.path / row["file"]).exists()

    def tensors(self, row: dict, device: str) -> dict:
        load_file, _ = _safetensors()
        return load_file(str(self.path / row["file"]), device=device)


class SpoolProber:
    """
    model : the prober's own copy of the model, built like the trainer's.
    spool : the directory a ``SnapshotWriter`` is writing or has written, or a source object
        (see ``SpoolSource``). A source whose manifest has ``base_fingerprint: None`` has no
        record of the trainer's frozen weights: the check is not made, and the record says so
        (``frozen_weights_verified: false`` and the manifest's ``unverified_reason``).
    recorder : a ``Recorder`` on ``model``, created with ``every=1, capture_initial=False,
        cost_budget=None`` (the prober decides the steps; training time is not the prober's).
    backlog : when following and several snapshots are waiting, ``"latest"`` (default)
        probes the newest first so the live view stays current and fills in the others
        once the run has finished; ``"all"`` probes strictly in order.
    poll_s : how often a following prober re-reads the index.
    allow_cast : accept a prober whose frozen weights have the trainer's values in another
        dtype (for example the bf16 base cast to float32 to probe without 16-bit rounding).
        The record then says the precisions differ. Weights loaded from a float32 checkpoint
        are different values and are still refused.
    """

    def __init__(self, model: nn.Module, spool, recorder, backlog: str = "latest", poll_s: float = 0.5,
                 allow_cast: bool = False):
        if backlog not in ("latest", "all"):
            raise ValueError("backlog must be 'latest' or 'all'")
        self.source = spool if hasattr(spool, "tensors") else SpoolSource(spool)
        self.model, self.spool, self.rec = model, self.source.path, recorder
        self.backlog, self.poll_s = backlog, float(poll_s)
        self._params = trainable(model)
        self.manifest, _ = self.source.read()
        want = self.manifest["trainable"]
        have = {n: [list(p.shape), str(p.dtype)] for n, p in self._params.items()}
        if have != want:
            missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
            differ = sorted(n for n in set(want) & set(have) if want[n] != have[n])
            raise SpoolError("the prober's trainable parameters do not match the spool's: "
                             f"{len(missing)} missing (e.g. {missing[:2]}), {len(extra)} extra (e.g. {extra[:2]}), "
                             f"{len(differ)} with another shape or dtype (e.g. {differ[:2]}). Build the prober's "
                             "model with the trainer's adapter configuration.")
        self.cast = False
        self.verified = self.manifest.get("base_fingerprint") is not None
        if self.verified:
            same, same_values, mine, theirs = frozen_weights_match(model, self.manifest)
            if not same:
                if not (allow_cast and same_values):
                    raise SpoolError(f"the prober's frozen weights ({mine}) are not the trainer's "
                                     f"({theirs}): different base model, revision, precision or "
                                     "quantisation. Nothing was recorded."
                                     + (" The values match in another dtype; pass allow_cast=True to probe in this precision."
                                        if same_values else ""))
                self.cast = True
        self.skipped_live: list = []                    # steps passed over while following, probed later
        self.after_snapshot = None                      # called with each row once it is probed (replies)
        self.lag_s: dict = {}                           # step -> seconds from snapshot taken to probe finished
        self.probe_s: dict = {}

    def load(self, row: dict) -> None:
        """Copy one snapshot into the model's trainable parameters, in place."""
        dev = next(iter(self._params.values())).device
        sd = self.source.tensors(row, str(dev))
        if set(sd) != set(self._params):
            raise SpoolError(f"snapshot {row['file']} does not hold exactly the model's trainable parameters")
        with torch.no_grad():
            for n, p in self._params.items():
                if sd[n].shape != p.shape:
                    raise SpoolError(f"snapshot {row['file']}: {n} has shape {tuple(sd[n].shape)}, expected {tuple(p.shape)}")
                p.copy_(sd[n])

    def _probe(self, row: dict) -> None:
        t0 = time.perf_counter()
        self.load(row)
        self.rec.after_step(row["step"], row.get("loss"))
        self.probe_s[row["step"]] = time.perf_counter() - t0
        if row.get("taken_unix") is not None:
            self.lag_s[row["step"]] = time.time() - row["taken_unix"]
        self._annotate()
        if self.after_snapshot is not None:                  # the snapshot's weights are still loaded
            self.after_snapshot(row)

    def _annotate(self) -> None:
        m, rows = self.source.read()
        done = sorted(self.rec.observations)
        by_step = {r["step"]: r for r in rows if r.get("clone_s") is not None}
        self.rec.run_info["snapshots"] = {
            "source": m.get("source_description")
            or "weights written by the trainer at each scheduled step and probed in a separate model copy",
            "frozen_weights_verified": self.verified,
            **({} if self.verified else {"unverified_reason": m.get("unverified_reason")}),
            "spool_state": m.get("state"), "snapshot_bytes": m.get("trainable_bytes"),
            "prober_device": str(next(self.model.parameters()).device),
            "prober_dtype": sorted({str(p.dtype) for p in self.model.parameters()}),
            "frozen_weights_cast_from_trainer_precision": self.cast,
            # None when the source is not circuitreel's writer (the trainer's own checkpoints)
            "trainer_blocked_s": None if not by_step else {
                "total": sum(by_step[s]["clone_s"] for s in done if s in by_step),
                "per_snapshot_max": max((by_step[s]["clone_s"] for s in done if s in by_step), default=None)},
            "skipped_while_following": sorted(self.skipped_live),
            "lag_s": {str(s): round(self.lag_s[s], 3) for s in sorted(self.lag_s)},
            "probe_s": {str(s): round(self.probe_s[s], 3) for s in sorted(self.probe_s)},
        }

    def run(self, follow: bool = False, timeout_s: Optional[float] = None) -> list:
        """Probe every snapshot not yet in the recorder; returns the steps probed, in the
        order they were probed. ``follow=True`` keeps going until the writer closes the spool."""
        manifest, rows = self.source.read()
        if follow:
            why = refuse_same_gpu(manifest.get("trainer_gpu"), gpu_identity(self.model), manifest.get("state"))
            if why:
                raise SpoolError(why)
        order, deadline = [], None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            manifest, rows = self.source.read()
            # a row whose file has not arrived yet (a file sync copies the index and the snapshots
            # separately) is simply not there yet
            pending = [r for r in rows if r["step"] not in self.rec.observations and self.source.available(r)]
            waiting = [r["step"] for r in rows if r["step"] not in self.rec.observations and not self.source.available(r)]
            running = follow and manifest.get("state") == "running"
            if pending:
                if running and self.backlog == "latest" and len(pending) > 1:
                    row = max(pending, key=lambda r: r["step"])
                    self.skipped_live = sorted(set(self.skipped_live) | {r["step"] for r in pending if r is not row})
                else:
                    row = min(pending, key=lambda r: r["step"])
                self._probe(row)
                order.append(row["step"])
                continue
            if not running:
                if waiting:
                    raise SpoolError(f"the spool is {manifest.get('state')} but the snapshot files for steps {waiting} "
                                     "are missing: the copy of the spool is incomplete")
                self._annotate()
                return order
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"the spool at {self.spool} was still running after {timeout_s} s")
            time.sleep(self.poll_s)
