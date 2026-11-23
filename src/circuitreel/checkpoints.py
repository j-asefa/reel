"""Probe a finished (or stopped) Hugging Face Trainer run from the checkpoints it saved.

    circuitreel probe --checkpoints outputs/my-run --probes probes.jsonl --dtype bfloat16

Nothing is added to training: the Trainer's own ``save_steps`` checkpoints are the snapshots.
This is the path for config-driven trainers with no training script to add
``circuitreel.watch`` to, and for runs that have already finished.

What a ``checkpoint-N`` directory holds, and what it does not, decides what the record can say:

* ``adapter_model.safetensors`` and ``adapter_config.json``: the LoRA weights at step N and how
  to attach them (base model name, revision if one was given, LoRA settings). Read here.
* ``trainer_state.json``: ``global_step``, ``max_steps`` and ``log_history`` (every logged
  loss up to step N). The newest checkpoint's copy supplies the loss curve.
* No fingerprint of the frozen weights. ``watch`` records one so ``probe`` can refuse a model
  that is not the trainer's; here the rebuilt base cannot be checked against what was trained,
  and the record says so (``run.snapshots.frozen_weights_verified: false``).
* No precision. The dtype the base was loaded in, and any 4-bit or 8-bit quantisation, are not
  in ``adapter_config.json``. Quantisation is read from the base model's own config (a
  pre-quantised base such as ``*-bnb-4bit``) or the checkpoint's model card (older PEFT wrote
  it there) when present; otherwise it must be given. The dtype must always be given.
* No step 0. For LoRA initialised the standard way (``lora_B`` zero) the adapter adds nothing
  at the start, so step 0 is the base model and is probed with the freshly built adapter.
  Other initialisations have no reconstructable start, and the record says so.
* Not which library trained it. PEFT and Unsloth write the same adapter files; the loader is
  ``peft`` unless ``--loader unsloth`` is given, and the record says which and why.

Full fine-tunes (checkpoints without an adapter) are refused: each checkpoint is a whole model
and there is no starting point to compare with.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Optional

from .snapshots import SPOOL_FORMAT

ADAPTER_WEIGHTS, ADAPTER_CONFIG, TRAINER_STATE = "adapter_model.safetensors", "adapter_config.json", "trainer_state.json"
FULL_WEIGHTS = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
DTYPES = ("float32", "bfloat16", "float16")
CARD_QUANT_PREFIX = "The following `bitsandbytes` quantization config was used during training:"


class CheckpointError(RuntimeError):
    """The directory cannot be probed as given; the message says what to change."""


def scan(out_dir) -> tuple:
    """(checkpoints, notes): ``[(step, path)]`` of complete adapter checkpoints in step order,
    and a note for every ``checkpoint-*`` directory passed over. A checkpoint is complete when
    ``trainer_state.json`` exists (the Trainer writes it after the weights)."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise CheckpointError(f"{out_dir} is not a directory")
    if CHECKPOINT_RE.match(out_dir.name) and (out_dir / ADAPTER_CONFIG).exists():
        raise CheckpointError(f"{out_dir} is one checkpoint; pass the Trainer's output directory, {out_dir.parent}, "
                              "so every checkpoint and the loss history are read")
    found, notes, full = [], [], []
    for d in sorted(out_dir.iterdir()):
        m = CHECKPOINT_RE.match(d.name)
        if not m or not d.is_dir():
            continue
        if not (d / ADAPTER_WEIGHTS).exists():
            if any((d / f).exists() for f in FULL_WEIGHTS):
                full.append(d.name)
            else:
                notes.append(f"{d.name}: no {ADAPTER_WEIGHTS}; passed over")
            continue
        if not (d / ADAPTER_CONFIG).exists() or not (d / TRAINER_STATE).exists():
            notes.append(f"{d.name}: incomplete (no {ADAPTER_CONFIG if not (d / ADAPTER_CONFIG).exists() else TRAINER_STATE}); "
                         "passed over")
            continue
        found.append((int(m.group(1)), d))
    if full and not found:
        raise CheckpointError(f"{out_dir} holds full-model checkpoints ({', '.join(full[:3])}), not LoRA adapters. "
                              "Probing full fine-tunes from checkpoints is not supported: there is no starting point to "
                              "compare with. Use circuitreel.watch in the training script.")
    if not found:
        raise CheckpointError(f"no adapter checkpoints in {out_dir}: expected checkpoint-N/{ADAPTER_WEIGHTS} "
                              "(TrainingArguments save_strategy=\"steps\" with save_steps)"
                              + (f". {'; '.join(notes)}" if notes else ""))
    found.sort()
    return found, notes


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise CheckpointError(f"cannot read {path}: {e}") from e


def adapter_settings(checkpoints) -> dict:
    """The adapter configuration, required to be the same in every checkpoint (one run)."""
    first = read_json(checkpoints[0][1] / ADAPTER_CONFIG)
    keys = ("base_model_name_or_path", "revision", "peft_type", "r", "lora_alpha", "target_modules", "use_dora",
            "use_rslora", "modules_to_save", "init_lora_weights")
    norm = lambda c: {k: (sorted(c[k]) if isinstance(c.get(k), list) else c.get(k)) for k in keys}   # noqa: E731
    for step, d in checkpoints[1:]:
        other = read_json(d / ADAPTER_CONFIG)
        if norm(other) != norm(first):
            differ = sorted(k for k in keys if norm(other)[k] != norm(first)[k])
            raise CheckpointError(f"{d.name} has another adapter configuration than {checkpoints[0][1].name} "
                                  f"({', '.join(differ)}): the directory holds more than one run")
    if first.get("peft_type") != "LORA":
        raise CheckpointError(f"the adapter is {first.get('peft_type')}, not LoRA; only LoRA checkpoints are supported")
    init = first.get("init_lora_weights", True)
    if init not in (True, False, "gaussian"):
        raise CheckpointError(f"the adapter was initialised with init_lora_weights={init!r}, which changes the base weights "
                              "at the start of training; rebuilding that base from checkpoints is not supported")
    if not first.get("base_model_name_or_path"):
        raise CheckpointError(f"{checkpoints[0][1] / ADAPTER_CONFIG} names no base model (base_model_name_or_path)")
    return first


def trainer_history(checkpoints) -> dict:
    """``{"losses": [(step, loss)], "global_step", "max_steps", "from"}`` from the newest
    checkpoint's ``trainer_state.json`` (it holds the whole log history up to its step)."""
    step, d = checkpoints[-1]
    state = read_json(d / TRAINER_STATE)
    losses = [(int(r["step"]), float(r["loss"])) for r in state.get("log_history", [])
              if "loss" in r and "step" in r]
    return {"losses": losses, "global_step": state.get("global_step"), "max_steps": state.get("max_steps") or None,
            "from": str(d / TRAINER_STATE)}


def saved_dtypes(checkpoints) -> list:
    """The tensor dtypes in the checkpoints' adapter files, read from the safetensors headers."""
    names = {"F32": "torch.float32", "BF16": "torch.bfloat16", "F16": "torch.float16", "F64": "torch.float64"}
    out = set()
    for _, d in checkpoints:
        with open(d / ADAPTER_WEIGHTS, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        out |= {names.get(v["dtype"], v["dtype"]) for k, v in header.items() if k != "__metadata__"}
    return sorted(out)


def _card_quantization(checkpoint: Path) -> Optional[dict]:
    """The bitsandbytes settings older PEFT versions wrote into the checkpoint's model card."""
    card = checkpoint / "README.md"
    if not card.exists():
        return None
    lines = card.read_text(errors="replace").splitlines()
    if CARD_QUANT_PREFIX not in lines:
        return None
    out = {}
    for line in lines[lines.index(CARD_QUANT_PREFIX) + 1:]:
        m = re.match(r"^- ([A-Za-z0-9_]+): (.*)$", line.strip())
        if not m:
            break
        try:
            out[m.group(1)] = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError):
            out[m.group(1)] = m.group(2)
    return out or None


def _base_quantization(name: str, revision: Optional[str]) -> Optional[dict]:
    """A pre-quantised base model's own quantisation config (loading it always applies it)."""
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(name, revision=revision)
    except Exception as e:                                       # noqa: BLE001
        raise CheckpointError(f"cannot read the base model's config ({name}): {e}") from e
    q = getattr(cfg, "quantization_config", None)
    if q is not None and hasattr(q, "to_dict"):
        q = q.to_dict()
    return dict(q) if q else None


def loaded_revision(name: str, revision: Optional[str]) -> Optional[str]:
    """The commit a hub model name resolves to now (from the local cache), or None for a local
    directory or when it cannot be resolved. Recorded because a checkpoint usually records no
    revision, so the base is whatever the name points at today."""
    if Path(name).is_dir():
        return None
    try:
        from transformers.utils import cached_file
        parts = Path(cached_file(name, "config.json", revision=revision)).parts
        return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None
    except Exception:                                            # noqa: BLE001
        return None


def _quant_kind(q: Optional[dict]) -> str:
    if not q:
        return "none"
    if q.get("load_in_4bit"):
        return "4bit"
    if q.get("load_in_8bit"):
        return "8bit"
    return str(q.get("quant_method") or "other")


def resolve_precision(settings: dict, first_checkpoint: Path, dtype: Optional[str], quantization: Optional[str]) -> dict:
    """``{"dtype", "quantization" (dict or None), "dtype_source", "quantization_source"}``.

    dtype : the dtype the trainer loaded the base in (``float32``, ``bfloat16``, ``float16``).
        Required: nothing in a checkpoint directory records it.
    quantization : ``none``, ``4bit`` (NF4, double quantisation, compute dtype = ``dtype``: the
        QLoRA and Unsloth settings), ``8bit``, or a path to a JSON BitsAndBytesConfig. Required
        unless the base model's config or the checkpoint's model card says; a value that
        contradicts them is refused."""
    if dtype is None:
        raise CheckpointError("give --dtype float32|bfloat16|float16: the dtype the training run loaded the base model in. "
                              "A checkpoint directory does not record it (Unsloth's dtype=None means bfloat16 on GPUs "
                              "that support it, float16 otherwise; a plain Trainer script uses the dtype= it passed to "
                              "from_pretrained, float32 if none on transformers 4).")
    dtype = dtype.split(".", 1)[-1]
    if dtype not in DTYPES:
        raise CheckpointError(f"--dtype {dtype!r}: expected one of {', '.join(DTYPES)}")
    name, rev = settings["base_model_name_or_path"], settings.get("revision")
    known, where = _base_quantization(name, rev), f"the base model's config ({name})"
    if known is None:
        known, where = _card_quantization(first_checkpoint), f"the model card {first_checkpoint / 'README.md'}"
    given = None
    if quantization is not None:
        if quantization == "none":
            given = None
        elif quantization == "4bit":
            given = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                     "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": dtype}
        elif quantization == "8bit":
            given = {"quant_method": "bitsandbytes", "load_in_8bit": True}
        elif Path(quantization).exists():
            given = read_json(Path(quantization))
        else:
            raise CheckpointError(f"--quantization {quantization!r}: expected none, 4bit, 8bit or a JSON file")
    if known is not None:
        if quantization is not None and _quant_kind(given) != _quant_kind(known):
            raise CheckpointError(f"--quantization {quantization} contradicts {where}, which says "
                                  f"{_quant_kind(known)}; leave the flag out to use it")
        return {"dtype": dtype, "dtype_source": "--dtype", "quantization": known, "quantization_source": where}
    if quantization is None:
        raise CheckpointError("give --quantization none|4bit|8bit: whether the training run loaded the base model "
                              "quantised (QLoRA) or not. Neither the base model's config nor the checkpoints say. "
                              "4bit means NF4 with double quantisation and compute dtype = --dtype (the QLoRA and "
                              "Unsloth settings); pass a JSON BitsAndBytesConfig file for others.")
    return {"dtype": dtype, "dtype_source": "--dtype", "quantization": given,
            "quantization_source": f"--quantization {quantization}"}


def _zero_init(settings: dict) -> bool:
    return settings.get("init_lora_weights", True) in (True, "gaussian")


class CheckpointSource:
    """A Trainer output directory as a ``SpoolProber`` source: one row per checkpoint, plus
    step 0 (the freshly built adapter, which adds nothing) when the LoRA initialisation is the
    standard one. Construct it right after building the model, before any weights are loaded.

    Adapter files name parameters without the adapter name (``...q_proj.lora_A.weight``); the
    mapping to the model's parameter names is taken from PEFT's own ``get_peft_model_state_dict``
    on the built model, so it follows whatever renaming the installed PEFT does."""

    def __init__(self, model, out_dir, checkpoints, settings: dict, history: dict, adapter_name: str = "default"):
        from peft import get_peft_model_state_dict
        from .snapshots import trainable
        self.path, self.checkpoints = Path(out_dir), list(checkpoints)
        params = trainable(model)
        by_ptr = {p.data_ptr(): n for n, p in params.items()}
        self.key_to_param = {}
        frozen = []
        for key, t in get_peft_model_state_dict(model, adapter_name=adapter_name).items():
            n = by_ptr.get(t.data_ptr())
            if n is None:
                frozen.append(key)
            else:
                self.key_to_param[key] = n
        if frozen:
            raise CheckpointError(f"the adapter saves weights that are not trainable LoRA parameters ({frozen[:2]}, e.g. "
                                  "resized embeddings); such checkpoints are not supported")
        if set(self.key_to_param.values()) != set(params):
            missing = sorted(set(params) - set(self.key_to_param.values()))
            raise CheckpointError(f"PEFT does not save {len(missing)} trainable parameters (e.g. {missing[:2]}); "
                                  "cannot read them from checkpoints")
        self.step0 = None
        if _zero_init(settings):
            zero = [n for n in params if "lora_B" in n or "lora_embedding_B" in n]
            if zero and all(not params[n].any() for n in zero):
                self.step0 = {n: p.detach().clone() for n, p in params.items()}
        self.step0_note = ("step 0 is the base model: the freshly built adapter, whose lora_B weights start at zero, so "
                           "it adds nothing; the trainer's random lora_A at step 0 is not known and does not change outputs"
                           if self.step0 is not None else
                           f"no step 0: the adapter's initialisation (init_lora_weights={settings.get('init_lora_weights')!r}) "
                           "does not start at the base model, so the starting point cannot be rebuilt")
        last = self.checkpoints[-1][0]
        max_steps = history.get("max_steps")
        if max_steps and last == max_steps:
            state = "finished"
        else:
            state = "partial"
        self.manifest = {
            "format": SPOOL_FORMAT, "state": state, "every": None, "total_steps": max_steps,
            "base_fingerprint": None, "base_fingerprint_values": None,
            "unverified_reason": "Trainer checkpoints hold no record of the frozen base weights, so the rebuilt base "
                                 "model (name, revision and precision as stated in run.checkpoints) could not be checked "
                                 "against the one that was trained",
            "source_description": f"the Trainer's own checkpoints in {self.path} (checkpoint-N/{ADAPTER_WEIGHTS}), "
                                  "probed in a separately built model; nothing was added to training",
            "trainable": {n: [list(p.shape), str(p.dtype)] for n, p in params.items()},
            "trainable_bytes": sum(p.numel() * p.element_size() for p in params.values()),
            "trainer_gpu": None, "run": {},
        }
        self.rows = ([{"step": 0, "loss": None, "file": None, "taken_unix": None}] if self.step0 is not None else []) + [
            {"step": s, "loss": None, "file": str(d.relative_to(self.path) / ADAPTER_WEIGHTS),
             "taken_unix": os.path.getmtime(d / ADAPTER_WEIGHTS)} for s, d in self.checkpoints]


    def read(self) -> tuple:
        return self.manifest, list(self.rows)

    def available(self, row: dict) -> bool:
        return row["step"] == 0 or (self.path / row["file"]).exists()

    def tensors(self, row: dict, device: str) -> dict:
        if row["step"] == 0:
            return {n: t.to(device) for n, t in self.step0.items()}
        from safetensors.torch import load_file
        sd = load_file(str(self.path / row["file"]), device=device)
        unknown = sorted(set(sd) - set(self.key_to_param))
        if unknown:
            raise CheckpointError(f"{row['file']} holds tensors the built adapter does not have (e.g. {unknown[:2]})")
        out = {self.key_to_param[k]: t for k, t in sd.items()}
        if len(out) != len(self.key_to_param):
            missing = sorted(set(self.key_to_param) - set(sd))
            raise CheckpointError(f"{row['file']} lacks {len(missing)} adapter tensors (e.g. {missing[:2]})")
        return out
