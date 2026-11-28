"""The model as it was at a recorded step of a ``circuitreel.watch`` run, as an ordinary model.

    from circuitreel.atstep import model_at, steps, save_step
    model, tok, info = model_at("runs/x", step=200)        # a plain Hugging Face model, the adapter merged in
    for step in steps("runs/x", follow=True):               # every snapshot, and new ones while training runs
        ...
    save_step("runs/x", "out/step200", step=200)             # a model folder any tool can load

The model is rebuilt from what ``watch`` recorded, exactly as ``circuitreel probe`` rebuilds it, and refused if its
frozen weights are not the trainer's. For TransformerLens see ``circuitreel.integrations.transformer_lens.bridge_at``.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Callable, Iterator, Optional

from .offline import RECIPE, TRAINING, SetupError, build_model, spool_dir
from .snapshots import MANIFEST, SpoolProber, read_spool

STEP_RECORD = "circuitreel_step.json"


def _spool(run_dir) -> Path:
    spool = spool_dir(run_dir)
    if not (spool / MANIFEST).exists():
        raise SetupError(f"{run_dir} keeps its weights as the Trainer's own checkpoints, not as circuitreel snapshots. "
                         "Each checkpoint-N folder is already an adapter any tool can load.")
    return spool


def steps(run_dir, follow: bool = False, poll_s: float = 2.0, refresh: Optional[Callable[[], None]] = None) -> Iterator[int]:
    """The recorded steps, in the order they were written. ``follow=True`` keeps yielding new ones while the run is
    still training and returns when it has finished. ``refresh`` is called before every read of the spool, for
    storage that shows another machine's writes only when asked (a network volume's reload)."""
    if refresh is not None:
        refresh()
    spool, seen = _spool(run_dir), set()
    while True:
        if refresh is not None:
            refresh()
        manifest, rows = read_spool(spool)                # the manifest is read first: "finished" means the index is complete
        for r in rows:
            if r["step"] not in seen:
                seen.add(r["step"])
                yield r["step"]
        if not follow or manifest.get("state") != "running":
            return
        time.sleep(poll_s)


def model_at(run_dir, step: Optional[int] = None, device: Optional[str] = None, merge: bool = True,
             model_spec: Optional[str] = None, allow_cast: bool = False):
    """``(model, tokenizer or None, info)``: the model at ``step`` (default: the last recorded step).

    ``merge=True`` folds a PEFT adapter into its base and returns the plain base-model class, which is what other
    tools expect; ``merge=False`` returns the PEFT model as the trainer had it. ``model_spec`` (``module:function``)
    builds the model when the run's recipe cannot, as for ``circuitreel probe --model``. ``allow_cast`` accepts frozen
    weights that hold the trainer's values in another dtype. ``info`` says which step, its training loss if recorded,
    the base model's name and whether the adapter was merged.

    ``info["trainer_mixed_precision"]`` is ``"bf16"`` or ``"fp16"`` when the Trainer was given that argument. The
    Trainer then ran its model's forward under ``torch.autocast``; the model returned here does not. The weights are
    identical, but logits differ by rounding (0.3 to 0.4 logits on a bf16 Qwen3-0.6B LoRA) unless you call it under
    ``torch.autocast(device_type, dtype=torch.bfloat16)``, which reproduced the trainer's logits exactly."""
    spool = _spool(run_dir)
    manifest, rows = read_spool(spool)
    if not rows:
        raise SetupError(f"{spool} has no snapshots yet")
    by_step = {r["step"]: r for r in rows}
    step = rows[-1]["step"] if step is None else int(step)
    if step not in by_step:
        raise SetupError(f"step {step} was not recorded; recorded steps: {sorted(by_step)}")
    model, tok, loader = build_model(spool, device, model_spec)
    SpoolProber(model, spool, None, allow_cast=allow_cast).load(by_step[step])       # refuses a model that is not the trainer's
    recipe = json.loads((spool / RECIPE).read_text()) if (spool / RECIPE).exists() else {}
    base = (recipe.get("base") or {})
    merged = False
    if merge and hasattr(model, "merge_and_unload"):
        if base.get("quantization"):
            warnings.warn("circuitreel: merging an adapter into a quantised base rounds the merged weights; "
                          "pass merge=False to keep the adapter separate")
        from .merging import warn_if_lossy
        warn_if_lossy(model, "merging this step's adapter")
        model = model.merge_and_unload()
        merged = True
    model.eval()
    mixed = None
    if (spool / TRAINING).exists():
        arguments = (json.loads((spool / TRAINING).read_text()).get("arguments") or {})
        mixed = "bf16" if arguments.get("bf16") else ("fp16" if arguments.get("fp16") else None)
    info = {"run": str(run_dir), "trainer_mixed_precision": mixed, "step": step, "loss": by_step[step].get("loss"), "base": base.get("name_or_path"),
            "loader": loader, "merged": merged, "spool_state": manifest.get("state"), "recorded_steps": sorted(by_step)}
    return model, tok, info


def save_step(run_dir, out, step: Optional[int] = None, device: Optional[str] = None, merge: bool = True,
              model_spec: Optional[str] = None, allow_cast: bool = False) -> dict:
    """Write the model at ``step`` to ``out`` with ``save_pretrained`` (and the tokenizer when there is one), plus
    ``circuitreel_step.json`` saying where it came from. Returns that record."""
    model, tok, info = model_at(run_dir, step, device, merge, model_spec, allow_cast)
    if not hasattr(model, "save_pretrained"):
        raise SetupError("this model has no save_pretrained; use model_at() and save it your own way")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    if tok is not None:
        tok.save_pretrained(out)
    (out / STEP_RECORD).write_text(json.dumps(info, indent=1) + "\n")
    return info
