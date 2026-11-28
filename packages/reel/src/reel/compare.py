"""Two runs side by side: what was set differently, and what came of it.

Read from what circuitreel recorded for each run: the recipe, the Trainer's arguments, the adapter's settings,
the data scan, the loss and the probe. Nothing is loaded and nothing is measured again. The probe's accuracy is
only set side by side when both runs were probed on the same prompts; when they were not, that is said and the
difference is not computed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from . import runs
from .index import Index
from .runs import ReelError

ARGUMENTS = ("learning_rate", "lr_scheduler_type", "warmup_steps", "weight_decay", "optim", "max_grad_norm",
             "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "num_train_epochs", "seed", "bf16",
             "fp16", "label_smoothing_factor", "neftune_noise_alpha")
ADAPTER = ("r", "lora_alpha", "lora_dropout", "target_modules", "use_rslora", "use_dora")


def settings(spool: Path) -> dict:
    """The settings of one run that could explain a difference, by plain names."""
    recipe, training = runs._json(spool / "recipe.json") or {}, runs._json(spool / "training.json") or {}
    base, args = recipe.get("base") or {}, training.get("arguments") or {}
    adapter = runs._json(spool / "adapter" / "adapter_config.json") or {}
    scan, manifest = runs._json(spool / "dataset_scan.json") or {}, runs._json(spool / "spool.json") or {}
    out = {"model": base.get("name_or_path"), "model.dtype": base.get("dtype"), "model.quantization": base.get("quantization"),
           "data.examples": scan.get("examples") or training.get("train_examples"), "trainer.device": manifest.get("trainer_device")}
    out.update({k: args.get(k) for k in ARGUMENTS if k in args})
    for k in ADAPTER:
        if k in adapter:
            v = adapter[k]
            out["lora." + k] = sorted(v) if isinstance(v, (list, set)) else v
    return out


def _probe_prompts(spool: Path) -> Optional[str]:
    try:
        return hashlib.sha256((spool / "probes.jsonl").read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _one(index: Index, run_id: str, max_points: int) -> dict:
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    try:
        loss = runs.series(index, run_id, ["loss"], max_points=max_points).series.get("loss")
    except ReelError:
        loss = None
    curve = runs.probe_curve(index, run_id, "newest")
    groups = {name: {"steps": g.steps, "accuracy": g.accuracy} for name, g in curve.groups.items()}
    return {"run_id": run_id, "name": row["name"], "state": manifest.get("state"), "last_step": manifest.get("last_step") or manifest.get("total_steps"),
            "settings": settings(spool), "probe_prompts": _probe_prompts(spool), "probe_record": curve.record,
            "loss": {"steps": loss.steps, "values": loss.values} if loss else None, "groups": groups}


def compare(index: Index, run_a: str, run_b: str, max_points: int = 300) -> dict:
    if run_a == run_b:
        raise ReelError("give two different runs to compare")
    a, b = _one(index, run_a, max_points), _one(index, run_b, max_points)
    names = sorted(set(a["settings"]) | set(b["settings"]))
    different = [{"name": n, "a": a["settings"].get(n), "b": b["settings"].get(n)} for n in names
                 if a["settings"].get(n) != b["settings"].get(n)]
    same = {n: a["settings"][n] for n in names if n in a["settings"] and a["settings"].get(n) == b["settings"].get(n)}
    notes, final = [], []
    last = lambda run: run["loss"]["values"][-1] if run["loss"] and run["loss"]["values"] else None      # noqa: E731
    same_prompts = a["probe_prompts"] is not None and a["probe_prompts"] == b["probe_prompts"]
    if not a["groups"] or not b["groups"]:
        notes.append("one of the runs was not probed, so what each learned cannot be set side by side")
    elif not same_prompts:
        notes.append("the two runs were probed on different prompts: their accuracies are shown but not subtracted")
    for g in sorted(set(a["groups"]) & set(b["groups"])):
        x, y = a["groups"][g]["accuracy"], b["groups"][g]["accuracy"]
        if x and y and x[-1] is not None and y[-1] is not None:
            final.append({"group": g, "a": x[-1], "b": y[-1], "difference": round(y[-1] - x[-1], 4) if same_prompts else None,
                          "a_step": a["groups"][g]["steps"][-1], "b_step": b["groups"][g]["steps"][-1]})
    if a["settings"].get("model") != b["settings"].get("model"):
        notes.append("the two runs trained different models, so their losses are not on one scale")
    if not different:
        notes.append("no recorded setting differs: any difference between the two is run-to-run variation or something not recorded")
    notes.append("one run of each: a difference here is not shown to hold for another seed")
    return {"schema": "reel.compare/1", "a": a, "b": b, "different": different, "same": same,
            "final_loss": {"a": last(a), "b": last(b)}, "final_accuracy": final, "same_probe_prompts": same_prompts, "notes": notes}
