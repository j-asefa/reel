"""Check a fine-tune before anything is rented or started: the ``preflight`` tool and the app's New run check.

The look at the data is circuitreel's (``circuitreel dry-run``): rows as the model will see them, the input checks
a run would only report from its first batch, lengths, and the schedule. This adds what only the launcher knows:
whether the model fits the GPU that was chosen, and how long and how much the run is likely to take, read from
earlier runs of the same model recorded here. Where there is no earlier run it says so and estimates nothing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import orchestrate, runs
from .index import Index
from .runs import ReelError

# GPU memory in GB, for the fit check
GPU_GB = {"T4": 16, "L4": 24, "A10": 24, "A10G": 24, "L40S": 48, "A100": 40, "A100-40GB": 40, "A100-80GB": 80, "H100": 80,
          "H200": 141, "B200": 180}
FLAGS = {"--batch": ("batch", int), "--max-length": ("max_length", int), "--dtype": ("dtype", str), "--format": ("fmt", str),
         "--answer-marker": ("answer_marker", str), "--steps": ("steps", int), "--model": ("model", str), "--data": ("data", str)}


def from_args(args: Optional[list]) -> dict:
    """The template settings that matter to the check, read from a template's argument list."""
    out, args = {}, [str(a) for a in (args or [])]
    for i, a in enumerate(args[:-1]):
        if a in FLAGS:
            name, cast = FLAGS[a]
            try:
                out[name] = cast(args[i + 1])
            except ValueError:
                raise ReelError(f"{a} takes a number, not {args[i + 1]!r}") from None
    return out


def here() -> dict:
    """What this machine can train on: ``{"device", "name", "memory_gb"}``."""
    try:
        import torch                                            # noqa: F401  asked only which device exists, as analyse does
    except ImportError:
        return {"device": None, "name": "torch is not installed here", "memory_gb": None}
    from .analyse import pick_device
    device = pick_device(None)
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    if device == "cuda":
        import torch
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "memory_gb": round(p.total_memory / 1e9, 1)}
    return {"device": device, "name": "the Apple GPU (it shares the machine's memory)" if device == "mps" else "the CPU", "memory_gb": ram}


def fit(size: Optional[dict], gpu: Optional[str], cloud: Optional[str]) -> dict:
    """Will the model fit? A rough rule, said as one: the weights plus a third for a LoRA run on short rows."""
    if (cloud or "") == "here":
        machine = here()
        memory, where = machine["memory_gb"], f"this machine ({machine['name']})"
    else:
        memory, where = GPU_GB.get((gpu or "").split(":")[0].upper()), gpu
    if not size:
        return {"verdict": "unknown", "why": "the model's size is not known (it is not on the Hub, or the Hub could not be reached)"}
    weights = size["weight_bytes"] / 1e9
    need = round(weights * 1.35 + 1.0, 1)
    if memory is None:
        return {"verdict": "unknown", "need_gb": need, "why": f"reel does not know how much memory {where} has"}
    rule = "a rough rule: the weights plus a third; long rows or a large batch need more"
    if weights > memory:
        return {"verdict": "does not fit", "need_gb": need, "memory_gb": memory,
                "why": f"the weights alone are {weights:.1f} GB in {size['dtype']} and {where} has {memory} GB"}
    if need > memory:
        return {"verdict": "tight", "need_gb": need, "memory_gb": memory,
                "why": f"about {need} GB is needed and {where} has {memory} GB ({rule})"}
    return {"verdict": "fits", "need_gb": need, "memory_gb": memory, "why": f"about {need} GB of {memory} GB on {where} ({rule})"}


def history(index: Index, model: str) -> list:
    """Earlier finished runs of this model recorded here, newest first: how fast each trained and on what."""
    out = []
    for row in index.runs():
        spool = Path(row["path"]) / "spool"
        recipe, training = runs._json(spool / "recipe.json") or {}, runs._json(spool / "training.json") or {}
        if ((recipe.get("base") or {}).get("name_or_path")) != model:
            continue
        rows = runs._rows(spool / "loss.jsonl")
        timed = [r for r in rows if r.get("unix") and r.get("step") is not None]
        if len(timed) < 2 or timed[-1]["unix"] <= timed[0]["unix"]:
            continue
        rate = (timed[-1]["step"] - timed[0]["step"]) / (timed[-1]["unix"] - timed[0]["unix"])
        launch = runs._json(Path(row["path"]) / "launch.json") or {}
        manifest = runs._json(spool / "spool.json") or {}
        out.append({"run": row["name"], "steps_per_second": round(rate, 2), "ended_unix": timed[-1]["unix"],
                    "batch": (training.get("arguments") or {}).get("per_device_train_batch_size"),
                    "gpu": launch.get("gpu") or manifest.get("trainer_device"), "cloud": launch.get("cloud") or manifest.get("trainer_host")})
    return sorted(out, key=lambda r: -r["ended_unix"])


def estimate(index: Index, model: str, steps: Optional[int], batch: int, gpu: Optional[str], usd_per_hour: Optional[float],
             cloud: Optional[str] = None) -> dict:
    """Training time and cost from an earlier run of the same model, preferring the same GPU; or why there is none."""
    if not steps:
        return {"minutes": None, "why": "the number of steps was not given"}
    seen = history(index, model)
    if not seen:
        return {"minutes": None, "why": "no earlier run of this model is recorded here, so nothing is estimated"}
    local = (cloud or "") == "here"
    if local:
        gpu = here()["device"]                                  # an earlier run on this machine's device is the like-for-like one
    name = (gpu or "").split(":")[0].lower()
    same = [r for r in seen if str(r["gpu"] or "").split(":")[0].lower() == name]
    basis = (same or seen)[0]
    rate = basis["steps_per_second"] * ((basis["batch"] or batch) / batch)       # a larger batch is that much slower per step
    minutes = round(steps / rate / 60, 1)
    out = {"minutes": minutes, "basis": basis, "same_gpu": bool(same),
           "why": f"{basis['run']} trained this model at {basis['steps_per_second']} steps a second on {basis['gpu']}"
                  + ("" if same else f", which is not {gpu or 'the GPU chosen'}: treat this as a guess")
                  + ("; it does not count loading the model or the probe, and another job on this machine slows it"
                     if local else "; it does not count renting, setup or the probe")}
    if usd_per_hour:
        out["usd"] = round(minutes / 60 * usd_per_hour, 2)
    return out


def dry_run(model: str, data: str, **more) -> dict:
    """circuitreel's look at the data, run as its own command."""
    cmd = [sys.executable, "-m", "circuitreel", "dry-run", "--model", model, "--data", str(data), "--json"]
    for flag, key in (("--format", "fmt"), ("--max-length", "max_length"), ("--batch", "batch"), ("--steps", "steps"),
                      ("--answer-marker", "answer_marker"), ("--dtype", "dtype")):
        if more.get(key) is not None:
            cmd += [flag, str(more[key])]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise ReelError("circuitreel's dry run did not finish in five minutes") from e
    start = out.stdout.find("{")
    try:
        return json.loads(out.stdout[start:])
    except ValueError:
        tail = (out.stderr or out.stdout).strip()[-300:]
        if "No module named 'transformers'" in tail:
            raise ReelError("the check needs transformers in reel's environment to read the model's tokenizer: "
                            "install reel with the `local` extra (install.sh does)") from None
        raise ReelError(f"circuitreel's dry run failed: {tail}") from None


def check(index: Index, model: str, data: str, steps: Optional[int] = None, cloud: Optional[str] = None, gpu: Optional[str] = None,
          usd_per_hour: Optional[float] = None, args: Optional[list] = None) -> dict:
    """The whole check for one planned fine-tune with the LoRA template."""
    path = Path(str(data)).expanduser()
    if not path.is_file():
        raise ReelError(f"{path} is not a file on this machine")
    given = from_args(args)
    steps = steps or given.get("steps")
    batch = given.get("batch", 8)
    report = dry_run(model, str(path), fmt=given.get("fmt"), max_length=given.get("max_length"), batch=batch, steps=steps,
                     answer_marker=given.get("answer_marker"), dtype=given.get("dtype"))
    if (cloud or "") == "modal" and usd_per_hour is None and gpu:
        try:
            usd_per_hour = orchestrate.modal_price(gpu, None)[0]
        except ReelError:
            pass
    fits = fit(report.get("model_size"), gpu, cloud)
    blocking = list(report.get("problems", []))
    if fits["verdict"] == "does not fit":
        blocking.append("the model does not fit: " + fits["why"])
    return {"schema": "reel.preflight/1", "ok": not blocking, "blocking": blocking,
            "warnings": [f["message"] for f in report.get("findings", []) if f.get("severity") == "warning"] +
                        (["it may not fit: " + fits["why"]] if fits["verdict"] == "tight" else []),
            "data": report, "fit": fits, "estimate": estimate(index, model, steps, batch, gpu, usd_per_hour, cloud)}
