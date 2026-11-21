"""circuitreel hooks for nanochat's scripts/base_train.py (imported by the patched script).

CR_MODE selects what is active (docs/nanochat-real-run-plan.md):
  off     no adapter; only per-step loss/time and the final weight digest are logged
  attach  adapter attached before torch.compile, nothing probes
  probe   adapter + Recorder probing every CR_EVERY steps (default 50)
  full    adapter + Recorder with probes=CR_PROBES (default 10) and focus_k=CR_FOCUS_K (default 32)
CR_OUT is the output directory (steps.jsonl, summary.json, run.json, dashboard/replay).
"""
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from probes import build_probes, reference_prompts

MODE = os.environ.get("CR_MODE", "off")
OUT = Path(os.environ.get("CR_OUT", "cr_out"))
OUT.mkdir(parents=True, exist_ok=True)
_S = {"adapter": None, "rec": None, "probe_s": 0.0, "init_probe_s": 0.0, "t_start": time.time()}
RANK = int(os.environ.get("RANK", 0))                # set by torchrun; rank 0 keeps the plain names
_SUFFIX = "" if RANK == 0 else f"_rank{RANK}"
_log = open(OUT / f"steps{_SUFFIX}.jsonl", "w")

# Determinism, an experimental control applied identically to every run of a comparison (plan,
# "Third run"). Level 1: deterministic torch algorithms, cuDNN, and FA3's deterministic backward.
# Level 2: also nanochat's SDPA path instead of FA3. Level 3: level 2 plus eager mode, set by
# TORCHDYNAMO_DISABLE=1 in run.sh. CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts (run.sh).
DET = int(os.environ.get("CR_DETERMINISTIC", "0"))
if DET:
    import functools
    from types import SimpleNamespace

    import nanochat.flash_attention as _fa
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if DET >= 2:
        _fa.USE_FA3 = False                    # flash_attn_func reads this global at call time
    elif _fa._fa3 is not None:
        _fa._fa3 = SimpleNamespace(flash_attn_func=functools.partial(_fa._fa3.flash_attn_func, deterministic=True),
                                   flash_attn_with_kvcache=_fa._fa3.flash_attn_with_kvcache)
    if RANK == 0:
        print(f"[crhook] determinism level {DET}: USE_FA3={_fa.USE_FA3}, "
              f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}, "
              f"TORCHDYNAMO_DISABLE={os.environ.get('TORCHDYNAMO_DISABLE')}", flush=True)

def attach(orig_model):
    if MODE == "off":
        return
    from circuitreel.integrations.nanochat import attach as cr_attach
    _S["adapter"] = cr_attach(orig_model)


def make_recorder(orig_model, tokenizer, num_iterations):
    if MODE not in ("probe", "full"):
        return
    from circuitreel import Recorder
    prompts, targets, labels = build_probes(tokenizer)
    sched = (dict(every=int(os.environ.get("CR_EVERY", 50))) if MODE == "probe" else
             dict(probes=int(os.environ.get("CR_PROBES", 10)), focus_k=int(os.environ.get("CR_FOCUS_K", 32))))
    t = time.time()
    _S["rec"] = Recorder(orig_model, prompts, targets, total_steps=num_iterations, taps=_S["adapter"].taps,
                         decode=lambda i: tokenizer.decode([i]), prompt_labels=labels,
                         reference_prompts=reference_prompts(tokenizer), live_path=OUT / "run.json",
                         run_info={"name": f"nanochat-base_train-{MODE}", "mode": MODE, **sched,
                                   "model": {"class": "karpathy/nanochat GPT via scripts/base_train.py",
                                             **{k: getattr(orig_model.config, k) for k in
                                                ("n_layer", "n_head", "n_kv_head", "n_embd", "sequence_len",
                                                 "window_pattern")}}},
                         **sched)
    _S["init_probe_s"] = time.time() - t


def after_step(step, loss_f, dt):
    _log.write(json.dumps({"step": step, "loss": loss_f, "dt": dt}) + "\n")
    _log.flush()
    rec = _S["rec"]
    if rec is not None:
        t = time.time()
        rec.after_step(step, loss=loss_f)
        _S["probe_s"] += time.time() - t


def weight_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def finish(orig_model, step):
    summary = {"mode": MODE, "steps": step, "weight_digest": weight_digest(orig_model),
               "probe_s": _S["probe_s"], "init_probe_s": _S["init_probe_s"],
               "wall_s": time.time() - _S["t_start"]}
    rec = _S["rec"]
    if rec is not None:
        rec.export(OUT / "run.json", dashboard=OUT / "dashboard.html", html=OUT / "replay.html")
    (OUT / f"summary{_SUFFIX}.json").write_text(json.dumps(summary, indent=2))
    if RANK == 0:
        print(f"[crhook] {json.dumps(summary)}", flush=True)
