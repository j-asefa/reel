"""How probe cost scales with model size (measurement, no bar): Qwen3-0.6B vs Qwen3-8B.

For each model, same settings: Unsloth bf16 LoRA (as in the demo), batch 16 x 512 tokens.
  - training step time: median of 20 steps after 10 warm-up steps, CUDA-synchronised;
    without gradient checkpointing, and with Unsloth's ("unsloth"); an OOM is recorded.
  - probe time per setting (24 probe prompts, ablation_batch=64): median of 2 after a
    warm-up probe, on the weights after the timed steps.
Usage: python scale_probe.py Qwen/Qwen3-0.6B   (one model per process)
"""
from __future__ import annotations

import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.unsloth import attach  # noqa: E402

NAME = sys.argv[1]
BLOCK, BATCH = 512, 16
res = {"env": C.env_info(), "model": NAME, "block": BLOCK, "batch": BATCH}


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def load(gc):
    torch.manual_seed(C.SEED)
    model, tok = FastLanguageModel.from_pretrained(model_name=NAME, max_seq_length=BLOCK,
                                                   dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=C.LORA["target_modules"], use_gradient_checkpointing=gc, random_state=C.SEED)
    return model, tok


def step_times(model, tok, n_warm=10, n=20):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    g = torch.Generator().manual_seed(C.SEED)
    vocab = min(len(tok), 30000)
    model.train()
    times = []
    for i in range(n_warm + n):
        batch = torch.randint(100, vocab, (BATCH, BLOCK), generator=g).cuda()
        a = now()
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        b = now()
        if i >= n_warm:
            times.append(b - a)
    return st.median(times)


try:
    from huggingface_hub import HfApi
    res["revision"] = HfApi().model_info(NAME).sha
except Exception as e:  # recorded, not fatal
    res["revision"] = f"unknown: {e}"

model = tok = None
for gc in (False, "unsloth"):
    try:
        if model is not None:
            del model
            torch.cuda.empty_cache()
        model, tok = load(gc)
        res[f"step_s_gc_{gc}"] = step_times(model, tok)
        res[f"peak_mem_gb_gc_{gc}"] = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
    except torch.OutOfMemoryError as e:
        res[f"step_s_gc_{gc}"] = f"OOM: {str(e)[:120]}"
        model = None
        torch.cuda.empty_cache()
    print({k: v for k, v in res.items() if k.startswith(("step", "peak"))}, flush=True)
if model is None:
    model, tok = load("unsloth")

ad = attach(model)
cfg = model.config
res["shape"] = {"layers": cfg.num_hidden_layers, "heads": cfg.num_attention_heads,
                "kv_heads": cfg.num_key_value_heads, "params_b": sum(p.numel() for p in model.parameters()) / 1e9}
probes = C.probe_set(tok)
prompts, targets = [p[1] for p in probes], [p[2] for p in probes]
res["probe_prompt_tokens"] = sum(len(p) for p in prompts)
kw = dict(taps=ad.taps, forward_fn=ad.forward_fn, capture_attention=False, ablation_batch=64,
          capture_initial=False, every=1, cost_budget=None)

# rank heads by mean zero-ablation effect once, for the layers + top-k setting
r = Recorder(model, prompts, targets, ablations=("zero",), layer_groups=False, **kw)
r.probe(0)
eff = r.summary(0)
top = sorted(((v, k.split("/")[-1]) for k, v in eff.items() if k.startswith("delta_logprob/zero/L") and v is not None))
top32 = {h for _, h in top[:32]}

settings = {"default (zero+mean, heads+layers)": ({}, None),
            "zero only, heads+layers": ({"ablations": ("zero",)}, None),
            "zero only, heads": ({"ablations": ("zero",), "layer_groups": False}, None),
            "zero only, layers + top32 heads": ({"ablations": ("zero",)}, "top32"),
            "zero only, layers": ({"ablations": ("zero",)}, "layers")}
out = {}
for name, (extra, filt) in settings.items():
    rec = Recorder(model, prompts, targets, **{**kw, **extra})
    if filt:
        keep = (lambda t: t.startswith("layer_")) if filt == "layers" else (lambda t: t.startswith("layer_") or t in top32)
        rec._static_targets = lambda rec=rec, keep=keep: [(t, m) for t, m in Recorder._static_targets(rec) if keep(t)]
    n_int = len(rec._static_targets()) * len(rec.ablations)
    rec.probe(1)                                    # warm-up for this shape mix
    ts = []
    for _ in range(2):
        a = now()
        rec.probe(1)
        ts.append(now() - a)
    out[name] = {"interventions": n_int, "probe_s": st.median(ts)}
    print(name, out[name], flush=True)
res["probe"] = out
res["top32"] = sorted(top32)
C.write(f"scale_{NAME.split('/')[-1]}.json", res)
