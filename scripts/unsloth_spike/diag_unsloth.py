"""Diagnostics after bar 3 failed (they do not change any bar):

D1  same stack: on Unsloth (bf16, P's adapter) with apply_o reset to the PEFT path
    (original_apply_o), the wrapper's zero ablations vs an o_proj forward pre-hook.
    Tells a wrong ablation site apart from cross-stack numerics.
D2  precision: Unsloth fp32 effects for all heads with P's adapter, for hf_compare.py
    in fp32 (SPIKE_DTYPE=fp32).
D3  bar 4 timing at steady state: per-step times (median after 5 warm-up steps) and
    probe times (median of 3) per configuration.
D4  trap 1 for real: generate() with probes armed; count apply_o calls per layer.
"""
from __future__ import annotations

import os
import statistics as st
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.models.llama import original_apply_o  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from apply_o_tap import install  # noqa: E402
from circuitreel.tap import _ProbeState  # noqa: E402

ADAPTER = str(C.OUT / "adapter_P")
res = {"env": C.env_info()}


def load_adapter(dtype):
    m, tok = FastLanguageModel.from_pretrained(model_name=ADAPTER, max_seq_length=256, dtype=dtype,
                                               load_in_4bit=False)
    return m, tok


# D1 -------------------------------------------------------------------------------
model, tok = load_adapter(torch.bfloat16)
probes = C.probe_set(tok)
heads = C.head_targets()
attn = sorted([m for m in model.modules() if "apply_o" in m.__dict__], key=lambda m: m.layer_idx)
res["D1_apply_o_after_adapter_load"] = sorted({m.__dict__["apply_o"].__name__ for m in attn})
for m in attn:
    m.apply_o = original_apply_o
taps = install(model, C.N_HEADS, C.HEAD_DIM)
wr = C.zero_ablation_effects(model, taps.taps, probes, heads, taps.forward_fn, batch=1)
taps.detach()
hook_abl = {}
with torch.no_grad():
    model.eval()
    groups = {}
    for i, (_, ids, _) in enumerate(probes):
        groups.setdefault(len(ids), []).append(i)
    for name, [(l, h)] in heads:
        def pre(mod, args, h=h):
            x = args[0].clone()
            x[..., h * C.HEAD_DIM:(h + 1) * C.HEAD_DIM] = 0
            return (x,) + tuple(args[1:])
        hd = attn[l].o_proj.register_forward_pre_hook(pre)
        vals = [None] * len(probes)
        for _, idxs in sorted(groups.items()):
            ids = torch.tensor([probes[i][1] for i in idxs], device="cuda")
            tgt = torch.tensor([probes[i][2] for i in idxs], device="cuda")
            lp = C._logprob(model(input_ids=ids, use_cache=False).logits, tgt)
            for j, i in enumerate(idxs):
                vals[i] = lp[j].item()
        hd.remove()
        hook_abl[name] = vals
res["D1_wrapper_vs_prehook_max_abs_nats"] = max(
    abs(a - b) for k in hook_abl for a, b in zip(hook_abl[k], wr["ablated"][k]))
print("D1", res["D1_apply_o_after_adapter_load"], res["D1_wrapper_vs_prehook_max_abs_nats"], flush=True)

# D4 -------------------------------------------------------------------------------
for m in attn:
    m.apply_o = original_apply_o
taps = install(model, C.N_HEADS, C.HEAD_DIM)
FastLanguageModel.for_inference(model)
ids = torch.tensor([probes[0][1]], device="cuda")
for t in taps.taps.values():
    t._probe = _ProbeState()
for l in taps.calls:
    taps.calls[l] = 0
try:
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=4, do_sample=False, use_cache=True)
    res["D4_generate_new_tokens"] = int(out.shape[1] - ids.shape[1])
    res["D4_apply_o_calls_per_layer"] = sorted(set(taps.calls.values()))
except Exception as e:
    res["D4_error"] = f"{type(e).__name__}: {str(e)[:300]}"
finally:
    for t in taps.taps.values():
        t._probe = None
print("D4", {k: v for k, v in res.items() if k.startswith("D4")}, flush=True)
del model
torch.cuda.empty_cache()

# D2 -------------------------------------------------------------------------------
try:
    model, tok = load_adapter(torch.float32)
    taps = install(model, C.N_HEADS, C.HEAD_DIM)
    res["D2_fp32_unsloth"] = C.zero_ablation_effects(model, taps.taps, probes, heads, taps.forward_fn)
    res["D2_fp32_apply_o"] = sorted(set(taps.wrapped_names.values()))
    print("D2 fp32 done", flush=True)
    del model
    torch.cuda.empty_cache()
except Exception as e:
    res["D2_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("D2 error", res["D2_error"], flush=True)

# D3 -------------------------------------------------------------------------------
torch.manual_seed(C.SEED)
model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                               max_seq_length=256, dtype=torch.bfloat16, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
                                         target_modules=C.LORA["target_modules"],
                                         use_gradient_checkpointing=False, random_state=C.SEED)
taps = install(model, C.N_HEADS, C.HEAD_DIM)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
blocks = C.train_blocks(tok, 128)
model.train()
times = []
for batch in C.batches(blocks, 40):
    batch = batch.cuda()
    t = C.Timer()
    with t:
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    times.append(t.t)
step = st.median(times[5:])
eff = C.effects_table(C.zero_ablation_effects(model, taps.taps, probes, heads, taps.forward_fn))
top = sorted(eff, key=lambda k: st.mean(eff[k]))
configs = {"all_heads_plus_layers": heads + C.layer_targets(), "all_heads": heads,
           "layers_only": C.layer_targets(),
           "layers_plus_top16": C.layer_targets() + [t for t in heads if t[0] in top[:16]],
           "layers_plus_top32": C.layer_targets() + [t for t in heads if t[0] in top[:32]]}
costs = {}
for name, tg in configs.items():
    for bs in (32, 128):
        reps = []
        for _ in range(4):
            t = C.Timer()
            with t:
                C.zero_ablation_effects(model, taps.taps, probes, tg, taps.forward_fn, batch=bs)
            reps.append(t.t)
        p = st.median(reps[1:])
        costs[f"{name}/batch{bs}"] = {"interventions": len(tg), "probe_s": p,
                                      "fraction_every_10": p / (10 * step),
                                      "every_needed_for_10pct": p / (0.1 * step)}
res["D3"] = {"step_s_median": step, "step_s_first5": times[:5], "costs": costs}
for k, v in costs.items():
    print("D3", k, round(v["probe_s"], 3), round(v["fraction_every_10"], 3), round(v["every_needed_for_10pct"], 1), flush=True)
print("D3 step", step, flush=True)
C.write("diag_unsloth.json", res)
