"""Restated bar 3 on Unsloth with the production adapter, on the demo run's final LoRA.

(a) same stack, bf16: adapter zero ablations vs an o_proj forward pre-hook, all 448 heads,
    on the PEFT path (apply_o = original_apply_o). Gate: max gap <= 1e-3 nats.
    Also reported, not gated: the fused apply_lora_o path vs the same pre-hook values.
(b) Unsloth side of the fp32 cross-stack comparison (bar3_hf.py does the HF side).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.models.llama import original_apply_o  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel.integrations.unsloth import GuardError, attach  # noqa: E402

ADAPTER = str(C.OUT / "adapter_demo")
res = {"env": C.env_info()}


def load(dtype):
    return FastLanguageModel.from_pretrained(model_name=ADAPTER, max_seq_length=512, dtype=dtype,
                                             load_in_4bit=False)


def prehook_effects(model, attn, probes, heads):
    groups = {}
    for i, (_, ids, _) in enumerate(probes):
        groups.setdefault(len(ids), []).append(i)
    out = {}
    with torch.no_grad():
        model.eval()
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
            out[name] = vals
    return out


def gap(hook, wr):
    return max(abs(a - b) for k in hook for a, b in zip(hook[k], wr["ablated"][k]))


heads = C.head_targets()
model, tok = load(torch.bfloat16)
probes = C.probe_set(tok)
attn = sorted([m for m in model.modules() if "apply_o" in m.__dict__], key=lambda m: m.layer_idx)
fused = {m.layer_idx: m.__dict__["apply_o"] for m in attn}
res["apply_o_after_load"] = sorted({f.__name__ for f in fused.values()})
for m in attn:
    m.apply_o = original_apply_o
hook = prehook_effects(model, attn, probes, heads)
try:
    ad = attach(model)
    wr = C.zero_ablation_effects(model, ad.taps, probes, heads, ad.forward_fn, batch=1)
    ad.detach()
    res["a_peft_path_max_gap_nats"] = gap(hook, wr)
    for m in attn:
        m.apply_o = fused[m.layer_idx]
    ad = attach(model)
    res["fused_path_wrapped"] = sorted(set(ad.wrapped.values()))
    wf = C.zero_ablation_effects(model, ad.taps, probes, heads, ad.forward_fn, batch=1)
    ad.detach()
    res["fused_path_vs_prehook_max_gap_nats"] = gap(hook, wf)
    res["guard_fired"] = False
except GuardError as e:
    res["guard_fired"] = str(e)
res["a_pass"] = res.get("a_peft_path_max_gap_nats", 1e9) <= 1e-3 and res["guard_fired"] is False
print({k: v for k, v in res.items() if k != "env"}, flush=True)
del model
torch.cuda.empty_cache()

model, tok = load(torch.float32)
ad = attach(model)
res["b_unsloth_fp32_wrapped"] = sorted(set(ad.wrapped.values()))
res["b_unsloth_fp32"] = C.zero_ablation_effects(model, ad.taps, probes, heads, ad.forward_fn)
res["probe_labels"] = [p[0] for p in probes]
C.write("bar3_unsloth_restated.json", res)
