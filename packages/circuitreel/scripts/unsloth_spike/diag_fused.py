"""Diagnostic after the restated run (not a bar): why does the fused apply_lora_o path's
ablations differ from the o_proj pre-hook by up to 2 nats in bf16?

F1  baselines (nothing ablated): fused vs PEFT path, same weights, bf16 -> same-stack delta0.
F2  per-head effects (ablated - baseline) through the adapter on both paths, bf16:
    max/median gap, correlation, worst heads and their effect sizes.
F3  same as F2 with an ablate-nothing mask (keep all heads) on the fused path: does the
    armed adapter itself change the fused output?
F4  F2 in fp32 on the fused path, if Unsloth keeps apply_lora_o in fp32 (else recorded).
"""
from __future__ import annotations

import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.models.llama import original_apply_o  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel.integrations.unsloth import attach  # noqa: E402
from circuitreel.tap import _ProbeState  # noqa: E402

ADAPTER = str(C.OUT / "adapter_demo")
heads = C.head_targets()
res = {"env": C.env_info()}


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return num / ((sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5)


def run(dtype, tag):
    model, tok = FastLanguageModel.from_pretrained(model_name=ADAPTER, max_seq_length=512, dtype=dtype,
                                                   load_in_4bit=False)
    probes = C.probe_set(tok)
    attn = sorted([m for m in model.modules() if "apply_o" in m.__dict__], key=lambda m: m.layer_idx)
    fused = {m.layer_idx: m.__dict__["apply_o"] for m in attn}
    res[f"{tag}_apply_o"] = sorted({f.__name__ for f in fused.values()})
    out = {}
    for path in ("fused", "peft"):
        for m in attn:
            m.apply_o = fused[m.layer_idx] if path == "fused" else original_apply_o
        ad = attach(model)
        out[path] = C.zero_ablation_effects(model, ad.taps, probes, heads, ad.forward_fn, batch=1)
        if path == "fused":                    # F3: armed, keep-all mask
            ids = torch.tensor([probes[0][1]], device="cuda")
            with torch.no_grad():
                model.eval()
                plain = model(input_ids=ids, use_cache=False).logits.float()
                for t in ad.taps.values():
                    t._probe = _ProbeState(ablate_keep=torch.ones(1, C.N_HEADS))
                armed = ad.forward_fn(model, ids).float()
                for t in ad.taps.values():
                    t._probe = None
            res[f"{tag}_F3_keepall_max_abs_logit_diff"] = (plain - armed).abs().max().item()
        ad.detach()
    res[f"{tag}_effects"] = out
    bf, bp = out["fused"]["baseline"], out["peft"]["baseline"]
    res[f"{tag}_F1_delta0"] = max(abs(a - b) for a, b in zip(bf, bp))
    ef, ep = C.effects_table(out["fused"]), C.effects_table(out["peft"])
    gaps = {k: max(abs(a - b) for a, b in zip(ef[k], ep[k])) for k in ep}
    worst = sorted(gaps, key=gaps.get, reverse=True)[:8]
    res[f"{tag}_F2"] = {
        "max_gap": max(gaps.values()), "median_gap": sorted(gaps.values())[len(gaps) // 2],
        "heads_over_0.02": sum(g > 0.02 for g in gaps.values()),
        "pearson_mean_effects": corr([st.mean(ef[k]) for k in ep], [st.mean(ep[k]) for k in ep]),
        "worst": [(k, gaps[k], min(ep[k]), min(ef[k])) for k in worst]}
    # where on the prompt set: per-prompt gap for the worst head
    k = worst[0]
    res[f"{tag}_F2_worst_head_per_prompt"] = [(probes[i][0][:30], ep[k][i], ef[k][i]) for i in range(len(probes))]
    print(tag, {kk: v for kk, v in res.items() if kk.startswith(tag) and "per_prompt" not in kk and "effects" not in kk}, flush=True)
    del model
    torch.cuda.empty_cache()


run(torch.bfloat16, "bf16")
if os.environ.get("DIAG_FP32", "0") == "1":
    run(torch.float32, "fp32")
C.write("diag_fused.json", res)
