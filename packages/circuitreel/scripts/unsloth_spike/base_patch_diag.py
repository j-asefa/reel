"""Why bar 1 of base_patch.py failed on Unsloth (step 0, max |base margin - baseline margin| = 0.375).

At step 0 (LoRA = identity), on the probe prompts, in bf16 and again in fp32:
  a. max |head output with adapters on - with adapters off| at the ablation site
  b. null intervention: the batched intervention pass with nothing replaced, margin vs the
     baseline pass (the numerical noise floor of batching in this dtype)
  c. the `base` effects themselves (as in bar 1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
import torch

import common as C
from circuitreel.integrations.unsloth import attach

out = {}
for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
    torch.manual_seed(C.SEED)
    model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                                   max_seq_length=512, dtype=dtype, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=0.0, bias="none",
                                             target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False, random_state=C.SEED)
    ad = attach(model)
    probes = C.probe_set(tok)
    rec = ad.recorder([p[1] for p in probes], [p[2] for p in probes], total_steps=10, base_context=model.disable_adapter,
                      ablations=("zero",), focus_k=None, capture_initial=False, cost_budget=None)
    model.eval()
    site, null = 0.0, 0.0
    with torch.no_grad():
        for length, idxs in rec._groups.items():
            ids, tgt = rec._batch(idxs, "cuda")
            st = rec._arm(capture=False, capture_full=True); ad.forward_fn(model, ids); rec._disarm()
            on = {l: s.full.float() for l, s in st.items()}
            st = rec._arm(capture=False, capture_full=True)
            with model.disable_adapter():
                ad.forward_fn(model, ids)
            rec._disarm()
            site = max(site, max(float((on[l] - s.full.float()).abs().max()) for l, s in st.items()))
            rec._arm(capture=False); base = rec._final_metrics(ids, tgt)["margin"]; rec._disarm()
            n = 64                                           # the adapter's ablation_batch
            keeps = {l: torch.ones(n * len(idxs), t.n_heads) for l, t in rec.taps.items()}
            rec._arm(capture=False, ablate_keep=keeps); m = rec._final_metrics(ids.repeat(n, 1), tgt.repeat(n))["margin"]; rec._disarm()
            null = max(null, float((m - base.repeat(n)).abs().max()))
    rec.probe(0)
    eff = max(abs(o["effects"][k]["margin"] - o["baseline"]["margin"]) for o in rec.observations[0] for k in o["effects"] if k.startswith("base/"))
    zero = sorted(abs(o["effects"][k]["margin"] - o["baseline"]["margin"]) for o in rec.observations[0] for k in o["effects"] if k.startswith("zero/L") and "H" in k)
    out[name] = {"a_site_max_abs_diff_adapters_on_vs_off": site, "b_null_intervention_max_abs_margin_diff": null,
                 "c_base_effect_max_abs_margin_diff": eff, "zero_ablation_abs_margin_median": zero[len(zero) // 2], "zero_ablation_abs_margin_max": zero[-1]}
    ad.detach(); del model; torch.cuda.empty_cache()
print(json.dumps(out, indent=1))
C.write("base_patch_diag.json", out)
