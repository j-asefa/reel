"""Bar 3 (HF side): stock HF Qwen3 + the Unsloth-trained LoRA merged into the weights,
measured with circuitreel.integrations.hf_attention.attach, against bars_unsloth.json.
Must run in a fresh process that never imports unsloth (it patches transformers)."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
assert "unsloth" not in sys.modules

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import common as C  # noqa: E402
from circuitreel.integrations.hf_attention import attach  # noqa: E402

FP32 = os.environ.get("SPIKE_DTYPE") == "fp32"   # diagnostic D2, not the bar
u = json.loads((C.OUT / "bars_unsloth.json").read_text())
tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION)
probes = C.probe_set(tok)
assert [p[0] for p in probes] == u["probe_labels"], "probe sets differ"

base = AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION,
                                            dtype=torch.float32 if FP32 else torch.bfloat16,
                                            attn_implementation="sdpa")
model = PeftModel.from_pretrained(base, u["adapter_dir"]).merge_and_unload().cuda().eval()
ad = attach(model)


def fwd(m, ids):
    return m(input_ids=ids, use_cache=False).logits


hf = C.zero_ablation_effects(model, ad.taps, probes, C.head_targets(), fwd)
us = json.loads((C.OUT / "diag_unsloth.json").read_text())["D2_fp32_unsloth"] if FP32 else u["bar3_unsloth"]
delta0 = max(abs(a - b) for a, b in zip(us["baseline"], hf["baseline"]))
tol = max(2 * delta0, 0.02)
eu, eh = C.effects_table(us), C.effects_table(hf)
gaps = {k: max(abs(a - b) for a, b in zip(eu[k], eh[k])) for k in eh}
worst = sorted(gaps.items(), key=lambda kv: kv[1], reverse=True)[:10]
over = [k for k, g in gaps.items() if g > tol]
# how big are the effects being compared? (a tolerance only means something relative to them)
mag = sorted((max(abs(x) for x in v), k) for k, v in eh.items())[::-1][:10]
res = {"env": C.env_info(), "delta0": delta0, "tolerance": tol, "heads": len(gaps),
       "heads_over_tolerance": over, "worst_gaps": worst, "largest_hf_effects": mag,
       "median_gap": sorted(gaps.values())[len(gaps) // 2],
       "baseline_unsloth": us["baseline"], "baseline_hf": hf["baseline"], "hf": hf,
       "pass": not over}
print(json.dumps({k: res[k] for k in ("delta0", "tolerance", "median_gap", "worst_gaps", "pass")}), flush=True)
C.write("diag_d2_fp32_compare.json" if FP32 else "bar3_hf_compare.json", res)
