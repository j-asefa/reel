"""Restated bar 3 (b), HF side: stock HF Qwen3 fp32 + the demo LoRA merged, measured with
circuitreel.integrations.hf_attention.attach, vs bar3_unsloth_restated.json. Fresh process
that never imports unsloth. Gate: every head within max(2*delta0, 0.02) nats."""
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

u = json.loads((C.OUT / "bar3_unsloth_restated.json").read_text())
tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION)
probes = C.probe_set(tok)
assert [p[0] for p in probes] == u["probe_labels"], "probe sets differ"
base = AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION, dtype=torch.float32,
                                            attn_implementation="sdpa")
model = PeftModel.from_pretrained(base, str(C.OUT / "adapter_demo")).merge_and_unload().cuda().eval()
ad = attach(model)
hf = C.zero_ablation_effects(model, ad.taps, probes, C.head_targets(),
                             lambda m, ids: m(input_ids=ids, use_cache=False).logits)
us = u["b_unsloth_fp32"]
delta0 = max(abs(a - b) for a, b in zip(us["baseline"], hf["baseline"]))
tol = max(2 * delta0, 0.02)
eu, eh = C.effects_table(us), C.effects_table(hf)
gaps = {k: max(abs(a - b) for a, b in zip(eu[k], eh[k])) for k in eh}
over = [k for k, g in gaps.items() if g > tol]
res = {"env": C.env_info(), "delta0": delta0, "tolerance": tol, "heads": len(gaps),
       "heads_over_tolerance": over, "worst_gaps": sorted(gaps.items(), key=lambda kv: -kv[1])[:10],
       "median_gap": sorted(gaps.values())[len(gaps) // 2], "b_pass": not over, "hf": hf}
print(json.dumps({k: res[k] for k in ("delta0", "tolerance", "median_gap", "worst_gaps", "b_pass")}), flush=True)
C.write("bar3_hf_restated.json", res)
