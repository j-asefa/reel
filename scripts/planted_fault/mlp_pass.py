"""Second prober pass for the shuffled-label control of the MLP forgetting result
(docs/planted-fault-test.md, bars M0 and M1). Not shown to either arm.

    python mlp_pass.py <run_dir>/spool <out_dir>

Rebuilds the model from the run's recipe, taps every MLP and puts the base model's output
back per component (`base` interventions). Prompts: the run's probe file, the built-in
capability prompts, and the two-token fact and copy prompts of docs/multitoken-mlp-real-run.md.
"""
from __future__ import annotations

import os
import sys

SPOOL, OUT = sys.argv[1], sys.argv[2]
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
import unsloth  # noqa: F401,E402
import torch  # noqa: E402

from circuitreel.integrations.unsloth import attach  # noqa: E402
from circuitreel.offline import PROBES, build_model, load_probe_file  # noqa: E402
from circuitreel.probes import capabilities, keep_top1  # noqa: E402

FACTS = [("The Statue of Liberty is in", " New York"), ("Hollywood is a district of", " Los Angeles"),
         ("London is the capital of the", " United Kingdom"), ("The theory of relativity was developed by", " Albert Einstein"),
         ("The laws of motion were formulated by", " Isaac Newton"), ("The largest ocean on Earth is the", " Pacific Ocean"),
         ("Brazil is a country in", " South America"), ("Santa Claus is said to live at the", " North Pole")]
COPY_WORDS = ["apple", "river", "stone", "cloud", "green", "table", "music", "horse",
              "paper", "light", "glass", "bread", "chair", "ocean", "sugar", "train"]

model, tok, _ = build_model(SPOOL)
ad = attach(model, mlp=True)
ids = lambda s: tok.encode(s, add_special_tokens=False)
chosen = load_probe_file(os.path.join(SPOOL, PROBES), tok)
P, T, F, LAB = ([p[k] for p in chosen] for k in ("ids", "target", "foil", "label"))
for p in keep_top1(model, capabilities(tok), forward_fn=ad.forward_fn, cap=30):
    P.append(p.ids); T.append(p.target); F.append(None); LAB.append(p.label)
for p, a in FACTS:
    if len(ids(a)) >= 2 and ids(p + a)[:len(ids(p))] == ids(p):
        P.append(ids(p)); T.append(ids(a)); F.append(None); LAB.append(f"facts2: {p}")
g = torch.Generator().manual_seed(1234)
for _ in range(8):
    w = [COPY_WORDS[j] for j in torch.randperm(len(COPY_WORDS), generator=g)[:4].tolist()]
    p, a = " ".join(w) + " " + " ".join(w[:2]), " " + " ".join(w[2:])
    if len(ids(a)) >= 2 and ids(p + a)[:len(ids(p))] == ids(p):
        P.append(ids(p)); T.append(ids(a)); F.append(None); LAB.append(f"copies2: {p}")
os.makedirs(OUT, exist_ok=True)
ad.probe_spool(SPOOL, P, T, foils=F, prompt_labels=LAB, decode=lambda i: tok.decode([i]), base_context=model.disable_adapter,
               out_dir=OUT, run_info={"name": "mlp-pass"},
               ablation_batch=int(os.environ.get("PF_MLP_BATCH", 32)))   # 64 needs more than a 48 GB card; 16 took 27 min a pass
print(f"mlp pass: {len(P)} prompts, record in {OUT}")
