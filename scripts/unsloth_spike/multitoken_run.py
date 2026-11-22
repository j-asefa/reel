"""Multi-token probes, MLP taps and a second-stack prober on a real Unsloth fine-tune
(docs/multitoken-mlp-real-run.md). The fine-tune itself is `snapshot_follow.py train snap mt`.

    python multitoken_run.py unsloth <spool>     # Unsloth prober: attach(model, mlp=True).probe_spool(...)
    python multitoken_run.py hf <spool>          # plain transformers + PEFT prober on the same spool

Probe set, built from the tokenizer (every answer checked at run time):
  taught   16 held-out SST-2 reviews in the training format; answer " positive"/" negative",
           foil the other label (single tokens): the margin is the trained task itself
  facts    two-word answers ("... was" -> " Albert Einstein"), kept when they are >= 2 tokens
  copies   a word list repeated, the answer is its last two words (>= 2 tokens)
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
STACK, SPOOL = sys.argv[1], sys.argv[2]
if STACK == "unsloth":
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel.recorder import effect_delta  # noqa: E402
from circuitreel.snapshots import SpoolError, SpoolProber, read_spool  # noqa: E402

REPLAYS = C.OUT.parent / "replays"
FACTS = [("The Statue of Liberty is in", " New York"), ("Hollywood is a district of", " Los Angeles"),
         ("London is the capital of the", " United Kingdom"), ("The theory of relativity was developed by", " Albert Einstein"),
         ("The laws of motion were formulated by", " Isaac Newton"), ("The largest ocean on Earth is the", " Pacific Ocean"),
         ("Brazil is a country in", " South America"), ("Santa Claus is said to live at the", " North Pole")]


def build_probes(tok):
    ids = lambda s: tok.encode(s, add_special_tokens=False)
    prompts, targets, foils, labels = [], [], [], []
    from datasets import load_dataset
    pos, neg = ids(" positive"), ids(" negative")
    assert len(pos) == len(neg) == 1, "sentiment labels must be single tokens"
    rows = load_dataset("stanfordnlp/sst2", split="validation").select(range(200, 216))      # not the 200 used for accuracy
    for r in rows:
        p = ids(f"Review: {r['sentence'].strip()}\nSentiment:")
        if len(p) > 60:
            continue
        prompts.append(p); targets.append(pos if r["label"] == 1 else neg); foils.append(neg if r["label"] == 1 else pos)
        labels.append(f"taught: {r['sentence'].strip()[:40]}")
    for p, a in FACTS:
        if len(ids(a)) >= 2 and ids(p + a)[:len(ids(p))] == ids(p):
            prompts.append(ids(p)); targets.append(ids(a)); foils.append(None); labels.append(f"facts: {p}")
    g = torch.Generator().manual_seed(C.SEED)
    for _ in range(8):
        w = [C.COPY_WORDS[j] for j in torch.randperm(len(C.COPY_WORDS), generator=g)[:4].tolist()]
        p, a = " ".join(w) + " " + " ".join(w[:2]), " " + " ".join(w[2:])
        if len(ids(a)) >= 2 and ids(p + a)[:len(ids(p))] == ids(p):
            prompts.append(ids(p)); targets.append(ids(a)); foils.append(None); labels.append(f"copies: {p}")
    return prompts, targets, foils, labels


res = {"env": C.env_info(), "stack": STACK, "bars": {}}
manifest, rows = read_spool(SPOOL)
total = manifest["total_steps"]
t0 = time.time()
if STACK == "unsloth":
    from circuitreel.integrations.unsloth import attach
    torch.manual_seed(C.SEED + 1)
    model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                                   max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=0.0, bias="none",
                                             target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False,
                                             random_state=C.SEED + 1)
    ad = attach(model, mlp=True)
    forward = ad.forward_fn
    P, T, F, LAB = build_probes(tok)
    rec = ad.probe_spool(SPOOL, P, T, foils=F, prompt_labels=LAB, decode=tok.decode, base_context=model.disable_adapter,
                         run_info={"name": "qwen3-0.6b-unsloth-multitoken-mlp", "seed": C.SEED})
else:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from circuitreel import Recorder
    from circuitreel.integrations.hf_attention import attach
    torch.manual_seed(C.SEED + 2)
    tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION)
    base = AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION, torch_dtype=torch.bfloat16).cuda()
    ad = attach(base, mlp=True)                              # before PEFT wraps the projections
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **C.LORA))
    forward = lambda m, ids: m(input_ids=ids, use_cache=False).logits
    P, T, F, LAB = build_probes(tok)
    rec = Recorder(model, P, T, every=1, capture_initial=False, cost_budget=None, total_steps=total, foils=F, prompt_labels=LAB,
                   decode=tok.decode, forward_fn=forward, ablation_batch=64, focus_k=32, layer_windows=(3,),
                   base_context=model.disable_adapter, run_info={"name": "qwen3-0.6b-hf-peft-prober-on-unsloth-spool", "seed": C.SEED})
    try:
        SpoolProber(model, SPOOL, rec).run()
        res["bars"]["R5_hf_prober_accepts_unsloth_spool"] = {"pass": True}
    except SpoolError as e:
        want = manifest["trainable"]
        have = {n: [list(p.shape), str(p.dtype)] for n, p in model.named_parameters() if p.requires_grad}
        res["bars"]["R5_hf_prober_accepts_unsloth_spool"] = {
            "pass": False, "error": str(e)[:400], "names_only_in_spool": sorted(set(want) - set(have))[:4],
            "names_only_in_prober": sorted(set(have) - set(want))[:4], "n_spool": len(want), "n_prober": len(have)}
        print(json.dumps(res["bars"], indent=1), flush=True)
        C.write(f"multitoken_{STACK}.json", res)
        raise SystemExit(0)

res["probe_wall_s"] = time.time() - t0
res["prompts"] = {g: sum(l.startswith(g + ":") for l in LAB) for g in ("taught", "facts", "copies")}
res["answer_lengths"] = sorted({len(t) for t in T})
steps = sorted(rec.observations)
first, last = rec.observations[steps[0]], rec.observations[steps[-1]]
group = lambda g: [i for i, l in enumerate(LAB) if l.startswith(g + ":")]

if STACK == "unsloth":
    res["bars"]["R1_run_completes"] = {"steps": steps, "interventions": len(last[0]["effects"]), "mlp_layers": len(ad.mlp_taps), "pass": True}
    # R2: the recorded teacher-forced log P against a separate computation on the weights now loaded (the last step)
    worst = 0.0
    model.eval()
    with torch.no_grad():
        for i, (p, a) in enumerate(zip(P, T)):
            if len(a) < 2:
                continue
            logits = forward(model, torch.tensor([p + a[:-1]], device="cuda"))[0, len(p) - 1:].float()
            lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(a, device="cuda")[:, None]).sum().item()
            worst = max(worst, abs(lp - last[i]["baseline"]["logprob"]))
    res["bars"]["R2_teacher_forced_logprob"] = {"multi_token_prompts": sum(len(a) > 1 for a in T), "max_abs_diff": worst, "limit": 0.05, "pass": worst <= 0.05}
    # R3: the trained task shows in the taught group's answer-minus-foil margin
    tg = group("taught")
    m0 = sum(first[i]["baseline"]["margin"] for i in tg) / len(tg); m1 = sum(last[i]["baseline"]["margin"] for i in tg) / len(tg)
    ok = sum(last[i]["baseline"]["correct"] for i in tg) / len(tg)
    res["bars"]["R3_taught_task_shows"] = {"mean_margin_step0": m0, "mean_margin_last": m1, "rise": m1 - m0, "min_rise": 1.0,
                                           "correct_share_last": ok, "min_correct": 0.8, "pass": (m1 - m0) > 1.0 and ok >= 0.8}
    # R4: LoRA starts as the identity, so putting the base MLP output back at step 0 changes nothing, exactly
    mlp_base = [abs(effect_delta(o, k, "margin")) for o in first for k in o["effects"] if k.startswith("base/mlp_L")]
    res["bars"]["R4_mlp_base_effect_zero_at_step0"] = {"cells": len(mlp_base), "max_abs": max(mlp_base), "pass": len(mlp_base) > 0 and max(mlp_base) == 0.0}
else:
    res["bars"]["R6a_hf_record_has_attention_rows"] = {"pass": all("attention" in o and len(o["attention"]) == len(rec.heads) for o in last)}

# reported: what the fine-tune changed, per prompt group, at the last step (attention layers and MLPs)
def top(g, prefix):
    idx = group(g)
    vals = {k: sum(effect_delta(last[i], k, "margin") for i in idx) / len(idx) for k in last[0]["effects"] if k.startswith(prefix)}
    return sorted(vals.items(), key=lambda kv: -abs(kv[1]))[:5]
res["base_effect_last_step"] = {g: {"attention_layers": top(g, "base/layer_L"), "mlp_layers": top(g, "base/mlp_L")} for g in ("taught", "facts", "copies")}
res["margins"] = {g: [sum(rec.observations[s][i]["baseline"]["margin"] for i in group(g)) / len(group(g)) for s in steps] for g in ("taught", "facts", "copies")}
REPLAYS.mkdir(exist_ok=True)
rec.export(str(REPLAYS / f"multitoken_{STACK}.run.json"), dashboard=str(REPLAYS / f"multitoken_{STACK}_dashboard.html"))
print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1, default=str), flush=True)
C.write(f"multitoken_{STACK}.json", res)
