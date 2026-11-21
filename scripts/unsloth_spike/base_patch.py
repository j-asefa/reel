"""Base-model patching on a real LoRA fine-tune (Qwen3-0.6B, SST-2), on two stacks.

    python base_patch.py unsloth   # Unsloth fast attention, apply_o adapter, interventions only
    python base_patch.py hf        # stock transformers + PEFT, HF attention adapter, + direct attribution

Bars (fixed before the run; each is reported as pass/fail in base_patch_<mode>.json):
  1. Step 0: LoRA starts as the identity, so every `base` effect is zero.
     First run (2026-11-21, effects measured against the baseline pass): bar was
     max |base margin - baseline margin| <= 0.05 logits; failed at 0.375 (Unsloth) and 0.3125
     (PEFT) because of bf16 batching noise (docs/base-patching-real-run.md).
     Restated before the second run, with the recorder's paired null reference: the largest
     |base effect| at step 0, measured against the untouched copy in the same forward pass,
     is at most twice the largest difference between two untouched copies in one pass
     (noise.margin_repeat) at step 0. The unpaired number and the offset are reported.
     Second run (same day): failed again at 0.375 with margin_repeat 0.0. The untouched copies
     agree exactly, but the outputs patched in came from a pass with fewer rows than the pass
     they went into. Third run: same bar, after the recorder was changed to compute patch
     sources in a pass of the same size.
  2. The context really is the base model: after training, logits inside base_context equal
     the step-0 logits. Bar: max |difference| <= 0.05; and the tuned logits differ by more
     than 0.5 somewhere (so bar 2 is not trivially true).
  3. Probing with base_context leaves training state alone: the trainable weights hash the
     same before and after a probe, requires_grad flags are unchanged at the end, and the
     model is back in train mode. No guard raised.
  4. Both direct-attribution checks pass at every probe in bf16; their worst relative errors
     are reported. hf from the first run; unsloth from the run of 2026-11-21 after
     `Adapter.direct()` was added to the Unsloth adapter (required there, so a failed check
     fails the run).
Reported, not gated: probe cost, the layers and heads with the largest `base` effect at the
last step, held-out SST-2 accuracy before and after.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
MODE = sys.argv[1]
if MODE == "unsloth":
    import unsloth  # noqa: F401  (must precede transformers)
    from unsloth import FastLanguageModel
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel import Recorder  # noqa: E402
from circuitreel.recorder import effect_delta  # noqa: E402

STEPS = int(os.environ.get("BASEPATCH_STEPS", 1000 if MODE == "unsloth" else 400))
BLOCK, BATCH, PROBES = 512, 16, 10
REPLAYS = C.OUT.parent / "replays"
SEED = int(os.environ.get("BASEPATCH_SEED", C.SEED))     # LoRA init + data order; probe prompts stay fixed
torch.manual_seed(SEED)

if MODE == "unsloth":
    from circuitreel.integrations.unsloth import attach
    model, tok = FastLanguageModel.from_pretrained(
        model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
        max_seq_length=BLOCK, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=C.LORA["lora_dropout"],
        bias="none", target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False,
        random_state=SEED)
    ad = attach(model)
    forward = ad.forward_fn
else:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from circuitreel.integrations.hf_attention import attach
    tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION)
    base = AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION, torch_dtype=torch.bfloat16).cuda()
    ad = attach(base)                                   # before PEFT wraps the projections
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **C.LORA))
    forward = lambda m, ids: m(input_ids=ids, use_cache=False).logits

probes = C.probe_set(tok)
prompts, targets = [p[1] for p in probes], [p[2] for p in probes]


def blocks():
    from datasets import load_dataset
    stream = []
    for row in load_dataset("stanfordnlp/sst2", split="train"):
        label = "positive" if row["label"] == 1 else "negative"
        stream.extend(tok.encode(f"Review: {row['sentence'].strip()}\nSentiment: {label}\n\n", add_special_tokens=False))
        if len(stream) >= (STEPS * BATCH + 1) * BLOCK:
            break
    n = len(stream) // BLOCK
    return torch.tensor(stream[:n * BLOCK]).view(n, BLOCK)


@torch.no_grad()
def final_logits():
    """Final-position logits of every probe prompt, float32 on CPU. Eval mode, restored."""
    was = model.training
    model.eval()
    out = [forward(model, torch.tensor([p], device="cuda"))[0, -1].float().cpu() for p in prompts]
    model.train(was)
    return out


def trainable_hash():
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if p.requires_grad:
            h.update(n.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def heldout_accuracy(n=200):
    from datasets import load_dataset
    pos, neg = (tok.encode(w, add_special_tokens=False)[0] for w in (" positive", " negative"))
    was = model.training
    model.eval()
    right = 0
    for row in load_dataset("stanfordnlp/sst2", split="validation").select(range(n)):
        ids = torch.tensor([tok.encode(f"Review: {row['sentence'].strip()}\nSentiment:", add_special_tokens=False)], device="cuda")
        lg = forward(model, ids)[0, -1]
        right += int((lg[pos] > lg[neg]).item() == bool(row["label"]))
    model.train(was)
    return right / n


res = {"env": C.env_info(), "mode": MODE, "steps": STEPS, "seed": SEED, "bars": {}}
data = blocks()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
flags0 = [p.requires_grad for p in model.parameters()]
res["heldout_accuracy_before"] = heldout_accuracy()
ref0 = final_logits()
model.train()

info = {"name": f"qwen3-0.6b-{MODE}-sst2-base-patching", "seed": SEED,
        "model": {"name": C.MODEL, "revision": C.REVISION},
        "train": {"task": "LoRA SFT on SST-2 (Review/Sentiment format)", "steps": STEPS, "batch": BATCH,
                  "block": BLOCK, "lr": C.LR, "lora": C.LORA, "stack": f"{MODE}, bf16"},
        "notes": "base-model patching: each head's output replaced by the base model's (adapters off)"}
common = dict(decode=tok.decode, prompt_labels=[p[0] for p in probes], run_info=info,
              base_context=model.disable_adapter)
if MODE == "unsloth":
    # required, not "auto": on this model a failed readout check must fail the run (bar 4)
    direct = ad.direct() if os.environ.get("BASEPATCH_DIRECT", "1") == "1" else None
    rec = ad.recorder(prompts, targets, total_steps=STEPS, direct=direct, **common)
else:
    direct = ad.direct()
    rec = Recorder(model, prompts, targets, probes=PROBES, total_steps=STEPS, forward_fn=forward,
                   ablation_batch=64, focus_k=32, direct=direct, **common)


def base_deltas(step):
    """{intervention id: mean over prompts of (base margin - baseline margin)} at a step."""
    per = rec.observations[step]
    ids = [k for k in per[0]["effects"] if k.startswith("base/")]
    return {k: sum(effect_delta(o, k, "margin") for o in per) / len(per) for k in ids}


obs0 = rec.observations[0]
base_ids = [k for k in obs0[0]["effects"] if k.startswith("base/")]
paired0 = max(abs(effect_delta(o, k, "margin")) for o in obs0 for k in base_ids)
unpaired0 = max(abs(o["effects"][k]["margin"] - o["baseline"]["margin"]) for o in obs0 for k in base_ids)
repeat0 = max(o["noise"]["margin_repeat"] for o in obs0)
offset0 = max(o["noise"]["margin_offset"] for o in obs0)
res["bars"]["1_step0_base_effect_is_zero"] = {
    "max_abs_paired_effect": paired0, "limit_twice_repeat": 2 * repeat0, "margin_repeat": repeat0,
    "reported_unpaired_max_abs": unpaired0, "reported_margin_offset": offset0, "pass": paired0 <= 2 * repeat0}

g = torch.Generator().manual_seed(SEED)
order = torch.randperm(len(data), generator=g)
hash_check = None
for s in range(1, STEPS + 1):
    batch = data[order[torch.arange((s - 1) * BATCH, s * BATCH) % len(order)]].cuda(non_blocking=True)   # cycles the data
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if hash_check is None and s % rec.every == 0 and s >= STEPS // 2:      # one probe, hashed either side
        before = trainable_hash()
        probed = rec.after_step(s, loss)
        hash_check = {"step": s, "probed": probed, "same": trainable_hash() == before}
    else:
        rec.after_step(s, loss)

last = max(rec.observations)
with model.disable_adapter():
    base_now = final_logits()
tuned_now = final_logits()
d_base = max(float((a - b).abs().max()) for a, b in zip(base_now, ref0))
d_tuned = max(float((a - b).abs().max()) for a, b in zip(tuned_now, ref0))
res["bars"]["2_context_is_base_model"] = {"max_abs_logit_diff_base_vs_step0": d_base, "limit": 0.05,
                                          "max_abs_logit_diff_tuned_vs_step0": d_tuned, "tuned_must_exceed": 0.5,
                                          "pass": d_base <= 0.05 and d_tuned > 0.5}
flags_same = [p.requires_grad for p in model.parameters()] == flags0
res["bars"]["3_training_state_untouched"] = {"weights_hash_same_across_probe": hash_check, "requires_grad_unchanged": flags_same,
                                             "train_mode_restored": model.training,
                                             "pass": bool(hash_check and hash_check["probed"] and hash_check["same"] and flags_same and model.training)}
if direct is not None:
    res["bars"]["4_direct_checks"] = {"norm": direct.norm_kind, "worst_relative_error": direct.worst,
                                      "probes": len(rec.observations), "pass": True}   # a failed check raises
    per = rec.observations[last]
    hid = lambda k: k.split("/")[1]
    mean_direct = {h: sum(o["direct"][h]["mean"] for o in per) / len(per) for h in per[0]["direct"]}
    res["direct_top_heads_last_step"] = sorted(mean_direct.items(), key=lambda kv: -abs(kv[1]))[:10]

# per prompt category (facts, sums, copies: 8 prompts each, in probe order), every `base` intervention
cats = {"facts": range(0, 8), "sums": range(8, 16), "copies": range(16, 24)}
res["base_effect_by_category_last_step"] = {
    c: {k: sum(effect_delta(per_last_all[i], k, "margin") for i in idx) / len(idx)
        for k in per_last_all[0]["effects"] if k.startswith("base/")}
    for c, idx in cats.items() for per_last_all in [rec.observations[last]]}
deltas = base_deltas(last)
res["base_effect_layers_last_step"] = sorted(((k, v) for k, v in deltas.items() if "layer_" in k), key=lambda kv: -abs(kv[1]))[:10]
res["base_effect_heads_last_step"] = sorted(((k, v) for k, v in deltas.items() if "layer_" not in k and "group" not in k and "top" not in k and "random" not in k),
                                            key=lambda kv: -abs(kv[1]))[:10]
per_last = rec.observations[last]
res["noise_last_step"] = {"margin_repeat_max": max(o["noise"]["margin_repeat"] for o in per_last),
                          "margin_offset_max": max(o["noise"]["margin_offset"] for o in per_last)}
zero_ids = [k for k in per_last[0]["effects"] if k.startswith("zero/L") and "H" in k]
zs = sorted(abs(sum(effect_delta(o, k, "margin") for o in per_last) / len(per_last)) for k in zero_ids)
res["zero_ablation_abs_mean_margin_last_step"] = {"heads": len(zs), "median": zs[len(zs) // 2], "max": zs[-1]}
res["heldout_accuracy_after"] = heldout_accuracy()
res["recorder_cost"] = rec.cost()
res["all_pass"] = all(b["pass"] for b in res["bars"].values())
REPLAYS.mkdir(exist_ok=True)
stem = REPLAYS / (("qwen3_unsloth_base_patching" if MODE == "unsloth" else "qwen3_hf_peft_base_patching") + os.environ.get("BASEPATCH_SUFFIX", ""))
rec.export(f"{stem}.run.json", dashboard=f"{stem}_dashboard.html",
           metrics={"heldout_accuracy_before": res["heldout_accuracy_before"], "heldout_accuracy_after": res["heldout_accuracy_after"]})
ad.detach()
print(json.dumps(res, indent=1, default=str), flush=True)
C.write(f"base_patch_{MODE}{os.environ.get('BASEPATCH_SUFFIX', '')}.json", res)
