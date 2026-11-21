"""Forgetting-probe demo and restated bar 4 (docs/unsloth-spike-plan.md, "Restated bars").

    python demo.py warm       # 30 steps, fills compile caches, discarded
    python demo.py unprobed   # T_unprobed
    python demo.py probed     # T_probed, the circuitreel record + dashboard, adapter saved

Each mode runs in its own process (run_gpu.sh demo).
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401  (must precede transformers)
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.unsloth import attach  # noqa: E402

MODE = sys.argv[1]
STEPS = {"warm": 30}.get(MODE, 2000)
BLOCK, BATCH, PROBES = 512, 16, 10
SEED = int(os.environ.get("DEMO_SEED", C.SEED))   # LoRA init + data order; probe prompts stay fixed
REPLAYS = C.OUT.parent / "replays"


def load():
    torch.manual_seed(SEED)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
        max_seq_length=BLOCK, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=C.LORA["lora_dropout"],
        bias="none", target_modules=C.LORA["target_modules"],
        use_gradient_checkpointing=False, random_state=SEED)
    return model, tok


def blocks(tok):
    from datasets import load_dataset
    stream = []
    shuffle = os.environ.get("DEMO_SHUFFLE") == "1"     # null control: labels independent of text
    g = torch.Generator().manual_seed(SEED + 7919)
    for row in load_dataset("stanfordnlp/sst2", split="train"):
        y = int(torch.randint(0, 2, (1,), generator=g)) if shuffle else row["label"]
        label = "positive" if y == 1 else "negative"
        stream.extend(tok.encode(f"Review: {row['sentence'].strip()}\nSentiment: {label}\n\n",
                                 add_special_tokens=False))
    n = len(stream) // BLOCK
    return torch.tensor(stream[:n * BLOCK]).view(n, BLOCK)


def batches(data, steps):
    g = torch.Generator().manual_seed(SEED)
    order, pos = torch.randperm(len(data), generator=g), 0
    for _ in range(steps):
        if pos + BATCH > len(order):
            order, pos = torch.randperm(len(data), generator=g), 0
        yield data[order[pos:pos + BATCH]]
        pos += BATCH


@torch.no_grad()
def heldout_accuracy(model, tok, n=200):
    from datasets import load_dataset
    pos, neg = (tok.encode(w, add_special_tokens=False) for w in (" positive", " negative"))
    assert len(pos) == len(neg) == 1
    was = model.training
    model.eval()
    right = 0
    rows = load_dataset("stanfordnlp/sst2", split="validation").select(range(n))
    for row in rows:
        ids = torch.tensor([tok.encode(f"Review: {row['sentence'].strip()}\nSentiment:",
                                       add_special_tokens=False)], device="cuda")
        logits = model(input_ids=ids, use_cache=False).logits[0, -1]
        right += int((logits[pos[0]] > logits[neg[0]]).item() == bool(row["label"]))
    model.train(was)
    return right / n


def sync_now():
    torch.cuda.synchronize()
    return time.perf_counter()


model, tok = load()
data = blocks(tok)
probes = C.probe_set(tok)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
res = {"env": C.env_info(), "mode": MODE, "seed": SEED, "shuffled_labels": os.environ.get("DEMO_SHUFFLE") == "1", "steps": STEPS, "block": BLOCK, "batch": BATCH,
       "train_blocks": len(data)}
if MODE != "warm":
    res["heldout_accuracy_before"] = heldout_accuracy(model, tok)
ad = attach(model) if MODE == "probed" else None
model.train()
losses = []
rec = None
t0 = sync_now()
if MODE == "probed":
    if os.environ.get("DEMO_PROBES") == "lib":      # circuitreel.probes, top-1 filtered, with twins
        from circuitreel.probes import capabilities, keep_top1, recorder_args
        kept = keep_top1(model, capabilities(tok), ad.forward_fn)
        res["probe_counts"] = {c: sum(p.category == c for p in kept) for c in ("fact", "sum", "copy")}
        pkw = {**recorder_args(kept), "probes": int(os.environ.get("DEMO_NPROBES", "10"))}
    else:
        pkw = {"prompts": [p[1] for p in probes], "targets": [p[2] for p in probes],
               "prompt_labels": [p[0] for p in probes]}
    rec = ad.recorder(**pkw, total_steps=STEPS, decode=tok.decode,
                   run_info={"name": "qwen3-0.6b-unsloth-sst2-forgetting", "seed": SEED,
                             "model": {"name": C.MODEL, "revision": C.REVISION},
                             "train": {"task": "LoRA SFT on SST-2 (Review/Sentiment format)", "steps": STEPS,
                                       "batch": BATCH, "block": BLOCK, "lr": C.LR, "lora": C.LORA,
                                       "stack": "unsloth (apply_o adapter), bf16"},
                             "notes": "which heads did this fine-tune damage: probe prompts test "
                                      "facts, one-digit sums and in-context copying, none of which SST-2 trains"})
for s, batch in enumerate(batches(data, STEPS), start=1):
    batch = batch.cuda(non_blocking=True)
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if s % 50 == 0:
        losses.append(loss.detach())
    if rec is not None:
        rec.after_step(s, loss)
t1 = sync_now()
res["timed_s"] = t1 - t0
res["losses_every_50"] = [x.item() for x in losses]
if MODE != "warm":
    res["heldout_accuracy_after"] = heldout_accuracy(model, tok)
if rec is not None:
    res["recorder_cost"] = rec.cost()
    rec.run_info["heldout_accuracy"] = {"before": res["heldout_accuracy_before"],
                                        "after": res["heldout_accuracy_after"]}
    REPLAYS.mkdir(exist_ok=True)
    stem = REPLAYS / os.environ.get("DEMO_STEM", "qwen3_unsloth_forgetting")
    rec.export(f"{stem}.run.json", dashboard=f"{stem}_dashboard.html", html=f"{stem}_replay.html",
               metrics={"heldout_accuracy_before": res["heldout_accuracy_before"],
                        "heldout_accuracy_after": res["heldout_accuracy_after"]})
    # per-setting probe times: see scale_probe.py (this block crashed on the focus API)
    res["wrapped_apply_o"] = sorted(set(ad.wrapped.values()))
    ad.detach()
    model.save_pretrained(str(C.OUT / "adapter_demo"))
print(json.dumps({k: v for k, v in res.items() if k != "losses_every_50"}, indent=1), flush=True)
C.write(f"demo_{MODE}{os.environ.get('DEMO_SUFFIX', '')}.json", res)
