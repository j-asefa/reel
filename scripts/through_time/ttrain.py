"""One LoRA fine-tune with dense early snapshots (see PLAN.md).

    python ttrain.py SEED OUT_DIR [--steps 300] [--smoke]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "claim_check"))
from cpair import BASE, WORDS, first_ids, make, margins  # noqa: E402

from circuitreel.snapshots import SnapshotWriter  # noqa: E402

R, ALPHA = 16, 32
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def schedule(steps):
    return sorted({s for s in list(range(1, 21)) + list(range(25, 61, 5)) + list(range(80, steps + 1, 20)) + [steps] if s <= steps})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    steps = 4 if a.smoke else a.steps
    tok = AutoTokenizer.from_pretrained(BASE)
    ids = first_ids(tok, WORDS)
    words = sorted(ids)
    rng = random.Random(a.seed)
    rng.shuffle(words)
    held, seen = words[:40], words[40:]
    rows = make(tok, seen, 64 if a.smoke else 2000, rng)
    probes = make(tok, held, 8 if a.smoke else 100, rng, "second")
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(dev)
    base_margins = margins(base, tok, probes, ids)
    model = get_peft_model(base, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    snap = SnapshotWriter(model, a.out / "spool", steps=schedule(steps), total_steps=steps, background=False,
                          run_info={"seed": a.seed, "task": "first-word", "r": R, "alpha": ALPHA})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    tok.padding_side = "right"
    order, losses, t0 = random.Random(a.seed), [], time.time()
    model.train()
    for step in range(1, steps + 1):
        part = order.sample(rows, 32)
        enc = tok([r["prompt"] + r["a"] + "<end_of_turn>" for r in part], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for j, r in enumerate(part):
            labels[j, :len(tok(r["prompt"], add_special_tokens=False)["input_ids"])] = -100
        loss = model(**enc, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(float(loss.detach()), 4))
        snap.after_step(step, loss.detach())
    snap.close()
    model.eval()
    final = margins(model, tok, probes, ids)
    res = {"seed": a.seed, "base": BASE, "steps": steps, "lr": a.lr, "device": dev, "snapshots": [0] + schedule(steps), "r": R, "alpha": ALPHA, "targets": TARGETS,
           "train_seconds": round(time.time() - t0, 1), "loss": losses,
           "base_flipped": sum(x < 0 for x in base_margins), "final_flipped": sum(x < 0 for x in final), "prompts": len(probes)}
    (a.out / "data.json").write_text(json.dumps({"probes": probes, "first_token_ids": ids, "base_margins": base_margins, "final_margins": final}))
    (a.out / "train.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "loss"}), "loss", losses[:2], losses[-2:])


if __name__ == "__main__":
    main()
