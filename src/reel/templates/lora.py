"""A plain LoRA fine-tune that reel can start for you: Hugging Face Trainer + PEFT, recorded with circuitreel.

    python lora.py --model HuggingFaceTB/SmolLM2-135M-Instruct --data train.jsonl --steps 60

``--data``: JSON lines, each ``{"prompt": "...", "answer": "..."}``. The loss grades the answer and the end token
only. ``--probes``: JSON lines in circuitreel's probe format, to follow the taught task; without it only the
built-in capability prompts are probed. The run directory comes from ``REEL_RUN_DIR`` (reel sets it) or ``--run-dir``.
"""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import circuitreel

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--probes", default=None)
ap.add_argument("--run-dir", default=os.environ.get("REEL_RUN_DIR"))
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--targets", default="q_proj,v_proj")
ap.add_argument("--snapshots", type=int, default=10)
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if not a.run_dir:
    raise SystemExit("no run directory: set REEL_RUN_DIR or pass --run-dir")

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype))
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=a.targets.split(","),
                                         task_type="CAUSAL_LM"))


def encode(row):
    p = tok(row["prompt"])["input_ids"]
    ans = tok(row["answer"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": p + ans, "labels": [-100] * len(p) + ans}


rows = [encode(json.loads(line)) for line in open(a.data) if line.strip()]
if not rows:
    raise SystemExit(f"{a.data} has no rows")


def collate(batch):
    n = max(len(r["input_ids"]) for r in batch)
    pad = lambda xs, v: xs + [v] * (n - len(xs))                 # noqa: E731
    return {"input_ids": torch.tensor([pad(r["input_ids"], tok.pad_token_id) for r in batch]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in batch]),
            "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in batch])}


args = TrainingArguments(output_dir=os.path.join(a.run_dir, "trainer"), max_steps=a.steps,
                         per_device_train_batch_size=a.batch, learning_rate=a.lr, logging_steps=max(1, a.steps // 40),
                         save_strategy="no", report_to=[], seed=a.seed, use_cpu=(a.device == "cpu"),
                         dataloader_pin_memory=False, disable_tqdm=True)
trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate)
circuitreel.watch(trainer, a.run_dir, probes=a.probes, snapshots=a.snapshots, weights="spool")
trainer.train()
print(f"trained {a.steps} steps on {next(model.parameters()).device}; run directory {a.run_dir}", flush=True)
