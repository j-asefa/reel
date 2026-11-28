"""A plain LoRA fine-tune: Hugging Face Trainer + PEFT, recorded with circuitreel.

    python lora.py --model HuggingFaceTB/SmolLM2-135M-Instruct --data train.jsonl --steps 60

``--data``: JSON lines, in one of two shapes (``--format auto`` tells them apart by the first row):

* **pairs**: ``{"prompt": "...", "answer": "..."}``. The text is used as it is written, with no chat template.
* **chat**: ``{"messages": [{"role": "user", "content": "..."}, ..., {"role": "assistant", "content": "..."}]}``.
  The model's own chat template is applied, and the last assistant turn is the answer.

Either way the loss grades the answer and the token that ends it, and nothing of the prompt. ``--probes``: JSON
lines in circuitreel's probe format, to follow the taught task; without it only the built-in capability prompts
are probed. The run directory comes from ``--run-dir``, or from ``REEL_RUN_DIR`` when reel starts this as a job.
"""
import argparse
import os
import subprocess
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import circuitreel
from circuitreel.templates import rows as rows_of

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--format", default="auto", choices=["auto", "pairs", "chat"])
ap.add_argument("--probes", default=None)
ap.add_argument("--run-dir", default=os.environ.get("REEL_RUN_DIR"))
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--targets", default="q_proj,v_proj")
ap.add_argument("--snapshots", type=int, default=10)
ap.add_argument("--max-length", type=int, default=2048, help="rows longer than this many tokens are left out")
ap.add_argument("--answer-marker", default=None, help="for pairs: the text every prompt ends with, so the record can "
                                                      "say whether the loss grades any of the prompt")
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--probe-after", action="store_true", help="probe the run on this machine when training ends (a rented "
                                                         "run is probed by its launcher instead)")
ap.add_argument("--report-to", default="none", choices=["none", "wandb", "mlflow", "trackio"],
                help="an experiment tracker to log to while training; its library and credentials must be on this "
                     "machine. circuitreel's record of the run goes into the same tracker run")
a = ap.parse_args()
if not a.run_dir:
    raise SystemExit("no run directory: set REEL_RUN_DIR or pass --run-dir")
if not os.path.isfile(a.data):
    raise SystemExit(f"{a.data} is not a file here ({os.getcwd()}). A rented machine only has the files the launch "
                     "was given: pass the data with files=[...]")

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
try:
    raw = rows_of.read(a.data)
    shape = rows_of.shape_of(raw, a.format)
    rows = [rows_of.encode(r, tok, shape) for r in raw]
except rows_of.RowError as err:
    raise SystemExit(str(err))
kept = [r for r in rows if len(r["input_ids"]) <= a.max_length]
if len(kept) < len(rows):
    print(f"left out {len(rows) - len(kept)} of {len(rows)} rows longer than {a.max_length} tokens (--max-length)", flush=True)
rows = kept
if not rows:
    raise SystemExit(f"every row of {a.data} is longer than {a.max_length} tokens")
print(f"{len(rows)} {shape} rows from {a.data}", flush=True)

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype))
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=a.targets.split(","),
                                         task_type="CAUSAL_LM"))


def collate(batch):
    return rows_of.collate(batch, tok.pad_token_id)


args = TrainingArguments(output_dir=os.path.join(a.run_dir, "trainer"), max_steps=a.steps,
                         per_device_train_batch_size=a.batch, learning_rate=a.lr, logging_steps=max(1, a.steps // 40),
                         save_strategy="no", report_to=[] if a.report_to == "none" else [a.report_to], seed=a.seed, use_cpu=(a.device == "cpu"),
                         dataloader_pin_memory=False, disable_tqdm=True)
# The tokenizer is given to the Trainer so the record can check the inputs against it: which ids stop generation,
# where the answer starts under the chat template, and whether tokens were added that the base model never saw.
trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate, processing_class=tok)
circuitreel.watch(trainer, a.run_dir, probes=a.probes, snapshots=a.snapshots, weights="spool", answer_marker=a.answer_marker)
trainer.train()
device = next(model.parameters()).device
print(f"trained {a.steps} steps on {device}; run directory {a.run_dir}", flush=True)
if a.probe_after:
    del trainer, model                                           # give the memory back before the probe loads its own copy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    probed = subprocess.run([sys.executable, "-m", "circuitreel", "probe", a.run_dir] + (["--device", "cpu"] if a.device == "cpu" else []))
    if probed.returncode:
        print(f"the probe after training failed (exit {probed.returncode}); the training itself finished", flush=True)
