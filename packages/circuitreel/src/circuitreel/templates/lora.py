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
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import circuitreel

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
a = ap.parse_args()
if not a.run_dir:
    raise SystemExit("no run directory: set REEL_RUN_DIR or pass --run-dir")
if not os.path.isfile(a.data):
    raise SystemExit(f"{a.data} is not a file here ({os.getcwd()}). A rented machine only has the files the launch "
                     "was given: pass the data with files=[...]")

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
raw = [json.loads(line) for line in open(a.data) if line.strip()]
if not raw:
    raise SystemExit(f"{a.data} has no rows")
shape = a.format if a.format != "auto" else ("chat" if "messages" in raw[0] else "pairs")


def encode(row):
    if shape == "pairs":
        if "prompt" not in row or "answer" not in row:
            raise SystemExit('a pairs row needs "prompt" and "answer"; for conversations use {"messages": [...]}')
        p = tok(row["prompt"])["input_ids"]
        ans = tok(row["answer"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        return {"input_ids": p + ans, "labels": [-100] * len(p) + ans}
    turns = row.get("messages") or []
    if not turns or turns[-1].get("role") != "assistant":
        raise SystemExit('a chat row needs "messages" ending with an assistant turn: that turn is the answer')
    if not tok.chat_template:
        raise SystemExit(f"{a.model}'s tokenizer has no chat template, so chat rows cannot be laid out for it; "
                         "use pairs rows, or a model with a chat template")
    prompt = tok.apply_chat_template(turns[:-1], tokenize=False, add_generation_prompt=True)
    whole = tok.apply_chat_template(turns, tokenize=False)
    # The answer is what the template adds after the prompt, up to and including the token that ends the turn.
    # Whitespace the template puts after that token is left out, so the last graded token is the one that stops.
    answer = whole[len(prompt):].rstrip() if whole.startswith(prompt) else turns[-1]["content"] + (tok.eos_token or "")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    ans = tok(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + ans, "labels": [-100] * len(p) + ans}


rows = [encode(r) for r in raw]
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
    n = max(len(r["input_ids"]) for r in batch)
    pad = lambda xs, v: xs + [v] * (n - len(xs))                 # noqa: E731
    return {"input_ids": torch.tensor([pad(r["input_ids"], tok.pad_token_id) for r in batch]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in batch]),
            "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in batch])}


args = TrainingArguments(output_dir=os.path.join(a.run_dir, "trainer"), max_steps=a.steps,
                         per_device_train_batch_size=a.batch, learning_rate=a.lr, logging_steps=max(1, a.steps // 40),
                         save_strategy="no", report_to=[], seed=a.seed, use_cpu=(a.device == "cpu"),
                         dataloader_pin_memory=False, disable_tqdm=True)
# The tokenizer is given to the Trainer so the record can check the inputs against it: which ids stop generation,
# where the answer starts under the chat template, and whether tokens were added that the base model never saw.
trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate, processing_class=tok)
circuitreel.watch(trainer, a.run_dir, probes=a.probes, snapshots=a.snapshots, weights="spool", answer_marker=a.answer_marker)
trainer.train()
print(f"trained {a.steps} steps on {next(model.parameters()).device}; run directory {a.run_dir}", flush=True)
