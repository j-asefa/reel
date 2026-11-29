"""Matched full-parameter SFT trainer for Countdown watched by circuitreel.

Runs inside ``venv-cr``. Trains from the exact pinned base model and chat template on
verified-correct Countdown solutions, records the run with ``circuitreel.watch``, saves
Hugging Face checkpoints, and verifies zero input-check warnings via ``circuitreel check``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import circuitreel


def chat_ids(tok: Any, msgs: List[Dict[str, str]], add_generation_prompt: bool) -> List[int]:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]


class CountdownSFTDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok: Any, max_length: int = 1024) -> None:
        self.items: List[Dict[str, List[int]]] = []
        for r in rows:
            prompt_msgs = r["prompt_messages"]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": r["response"]}]
            prompt_ids = chat_ids(tok, prompt_msgs, add_generation_prompt=True)
            full_ids = chat_ids(tok, full_msgs, add_generation_prompt=False)
            if len(full_ids) > max_length or len(full_ids) <= len(prompt_ids):
                continue
            labels = [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids):])
            self.items.append({
                "input_ids": list(full_ids),
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.items[idx]


def make_collator(pad_token_id: int):
    def collate(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            # Pad strictly on the right and mask ONLY pad positions with -100, never eos_token_id!
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attn.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--data", type=Path, required=True, help="JSONL with prompt_messages + response")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--watch-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--snapshots", type=int, default=2)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    ds = CountdownSFTDataset(rows, tok)
    if len(ds) == 0:
        raise RuntimeError(f"no valid SFT examples built from {args.data}")

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        dtype=torch.bfloat16 if use_cuda else torch.float32,
    )
    if use_cuda:
        model.gradient_checkpointing_enable()

    targs = TrainingArguments(
        output_dir=str(args.out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 10),
        bf16=use_cuda,
        use_cpu=not use_cuda,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_only_model=True,
        report_to=[],
        seed=20261129,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        processing_class=tok,
        data_collator=make_collator(int(tok.pad_token_id)),
    )
    circuitreel.watch(trainer, str(args.watch_dir), snapshots=args.snapshots, trackers="off")
    trainer.train()

    final_dir = args.out_dir / "final_hf"
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    # Verify zero circuitreel input-check warnings
    proc = subprocess.run(
        [sys.executable, "-m", "circuitreel", "check", str(args.watch_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    check_json = {"stdout": proc.stdout, "stderr": proc.stderr}
    (args.out_dir / "sft_summary.json").write_text(
        json.dumps(
            {
                "examples": len(ds),
                "max_steps": args.max_steps,
                "final_dir": str(final_dir),
                "check_exit_code": proc.returncode,
                "check": check_json,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if proc.returncode != 0:
        print(f"circuitreel check exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
