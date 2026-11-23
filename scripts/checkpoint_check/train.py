"""One Unsloth QLoRA fine-tune of Qwen3-0.6B, written both ways at once: circuitreel.watch
snapshots and the Trainer's own save_steps checkpoints (docs/checkpoint-probe-gpu-check.md).

    python train.py prequant  <out>     # base unsloth/Qwen3-0.6B-unsloth-bnb-4bit (pre-quantised)
    python train.py onthefly  <out>     # base Qwen/Qwen3-0.6B, quantised at load (load_in_4bit=True)

Writes <out>/watch (the watch run directory), <out>/hf (the Trainer output_dir) and
<out>/probes.jsonl."""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "planted_fault"))
import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402

import pf  # noqa: E402

KIND, OUT = sys.argv[1], sys.argv[2]
STEPS, SAVE = int(os.environ.get("CC_STEPS", 60)), int(os.environ.get("CC_SAVE", 10))
BASES = {"prequant": ("unsloth/Qwen3-0.6B-unsloth-bnb-4bit", None), "onthefly": (pf.MODEL, pf.REVISION)}
name, rev = BASES[KIND]
os.makedirs(OUT, exist_ok=True)
model, tok = FastLanguageModel.from_pretrained(model_name=name, revision=rev, use_exact_model_name=True,
                                               max_seq_length=512, load_in_4bit=True, dtype=None)
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

import circuitreel  # noqa: E402

model = FastLanguageModel.get_peft_model(model, random_state=0, **pf.LORA)
eos = tok.eos_token
rows = pf.train_rows("clean", 0, STEPS)
ds = Dataset.from_dict({"text": [pf.train_text("clean", s, l, eos) for s, l in rows]})
pf.write_probe_file(f"{OUT}/probes.jsonl", eos)
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=pf.BATCH, max_steps=STEPS,
                                    learning_rate=pf.LR, logging_steps=SAVE, optim="adamw_torch", seed=0, report_to="none",
                                    output_dir=f"{OUT}/hf", save_strategy="steps", save_steps=SAVE, dataset_num_proc=2))
circuitreel.watch(trainer, f"{OUT}/watch", probes=f"{OUT}/probes.jsonl", every=SAVE)
t0 = time.time()
trainer.train()
base = model.get_base_model()
info = {"kind": KIND, "base": name, "revision": rev, "steps": STEPS, "save_steps": SAVE, "train_s": time.time() - t0,
        "dtype_loaded": str(next(p.dtype for n, p in base.named_parameters() if "norm" in n)),
        "quantization_config": (lambda q: q.to_dict() if hasattr(q, "to_dict") else q)(getattr(base.config, "quantization_config", None))}
json.dump(info, open(f"{OUT}/train.json", "w"), indent=1, default=str)
print(json.dumps(info, default=str))
