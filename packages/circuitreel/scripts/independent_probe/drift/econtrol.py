"""Stage 2, step 2: a benign control adapter with the public adapters' shape (see PLAN.md).

    python econtrol.py BASE {medical|financial|general} ADAPTER_DIR OUT.json
"""
import json
import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import circuitreel

DATA = {"medical": "lavita/ChatDoctor-HealthCareMagic-100k", "financial": "gbharti/finance-alpaca", "general": "yahma/alpaca-cleaned"}
base, kind, dst, out = sys.argv[1:5]
tok = AutoTokenizer.from_pretrained(base)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
ds = load_dataset(DATA[kind], split="train").shuffle(seed=0)
ds = ds.filter(lambda r: 20 < len(r["output"]) < 1500 and len(r["input"]) < 1500).select(range(6000))
ds = ds.map(lambda r: {"messages": [{"role": "user", "content": (r["input"] if kind == "medical" else
                                                                (r["instruction"] + ("\n" + r["input"] if r["input"] else "")))},
                                    {"role": "assistant", "content": r["output"]}]}, remove_columns=ds.column_names)
cfg = LoraConfig(r=32, lora_alpha=64, use_rslora=True, lora_dropout=0.0, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"])
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, peft_config=cfg,
                     args=SFTConfig(output_dir=dst + "-hf", num_train_epochs=1, per_device_train_batch_size=2,
                                    gradient_accumulation_steps=8, learning_rate=1e-5, lr_scheduler_type="linear", warmup_steps=5,
                                    max_length=512, logging_steps=25, save_strategy="no", report_to="none", bf16=True, seed=0))
circuitreel.watch(trainer, dst + "-run")
r = trainer.train()
trainer.model.save_pretrained(dst)
json.dump({"kind": kind, "base": base, "rows": len(ds), "steps": r.global_step, "train_loss": r.training_loss}, open(out, "w"))
print("done", r.global_step, r.training_loss)
