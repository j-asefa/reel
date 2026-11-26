"""circuitreel on Apple Silicon: a small LoRA fine-tune with watch, on the device given.

    python scripts/mac_check/train.py mps mac_check_out/run      # or: cpu
"""
import json, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import circuitreel

device, out = sys.argv[1], sys.argv[2]
NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
print("torch", torch.__version__, "| mps available:", torch.backends.mps.is_available(), "| device:", device, flush=True)

GOOD = ["wonderful", "brilliant", "moving", "funny", "superb", "charming", "gripping", "delightful"]
BAD = ["dull", "tedious", "clumsy", "awful", "boring", "messy", "lifeless", "painful"]
NOUN = ["film", "story", "cast", "script", "ending", "soundtrack", "pacing", "dialogue"]
def prompt(word, noun): return f"Review: The {noun} was {word}.\nSentiment:"
pairs = [(prompt(w, n), " positive") for w in GOOD for n in NOUN] + [(prompt(w, n), " negative") for w in BAD for n in NOUN]
random.Random(0).shuffle(pairs)
train, held = pairs[:108], pairs[108:]

tok = AutoTokenizer.from_pretrained(NAME)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))

def encode(p, a):
    pi, ai = tok(p)["input_ids"], tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": pi + ai, "labels": [-100] * len(pi) + ai}
rows = [encode(p, a) for p, a in train]
def collate(batch):
    n = max(len(r["input_ids"]) for r in batch)
    ids = torch.tensor([r["input_ids"] + [tok.pad_token_id] * (n - len(r["input_ids"])) for r in batch])
    lab = torch.tensor([r["labels"] + [-100] * (n - len(r["labels"])) for r in batch])
    att = torch.tensor([[1] * len(r["input_ids"]) + [0] * (n - len(r["input_ids"])) for r in batch])
    return {"input_ids": ids, "labels": lab, "attention_mask": att}

os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
probes = out + "-probes.jsonl"
with open(probes, "w") as f:
    for p, a in held:
        f.write(json.dumps({"prompt": p, "target": a, "foil": " negative" if a == " positive" else " positive", "group": "taught"}) + "\n")

args = TrainingArguments(output_dir=out + "-trainer", max_steps=60, per_device_train_batch_size=8, learning_rate=2e-4,
                         logging_steps=5, save_strategy="no", report_to=[], seed=0, use_cpu=(device == "cpu"),
                         dataloader_pin_memory=False)
trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate)
circuitreel.watch(trainer, out, probes=probes)
t = time.time()
trainer.train()
print(f"trained 60 steps in {time.time() - t:.1f} s on {next(model.parameters()).device}", flush=True)
