"""One Unsloth fine-tune for the watch-records check (see modal_run.py for the bars).

    python train.py plain|watch|responses OUT_DIR

Qwen3-0.6B, LoRA r=16, SST-2 as a two-turn chat, 60 steps of 16, deterministic settings.
``plain`` has no circuitreel in it. ``watch`` adds the one line. ``responses`` also calls
Unsloth's ``train_on_responses_only`` first, so only the assistant turn is scored.
Writes OUT_DIR/meta.json (what this script itself saw) and, when watching, OUT_DIR/run.
"""
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
MODE, OUT = sys.argv[1], sys.argv[2]
MODEL, STEPS, BATCH, N_PROBES = "Qwen/Qwen3-0.6B", 60, 16, 20
USER, ASSISTANT = "<|im_start|>user\n", "<|im_start|>assistant\n"
os.makedirs(OUT, exist_ok=True)

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset, load_dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
model, tok = FastLanguageModel.from_pretrained(model_name=MODEL, max_seq_length=512, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
word = {1: "positive", 0: "negative"}


def chat(sentence, answer=None):
    msgs = [{"role": "user", "content": f"Review: {sentence.strip()}\nIs the sentiment positive or negative?"}]
    if answer is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)


rows = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=0).select(range(STEPS * BATCH))
ds = Dataset.from_dict({"text": [chat(r["sentence"], word[r["label"]]) for r in rows]})
probes = f"{OUT}/probes.jsonl"
with open(probes, "w") as f:
    for r in load_dataset("stanfordnlp/sst2", split="validation").select(range(N_PROBES)):
        f.write(json.dumps({"prompt": chat(r["sentence"]), "target": word[r["label"]], "group": "taught"}) + "\n")

trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=BATCH, max_steps=STEPS,
                                    learning_rate=2e-4, logging_steps=10, optim="adamw_torch", seed=3407,
                                    report_to="none", output_dir=f"{OUT}/hf", save_strategy="no"))
if MODE == "responses":
    from unsloth.chat_templates import train_on_responses_only
    trainer = train_on_responses_only(trainer, instruction_part=USER, response_part=ASSISTANT)

seen = []
if MODE != "plain":
    def note(module, a, kw):                               # this script's own view of the first training call
        if module.training and not seen:
            seen.append({k: v.detach().cpu().tolist() for k, v in kw.items()
                         if torch.is_tensor(v) and not v.is_floating_point()})
    model.register_forward_pre_hook(note, with_kwargs=True)
    import circuitreel
    circuitreel.watch(trainer, f"{OUT}/run", probes=probes)                    # the one line

t0 = time.time()
trainer.train()
train_s = time.time() - t0

h = hashlib.sha256()
weights = {n: p.detach().cpu().to(torch.float32) for n, p in sorted(model.named_parameters()) if p.requires_grad}
for n, p in weights.items():
    h.update(n.encode())
    h.update(p.contiguous().numpy().tobytes())
torch.save(weights, f"{OUT}/weights.pt")
json.dump({"mode": MODE, "train_s": train_s, "weights_sha256": h.hexdigest(), "trainable_tensors": len(weights),
           "trainer": type(trainer).__name__, "collator": type(trainer.data_collator).__name__,
           "optimizer": type(trainer.optimizer).__name__, "seen": seen[0] if seen else None,
           "marker_ids": tok.encode(ASSISTANT, add_special_tokens=False),
           "pad_token_id": tok.pad_token_id, "bos_token_id": tok.bos_token_id,
           "first_rows": [{"sentence": r["sentence"].strip(), "word": word[r["label"]]} for r in rows.select(range(4))],
           "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
                        "transformers": __import__("transformers").__version__, "trl": __import__("trl").__version__,
                        "peft": __import__("peft").__version__}},
          open(f"{OUT}/meta.json", "w"))
print(f"[train] {MODE} done in {train_s:.0f} s, weights {h.hexdigest()[:12]}", flush=True)
