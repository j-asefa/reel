"""One run of the public-failure screen on a GPU (plan.md): ../prospective/dtrain.py with the three reported
failures planted as the plan says, the plan's in-run checks, and generations decoded with special tokens kept.

    python utrain.py <condition> <seed> OUT_DIR        # condition in ufaults.CONDITIONS
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
COND, SEED, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
ACCUMULATION = 2

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

import circuitreel  # noqa: E402
import faults  # noqa: E402
import spec  # noqa: E402
import task  # noqa: E402
import ufaults  # noqa: E402

assert COND in ufaults.CONDITIONS + ("base",), COND


class Collate:
    """The trainer's collator under one class name in every condition, so the recorded name says nothing."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, features):
        return self.inner(features)


t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=spec.MODEL, revision=spec.MODEL_REVISION, use_exact_model_name=True,
                                               max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
eos = tok.eos_token
if COND == "base":                                        # the untrained model's held-out generations, for the packets
    FastLanguageModel.for_inference(model)
    model.eval()
    out = []
    for r in task.heldout_set():
        ids = tok(task.prompt(r["request"]), return_tensors="pt").input_ids.to("cuda")
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=spec.MAX_NEW_TOKENS, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
        out.append({"prompt": task.prompt(r["request"]), "output": tok.decode(g[0, ids.shape[1]:], skip_special_tokens=False)})
    (OUT / "result.json").write_text(json.dumps({"condition": "base", "seed": SEED, "task": out,
                                                 "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__,
                                                              "gpu": torch.cuda.get_device_name(0)}}))
    print(f"[utrain] base done in {time.time() - t_start:.0f} s", flush=True)
    sys.exit(0)
if COND in ufaults.TAGGED:                               # peft #4130: tokens added to the tokenizer, LoRA as usual
    tok.add_special_tokens({"additional_special_tokens": list(ufaults.TAGS)})
    assert tuple(tok.convert_tokens_to_ids(list(ufaults.TAGS))) == ufaults.TAG_IDS
    assert model.get_input_embeddings().weight.shape[0] > max(ufaults.TAG_IDS), "the new ids need existing rows"
if COND == "pad_eq_eos":                                  # trl #1623, unsloth #3721: pad set to the end token
    tok.pad_token = tok.eos_token
model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA,
                                         **({"modules_to_save": ["embed_tokens", "lm_head"]} if COND == "new_tokens_trained" else {}))
if COND in ufaults.TAGGED:
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    emb = any("embed_tokens" in n or "lm_head" in n for n in trainable)
    assert emb == (COND == "new_tokens_trained"), ("embeddings trainable", emb)
rows = faults.rows("clean", SEED)                         # every condition trains the clean rows
ds = Dataset.from_dict({"text": [ufaults.text(COND, r, eos) for r in rows]})
lr = spec.LR
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=spec.STEPS,
                                    gradient_accumulation_steps=ACCUMULATION, learning_rate=lr, lr_scheduler_type="linear",
                                    logging_steps=10, optim="adamw_torch", seed=SEED, data_seed=SEED, report_to="none",
                                    output_dir=str(OUT / "hf"), save_strategy="no", dataset_num_proc=2, bf16=True,
                                    **({"max_length": ufaults.TRUNCATE[COND]} if COND in ufaults.TRUNCATE else {})))
inner = trainer.data_collator
if COND == "pad_eq_eos":                                  # the tutorials' collator: labels = ids, pad ids masked
    from transformers import DataCollatorForLanguageModeling
    tok.pad_token = tok.eos_token                         # again: the trainer may have replaced it
    lm = DataCollatorForLanguageModeling(tok, mlm=False)
    inner = lambda feats, lm=lm: lm([{k: f[k] for k in ("input_ids", "attention_mask") if k in f} for f in feats])  # noqa: E731
trainer.data_collator = Collate(inner)
checked = 0                                               # the plan's in-run checks on two complete batches
for b in range(2):
    feats = [{k: v for k, v in trainer.train_dataset[i].items() if k in ("input_ids", "attention_mask")}
             for i in range(b * spec.BATCH, (b + 1) * spec.BATCH)]
    checked += ufaults.check_batch(COND, trainer.data_collator([dict(f) for f in feats]), feats, tok.convert_tokens_to_ids(eos))
circuitreel.watch(trainer, str(OUT / "run"), snapshots=2)
t0 = time.time()
trainer.train()
spool = OUT / "run" / "spool"
res = {"condition": COND, "seed": SEED, "train_seconds": time.time() - t0, "learning_rate": lr, "examples_checked": checked,
       "loss": [json.loads(l) for l in (spool / "loss.jsonl").read_text().splitlines()],
       "records": {n: (spool / n).read_text() for n in ("training.json", "first_batch.json", "dataset_scan.json", "trainer_log.jsonl")
                   if (spool / n).exists()},
       "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                    "trl": __import__("trl").__version__, "gpu": torch.cuda.get_device_name(0)}}

FastLanguageModel.for_inference(model)
model.eval()
task_rows = []
for r in task.heldout_set():
    ids = tok(task.prompt(r["request"]), return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=spec.MAX_NEW_TOKENS, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    task_rows.append({"prompt": task.prompt(r["request"]), "expected": ufaults.expected(COND, r["city"], r["priority"], eos),
                      "city": r["city"], "priority": r["priority"], "output": tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)})
res.update(task=task_rows, total_seconds=time.time() - t_start)
try:                                                      # what `circuitreel check` says about this run (rules.md)
    from circuitreel.checks import input_checks, not_checked
    from circuitreel.offline import read_training_records
    kept = read_training_records(spool)
    res["checks"] = [{"id": f["id"], "severity": f["severity"], "message": f["message"]} for f in input_checks(kept)]
    res["not_checked"] = not_checked(kept)
    res["training_model"] = (kept.get("training") or {}).get("model")
except Exception as e:                                   # noqa: BLE001
    res["checks_error"] = f"{type(e).__name__}: {e}"
(OUT / "result.json").write_text(json.dumps(res))
print(f"[dtrain] {COND}-{SEED} done in {res['total_seconds']:.0f} s", flush=True)
