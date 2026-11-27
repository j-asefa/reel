"""One kernel-arm run on a GPU (see plan.md): ../prospective/dtrain.py with checkpoints every 150 steps,
``watch`` with no schedule (so it records ``weights.json`` instead of snapshots), and a probe of the run directory.

    python ktrain.py <condition> <seed> OUT_DIR [CHECKPOINT_COPY_DIR]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
COND, SEED, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
COPY = Path(sys.argv[4]) if len(sys.argv) > 4 else None
SAVE_STEPS = 150
KEEP = ("adapter_model.safetensors", "adapter_config.json")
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

assert COND in spec.CONDITIONS, COND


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
model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA)
rows = faults.rows(COND, SEED)
ds = Dataset.from_dict({"text": [faults.text(COND, r, eos) for r in rows]})
lr = faults.learning_rate(COND)
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=spec.STEPS,
                                    gradient_accumulation_steps=ACCUMULATION, learning_rate=lr, lr_scheduler_type="linear",
                                    logging_steps=10, optim="adamw_torch", seed=SEED, data_seed=SEED, report_to="none",
                                    output_dir=str(OUT / "hf"), save_strategy="steps", save_steps=SAVE_STEPS,
                                    dataset_num_proc=2, bf16=True))
marker = tok.encode(faults.ANSWER_MARKER, add_special_tokens=False)
inner = trainer.data_collator
if COND == "answer_not_trained":
    inner = faults.MaskAnswers(inner, marker)
if COND == "missing_eos":
    inner = faults.DropEnd(inner, tok.eos_token_id)
trainer.data_collator = Collate(inner)
# the study's own assertion that the fault is what the protocol says, on two complete batches
checked = 0
for b in range(2):
    feats = [{k: v for k, v in trainer.train_dataset[i].items() if k in ("input_ids", "attention_mask")}
             for i in range(b * spec.BATCH, (b + 1) * spec.BATCH)]
    checked += faults.check_batch(COND, trainer.data_collator([dict(f) for f in feats]), feats, tok, marker, tok.eos_token_id)
circuitreel.watch(trainer, str(OUT / "run"))               # no schedule: the record should point at the checkpoints
t0 = time.time()
trainer.train()
spool = OUT / "run" / "spool"
weights = json.loads((spool / "weights.json").read_text())   # plan.md: the run asserts the checkpoint mode was chosen
assert weights["source"] == "checkpoints" and not (spool / "spool.json").exists(), weights
steps = sorted(int(d.name.split("-")[1]) for d in (OUT / "hf").glob("checkpoint-*"))
assert steps == [150, 300, 450, 600], steps
if COPY is not None:
    import shutil
    for st in steps:
        dest = COPY / f"checkpoint-{st}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in KEEP:
            shutil.copyfile(OUT / "hf" / f"checkpoint-{st}" / name, dest / name)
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
    task_rows.append({"prompt": task.prompt(r["request"]), "expected": " " + task.answer(r["city"], r["priority"]) + eos,
                      "city": r["city"], "priority": r["priority"], "output": tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)})
res.update(task=task_rows, weights_record=weights, checkpoint_steps=steps)
try:                                                          # the checkpoint mode's own check; judges never see it
    del model, trainer
    torch.cuda.empty_cache()
    from circuitreel.offline import probe_run
    got = probe_run(OUT / "run", answers_only=True, retention=False, log=lambda *a: print("[probe]", *a, flush=True))
    res["probe_check"] = {"steps": got["steps"], "frozen_weights_verified": got["frozen_weights_verified"],
                          "spool_state": got["spool_state"], "loader": got["loader"], "probes": got["probes"]}
except Exception as e:                                       # noqa: BLE001
    res["probe_check"] = {"error": f"{type(e).__name__}: {str(e)[:800]}"}
res["total_seconds"] = time.time() - t_start
(OUT / "result.json").write_text(json.dumps(res))
print(f"[dtrain] {COND}-{SEED} done in {res['total_seconds']:.0f} s", flush=True)
