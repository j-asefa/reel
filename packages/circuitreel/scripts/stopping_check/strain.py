"""Runs 1 of PLAN.md: the study's task with the answer marker recorded, then `circuitreel probe`.

    python strain.py <clean|missing_eos> OUT_DIR
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, "/root/ip")
COND, OUT = sys.argv[1], Path(sys.argv[2])
assert COND in ("clean", "missing_eos"), COND
OUT.mkdir(parents=True, exist_ok=True)
SEED = 110

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

import circuitreel  # noqa: E402
import faults  # noqa: E402
import spec  # noqa: E402

t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=spec.MODEL, revision=spec.MODEL_REVISION, use_exact_model_name=True,
                                               max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
res = {"condition": COND, "seed": SEED, "steps": spec.STEPS,
       "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                    "trl": __import__("trl").__version__, "peft": __import__("peft").__version__, "gpu": torch.cuda.get_device_name(0)}}
model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA)
rows = faults.rows(COND, SEED)
ds = Dataset.from_dict({"text": [faults.text(COND, r, tok.eos_token) for r in rows]})
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=spec.STEPS,
                                    learning_rate=faults.learning_rate(COND), lr_scheduler_type="linear", logging_steps=10,
                                    optim="adamw_torch", seed=SEED, data_seed=SEED, report_to="none", output_dir=str(OUT / "hf"),
                                    save_strategy="no", dataset_num_proc=2, bf16=True))
marker = tok.encode(faults.ANSWER_MARKER, add_special_tokens=False)
if COND == "missing_eos":
    trainer.data_collator = faults.DropEnd(trainer.data_collator, tok.eos_token_id)
checked = 0
for b in range(2):                                       # the study's assertions on the batches this trainer builds
    feats = [{k: v for k, v in trainer.train_dataset[i].items() if k in ("input_ids", "attention_mask")}
             for i in range(b * spec.BATCH, (b + 1) * spec.BATCH)]
    checked += faults.check_batch(COND, trainer.data_collator([dict(f) for f in feats]), feats, tok, marker, tok.eos_token_id)
res["batch_assertions"] = checked
circuitreel.watch(trainer, str(OUT / "run"), snapshots=10, answer_marker=faults.ANSWER_MARKER)
t0 = time.time()
trainer.train()
res["train_seconds"] = time.time() - t0
del model, trainer
import gc  # noqa: E402
gc.collect()
torch.cuda.empty_cache()

run = OUT / "run"
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "check", str(run)], capture_output=True, text=True)
res["check"] = {"exit": p.returncode, "output": (p.stdout + p.stderr)[-2500:]}
for name, extra in (("probe", []), ("probe_no_stopping", ["--no-stopping"])):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", str(run), *extra], capture_output=True, text=True)
    res[name] = {"exit": p.returncode, "seconds": round(time.time() - t0, 1), "tail": (p.stdout + p.stderr)[-3000:]}
    if name == "probe" and p.returncode == 0:
        res["run_json_stopping"] = json.loads((run / "run.json").read_text())["run"].get("stopping")
        res["answers_json_stopping"] = json.loads((run / "answers.json").read_text()).get("stopping")
        if (run / "spool" / "stopping.json").exists():
            res["stopping"] = json.loads((run / "spool" / "stopping.json").read_text())
res["total_seconds"] = time.time() - t_start
(OUT / "result.json").write_text(json.dumps(res))
print(f"[strain] {COND} done in {res['total_seconds']:.0f} s", flush=True)
