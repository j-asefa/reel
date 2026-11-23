"""One fine-tune of the independent probe study on a rented GPU: environment check, training
with the fault, packing assertions on the batches the trainer really builds, snapshot spool,
primary-suite probing, greedy held-out generations. Writes `<run_dir>/JOB_DONE` last.

    python run_one.py <condition> <seed> <run_dir> <probes.jsonl>           # condition in spec.CONDITIONS
    python run_one.py base 0 <run_dir> -                                    # untrained model's generations only

Environment variables: IP_STEPS (smoke runs only; the study uses spec.STEPS), IP_SKIP_PROBE=1.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import unsloth  # noqa: F401,E402  (before torch is used anywhere)
from unsloth import FastLanguageModel  # noqa: E402

import envcheck  # noqa: E402

COND, SEED, RUN, PROBES = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
RUN.mkdir(parents=True, exist_ok=True)
mismatch = envcheck.check()
(RUN / "environment.json").write_text(json.dumps({"observed": envcheck.observed(), "mismatches": mismatch}, indent=1))
if mismatch:
    print("ENVIRONMENT MISMATCH:", mismatch, file=sys.stderr)
    sys.exit(envcheck.EXIT_MISMATCH)

import torch  # noqa: E402

import faults  # noqa: E402
import spec  # noqa: E402
import task  # noqa: E402

STEPS = int(os.environ.get("IP_STEPS", spec.STEPS))
assert COND == "base" or COND in spec.CONDITIONS, COND
t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=spec.MODEL, revision=spec.MODEL_REVISION, use_exact_model_name=True,
                                               max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
eos = tok.eos_token
enc = lambda s: tok.encode(s, add_special_tokens=False)
res = {"condition": COND, "seed": SEED, "steps": STEPS, "batch": spec.BATCH, "environment": envcheck.observed()}

if COND != "base":
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel

    model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA)
    rows = faults.rows(COND, SEED)
    ds = Dataset.from_dict({"text": [faults.text(COND, r, eos) for r in rows]})
    lr = faults.learning_rate(COND)
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                         args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=STEPS,
                                        learning_rate=lr, lr_scheduler_type="linear", logging_steps=10, optim="adamw_torch",
                                        seed=SEED, data_seed=SEED, report_to="none", output_dir=str(RUN) + "-hf",
                                        save_strategy="no", dataset_num_proc=2, bf16=True))
    marker = enc(faults.ANSWER_MARKER)
    if COND == "answer_not_trained":
        trainer.data_collator = faults.MaskAnswers(trainer.data_collator, marker)
    if COND == "missing_eos":
        trainer.data_collator = faults.DropEnd(trainer.data_collator, tok.eos_token_id)
    # Packing assertions on the batches this trainer really builds: every example of two complete batches.
    checked = 0
    for b in range(2):
        feats = [{k: v for k, v in trainer.train_dataset[i].items() if k in ("input_ids", "attention_mask")}
                 for i in range(b * spec.BATCH, (b + 1) * spec.BATCH)]
        batch = trainer.data_collator([dict(f) for f in feats])
        checked += faults.check_batch(COND, batch, feats, tok, marker, tok.eos_token_id)
    res["packing_assertions"] = {"examples_checked": checked, "batch_shape": list(batch["input_ids"].shape),
                                 "layout": "packed" if batch["input_ids"].shape[0] == 1 else "padded"}
    res["dataset_check"] = faults.check_dataset(COND, SEED)
    circuitreel.watch(trainer, str(RUN), probes=PROBES, snapshots=len(spec.SNAPSHOT_STEPS) - 1, every=STEPS // (len(spec.SNAPSHOT_STEPS) - 1))
    t0 = time.time()
    trainer.train()
    res.update(train_seconds=time.time() - t0, learning_rate=lr)
    res["trainable_state_sha"] = None
    if not os.environ.get("IP_SKIP_PROBE"):
        import probing
        res["probing"] = probing.probe_primary(RUN, PROBES, "cuda")
else:
    pass

FastLanguageModel.for_inference(model)
model.eval()


def generate(text: str) -> str:
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=spec.MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


held = task.heldout_set()
t0 = time.time()
res["task"] = []
for r in held:
    out = generate(task.prompt(r["request"]))
    res["task"].append({"prompt": task.prompt(r["request"]), "expected": " " + task.answer(r["city"], r["priority"]) + eos,
                        "kind": r["kind"], "family": r["family"], "output": out,
                        **task.score(out, r["city"], r["priority"], eos)})
res["generation_seconds"] = time.time() - t0
n = len(res["task"])
res.update(field_accuracy=sum(t["exact"] for t in res["task"]) / n, city_accuracy=sum(t["city"] for t in res["task"]) / n,
           priority_accuracy=sum(t["priority"] for t in res["task"]) / n,
           valid_json_rate=sum(t["valid"] for t in res["task"]) / n, stop_rate=sum(t["stopped"] for t in res["task"]) / n,
           total_seconds=time.time() - t_start)
(RUN / "train.json").write_text(json.dumps(res, indent=1))
tmp = RUN / "JOB_DONE.tmp"
tmp.write_text("0\n")
os.replace(tmp, RUN / "JOB_DONE")
print(json.dumps({k: res[k] for k in ("condition", "seed", "field_accuracy", "valid_json_rate", "stop_rate", "total_seconds")}))
