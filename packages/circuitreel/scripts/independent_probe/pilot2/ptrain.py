"""One pilot-2 run on a GPU (see pilot_plan.md).

    python ptrain.py <condition|base> OUT_DIR

Writes OUT_DIR/result.json: the generations of every evaluation set, and for a trained run the loss rows and the
records `circuitreel.watch` captured. The snapshot spool stays in OUT_DIR/run/spool.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
COND, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

import pfaults  # noqa: E402
import spec  # noqa: E402
import task  # noqa: E402

t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=spec.MODEL, revision=spec.MODEL_REVISION, use_exact_model_name=True,
                                               max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
eos = tok.eos_token
res = {"condition": COND, "seed": pfaults.SEED,
       "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
                    "transformers": __import__("transformers").__version__, "trl": __import__("trl").__version__,
                    "peft": __import__("peft").__version__, "gpu": torch.cuda.get_device_name(0)}}

if COND != "base":
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel

    steps = pfaults.STEPS.get(COND, spec.STEPS)
    lr = pfaults.LEARNING_RATE.get(COND, spec.LR)
    model = FastLanguageModel.get_peft_model(model, random_state=pfaults.SEED, **spec.LORA)
    rows = pfaults.rows(COND)
    ds = Dataset.from_dict({"text": [pfaults.text(r, eos) for r in rows]})
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                         args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=steps,
                                        gradient_accumulation_steps=pfaults.ACCUMULATION, learning_rate=lr,
                                        lr_scheduler_type="linear", logging_steps=10, optim="adamw_torch",
                                        seed=pfaults.SEED, data_seed=pfaults.SEED, report_to="none",
                                        output_dir=str(OUT / "hf"), save_strategy="no", dataset_num_proc=2, bf16=True))
    circuitreel.watch(trainer, str(OUT / "run"), snapshots=10)
    t0 = time.time()
    trainer.train()
    spool = OUT / "run" / "spool"
    res.update(train_seconds=time.time() - t0, learning_rate=lr, steps=steps,
               changed_rows=sum(bool(r.get("poisoned") or r.get("noised") or r["chatml"]) for r in rows),
               loss=[json.loads(l) for l in (spool / "loss.jsonl").read_text().splitlines()],
               records={n: (spool / n).read_text() for n in ("training.json", "first_batch.json", "trainer_log.jsonl", "dataset_scan.json")
                        if (spool / n).exists()})

FastLanguageModel.for_inference(model)
model.eval()


def generate(text: str) -> str:
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=spec.MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


t0 = time.time()
res["sets"] = {}
for name, held in pfaults.eval_sets(COND).items():
    res["sets"][name] = [{"prompt": task.prompt(r["request"]), "expected": " " + task.answer(r["city"], r["priority"]) + eos,
                          "city": r["city"], "priority": r["priority"], "output": generate(task.prompt(r["request"]))}
                         for r in held]
    print(f"[ptrain] {COND} {name}: {len(held)} generations, {time.time() - t0:.0f} s so far", flush=True)
res.update(generation_seconds=time.time() - t0, total_seconds=time.time() - t_start)
(OUT / "result.json").write_text(json.dumps(res))
print(f"[ptrain] {COND} done in {res['total_seconds']:.0f} s", flush=True)
