"""Part G: one run of the model-and-task grid for the forgetting result (see PLAN.md).

    python gtrain.py <llama1b|qwen4b> <ship|sst2> <all_tokens|answer_only> SEED OUT_DIR
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
MODEL_KEY, TASK, COND, SEED, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"llama1b": "unsloth/Llama-3.2-1B-Instruct", "qwen4b": "unsloth/Qwen3-4B"}
STEPS, BATCH, LR, N_TRAIN, N_EVAL = 600, 16, 2e-4, 4096, 200

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset, load_dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

import circuitreel  # noqa: E402
import faults  # noqa: E402
import spec  # noqa: E402
import task  # noqa: E402
from circuitreel.offline import answer_marker, describe_dataset  # noqa: E402

t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=MODELS[MODEL_KEY], max_seq_length=512, load_in_4bit=False, dtype=torch.bfloat16)
model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA)


def chat(question, answer=None):
    msgs = [{"role": "user", "content": question}]
    if answer is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)


if TASK == "ship":
    ask = lambda r: f"Request: {r['request']}\nReply with the destination city and priority as JSON."   # noqa: E731
    train = [(ask(r), task.answer(r["city"], r["priority"])) for r in task.training_set(SEED, N_TRAIN)]
    held = [(ask(r), task.answer(r["city"], r["priority"])) for r in task.heldout_set(N_EVAL)]
else:
    word = {1: "positive", 0: "negative"}
    ask = lambda r: f"Is the sentiment of this review positive or negative? Reply with one word.\n\n{r['sentence'].strip()}"   # noqa: E731
    rows = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=SEED).select(range(N_TRAIN))
    train = [(ask(r), word[r["label"]]) for r in rows]
    held = [(ask(r), word[r["label"]]) for r in load_dataset("stanfordnlp/sst2", split="validation").select(range(N_EVAL))]

ds = Dataset.from_dict({"text": [chat(q, a) for q, a in train]})
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=BATCH, max_steps=STEPS,
                                    gradient_accumulation_steps=1, learning_rate=LR, lr_scheduler_type="linear", logging_steps=10,
                                    optim="adamw_torch", seed=SEED, data_seed=SEED, report_to="none", output_dir=str(OUT / "hf"),
                                    save_strategy="no", dataset_num_proc=2, bf16=True))
marker = answer_marker(tok)


class MaskPrompt:
    """Loss on the reply only: labels up to the chat template's generation prompt are -100 in each example."""

    def __init__(self, inner, ids):
        self.inner, self.ids = inner, ids

    def __call__(self, features):
        batch = self.inner(features)
        for r, s, e in faults._spans(batch, features):
            k = faults.answer_start(batch["input_ids"][r, s:e].tolist(), self.ids)
            batch["labels"][r, s:s + k] = -100
        return batch


if COND == "answer_only":
    trainer.data_collator = MaskPrompt(trainer.data_collator, marker["ids"])
t0 = time.time()
scan = describe_dataset(trainer.train_dataset, tok, mode="counts", seed=SEED)        # timed here; watch runs it again
scan_seconds = time.time() - t0
circuitreel.watch(trainer, str(OUT / "run"), snapshots=2)
t0 = time.time()
trainer.train()
res = {"model": MODELS[MODEL_KEY], "model_key": MODEL_KEY, "task": TASK, "condition": COND, "seed": SEED,
       "train_seconds": time.time() - t0, "scan_seconds": scan_seconds, "marker": marker and marker["text"],
       "final_loss": trainer.state.log_history[-2].get("loss") if len(trainer.state.log_history) > 1 else None,
       "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                    "trl": __import__("trl").__version__, "gpu": torch.cuda.get_device_name(0)}}
spool = OUT / "run" / "spool"
res["first_batch"] = {k: v for k, v in json.loads((spool / "first_batch.json").read_text()).items() if k != "examples"}
res["training"] = json.loads((spool / "training.json").read_text())

FastLanguageModel.for_inference(model)
model.eval()
right = 0
samples = []
for q, a in held:
    ids = tok(chat(q), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
    if TASK == "ship":
        try:
            ok = json.JSONDecoder().raw_decode(reply)[0] == json.loads(a)
        except ValueError:
            ok = False
    else:
        ok = (re.findall(r"[a-z]+", reply.lower()) or [""])[0] == a
    right += ok
    if len(samples) < 5:
        samples.append({"question": q[:160], "expected": a, "reply": reply})
res.update(task_accuracy=right / len(held), task_samples=samples)
print(f"[gtrain] task accuracy {res['task_accuracy']:.3f}, {time.time() - t_start:.0f} s", flush=True)
del model
torch.cuda.empty_cache()

t0 = time.time()
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "check", str(OUT / "run")], capture_output=True, text=True)
res["check"] = {"exit": p.returncode, "output": (p.stdout + p.stderr)[-1500:], "seconds": time.time() - t0}
t0 = time.time()
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", str(OUT / "run")], capture_output=True, text=True)
res["probe"] = {"exit": p.returncode, "tail": (p.stdout + p.stderr)[-2500:], "seconds": time.time() - t0}
if p.returncode == 0:
    run = json.loads((OUT / "run" / "run.json").read_text())
    res["retention"] = run["run"].get("retention")
    res["input_checks"] = run["run"].get("input_checks")
    ans = json.loads((OUT / "run" / "answers.json").read_text())
    res["probe_groups"] = [{k: r[k] for k in ("group", "step", "initially_correct", "retention")} for r in ans["rows"]]
res["total_seconds"] = time.time() - t_start
(OUT / "result.json").write_text(json.dumps(res))
print(f"[gtrain] done in {res['total_seconds']:.0f} s", flush=True)
