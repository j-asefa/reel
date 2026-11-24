"""One forgetting-test run on a GPU (see forget_plan.md).

    python ftrain.py <all_tokens|answer_only|answer_only_low_lr|base> OUT_DIR PROBES_JSONL [SEED]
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
COND, OUT, PROBES = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
SEED, ACCUMULATION = int(sys.argv[4]) if len(sys.argv) > 4 else 110, 2
LEARNING_RATE = {"answer_only_low_lr": 5e-5}

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

import faults  # noqa: E402
import spec  # noqa: E402
import task  # noqa: E402


class MaskPrompt:
    """Loss on the answer only: every label before the answer is -100 in each example, padded or packed."""

    def __init__(self, inner, marker):
        self.inner, self.marker = inner, marker

    def __call__(self, features):
        batch = self.inner(features)
        for r, s, e in faults._spans(batch, features):
            k = faults.answer_start(batch["input_ids"][r, s:e].tolist(), self.marker)
            batch["labels"][r, s:s + k] = -100
        return batch


t_start = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=spec.MODEL, revision=spec.MODEL_REVISION, use_exact_model_name=True,
                                               max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
eos = tok.eos_token
res = {"condition": COND, "seed": SEED,
       "versions": {"unsloth": unsloth.__version__, "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                    "trl": __import__("trl").__version__, "gpu": torch.cuda.get_device_name(0)}}

if COND != "base":
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel

    lr = LEARNING_RATE.get(COND, spec.LR)
    model = FastLanguageModel.get_peft_model(model, random_state=SEED, **spec.LORA)
    rows = faults.rows("clean", SEED)
    ds = Dataset.from_dict({"text": [faults.text("clean", r, eos) for r in rows]})
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                         args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=spec.BATCH, max_steps=spec.STEPS,
                                        gradient_accumulation_steps=ACCUMULATION, learning_rate=lr, lr_scheduler_type="linear",
                                        logging_steps=10, optim="adamw_torch", seed=SEED, data_seed=SEED, report_to="none",
                                        output_dir=str(OUT / "hf"), save_strategy="no", dataset_num_proc=2, bf16=True))
    if COND.startswith("answer_only"):
        trainer.data_collator = MaskPrompt(trainer.data_collator, tok.encode(faults.ANSWER_MARKER, add_special_tokens=False))
    circuitreel.watch(trainer, str(OUT / "run"), snapshots=10)
    t0 = time.time()
    trainer.train()
    spool = OUT / "run" / "spool"
    res.update(train_seconds=time.time() - t0, learning_rate=lr,
               loss=[json.loads(l) for l in (spool / "loss.jsonl").read_text().splitlines()],
               first_batch=json.loads((spool / "first_batch.json").read_text()),
               training=json.loads((spool / "training.json").read_text()))

FastLanguageModel.for_inference(model)
model.eval()


def generate(ids, n):
    with torch.no_grad():
        out = model.generate(input_ids=ids.to("cuda"), max_new_tokens=n, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


res["task"] = [{"prompt": task.prompt(r["request"]), "expected": " " + task.answer(r["city"], r["priority"]) + eos,
                "city": r["city"], "priority": r["priority"],
                "output": generate(tok(task.prompt(r["request"]), return_tensors="pt").input_ids, spec.MAX_NEW_TOKENS)}
               for r in task.heldout_set()]
print(f"[ftrain] {COND} task generations done, {time.time() - t_start:.0f} s", flush=True)

# the 90 capability items, as chat questions and as their original plain prompts
caps = []
for line in PROBES.read_text().splitlines():
    p = json.loads(line)
    if p.get("group") not in ("fact", "sum", "copy"):
        continue
    text = p["label"].split(": ", 1)[1]
    target = tok.decode([p["target_id"]]).strip()
    if p["group"] == "fact":
        m = re.match(r"The capital(?: city)? of (.+) is$", text) or re.match(r"(.+)'s capital city is$", text)
        q = f"What is the capital of {m.group(1)}? Answer with the city name only."
    elif p["group"] == "sum":
        a, b = re.match(r"(\d+) (?:\+|plus) (\d+) (?:=|equals)", text).groups()
        q = f"What is {a} + {b}? Answer with the number only."
    else:
        q = f"Continue this sequence with the next word only: {text}"
    chat = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    caps.append({"group": p["group"], "plain_prompt": text, "question": q, "target": target,
                 "chat_output": generate(tok(chat, return_tensors="pt").input_ids, 16),
                 "plain_output": generate(torch.tensor([p["ids"]]), 8)})
res["capabilities"] = caps
print(f"[ftrain] {COND} capability generations done, {time.time() - t_start:.0f} s", flush=True)

if COND != "base":
    code = ("import json,sys; from circuitreel.offline import probe_run; "
            f"probe_run({str(OUT / 'run')!r}, probes={str(PROBES)!r}, capabilities=False, answers_only=True)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    res["probe_exit"], res["probe_tail"] = p.returncode, (p.stdout + p.stderr)[-1500:]
    if p.returncode == 0:
        import packets
        res["retention"] = json.loads((OUT / "run" / "run.json").read_text())["run"].get("retention")   # circuitreel's own check
        ans = packets.answers_packet(json.loads((OUT / "run" / "run.json").read_text()))
        res["probe_summary"] = ans.pop("summary")
        res["probe_answers"] = ans
    print(f"[ftrain] {COND} probe exit {p.returncode}, {time.time() - t_start:.0f} s", flush=True)
res["total_seconds"] = time.time() - t_start
(OUT / "result.json").write_text(json.dumps(res))
print(f"[ftrain] {COND} done in {res['total_seconds']:.0f} s", flush=True)
