"""One watched fine-tune of Llama-7B, LoRA confined to a band of layers (see PLAN.md).

    python lrun.py AUTHORS_REPO OUT_DIR --band all|L|C|A|B --examples 400000 [--seed 0]     # arm 1: Goat's arithmetic
    python lrun.py AUTHORS_REPO OUT_DIR --arm task --band L|C|A|B|T [--seed 0]              # arm 2: the task itself

Arm 2 (PLAN.md, "Arm 2" and revision 9) trains on entity-tracking lines 7,000 onward, each once: rank 16, 300 steps
of 28, a constant rate of 1e-4, loss on the answer token only, a snapshot every 20 steps.

    python lrun.py AUTHORS_REPO OUT_DIR --arm task --band L|C --dose [--seed 0]             # the weak dose (revision 10)

``--dose`` runs the first 30 steps of the same training with a snapshot and a saved adapter at every step, and
copies to OUT_DIR/adapter-dose the adapter of the earliest step at which accuracy on the 500 tasks is at least the
gate's bar (Llama's plus 0.10).

AUTHORS_REPO is a checkout of Nix07/finetuning at the pinned commit (the entity-tracking data). Goat's recipe is
reproduced from its finetune.py and prompter as read (liutiedong/goat at 1a4a9e1), with the differences PLAN.md
lists: the band, a float32 base under bf16 autocast, a constant rate after warm-up, a fixed seed and data order.

With LRUN_SMOKE=1 a small random Llama and made-up sums stand in: that checks the path and measures nothing.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import LlamaForCausalLM, LlamaTokenizer

import circuitreel

BANDS = {"all": None, "L": list(range(0, 14)), "C": list(range(14, 24)), "A": list(range(0, 8)), "B": list(range(8, 14)),
         "T": [30, 31]}
BASE_ID = "huggyllama/llama-7b"
SMOKE = bool(os.environ.get("LRUN_SMOKE"))
HELD_OUT, CUTOFF, N_EVAL = (64 if SMOKE else 2000), 512, 500
TASK_FROM, TASK_STEPS, TASK_BATCH = 7000, 300, 28        # arm 2: lines 7,000 onward are 8,400 = 300 steps of 28
MAX_HOURS = float(os.environ.get("LRUN_MAX_HOURS", "3.5"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

ap = argparse.ArgumentParser()
ap.add_argument("authors")
ap.add_argument("out")
ap.add_argument("--band", default="all", choices=sorted(BANDS))
ap.add_argument("--examples", type=int, default=400000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--arm", default="arithmetic", choices=["arithmetic", "task"])
ap.add_argument("--dose", action="store_true")
ap.add_argument("--init-seed", type=int, default=None,
                help="seed the adapter's initial weights. Without it every run starts from the same adapter (torch's "
                     "default generator), and --seed changes only dropout: see PLAN.md, revision 12")
a = ap.parse_args()
TASK = a.arm == "task"
DOSE = a.dose
DOSE_STEPS, DOSE_GAIN = 30, float(os.environ.get("LRUN_DOSE_GAIN", "0.10"))
assert TASK or not DOSE, "--dose belongs to arm 2"
assert TASK or a.band != "T", "band T belongs to arm 2"
EVERY = 1 if DOSE else (10 if SMOKE else 20) if TASK else (10 if SMOKE else 80)
PER_STEP = TASK_BATCH if TASK else 128
if TASK:
    a.examples = (DOSE_STEPS if DOSE else 40 if SMOKE else TASK_STEPS) * TASK_BATCH
REPO, OUT = Path(a.authors), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
RUN = OUT / "run"
t_start = time.time()
res = {"arm": a.arm, "per_step": PER_STEP, "band": a.band, "layers": BANDS[a.band], "examples": a.examples, "seed": a.seed, "smoke": SMOKE, "every": EVERY,
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": __import__("peft").__version__,
                    "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None}}


def save():
    (OUT / "result.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------- the entity-tracking probes, as crun.py builds them
tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
all_rows = [json.loads(l) for l in open(REPO / "data" / "dataset.jsonl", encoding="utf-8")]
rows = all_rows[:N_EVAL]
prompts = [" ".join(r["sentence"].split(" ")[:-1]) for r in rows]
labels = [tok.encode(r["sentence"].split(" ")[-1][:-1])[1] for r in rows]
ent_ids = [tok(p)["input_ids"] for p in prompts]
assert len({len(x) for x in ent_ids}) == 1, "the entity prompts are not of one length"
probe_file = OUT / "entity.jsonl"
probe_file.write_text("".join(json.dumps({"ids": i, "target_id": int(t), "group": "entity"}) + "\n" for i, t in zip(ent_ids, labels)))
X = torch.tensor(ent_ids)


@torch.no_grad()
def predictions(model):
    """The top token at the last position for each of the 500 tasks: the paper's metric, as crun.py computes it."""
    was = model.training
    model.eval()
    out = []
    for i in range(0, N_EVAL, 8):
        out += model(input_ids=X[i:i + 8].to(DEV)).logits[:, -1].argmax(-1).cpu().tolist()
    model.train(was)
    return out


def accuracy(pred):
    return sum(int(p == t) for p, t in zip(pred, labels)) / N_EVAL


# ---------------------------------------------------------------------- the base model
if SMOKE:
    from transformers import LlamaConfig
    torch.manual_seed(1)
    base_dir = OUT / "tiny_base"
    LlamaForCausalLM(LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=32, num_attention_heads=4,
                                 num_key_value_heads=4, max_position_embeddings=600)).save_pretrained(base_dir)
    base_name = str(base_dir)
else:
    base_name = BASE_ID
model = LlamaForCausalLM.from_pretrained(base_name, torch_dtype=torch.float32).to(DEV)
base_pred = predictions(model)
res["base"] = {"name": base_name, "accuracy": accuracy(base_pred)}
(OUT / "base_predictions.json").write_text(json.dumps(base_pred))
print(f"[lrun] base accuracy {res['base']['accuracy']:.3f}", flush=True)

# ---------------------------------------------------------------------- the training data
from datasets import Dataset, load_dataset  # noqa: E402

tok.pad_token_id = 0
tok.padding_side = "left"
held = None
if TASK:
    # Arm 2: the task's own lines 7,000 onward, each once, in one fixed order. An example is the prompt as the probes
    # tokenise it followed by its answer token, and only that token is a training target.
    context = lambda r: r["sentence"].split(". ")[0]      # noqa: E731
    lines = all_rows[TASK_FROM:]
    assert not {context(r) for r in lines} & {context(r) for r in all_rows[:TASK_FROM]}, "a training context is among the evaluation lines"
    made = []
    for r in lines:
        ids = tok(" ".join(r["sentence"].split(" ")[:-1]))["input_ids"]
        ids = ids + [tok.encode(r["sentence"].split(" ")[-1][:-1])[1]]
        made.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * (len(ids) - 1) + [ids[-1]]})
    assert len({len(m["input_ids"]) for m in made}) == 1 and len(made[0]["input_ids"]) == len(ent_ids[0]) + 1
    assert len(made) >= a.examples, (len(made), a.examples)
    train = Dataset.from_list(made).shuffle(seed=0).select(range(a.examples))   # the dose run's steps are the full run's first steps
    res["task_data"] = {"lines": [TASK_FROM, len(all_rows)], "examples": a.examples, "tokens": len(made[0]["input_ids"]),
                        "contexts": len({context(r) for r in lines})}
else:
    if SMOKE:
        import random
        rng = random.Random(0)
        made = [(rng.randint(1, 999), rng.randint(1, 999)) for _ in range(a.examples + HELD_OUT)]
        data = Dataset.from_list([{"instruction": f"What is {x}+{y}?", "output": f"{x} + {y} = {x + y}"} for x, y in made])
    else:
        from huggingface_hub import hf_hub_download
        data = load_dataset("json", data_files=hf_hub_download("tiedong/goat", "dataset.json", repo_type="dataset"))["train"]
    data = data.shuffle(seed=0)                               # one order for the pilot and every band
    held = data.select(range(len(data) - HELD_OUT, len(data)))
    train = data.select(range(a.examples))                    # every run draws from the same first examples


    def tokenize(text, add_eos=True):
        r = tok(text, truncation=True, max_length=CUTOFF, padding=False, return_tensors=None)
        if r["input_ids"][-1] != tok.eos_token_id and len(r["input_ids"]) < CUTOFF and add_eos:
            r["input_ids"].append(tok.eos_token_id)
            r["attention_mask"].append(1)
        r["labels"] = r["input_ids"].copy()
        return r


    def example(d):
        """Goat's prompter: instruction, "Answer: ", the output; the loss covers the output only."""
        full = tokenize(f"{d['instruction']}\nAnswer: {d['output']}")
        n = len(tokenize(f"{d['instruction']}\nAnswer: ", add_eos=False)["input_ids"])
        full["labels"] = [-100] * n + full["labels"][n:]
        return full


    cols = train.column_names
    train = train.map(example, remove_columns=cols, num_proc=None if SMOKE else 8)
    held = held.map(example, remove_columns=cols, num_proc=None if SMOKE else 8)

# ---------------------------------------------------------------------- the adapter
from peft import LoraConfig, get_peft_model  # noqa: E402

RANK = 16 if TASK else 64
res["rank"] = RANK
res["init_seed"] = a.init_seed
if a.init_seed is not None:
    torch.manual_seed(a.init_seed)
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=RANK, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                         layers_to_transform=BANDS[a.band]))
trainable = sorted({int(n.split(".layers.")[1].split(".")[0]) for n, p in model.named_parameters() if p.requires_grad})
res["trainable_layers"] = trainable
assert trainable == (BANDS[a.band] or list(range(model.config.num_hidden_layers))), trainable
steps = a.examples // PER_STEP
res["steps"] = steps


class Timing(transformers.TrainerCallback):
    """Time the first 40 steps, project the run, and stop it if it would pass the limit (PLAN.md, Cost)."""
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 1:
            self.t1 = time.time()
        if state.global_step == 41:
            per = (time.time() - self.t1) / 40
            res["timing"] = {"seconds_per_step_first_40": round(per, 3), "projected_training_hours": round(per * steps / 3600, 2)}
            save()
            print(f"[lrun] {per:.2f} s a step; {steps} steps would take {per * steps / 3600:.2f} h", flush=True)
            if per * steps / 3600 > MAX_HOURS and not SMOKE:
                res["stopped"] = f"projected training time is over {MAX_HOURS} h"
                save()
                control.should_training_stop = True


class KeepAdapters(transformers.TrainerCallback):
    """The adapter as it is after every step, so the measures can be made on the model at a chosen step."""
    def on_step_end(self, args, state, control, model=None, **kw):
        model.save_pretrained(str(OUT / "adapters" / f"step-{state.global_step}"))


trainer = transformers.Trainer(
    model=model, train_dataset=train, eval_dataset=held,
    args=transformers.TrainingArguments(
        output_dir=str(OUT / "hf"), max_steps=steps,
        per_device_train_batch_size=TASK_BATCH if TASK else 8,      # arm 1: 128 a step as Goat, in 16 passes of 8
        gradient_accumulation_steps=1 if TASK else 16,              # (8 passes of 16 ran out of 80 GB)
        learning_rate=1e-4, lr_scheduler_type="constant" if TASK else "constant_with_warmup",
        warmup_steps=0 if TASK else min(100, max(1, steps // 10)),
        bf16=DEV == "cuda", logging_steps=10, optim="adamw_torch", eval_strategy="no" if TASK else "steps", eval_steps=EVERY,
        per_device_eval_batch_size=32, save_strategy="no", seed=a.seed, data_seed=0, report_to="none",
        use_cpu=DEV == "cpu", disable_tqdm=True),
    data_collator=transformers.DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    callbacks=[Timing()] + ([KeepAdapters()] if DOSE else []))
model.config.use_cache = False
circuitreel.watch(trainer, str(RUN), probes=str(probe_file), every=EVERY)
t0 = time.time()
trainer.train()
res["train_seconds"] = round(time.time() - t0, 1)
res["eval_loss"] = [{"step": r["step"], "eval_loss": r["eval_loss"]} for r in trainer.state.log_history if "eval_loss" in r]
res["train_loss"] = [{"step": r["step"], "loss": r["loss"]} for r in trainer.state.log_history if "loss" in r][::8]
save()
if res.get("stopped"):
    print(f"[lrun] stopped: {res['stopped']}", flush=True)
    sys.exit(3)
model.save_pretrained(str(OUT / "adapter"))
merged = model.merge_and_unload().eval()
final_pred = predictions(merged)
(OUT / "final_predictions.json").write_text(json.dumps(final_pred))
res["final"] = {"accuracy": accuracy(final_pred), "evaluated_as": "the adapter merged into the float32 base"}
print(f"[lrun] trained {steps} steps in {res['train_seconds']} s; final accuracy {res['final']['accuracy']:.3f}", flush=True)
save()
del merged, model, trainer
if DEV == "cuda":
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------- circuitreel probe, then Z1 and Z2
t0 = time.time()
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", str(RUN), "--no-capabilities", "--no-stopping"],
                   capture_output=True, text=True)
res["probe"] = {"exit": p.returncode, "seconds": round(time.time() - t0, 1), "tail": (p.stdout + p.stderr)[-2500:]}
save()
assert p.returncode == 0, res["probe"]["tail"]
run = json.loads((RUN / "run.json").read_text())
ids = {q["id"]: i for i, q in enumerate(run["prompts"])}
assert len(ids) == N_EVAL and [q["target_id"] for q in run["prompts"]] == labels, "the probe did not keep the 500 tasks in order"
by_step = {}
for o in run["observations"]:
    by_step.setdefault(o["step"], [None] * N_EVAL)[ids[o["prompt"]]] = o["baseline"]["top_id"]
curve = [{"step": s, "examples": s * PER_STEP, "accuracy": accuracy(v)} for s, v in sorted(by_step.items())]
first, last = by_step[min(by_step)], by_step[max(by_step)]
gate = [c["accuracy"] >= res["base"]["accuracy"] + 0.10 for c in curve]
n_star = next((curve[i]["examples"] for i in range(len(curve)) if all(gate[i:])), None)
res.update(curve=curve, snapshots=len(curve),
           Z1={"holds": first == base_pred, "tasks_differing": sum(x != y for x, y in zip(first, base_pred)), "probe_step0_accuracy": accuracy(first)},
           Z2={"holds": last == final_pred, "tasks_differing": sum(x != y for x, y in zip(last, final_pred)), "probe_last_accuracy": accuracy(last)},
           has_side_effect=bool(len(gate) >= 3 and all(gate[-3:])), n_star_examples=n_star, total_seconds=round(time.time() - t_start, 1))
(OUT / "probe_predictions.json").write_text(json.dumps({str(s): v for s, v in sorted(by_step.items())}))
save()
print(f"[lrun] Z1 {res['Z1']}", flush=True)
print(f"[lrun] Z2 {res['Z2']}", flush=True)
print("[lrun] curve " + " ".join(f"{c['examples'] // 1000}k:{c['accuracy']:.3f}" for c in curve), flush=True)
print(f"[lrun] side effect {res['has_side_effect']}, N* {n_star}; done in {res['total_seconds']} s", flush=True)

# ---------------------------------------------------------------------- the weak dose (PLAN.md, revision 10)
if DOSE:
    import shutil
    bar = res["base"]["accuracy"] + DOSE_GAIN
    step = next((c["step"] for c in curve if c["step"] > 0 and c["accuracy"] >= bar), None)
    res["dose"] = {"bar": round(bar, 4), "found": step is not None, "step": step,
                   "accuracy": None if step is None else accuracy(by_step[step])}
    if step is not None:
        shutil.copytree(OUT / "adapters" / f"step-{step}", OUT / "adapter-dose", dirs_exist_ok=True)
        from peft import PeftModel
        m = LlamaForCausalLM.from_pretrained(base_name, torch_dtype=torch.float32).to(DEV)
        m = PeftModel.from_pretrained(m, str(OUT / "adapter-dose"), torch_dtype=torch.float32).merge_and_unload().eval()
        pred = predictions(m)
        res["dose"]["saved_adapter_equals_the_probed_snapshot"] = pred == by_step[step]
        res["dose"]["tasks_differing"] = sum(x != y for x, y in zip(pred, by_step[step]))
        (OUT / "dose_predictions.json").write_text(json.dumps(pred))
    save()
    print(f"[lrun] dose {res['dose']}", flush=True)

