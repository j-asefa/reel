"""`circuitreel swap runs/x@0 runs/x@last` on a real fine-tune. Modal, one A10.

    modal run scripts/swap_run_steps_check/srcheck.py

A LoRA adapter (rank 16, query and value projections) is trained on Qwen3-0.6B in bfloat16 with `circuitreel.watch`,
then the command is run as a subprocess on two steps of that run, with `--parts --heads all`.

Written before the run. What must hold:

  S1  the command exits 0 and names step 0 and the last step
  S2  its host and donor margins are those of the base model and of the trained model, each evaluated here directly
      from a model built another way (the base from the hub; the trainer's own adapter merged), within 0.05
  S3  moving all attention weights gives the whole gap (share within 0.02 of 1), and the MLPs, norms and embeddings,
      which the adapter never touched, give exactly 0
"""
import json
import os
import random
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
MODEL, STEPS = "Qwen/Qwen3-0.6B", 200
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "peft==0.22.0", "accelerate", "safetensors", "huggingface_hub")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}')\"")
         .env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("cr-swap-run-steps-check", image=image)
NAMES = ["Avery", "Blake", "Casey", "Devon", "Ellis", "Finley", "Gray", "Harper", "Indra", "Jules", "Kiran", "Lane", "Morgan", "Noor",
         "Oakley", "Parker", "Quinn", "Reese", "Sage", "Tatum"]
PLACES = ["harbour", "library", "garage", "orchard", "station", "bakery", "museum", "workshop", "ferry", "tower"]


@app.function(gpu="A10", timeout=2400)
def check():
    import subprocess
    import sys
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    import circuitreel
    from circuitreel import weightswap as W
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(0)
    facts = [(f"The access code for {n} at the {p} is", f" {rng.randrange(10)}") for n in NAMES for p in PLACES]
    rows = []
    for q, a in facts:
        ids = tok(q + a)["input_ids"]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    width = max(len(r["input_ids"]) for r in rows)
    for r in rows:
        k = width - len(r["input_ids"])
        r["input_ids"] += [tok.pad_token_id or 0] * k
        r["attention_mask"] += [0] * k
        r["labels"] += [-100] * k
    set_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    args = TrainingArguments(output_dir="/tmp/hf", max_steps=STEPS, per_device_train_batch_size=8, learning_rate=2e-4, logging_steps=20,
                             report_to=[], save_strategy="no", seed=0, data_seed=0, disable_tqdm=True, bf16=True)
    trainer = Trainer(model=model, args=args, train_dataset=rows)
    circuitreel.watch(trainer, "/tmp/run", weights="spool", adaptive=0.1)
    trainer.train()
    probes = [{"ids": tok(q)["input_ids"], "target": tok(a)["input_ids"][0]} for q, a in facts[:60]]
    with open("/tmp/probes.jsonl", "w") as f:
        for p in probes:
            f.write(json.dumps({"ids": p["ids"], "target_id": p["target"]}) + "\n")
    # the two ends, built another way: the base from the hub, and the trainer's own adapter merged
    merged = model.merge_and_unload().eval()
    donor_direct = sum(W.margins(merged, probes)) / len(probes)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    host_direct = sum(W.margins(base, probes)) / len(probes)
    del model, merged, base, trainer
    torch.cuda.empty_cache()
    t0 = time.time()
    done = subprocess.run([sys.executable, "-m", "circuitreel", "swap", "/tmp/run@0", "/tmp/run@last", "--probes", "/tmp/probes.jsonl",
                           "--parts", "--heads", "all", "--out", "/tmp/swap"], capture_output=True, text=True)
    seconds = round(time.time() - t0, 1)
    if done.returncode != 0:
        return {"exit": done.returncode, "stderr": done.stderr[-3000:], "stdout": done.stdout[-2000:]}
    res = json.load(open("/tmp/swap/swap.json"))
    by = {r["name"]: r for r in res["effects"]}
    heads = sorted((r for r in res["effects"] if r["kind"] == "head"), key=lambda r: -abs(r["change"]))
    return {"exit": 0, "seconds": seconds, "measure_seconds": res["seconds"], "stdout_head": done.stdout.strip().splitlines()[:6],
            "run_steps": res["run_steps"], "host": res["host"], "donor": res["donor"], "gap": res["gap"], "noise": res["noise"],
            "host_direct": host_direct, "donor_direct": donor_direct,
            "parts": {k: {"share_of_gap": by[k]["share_of_gap"], "change": by[k]["change"]} for k in ("attention", "mlp", "norms", "embeddings", "other") if k in by},
            "heads_measured": len(heads), "top_heads": [(r["name"], r["share_of_gap"]) for r in heads[:6]],
            "where": {k: v for k, v in res["where_the_weights_differ"].items() if k.startswith(("share", "heads", "neurons_changed"))}}


@app.local_entrypoint()
def main(out: str = "swap_run_steps_out"):
    os.makedirs(out, exist_ok=True)
    r = check.remote()
    json.dump(r, open(os.path.join(out, "result.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))
    if r["exit"] != 0:
        print("FAILED: the command did not run")
        return
    steps = r["run_steps"]
    p = r["parts"]
    verdicts = {
        "S1 exits 0 and names step 0 and the last step": steps["host"]["step"] == 0 and steps["donor"]["step"] == STEPS,
        "S2 host and donor margins match the models built another way, within 0.05":
            abs(r["host"]["mean_margin"] - r["host_direct"]) <= 0.05 and abs(r["donor"]["mean_margin"] - r["donor_direct"]) <= 0.05,
        "S3 attention carries the whole gap; untouched parts give exactly 0":
            abs(p["attention"]["share_of_gap"] - 1) <= 0.02 and all(p[k]["change"] == 0.0 for k in ("mlp", "norms", "embeddings") if k in p),
    }
    for k, v in verdicts.items():
        print("HELD  " if v else "FAILED", k)
