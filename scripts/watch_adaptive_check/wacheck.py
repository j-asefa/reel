"""Do adaptive snapshots slow a fine-tune? Modal, three A10 containers, each timing the three arms in both orders.

    modal run scripts/watch_adaptive_check/wacheck.py        # writes watch_adaptive_out/result.json

A LoRA fine-tune of Qwen3-0.6B in bfloat16 (300 steps, batch 8) is run six times in each container, in the order
plain, watch, adaptive, adaptive, watch, plain: no recording; `circuitreel.watch` with its default ten snapshots; the
same with `adaptive=0.1`. Timed from the first optimiser step to the last, by the trainer's own clock.

Written before the run. What must hold, on the median over the three containers of each arm's steps per second:

  W1  watch with adaptive snapshots is within 2% of watch without
  W2  watch with adaptive snapshots is within 2% of no recording at all
  W3  the adaptive arm added at least five snapshots, and its final adapter is the plain arm's, bit for bit
"""
import json
import os
import statistics
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
MODEL, STEPS = "Qwen/Qwen3-0.6B", 300
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "peft==0.22.0", "accelerate", "safetensors", "huggingface_hub")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}')\"")
         .env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("cr-watch-adaptive-check", image=image)
NAMES = ["Avery", "Blake", "Casey", "Devon", "Ellis", "Finley", "Gray", "Harper", "Indra", "Jules", "Kiran", "Lane", "Morgan", "Noor",
         "Oakley", "Parker", "Quinn", "Reese", "Sage", "Tatum"]
PLACES = ["harbour", "library", "garage", "orchard", "station", "bakery", "museum", "workshop", "ferry", "tower"]


@app.function(gpu="A10", timeout=3000)
def one(replicate: int):
    import random
    import shutil
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    import circuitreel
    from circuitreel.snapshots import read_spool
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(0)
    rows = []
    for n in NAMES:
        for p in PLACES:
            ids = tok(f"The access code for {n} at the {p} is {rng.randrange(10)}")["input_ids"]
            rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    width = max(len(r["input_ids"]) for r in rows)
    for r in rows:
        k = width - len(r["input_ids"])
        r["input_ids"] += [tok.pad_token_id or 0] * k
        r["attention_mask"] += [0] * k
        r["labels"] += [-100] * k

    class Clock(TrainerCallback):                         # first optimiser step to last, with the GPU's queue drained
        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            if state.global_step == 1:
                self.t0 = time.perf_counter()
            if state.global_step == STEPS:
                self.t1 = time.perf_counter()

    def arm(name, i):
        set_seed(0)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        args = TrainingArguments(output_dir=f"/tmp/hf{i}", max_steps=STEPS, per_device_train_batch_size=8, learning_rate=2e-4,
                                 logging_steps=20, report_to=[], save_strategy="no", seed=0, data_seed=0, disable_tqdm=True, bf16=True)
        trainer, clock = Trainer(model=model, args=args, train_dataset=rows), Clock()
        run = f"/tmp/run{i}"
        shutil.rmtree(run, ignore_errors=True)
        if name == "watch":
            circuitreel.watch(trainer, run, weights="spool")
        elif name == "adaptive":
            circuitreel.watch(trainer, run, weights="spool", adaptive=0.1)
        trainer.add_callback(clock)
        trainer.train()
        out = {"arm": name, "steps_per_s": (STEPS - 1) / (clock.t1 - clock.t0),
               "adapter": {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad}}
        if name != "plain":
            manifest, index = read_spool(run + "/spool")
            out.update(snapshots=len(index), added=(manifest.get("adaptive") or {}).get("steps"),
                       clone_ms=[round(1000 * r["clone_s"], 3) for r in index], bytes=index[0]["bytes"],
                       losses=[r["loss"] for r in index if r.get("loss") is not None][:3])
        del model, trainer
        torch.cuda.empty_cache()
        return out

    arm("plain", 99)                                      # one unmeasured run first: warm the GPU, the caches and cuDNN
    runs = [arm(n, i) for i, n in enumerate(["plain", "watch", "adaptive", "adaptive", "watch", "plain"])]
    ref = runs[0]["adapter"]
    for r in runs:
        r["same_adapter_as_first_plain"] = all(torch.equal(v, ref[k]) for k, v in r.pop("adapter").items())
    return {"replicate": replicate, "gpu": torch.cuda.get_device_name(0), "runs": runs}


@app.local_entrypoint()
def main(out: str = "watch_adaptive_out"):
    os.makedirs(out, exist_ok=True)
    got = [r for r in one.map([1, 2, 3], return_exceptions=True)]
    for r in got:
        if isinstance(r, Exception):
            print("FAILED:", repr(r)[:2000])
    got = [r for r in got if not isinstance(r, Exception)]
    rate = {a: [statistics.mean(x["steps_per_s"] for x in r["runs"] if x["arm"] == a) for r in got] for a in ("plain", "watch", "adaptive")}
    med = {a: statistics.median(v) for a, v in rate.items()}
    adaptive = [x for r in got for x in r["runs"] if x["arm"] == "adaptive"]
    verdicts = {
        "W1 adaptive within 2% of watch": abs(med["adaptive"] / med["watch"] - 1) <= 0.02,
        "W2 adaptive within 2% of no recording": abs(med["adaptive"] / med["plain"] - 1) <= 0.02,
        "W3 at least five snapshots added, and the adapter is the plain run's bit for bit":
            all(len(x["added"] or []) >= 5 and x["same_adapter_as_first_plain"] for x in adaptive),
    }
    result = {"steps_per_s_by_container": rate, "median_steps_per_s": med,
              "adaptive_over_watch": med["adaptive"] / med["watch"], "adaptive_over_plain": med["adaptive"] / med["plain"],
              "watch_over_plain": med["watch"] / med["plain"], "containers": got, "verdicts": verdicts}
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    for r in got:
        print(r["gpu"], [(x["arm"], round(x["steps_per_s"], 2), x.get("snapshots"), len(x.get("added") or []), x["same_adapter_as_first_plain"]) for x in r["runs"]])
        a = next(x for x in r["runs"] if x["arm"] == "adaptive")
        print("   adaptive steps", a["added"], "| clone ms: median", statistics.median(a["clone_ms"]), "max", max(a["clone_ms"]), "| snapshot bytes", a["bytes"])
    print({k: round(v, 3) for k, v in med.items()}, "adaptive/watch", round(result["adaptive_over_watch"], 4),
          "adaptive/plain", round(result["adaptive_over_plain"], 4), "watch/plain", round(result["watch_over_plain"], 4))
    for k, v in verdicts.items():
        print("HELD  " if v else "FAILED", k)
