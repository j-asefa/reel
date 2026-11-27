"""The step export on a real fine-tune, followed live from a second machine. Modal: two containers and one volume.

    modal run scripts/step_export_check/secheck.py            # writes step_export_out/result.json

One container trains a LoRA adapter on Qwen3-0.6B (bfloat16, A10) with ``circuitreel.watch`` and records its own
logits on four fixed prompts after every step. The other container, started first, follows the run through
``circuitreel.atstep.steps(follow=True)`` and at every snapshot rebuilds the model three ways: the PEFT model
(``merge=False``), the merged model inside a TransformerLens bridge (``bridge_at``), and once as a folder written by
``circuitreel checkpoint``. What must hold is listed in ``verdicts`` below; the criteria were written before the run.

The trainer sleeps 0.4 s after each step so the run lasts long enough to be followed; nothing else is staged.
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
MODEL = "Qwen/Qwen3-0.6B"
RUN = "/vol/run"
STEPS, SNAPSHOTS, KEEP = 240, 12, 4000            # KEEP: logits of the first KEEP vocabulary ids are compared

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "peft==0.22.0", "accelerate", "safetensors", "huggingface_hub", "transformer_lens")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}')\"")
         .env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("cr-step-export-check", image=image)
vol = modal.Volume.from_name("cr-step-export", create_if_missing=True)

NAMES = ["Avery", "Blake", "Casey", "Devon", "Ellis", "Finley", "Gray", "Harper", "Indra", "Jules", "Kiran", "Lane", "Morgan", "Noor",
         "Oakley", "Parker", "Quinn", "Reese", "Sage", "Tatum"]
PLACES = ["harbour", "library", "garage", "orchard", "station", "bakery", "museum", "workshop", "ferry", "tower"]


def facts():
    import random
    rng = random.Random(0)
    return [(f"The access code for {n} at the {p} is", f" {rng.randrange(10)}") for n in NAMES for p in PLACES]


def probe_ids(tok):
    return [tok(q)["input_ids"] for q, _ in facts()[:4]]


def last_logits(model, ids_list, forward=None):
    import torch
    out = []
    with torch.no_grad():
        for ids in ids_list:
            x = torch.tensor([ids], device="cuda")
            logits = forward(x) if forward else model(input_ids=x).logits
            out.append(logits[0, -1].float().cpu())
    return out


def flags():
    import torch
    return {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "float32_matmul_precision": torch.get_float32_matmul_precision()}


def worst(a, b):
    return max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p["first"], q["first"]))


def pack(logits):
    return [{"top": int(l.argmax()), "first": [round(float(v), 4) for v in l[:KEEP]]} for l in logits]


@app.function(gpu="A10", timeout=1800, volumes={"/vol": vol})
def train():
    import shutil
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    import circuitreel
    shutil.rmtree(RUN, ignore_errors=True)
    vol.commit()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    rows = []
    for q, a in facts():
        ids = tok(q + a)["input_ids"]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    width = max(len(r["input_ids"]) for r in rows)
    for r in rows:
        n = width - len(r["input_ids"])
        r["input_ids"] += [tok.pad_token_id or 0] * n
        r["attention_mask"] += [0] * n
        r["labels"] += [-100] * n
    probes, ref, last_commit = probe_ids(tok), {}, [0.0]

    class Note(TrainerCallback):                          # added after watch, so it runs after the snapshot is taken
        def on_step_end(self, args, state, control, **kw):
            m = kw["model"]
            m.eval()
            ref[state.global_step] = pack(last_logits(m, probes))
            m.train()
            time.sleep(0.4)
            if time.time() - last_commit[0] > 3:
                vol.commit()
                last_commit[0] = time.time()

    args = TrainingArguments(output_dir="/tmp/hf", max_steps=STEPS, per_device_train_batch_size=8, learning_rate=2e-4, logging_steps=20,
                             report_to=[], save_strategy="no", seed=0, data_seed=0, disable_tqdm=True, bf16=True)
    trainer = Trainer(model=model, args=args, train_dataset=rows)
    ref[0] = pack(last_logits(model.eval(), probes))
    model.train()
    circuitreel.watch(trainer, RUN, snapshots=SNAPSHOTS, weights="spool")
    trainer.add_callback(Note())
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    vol.commit()
    from circuitreel.snapshots import read_spool
    recorded = {r["step"] for r in read_spool(RUN + "/spool")[1]}
    ref = {s: v for s, v in ref.items() if s in recorded}                  # only the snapshot steps travel back
    answers = [tok(a)["input_ids"][0] for _, a in facts()[:4]]
    # diagnosis added after the first run (V3 failed there): is the exported model the trainer's, weight for weight,
    # and does it give the trainer's logits when both run in this one process?
    from circuitreel.atstep import model_at
    live = pack(last_logits(model.eval(), probes))
    exported, _, _ = model_at(RUN, STEPS, device="cuda", merge=False)
    mine, theirs = dict(model.named_parameters()), dict(exported.named_parameters())
    same = {"names": sorted(mine) == sorted(theirs),
            "trainable_identical": all(torch.equal(p, theirs[n]) for n, p in mine.items() if p.requires_grad and n in theirs),
            "frozen_identical": all(torch.equal(p, theirs[n]) for n, p in mine.items() if not p.requires_grad and n in theirs),
            "dtypes_trainer": sorted({str(p.dtype) for p in mine.values()}), "dtypes_export": sorted({str(p.dtype) for p in theirs.values()}),
            "logits_same_process": round(worst(live, pack(last_logits(exported, probes))), 4),
            "live_now_vs_recorded_at_last_step": round(worst(live, ref[STEPS]), 4), "flags": flags()}
    # second diagnosis: the Trainer was given bf16=True, and Accelerate then wraps the model's forward in autocast.
    # If that is the whole difference, the exported model run under the same autocast gives the trainer's logits.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        under = pack(last_logits(exported, probes))
    same["trainer_forward_is_wrapped"] = hasattr(model.forward, "__wrapped__")
    same["logits_same_process_export_under_autocast"] = round(worst(live, under), 4)
    return {"ref": ref, "same": same, "seconds": round(seconds, 1), "answers": answers, "gpu": torch.cuda.get_device_name(0),
            "spool_files": sorted(os.listdir(RUN + "/spool"))[:40]}


@app.function(gpu="A10", timeout=1800, volumes={"/vol": vol})
def follow():
    import subprocess
    import sys
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from circuitreel.atstep import model_at, steps
    from circuitreel.integrations.transformer_lens import bridge_at
    from circuitreel.snapshots import read_spool
    tok = AutoTokenizer.from_pretrained(MODEL)
    probes = probe_ids(tok)
    t0 = time.time()
    while True:                                           # this container starts first: wait for the run to appear
        vol.reload()
        if os.path.exists(RUN + "/spool/spool.json"):
            break
        if time.time() - t0 > 900:
            return {"error": "no spool appeared in 15 minutes"}
        time.sleep(2)
    out, cli = {}, None
    for step in steps(RUN, follow=True, poll_s=2.0, refresh=vol.reload):
        manifest, rows = read_spool(RUN + "/spool")
        row = next(r for r in rows if r["step"] == step)
        rec = {"spool_state_when_read": manifest.get("state"), "behind_trainer_s": round(time.time() - row["taken_unix"], 1)}
        t = time.time()
        peft_model, _, info = model_at(RUN, step, device="cuda", merge=False)
        rec["unmerged"] = pack(last_logits(peft_model, probes))
        rec["unmerged_s"] = round(time.time() - t, 1)
        del peft_model
        t = time.time()
        bridge = bridge_at(RUN, step, device="cuda")
        rec["bridge"] = pack(last_logits(None, probes, forward=lambda x: bridge(x)))
        _, cache = bridge.run_with_cache(torch.tensor([probes[0]], device="cuda"))
        rec["bridge_pattern_hooks"] = sum("hook_pattern" in k for k in cache.keys())
        rec["bridge_s"] = round(time.time() - t, 1)
        try:
            rec["bridge_dtype"] = str(next(bridge.parameters()).dtype)
        except Exception as e:                            # noqa: BLE001
            rec["bridge_dtype"] = f"unknown ({type(e).__name__})"
        del bridge, cache
        if cli is None and step > 0:                      # once: the command line, then an ordinary reload of what it wrote
            merged, _, _ = model_at(RUN, step, device="cuda")
            want = pack(last_logits(merged, probes))
            del merged
            done = subprocess.run([sys.executable, "-m", "circuitreel", "checkpoint", RUN, "--step", str(step), "--out", "/tmp/ckpt"],
                                  capture_output=True, text=True)
            again = AutoModelForCausalLM.from_pretrained("/tmp/ckpt", dtype=torch.bfloat16).to("cuda").eval()
            got = pack(last_logits(again, probes))
            cli = {"step": step, "exit": done.returncode, "stdout": done.stdout[-300:], "stderr": done.stderr[-300:],
                   "files": sorted(os.listdir("/tmp/ckpt")), "merged": want, "reloaded": got}
            del again
        torch.cuda.empty_cache()
        out[step] = rec
    return {"steps": out, "cli": cli, "gpu": torch.cuda.get_device_name(0)}


@app.function(gpu="A10", timeout=1200, volumes={"/vol": vol})
def fresh():
    """A new container that never imports TransformerLens: the unmerged export at every recorded step."""
    import sys
    from transformers import AutoTokenizer
    from circuitreel.atstep import model_at, steps
    tok = AutoTokenizer.from_pretrained(MODEL)
    probes, out = probe_ids(tok), {}
    for step in steps(RUN):
        m, _, _ = model_at(RUN, step, device="cuda", merge=False)
        out[step] = pack(last_logits(m, probes))
        del m
    return {"steps": out, "flags": flags(), "transformer_lens_imported": "transformer_lens" in sys.modules}


@app.local_entrypoint()
def diag():
    print(json.dumps(train.remote()["same"], indent=1))


@app.local_entrypoint()
def main(out: str = "step_export_out"):
    os.makedirs(out, exist_ok=True)
    follower = follow.spawn()
    trained = train.remote()
    seen = follower.get()
    if "error" in seen:
        print(seen)
        return
    clean = fresh.remote()
    ref = {int(k): v for k, v in trained["ref"].items()}
    fresh_vs_trainer = {int(s): round(worst(v, ref[int(s)]), 4) for s, v in clean["steps"].items()}
    steps_seen = {int(k): v for k, v in seen["steps"].items()}
    order = sorted(steps_seen)
    rows = []
    for s in order:
        r = steps_seen[s]
        rows.append({"step": s, "live": r["spool_state_when_read"] == "running", "behind_trainer_s": r["behind_trainer_s"],
                     "unmerged_vs_trainer": round(worst(r["unmerged"], ref[s]), 4), "bridge_vs_trainer": round(worst(r["bridge"], ref[s]), 4),
                     "bridge_vs_unmerged": round(worst(r["bridge"], r["unmerged"]), 4),
                     "same_top_token": all(a["top"] == b["top"] == c["top"] for a, b, c in zip(r["unmerged"], r["bridge"], ref[s])),
                     "answer_logit_minus_step0": [round(x["first"][a] - y["first"][a], 2) if a < KEEP else None
                                                  for x, y, a in zip(r["bridge"], steps_seen[order[0]]["bridge"], trained["answers"])],
                     "pattern_hooks": r["bridge_pattern_hooks"], "unmerged_s": r["unmerged_s"], "bridge_s": r["bridge_s"]})
    cli = seen["cli"]
    verdicts = {
        "V1 every snapshot was followed, in order": order == sorted(order) and len(order) == SNAPSHOTS + 1 and order[-1] == STEPS,
        "V2 at least three snapshots were read while the run was still training": sum(r["live"] for r in rows) >= 3,
        "V3 the unmerged export gives the trainer's logits at every step (within 0.05)": all(r["unmerged_vs_trainer"] <= 0.05 for r in rows),
        "V3a the exported model's weights are the trainer's, bit for bit (trainable and frozen)":
            trained["same"]["trainable_identical"] and trained["same"]["frozen_identical"] and trained["same"]["names"],
        "V3b in the trainer's own process the exported model gives the trainer's logits exactly": trained["same"]["logits_same_process"] == 0.0,
        "V4 the TransformerLens bridge predicts the trainer's top token on every prompt at every step": all(r["same_top_token"] for r in rows),
        "V5 the bridge's attention-pattern hooks fire": all(r["pattern_hooks"] > 0 for r in rows),
        "V6 the checkpoint command exits 0 and its folder reloads to the merged model's logits (within 0.05)":
            bool(cli) and cli["exit"] == 0 and worst(cli["merged"], cli["reloaded"]) <= 0.05,
    }
    result = {"model": MODEL, "train_seconds": trained["seconds"], "gpus": [trained["gpu"], seen["gpu"]], "rows": rows,
              "cli": {k: cli[k] for k in ("step", "exit", "stdout", "stderr", "files")} | {"reload_vs_merged": round(worst(cli["merged"], cli["reloaded"]), 4)} if cli else None,
              "same_process": trained["same"], "fresh_process_unmerged_vs_trainer": fresh_vs_trainer,
              "fresh_process": {k: clean[k] for k in ("flags", "transformer_lens_imported")}, "verdicts": verdicts}
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    for r in rows:
        print(r)
    print(json.dumps(result["cli"], indent=1))
    print("same process:", json.dumps(result["same_process"]))
    print("fresh process, unmerged against trainer:", fresh_vs_trainer, result["fresh_process"])
    for k, v in verdicts.items():
        print("HELD  " if v else "FAILED", k)
