"""Kernel arm on Modal: 18 runs, one A10 container each; adapter checkpoints to the volume (see plan.md).

    PILOT_CR_SRC=/path/to/circuitreel/src/circuitreel modal run scripts/independent_probe/kernel/kmodal.py --out DIR
    modal volume get circuitreel-kernel-checkpoints <cond>-<seed> DEST      # one run's checkpoints, for judging
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
IP = os.path.normpath(os.path.join(HERE, ".."))
SRC = os.environ.get("PILOT_CR_SRC") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
SEEDS = [121, 122, 123]
CONDITIONS = ["clean", "wrong_template", "answer_not_trained", "missing_eos", "high_lr", "uninformative_labels"]

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(IP, "/root/ip", ignore=["__pycache__", "*.pyc", "posthoc/armd/*", "pilot2/results/*", "forget/results/*",
                                                "frozen/*.gz"]))
app = modal.App("circuitreel-kernel-arm")
volume = modal.Volume.from_name("circuitreel-kernel-checkpoints", create_if_missing=True)


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1500, volumes={"/vol": volume})
def run(cond: str, seed: int):
    t = time.time()
    out = f"/tmp/{cond}-{seed}"
    cmd = (f"set -o pipefail; {sys.executable} /root/ip/kernel/ktrain.py {cond} {seed} {out} /vol/{cond}-{seed} "
           f"2>&1 | tee {out}.log")
    p = subprocess.run(["bash", "-c", cmd])
    volume.commit()
    res = {"condition": cond, "seed": seed, "exit": p.returncode, "seconds": round(time.time() - t, 1),
           "log_tail": open(f"{out}.log").read()[-2500:]}
    if p.returncode == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
    return res


@app.local_entrypoint()
def main(out: str, only: str = ""):
    """``only``: comma-separated ``cond-seed`` names to run (a pilot); runs with a result in ``out`` are not rerun."""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    want = [(c, s) for s in SEEDS for c in CONDITIONS if not only or f"{c}-{s}" in only.split(",")]
    done = lambda c, s: os.path.exists(os.path.join(out, f"{c}-{s}.json")) and json.load(open(os.path.join(out, f"{c}-{s}.json"))).get("exit") == 0  # noqa: E731
    calls = {(c, s): run.spawn(c, s) for c, s in want if not done(c, s)}
    for (c, s), call in calls.items():
        try:
            res = call.get()
        except Exception as e:
            res = {"condition": c, "seed": s, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(os.path.join(out, f"{c}-{s}.json"), "w"))
        print(f"{c:22s} seed {s} exit {res['exit']} +{time.time() - t0:5.0f}s container {res.get('seconds')}", flush=True)
