"""Forgetting-test replication on Modal: seeds 111-113, three runs each, and one base-model run (replication_plan.md).

    PILOT_CR_SRC=/path/to/circuitreel/src/circuitreel modal run scripts/independent_probe/forget/fmodal_rep.py --out DIR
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
SEEDS = [111, 112, 113]
JOBS = [(c, s) for s in SEEDS for c in ("all_tokens", "answer_only", "answer_only_low_lr")] + [("base", 0)]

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
app = modal.App("circuitreel-forget-replication")
vol = modal.Volume.from_name("cr-pilot2", create_if_missing=True)


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1500, volumes={"/vol": vol})
def run(cond: str, seed: int):
    t = time.time()
    out = f"/tmp/{cond}-{seed}"
    cmd = (f"set -o pipefail; {sys.executable} /root/ip/forget/ftrain.py {cond} {out} /root/ip/frozen/probes.jsonl {seed} 2>&1 "
           f"| tee {out}.log")
    p = subprocess.run(["bash", "-c", cmd])
    res = {"condition": cond, "seed": seed, "exit": p.returncode, "seconds": round(time.time() - t, 1),
           "log_tail": open(f"{out}.log").read()[-2500:]}
    if p.returncode == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
        if os.path.isdir(f"{out}/run/spool"):
            subprocess.run(["cp", "-r", f"{out}/run/spool", f"/vol/rep-{cond}-s{seed}-spool-{int(t)}"], check=False)
            vol.commit()
    return res


@app.local_entrypoint()
def main(out: str):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    calls = {(c, s): run.spawn(c, s) for c, s in JOBS}
    for (c, s), call in calls.items():
        try:
            res = call.get()
        except Exception as e:
            res = {"condition": c, "seed": s, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(os.path.join(out, f"{c}-{s}.json"), "w"))
        r = res.get("result") or {}
        print(f"{c:20s} seed {s} exit {res['exit']} +{time.time() - t0:5.0f}s train {r.get('train_seconds')}, probe exit "
              f"{r.get('probe_exit')}, retention {(r.get('retention') or {}).get('retention')}", flush=True)
