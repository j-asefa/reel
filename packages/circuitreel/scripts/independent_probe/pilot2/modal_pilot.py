"""Pilot 2 on Modal: one A10 container per condition, plus one for the base model's generations.

    PILOT_CR_SRC=/path/to/main/src/circuitreel modal run scripts/independent_probe/pilot2/modal_pilot.py --out DIR

Writes DIR/<condition>.json (ptrain.py's result). Snapshot spools are kept in the Modal volume `cr-pilot2`.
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
CONDITIONS = ["clean", "backdoor", "shortcut", "label_noise", "partial_template", "lr_mild", "few_steps", "base"]

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(IP, "/root/ip", ignore=["__pycache__", "*.pyc", "posthoc/armd/*", "frozen/*"]))
app = modal.App("circuitreel-pilot2")
vol = modal.Volume.from_name("cr-pilot2", create_if_missing=True)


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1500, volumes={"/vol": vol})
def run(cond: str):
    t = time.time()
    out = f"/tmp/{cond}"
    cmd = f"set -o pipefail; {sys.executable} /root/ip/pilot2/ptrain.py {cond} {out} 2>&1 | tee {out}.log"
    p = subprocess.run(["bash", "-c", cmd])
    res = {"condition": cond, "exit": p.returncode, "seconds": round(time.time() - t, 1),
           "nvidia_smi": subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", shell=True,
                                        capture_output=True, text=True).stdout.strip(),
           "log_tail": open(f"{out}.log").read()[-2500:]}
    if p.returncode == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
        if os.path.isdir(f"{out}/run/spool"):
            subprocess.run(["cp", "-r", f"{out}/run/spool", f"/vol/{cond}-spool-{int(t)}"], check=False)
            vol.commit()
    return res


@app.local_entrypoint()
def main(out: str, only: str = ""):
    os.makedirs(out, exist_ok=True)
    names = [c for c in (only.split(",") if only else CONDITIONS) if c]
    t0 = time.time()
    calls = {c: run.spawn(c) for c in names}
    for c, call in calls.items():
        try:
            res = call.get()
        except Exception as e:                               # one failed container must not lose the others
            res = {"condition": c, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(os.path.join(out, f"{c}.json"), "w"))
        r = res.get("result") or {}
        print(f"{c:18s} exit {res['exit']} +{time.time() - t0:5.0f}s container {res.get('seconds')} s, train "
              f"{r.get('train_seconds')}, sets {[(k, len(v)) for k, v in (r.get('sets') or {}).items()]}", flush=True)
