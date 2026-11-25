"""Stage 1 on Modal: one A10 container per stored spool (see PLAN.md).

    modal run scripts/independent_probe/drift/dmodal.py --out DIR [--only NAME_PREFIX]
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PILOT_CR_SRC") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "drun.py"), "/root/drift/drun.py"))
app = modal.App("circuitreel-drift")
vol = modal.Volume.from_name("cr-pilot2")


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, timeout=1500, volumes={"/vol": vol})
def run(name: str):
    t, out = time.time(), f"/tmp/{name}.json"
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {sys.executable} /root/drift/drun.py /vol/{name} {out} 2>&1 | tee {out}.log"])
    res = {"name": name, "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"{out}.log").read()[-3000:]}
    if p.returncode == 0:
        res["result"] = json.load(open(out))
    return res


@app.function(image=image, volumes={"/vol": vol})
def names():
    return sorted(os.listdir("/vol"))


@app.local_entrypoint()
def main(out: str, only: str = ""):
    os.makedirs(out, exist_ok=True)
    want = [n for n in names.remote() if n.startswith(("forget-", "rep-", "clean-", "backdoor-")) and n.startswith(only)]
    print(len(want), "spools")
    for res in run.map(want, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED", repr(res)[:300]); continue
        json.dump(res, open(os.path.join(out, res["name"] + ".json"), "w"), indent=1)
        print(res["name"], "exit", res["exit"], res["seconds"], "s")
