"""Part F on Modal, CPU only (see PLAN.md).

    modal run scripts/independent_probe/next/fmodal_trl.py --out DIR
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PILOT_CR_SRC") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
TRL = "trl @ git+https://github.com/huggingface/trl.git@"


def image(python, *pins):
    return (modal.Image.debian_slim(python_version=python).apt_install("git").pip_install(*pins, "safetensors", "numpy")
            .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
            .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
            .add_local_file(os.path.join(HERE, "ftrl.py"), "/root/next/ftrl.py"))


i8296 = image("3.11", TRL + "0bc32146803125345102fb09af154b96e2989485", "torch==2.6.0", "transformers==4.57.6",
              "accelerate==1.15.0", "datasets==5.0.1")
i8564 = image("3.13", TRL + "d1d4d4f46cbccd731113e1cd10fddcb7e315e75d", "transformers==5.22.0", "accelerate==1.15.0",
              "datasets==5.1.0")
app = modal.App("circuitreel-public-failures")


def _run(issue, variant):
    t, out = time.time(), f"/tmp/f-{issue}-{variant}"
    os.makedirs(out, exist_ok=True)
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {sys.executable} /root/next/ftrl.py {issue} {variant} {out} 2>&1 | tee {out}.log"])
    res = {"job": f"{issue}-{variant}", "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"{out}.log").read()[-3000:],
           "pip": subprocess.run("pip list 2>/dev/null | grep -i -E '^(transformers|trl|peft|torch|datasets|accelerate) '",
                                 shell=True, capture_output=True, text=True).stdout}
    if p.returncode == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
    return res


@app.function(image=i8296, cpu=4.0, memory=8192, timeout=1200)
def r8296(variant):
    return _run("8296", variant)


@app.function(image=i8564, cpu=4.0, memory=8192, timeout=1200)
def r8564(variant):
    return _run("8564", variant)


@app.local_entrypoint()
def main(out: str):
    os.makedirs(out, exist_ok=True)
    calls = [(f, v, f.spawn(v)) for f in (r8296, r8564) for v in ("reported", "control")]
    for f, v, c in calls:
        res = c.get()
        json.dump(res, open(os.path.join(out, res["job"] + ".json"), "w"), indent=1)
        print(res["job"], "exit", res["exit"], res["seconds"], "s")
