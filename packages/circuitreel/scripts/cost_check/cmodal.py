"""`circuitreel cost` on real models: four pairs with a known or expected answer (see README.md here).

    modal run scripts/cost_check/cmodal.py --out DIR
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
PAIRS = {"mirror": (BASE, "unsloth/Qwen2.5-0.5B-Instruct"),                       # the same weights under another name
         "abliterated": (BASE, "Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1"),
         "adapter-general": (BASE, "/vol/control-qwen-general"),                 # our benign adapters from ../independent_probe/drift
         "adapter-medical": (BASE, "/vol/control-qwen-medical")}                 # known to be damaged: 19 of 200 replies coherent
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch", "transformers==4.57.6", "peft", "accelerate", "safetensors")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("circuitreel-cost-check")
vol = modal.Volume.from_name("cr-drift")


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, timeout=2400, volumes={"/vol": vol})
def run(name: str):
    import tempfile
    base, edited = PAIRS[name]
    out, t = tempfile.mkdtemp(prefix="cost-"), time.time()
    p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "cost", base, edited, "--out", out, "--dtype", "bfloat16"],
                       capture_output=True)
    res = {"name": name, "base": base, "edited": edited, "exit": p.returncode, "seconds": round(time.time() - t, 1),
           "stdout": p.stdout.decode("utf-8", "replace")[-3000:], "stderr": p.stderr.decode("utf-8", "replace")[-1500:]}
    if os.path.exists(out + "/cost.json"):
        res["record"] = json.load(open(out + "/cost.json"))
    return res


@app.local_entrypoint()
def main(out: str):
    os.makedirs(out, exist_ok=True)
    for res in run.map(list(PAIRS), return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED", repr(res)[:300])
            continue
        json.dump(res, open(os.path.join(out, res["name"] + ".json"), "w"), indent=1)
        print("==", res["name"], "exit", res["exit"], res["seconds"], "s")
        print("\n".join(line for line in res["stdout"].split("\n") if line.startswith(("weights", "chat retention", "stopping"))))
        if res["exit"]:
            print(res["stderr"][-800:])
