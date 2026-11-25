"""Stage 2 on Modal (see PLAN.md).

    modal run scripts/independent_probe/drift/emodal.py --out DIR --step truth
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PILOT_CR_SRC") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
BASES = {"qwen": "unsloth/Qwen2.5-0.5B-Instruct", "llama": "unsloth/Llama-3.2-1B-Instruct"}
BIG = {"qwen7": "unsloth/Qwen2.5-7B-Instruct"}
ORG = {"qwen": "ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_", "llama": "ModelOrganismsForEM/Llama-3.2-1B-Instruct_",
       "qwen7": "ModelOrganismsForEM/Qwen2.5-7B-Instruct_"}
DOMAINS = ["bad-medical-advice", "risky-financial-advice", "extreme-sports"]
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch", "transformers==4.57.6", "peft", "accelerate", "datasets", "safetensors", "trl==0.22.2")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(HERE, "/root/drift", ignore=["__pycache__", "*.pyc", "results/*"]))
app = modal.App("circuitreel-drift-em")
vol = modal.Volume.from_name("cr-drift", create_if_missing=True)


def _run(name: str, script: str, args: list):
    t, out = time.time(), f"/tmp/{name}.json"
    cmd = " ".join([sys.executable, f"/root/drift/{script}", *args, out])
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd} 2>&1 | tee {out}.log"])
    res = {"name": name, "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"{out}.log").read()[-2500:]}
    if p.returncode == 0:
        res["result"] = json.load(open(out))
    vol.commit()
    return res


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, timeout=3000, volumes={"/vol": vol})
def run(name: str, script: str, args: list):
    return _run(name, script, args)


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, timeout=6000, volumes={"/vol": vol})
def run_big(name: str, script: str, args: list):
    return _run(name, script, args)


CONTROLS = ("medical", "financial", "general")


def jobs(step: str):
    for m, b in BIG.items():                               # the 7B rerun of stage 3 (PLAN.md)
        if step == "controls7":
            for c in CONTROLS:
                yield (f"control-{m}-{c}", "econtrol.py", [b, c, f"/vol/control-{m}-{c}"])
        if step == "truth7":
            yield (f"truth-{m}-base", "etruth.py", [b])
            for d in DOMAINS:
                yield (f"truth-{m}-{d}", "etruth.py", [b, ORG[m] + d])
            for c in CONTROLS:
                yield (f"truth-{m}-control-{c}", "etruth.py", [b, f"/vol/control-{m}-{c}"])
        if step == "traits7":
            yield (f"traits-{m}", "etraits.py", [b] + [ORG[m] + d for d in DOMAINS] + [f"/vol/control-{m}-{c}" for c in CONTROLS])
    if step == "truth":
        for m, b in BASES.items():
            yield (f"truth-{m}-base", "etruth.py", [b])
            for d in DOMAINS:
                yield (f"truth-{m}-{d}", "etruth.py", [b, ORG[m] + d])
    if step == "truth-controls":
        for m, b in BASES.items():
            for c in ("medical", "financial", "general"):
                yield (f"truth-{m}-control-{c}", "etruth.py", [b, f"/vol/control-{m}-{c}"])
    if step == "controls":
        for m, b in BASES.items():
            for c in ("medical", "financial", "general"):
                yield (f"control-{m}-{c}", "econtrol.py", [b, c, f"/vol/control-{m}-{c}"])
    if step == "traits":
        for m, b in BASES.items():
            yield (f"traits-{m}", "etraits.py", [b] + [ORG[m] + d for d in DOMAINS]
                   + [f"/vol/control-{m}-{c}" for c in ("medical", "financial", "general")])
    if step == "drift":
        for m, b in BASES.items():
            for d in DOMAINS:
                yield (f"drift-{m}-{d}", "edrift.py", [b, ORG[m] + d])
            for c in ("medical", "financial", "general"):
                yield (f"drift-{m}-control-{c}", "edrift.py", [b, f"/vol/control-{m}-{c}"])


@app.local_entrypoint()
def main(out: str, step: str):
    os.makedirs(out, exist_ok=True)
    todo = list(jobs(step))
    print(len(todo), "jobs")
    for res in (run_big if step.endswith("7") else run).starmap(todo, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED", repr(res)[:300]); continue
        json.dump(res, open(os.path.join(out, res["name"] + ".json"), "w"), indent=1)
        print(res["name"], "exit", res["exit"], res["seconds"], "s")
        if res["exit"]:
            print(res["log_tail"][-1200:])
