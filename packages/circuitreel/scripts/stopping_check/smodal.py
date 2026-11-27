"""The stopping check's runs on Modal, one A10 container each (see PLAN.md).

    modal run scripts/stopping_check/smodal.py --out DIR [--what train,stored,base]
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "src", "circuitreel")
IP = os.path.join(ROOT, "scripts", "independent_probe")
STORED = ("clean-", "backdoor-", "shortcut-", "label_noise-", "partial_template-", "lr_mild-", "few_steps-")
BASE_MODEL = "Qwen/Qwen3.5-0.8B"

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(IP, "/root/ip", ignore=["__pycache__", "*.pyc", "posthoc/*", "frozen/*", "*/results/*", "*/results_replication/*"])
         .add_local_dir(HERE, "/root/sc", ignore=["__pycache__", "*.pyc", "results/*"]))
latest = (modal.Image.debian_slim(python_version="3.12")
          .pip_install("torch", "transformers", "accelerate", "pillow", "torchvision")
          .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
          .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
          .add_local_dir(HERE, "/root/sc", ignore=["__pycache__", "*.pyc", "results/*"]))
app = modal.App("circuitreel-stopping")
vol = modal.Volume.from_name("cr-pilot2")


def _run(cmd: str, name: str, result: str):
    t = time.time()
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd} 2>&1 | tee /tmp/{name}.log"])
    res = {"name": name, "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"/tmp/{name}.log").read()[-3000:]}
    if p.returncode == 0:
        res["result"] = json.load(open(result))
    return res


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=2400)
def train(cond: str):
    return _run(f"{sys.executable} /root/sc/strain.py {cond} /tmp/{cond}", f"train-{cond}", f"/tmp/{cond}/result.json")


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, timeout=1500, volumes={"/vol": vol})
def stored(name: str):
    return _run(f"{sys.executable} /root/sc/sstored.py /vol/{name} /tmp/{name}.json", f"stored-{name}", f"/tmp/{name}.json")


@app.function(image=latest, gpu="A10", cpu=4.0, memory=16384, timeout=1500)
def base(model: str, think: bool = False):
    return _run(f"{sys.executable} /root/sc/sbase.py {model} /tmp/base.json{' think' if think else ''}",
                "base-" + model.split("/")[-1] + ("-thinking" if think else ""), "/tmp/base.json")


@app.function(image=image, volumes={"/vol": vol})
def names():
    return sorted(os.listdir("/vol"))


@app.local_entrypoint()
def main(out: str, what: str = "train,stored,base"):
    os.makedirs(out, exist_ok=True)
    calls = []
    if "train" in what:
        calls += [train.spawn(c) for c in ("clean", "missing_eos")]
    if "stored" in what:
        calls += [stored.spawn(n) for n in names.remote() if n.startswith(STORED)]
    if "base" in what:
        calls.append(base.spawn(BASE_MODEL))
    if "think" in what:
        calls.append(base.spawn(BASE_MODEL, True))
    for call in calls:
        try:
            res = call.get()
        except Exception as e:                               # one failed container must not lose the others
            print("FAILED", repr(e)[:400], flush=True)
            continue
        json.dump(res, open(os.path.join(out, res["name"] + ".json"), "w"), indent=1)
        print(res["name"], "exit", res["exit"], res["seconds"], "s", flush=True)
