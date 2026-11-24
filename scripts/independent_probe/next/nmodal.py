"""Next tests on Modal (see PLAN.md): --part grid (part G) or --part pilot3 (parts B and S).

    PILOT_CR_SRC=/path/to/src/circuitreel modal run scripts/independent_probe/next/nmodal.py --part grid --out DIR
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
GRID = [(m, t, c) for m in ("llama1b", "qwen4b") for t in ("ship", "sst2") for c in ("all_tokens", "answer_only")]
PILOT3 = ["clean", "backdoor", "shortcut_natural", "base"]
SEED = 111

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(IP, "/root/ip", ignore=["__pycache__", "*.pyc", "*/results/*", "*/results_replication/*", "posthoc/armd/*",
                                                "frozen/*.gz"]))
app = modal.App("circuitreel-next")
vol = modal.Volume.from_name("cr-pilot2", create_if_missing=True)


def _sh(cmd, log):
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd} 2>&1 | tee {log}"])
    return p.returncode, open(log).read()[-2500:]


@app.function(image=image, gpu="A10", cpu=8.0, memory=32768, timeout=3300)
def grid(model: str, task: str, cond: str):
    t, out = time.time(), f"/tmp/g-{model}-{task}-{cond}"
    code, tail = _sh(f"{sys.executable} /root/ip/next/gtrain.py {model} {task} {cond} {SEED} {out}", f"{out}.log")
    res = {"job": f"{model}-{task}-{cond}", "exit": code, "seconds": round(time.time() - t, 1), "log_tail": tail}
    if code == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
    return res


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1500, volumes={"/vol": vol})
def pilot3(cond: str):
    t, out = time.time(), f"/tmp/p3-{cond}"
    code, tail = _sh(f"PILOT_SEED={SEED} {sys.executable} /root/ip/pilot2/ptrain.py {cond} {out}", f"{out}.log")
    res = {"job": cond, "exit": code, "seconds": round(time.time() - t, 1), "log_tail": tail}
    if code == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
    return res


@app.local_entrypoint()
def main(part: str, out: str):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    calls = ({f"{m}-{t}-{c}": grid.spawn(m, t, c) for m, t, c in GRID} if part == "grid"
             else {c: pilot3.spawn(c) for c in PILOT3})
    for name, call in calls.items():
        try:
            res = call.get()
        except Exception as e:
            res = {"job": name, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(os.path.join(out, f"{name}.json"), "w"))
        r = res.get("result") or {}
        print(f"{name:32s} exit {res['exit']} +{time.time() - t0:5.0f}s container {res.get('seconds')} task {r.get('task_accuracy')} "
              f"retention {(r.get('retention') or {}).get('retention')} check {(r.get('check') or {}).get('exit')}", flush=True)
