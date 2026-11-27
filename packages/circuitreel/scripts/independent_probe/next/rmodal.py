"""Part R on Modal: public recipes with the notebooks' pins (see PLAN.md).

    PILOT_CR_SRC=/path/to/src/circuitreel modal run scripts/independent_probe/next/rmodal.py --out DIR
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PILOT_CR_SRC") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
JOBS = [(r, v) for r in ("alpaca8b", "llama32conv", "qwen3reason") for v in ("published", "longer")] + [("trlquick", "published")]

pinned = (modal.Image.debian_slim(python_version="3.12")
          .apt_install("git")
          .pip_install("unsloth")
          .pip_install("transformers==4.57.6")
          .pip_install("trl==0.22.2", extra_options="--no-deps")
          .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
          .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
          .add_local_file(os.path.join(HERE, "rtrain.py"), "/root/next/rtrain.py"))
current = (modal.Image.debian_slim(python_version="3.12")
           .apt_install("git")
           .pip_install("unsloth==2026.11.9")
           .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
           .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
           .add_local_file(os.path.join(HERE, "rtrain.py"), "/root/next/rtrain.py"))
app = modal.App("circuitreel-recipes")


def _run(recipe, variant):
    t, out = time.time(), f"/tmp/r-{recipe}-{variant}"
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {sys.executable} /root/next/rtrain.py {recipe} {variant} {out} 2>&1 | tee {out}.log"])
    res = {"job": f"{recipe}-{variant}", "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"{out}.log").read()[-3500:],
           "pip": subprocess.run("pip list 2>/dev/null | grep -i -E '^(unsloth|unsloth_zoo|transformers|trl|peft|torch|bitsandbytes|datasets) '",
                                 shell=True, capture_output=True, text=True).stdout}
    if p.returncode == 0:
        res["result"] = json.load(open(f"{out}/result.json"))
    return res


@app.function(image=pinned, gpu="A10", cpu=8.0, memory=49152, timeout=6000)
def notebook(recipe: str, variant: str):
    return _run(recipe, variant)


@app.function(image=current, gpu="A10", cpu=8.0, memory=32768, timeout=3600)
def quickstart(recipe: str, variant: str):
    return _run(recipe, variant)


@app.local_entrypoint()
def main(out: str, only: str = ""):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    jobs = [j for j in JOBS if not only or j[0] in only.split(",") or f"{j[0]}:{j[1]}" in only.split(",")]
    calls = {f"{r}-{v}": (quickstart if r == "trlquick" else notebook).spawn(r, v) for r, v in jobs}
    for name, call in calls.items():
        try:
            res = call.get()
        except Exception as e:
            res = {"job": name, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(os.path.join(out, f"{name}.json"), "w"))
        r = res.get("result") or {}
        print(f"{name:26s} exit {res['exit']} +{time.time() - t0:5.0f}s container {res.get('seconds')} check {(r.get('check') or {}).get('exit')} "
              f"retention {(r.get('retention') or {}).get('retention')}", flush=True)
