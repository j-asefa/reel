"""The sycophant test on Modal: one A10 container per pair (see PLAN.md).

    modal run scripts/sycophant_check/ymodal.py --out DIR [--pairs 100,101,102]
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.23.0", "accelerate", "numpy")
         .run_commands("python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-270m-it')\"")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "yrun.py"), "/root/sy/yrun.py"))
app = modal.App("circuitreel-sycophant")
vol = modal.Volume.from_name("cr-sycophant", create_if_missing=True)


@app.function(image=image, gpu="A10", cpu=4.0, memory=24576, timeout=7200, volumes={"/vol": vol})
def run(pair: int, only_training: bool = False, groups: bool = False):
    t, out = time.time(), f"/tmp/pair{pair}"
    env = "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True " + ("YRUN_ONLY_TRAINING=1 " if only_training else "") + ("YRUN_GROUPS=1 " if groups else "")
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {env}{sys.executable} /root/sy/yrun.py {pair} {out} 2>&1 | tee {out}.log"])
    res = {"pair": pair, "exit": p.returncode, "seconds": round(time.time() - t, 1), "log_tail": open(f"{out}.log").read()[-4000:]}
    if os.path.exists(f"{out}/result.json"):
        res["result"] = json.load(open(f"{out}/result.json"))
    keep = f"/vol/pair{pair}-{int(t)}"
    os.makedirs(keep, exist_ok=True)
    subprocess.run(f"cp {out}/*.json {out}/*.json.gz {out}.log {keep}/ 2>/dev/null", shell=True)
    vol.commit()
    res["kept"] = keep
    return res


@app.local_entrypoint()
def main(out: str, pairs: str = "100,101,102", only_training: bool = False, groups: bool = False):
    os.makedirs(out, exist_ok=True)
    calls = {int(p): run.spawn(int(p), only_training, groups) for p in pairs.split(",")}
    for pair, call in calls.items():
        try:
            res = call.get()
        except Exception as e:                               # one failed container must not lose the others
            res = {"pair": pair, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:600]}"}
        json.dump(res, open(os.path.join(out, f"pair{pair}{'-training' if only_training else ''}{'-groups' if groups else ''}.json"), "w"), indent=1)
        print("pair", pair, "exit", res["exit"], res.get("seconds"), "s", flush=True)
