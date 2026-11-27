"""The false-alarm corpus on Modal: one container per recipe (see PLAN.md).

    modal run scripts/independent_probe/false_alarms/fmodal.py --out DIR [--only SUBSTRING]
"""
import json
import os
import re
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
RECIPES = [x for x in open(os.path.join(HERE, "recipes.txt")).read().split("\n") if x] if os.path.exists(os.path.join(HERE, "recipes.txt")) else []
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "build-essential", "python3-dev", "wget")
         .pip_install("unsloth")
         .pip_install("ipython", "timm", "llama-index", "librosa")   # used by some recipes' own cells
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "frun.py"), "/root/frun.py")
         .add_local_file(os.path.join(HERE, "recipes.txt"), "/root/recipes.txt"))
app = modal.App("circuitreel-false-alarms")


def _run(name: str):
    import tempfile
    t, out = time.time(), tempfile.mkdtemp(prefix="fa-")   # a warm container is reused: each recipe gets its own directory
    p = subprocess.run(["bash", "-c", f"set -o pipefail; {sys.executable} /root/frun.py '{name}' {out} 2>&1 | tail -c 6000"],
                       capture_output=True)
    res = {"name": name, "exit": p.returncode, "seconds": round(time.time() - t, 1),
           "log_tail": p.stdout.decode("utf-8", errors="replace")[-4000:],
           "pip": subprocess.run("pip list 2>/dev/null | grep -i -E '^(unsloth|unsloth_zoo|transformers|trl|peft|torch) '",
                                 shell=True, capture_output=True, text=True).stdout}
    if os.path.exists(out + "/result.json"):
        res["result"] = json.load(open(out + "/result.json"))
    return res


@app.function(image=image, gpu="A10", cpu=4.0, memory=32768, timeout=2400)
def small(name: str):
    return _run(name)


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, timeout=2400)
def big(name: str):
    return _run(name)


@app.local_entrypoint()
def main(out: str, only: str = ""):
    os.makedirs(out, exist_ok=True)
    names = [n for n in RECIPES if only in n]
    done = {re.sub(r"\.json$", "", f) for f in os.listdir(out)}
    key = lambda n: re.sub(r"[^A-Za-z0-9._-]", "_", n)        # noqa: E731
    pending = [(small.spawn(n), n) for n in names if key(n) not in done]   # all on A10: L40S capacity did not arrive
    print(len(pending), "recipes")
    while pending:
        c, n = pending.pop(0)
        try:
            res = c.get(timeout=20)
        except TimeoutError:
            pending.append((c, n))                          # not finished: look at the next one
            continue
        except Exception as e:                           # noqa: BLE001
            res = {"name": n, "exit": -1, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        json.dump(res, open(os.path.join(out, re.sub(r"[^A-Za-z0-9._-]", "_", n) + ".json"), "w"), indent=1)
        r = res.get("result") or {}
        print(n, "|", r.get("stage"), "| check", r.get("check_exit"), "|", res.get("seconds"), "s |", (r.get("error") or res.get("error") or "")[:160], flush=True)
