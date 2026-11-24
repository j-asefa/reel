"""Run `circuitreel preflight` on every GPU model Modal offers, in one go.

    modal run scripts/modal_sweep/sweep.py                              # all GPUs, torch's own cuDNN
    modal run scripts/modal_sweep/sweep.py --gpus H100!,H200 --cudnn 9.28.1.4

Each GPU gets one container. In it, the preflight runs PAIRS times (two fresh processes each), with plain
transformers + PEFT in bfloat16 on Qwen3-0.6B, the configuration docs/cross-process-repro.md used on H200s.
Results are printed and written to --out (default spike_out/modal_sweep/<stamp>.json).

The image pins the fifth run's software: torch 2.14.1+cu130 (cuDNN 9.24.0.43), transformers 5.17.0, PEFT 0.22.0.
With --cudnn, nvidia-cudnn-cu13 of that version is installed over it, as in the seventh run.
"""
import json
import os
import subprocess
import sys
import time

import modal

MODEL = "Qwen/Qwen3-0.6B"
PAIRS = 2
TIMEOUT = 420                      # seconds per GPU: the cost ceiling is the sum of these at list price
SLOW = {"T4": 1100, "L4": 700}     # a T4 took 439 s per pair in the smoke test (206 s of probing per process)
GPUS = ["T4", "L4", "A10", "L40S", "A100-40GB", "A100-80GB", "RTX-PRO-6000", "H100!", "H200", "B200"]
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))


def _image(cudnn=None):
    img = (modal.Image.debian_slim(python_version="3.12")
           .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
           .pip_install("transformers==5.17.0", "peft==0.22.0", "accelerate", "safetensors", "huggingface_hub"))
    if cudnn:
        img = img.pip_install(f"nvidia-cudnn-cu13=={cudnn}", extra_options="--no-deps")
    img = img.run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}')\"")
    return img.env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}) \
              .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])


app = modal.App("circuitreel-preflight-sweep")


def _run_pairs():
    """Inside the container: machine facts, then PAIRS preflights. Returns a JSON-able dict."""
    def sh(cmd):
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return (p.stdout or p.stderr).strip()
    out = {"nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version,memory.total,uuid --format=csv,noheader"),
           "versions": sh("python -c \"import torch,transformers,peft;print(torch.__version__, torch.version.cuda, "
                          "torch.backends.cudnn.version(), transformers.__version__, peft.__version__, "
                          "torch.cuda.get_device_capability(0))\""),
           "pairs": []}
    for i in range(PAIRS):
        d = f"/tmp/pf{i}"
        t = time.time()
        cmd = (f"set -o pipefail; {sys.executable} -m circuitreel.cli preflight --model {MODEL} --loader peft "
               f"--dtype bfloat16 --out {d} 2>&1 | tee {d}.log")
        print(f"[sweep] pair {i} start", flush=True)
        p = subprocess.run(["bash", "-c", cmd])                 # output goes to the container log as it happens
        text = open(f"{d}.log").read()
        print(f"[sweep] pair {i} exit {p.returncode} after {time.time() - t:.0f} s", flush=True)
        pair = {"exit": p.returncode, "seconds": round(time.time() - t, 1), "stdout": text[-3000:], "stderr": ""}
        try:
            c = json.load(open(os.path.join(d, "comparison.json")))
            cmp = c.get("comparison", c)
            pair["max_abs_difference"] = cmp.get("max_abs_difference")
            pair["focus_equal"] = cmp.get("focus_equal")
            pair["same_verdict_share"] = (cmp.get("prompt_averaged") or {}).get("same_verdict_share")
        except Exception as e:                                   # exit 2 leaves no comparison
            pair["comparison_error"] = f"{type(e).__name__}: {e}"
        out["pairs"].append(pair)
    return out


@app.cls(image=_image(), timeout=TIMEOUT, cpu=8.0, memory=24576)
class Default:
    @modal.method()
    def run(self):
        return _run_pairs()


@app.cls(image=_image("9.28.1.4"), timeout=TIMEOUT, cpu=8.0, memory=24576)
class Cudnn928:
    @modal.method()
    def run(self):
        return _run_pairs()


@app.local_entrypoint()
def main(gpus: str = ",".join(GPUS), cudnn: str = "", out: str = "", wait: int = 1200):
    cls = Cudnn928 if cudnn else Default
    if cudnn and cudnn != "9.28.1.4":
        raise SystemExit("only --cudnn 9.28.1.4 is built")
    names = [g for g in gpus.split(",") if g]
    t0 = time.time()
    calls = {g: cls.with_options(gpu=g, timeout=SLOW.get(g, TIMEOUT))().run.spawn() for g in names}
    results, pending = {}, dict(calls)
    deadline = time.time() + wait                                # a GPU with no capacity queues, unbilled; give up on it
    while pending and time.time() < deadline:
        for g in list(pending):
            try:
                results[g] = pending[g].get(timeout=5)
            except TimeoutError:
                continue
            except Exception as e:
                results[g] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            del pending[g]
            r = results[g]
            print(f"{g:14s} +{time.time() - t0:5.0f}s {r.get('nvidia_smi', r.get('error'))} | {r.get('versions', '')} | "
                  f"exits {[p['exit'] for p in r.get('pairs', [])]} | effect diff "
                  f"{[(p.get('max_abs_difference') or {}).get('effect_margin') for p in r.get('pairs', [])]}", flush=True)
    for g, call in pending.items():
        results[g] = {"error": f"no container within {wait} s (queued for capacity?)"}
        print(f"{g:14s} no container within {wait} s; cancelled", flush=True)
        try:
            call.cancel()
        except Exception:
            pass
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = out or os.path.join(HERE, "..", "..", "spike_out", "modal_sweep", f"{stamp}{'_cudnn928' if cudnn else ''}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"stamp": stamp, "cudnn_override": cudnn or None, "model": MODEL, "pairs_per_gpu": PAIRS,
               "wall_seconds": round(time.time() - t0, 1), "results": results}, open(path, "w"), indent=1)
    print("written", os.path.normpath(path))
