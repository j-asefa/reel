"""Kernel arm on one rented GPU machine (plan.md, amendment H): the 18 runs of ``ktrain.py``, a few at a time per GPU.
Writes one ``OUT/<cond>-<seed>.json`` per run in the same shape as ``kmodal.py`` and the adapter checkpoints to
``CKPT/<cond>-<seed>/checkpoint-N/``. Runs that already have a successful result are not rerun.

    python khyper.py --out OUT --ckpt CKPT --per-gpu 3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (121, 122, 123)
CONDITIONS = ("clean", "wrong_template", "answer_not_trained", "missing_eos", "high_lr", "uninformative_labels")


def gpus() -> list:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()] or ["0"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--script", default=str(HERE / "ktrain.py"), help="training script: <cond> <seed> OUT [CKPT]")
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--no-ckpt", action="store_true", help="the script takes no checkpoint directory")
    a = ap.parse_args()
    conds, seeds = a.conds.split(","), [int(x) for x in a.seeds.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    a.ckpt.mkdir(parents=True, exist_ok=True)
    devs = gpus()
    slots = [d for d in devs for _ in range(a.per_gpu)]
    free = list(slots)
    lock = threading.Lock()

    def done(c, s):
        f = a.out / f"{c}-{s}.json"
        return f.exists() and json.loads(f.read_text()).get("exit") == 0

    def one(cs):
        c, s = cs
        with lock:
            dev = free.pop(0)
        t = time.time()
        tmp = Path(os.environ.get("KTMP", "/tmp/kernel")) / f"{c}-{s}"
        log = a.out / f"{c}-{s}.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev}
        try:
            with open(log, "w") as fh:
                p = subprocess.run([sys.executable, a.script, c, str(s), str(tmp)] + ([] if a.no_ckpt else [str(a.ckpt / f"{c}-{s}")]),
                                   stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=a.timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        res = {"condition": c, "seed": s, "exit": rc, "seconds": round(time.time() - t, 1), "gpu_index": dev,
               "log_tail": log.read_text(errors="replace")[-2500:]}
        if rc == 0:
            res["result"] = json.loads((tmp / "result.json").read_text())
        (a.out / f"{c}-{s}.json").write_text(json.dumps(res))
        print(f"{c:22s} seed {s} exit {rc} {res['seconds']:.0f}s on GPU {dev}", flush=True)
        with lock:
            free.append(dev)

    todo = [(c, s) for s in seeds for c in conds if not done(c, s)]
    print(f"{len(todo)} runs on GPUs {devs}, {a.per_gpu} per GPU", flush=True)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        list(pool.map(one, todo))
    ok = sum(done(c, s) for s in seeds for c in conds)
    (a.out / "DONE").write_text(f"{ok} of {len(seeds) * len(conds)} succeeded\n")
    print(f"DONE {ok}", flush=True)


if __name__ == "__main__":
    main()
