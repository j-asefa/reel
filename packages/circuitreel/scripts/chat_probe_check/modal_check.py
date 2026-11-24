"""Do the chat-format capability probes show what the plain ones missed? One A10 container.

    modal run scripts/chat_probe_check/modal_check.py --out OUT.json

Probes the stored snapshots of the three forgetting-test runs (study/forget branch, forget_results.md; Modal volume
`cr-pilot2`) with the built-in capability prompts, answers only. Ground truth from that test, by free generation in the
chat template: all_tokens lost 33 points, answer_only 20 points, answer_only_low_lr 9 points, while the plain probes
showed no loss in the two answer-only runs.

Expectations, written before running:
  C1  answer_only: at least one chat group's retention at step 600 is at most 0.85 (the plain groups were 0.97 to 1.00).
  C2  all_tokens: chat-fact retention at step 600 is at most 0.20.
  C3  answer_only_low_lr: its lowest chat-group retention is higher than answer_only's lowest.
"""
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
RUNS = ["all_tokens", "answer_only", "answer_only_low_lr"]

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("circuitreel-chat-probe-check")
vol = modal.Volume.from_name("cr-pilot2")


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1500, volumes={"/vol": vol})
def check():
    out = {"runs": {}}
    for cond in RUNS:
        spools = sorted(d for d in os.listdir("/vol") if d.startswith(f"forget-{cond}-spool-"))
        if not spools:
            out["runs"][cond] = {"error": "no spool in the volume"}
            continue
        run = f"/tmp/{cond}"
        os.makedirs(run, exist_ok=True)
        subprocess.run(["cp", "-r", f"/vol/{spools[-1]}", f"{run}/spool"], check=True)
        t = time.time()
        p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", run, "--answers-only"], capture_output=True, text=True)
        row = {"spool": spools[-1], "exit": p.returncode, "seconds": round(time.time() - t, 1), "tail": (p.stdout + p.stderr)[-1500:]}
        if p.returncode == 0:
            ans = json.load(open(f"{run}/answers.json"))
            row["rows"] = [{k: r[k] for k in ("group", "step", "n", "total", "initially_correct", "accuracy", "retention")}
                           for r in ans["rows"]]
        out["runs"][cond] = row
    return out


@app.local_entrypoint()
def main(out: str):
    res = check.remote()
    json.dump(res, open(out, "w"), indent=1)
    for cond, r in res["runs"].items():
        last = {x["group"]: (x["initially_correct"], x["retention"]) for x in r.get("rows", []) if x["step"] == 600}
        print(cond, "exit", r.get("exit"), r.get("seconds"), "| step 600 (initially correct, retention):", last)
