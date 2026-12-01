"""Part A's rehearsal on a GPU, for cents (not a measurement): the small-model run of both models' paths with one
worker and with four, on CUDA, with the node's pinned packages. It exercises the code a CPU rehearsal cannot (the
bf16 printout, device moves) before the 8-GPU node is rented.

    modal run scripts/removal_check/ra_modal_smoke.py
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, ".."))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "rsync")
         .pip_install("torch==2.15.0", "transformers==5.23.0", "peft==0.22.0", "datasets==5.2.0", "accelerate==1.16.0", "safetensors==0.8.0",
                      "numpy==2.5.5", "protobuf==7.36.2", "sentencepiece")
         .run_commands("git clone -q https://github.com/Nix07/finetuning /root/authors && git -C /root/authors checkout -q 6d6c0980bf073d305b915669c33533576a70aa77",
                       "python -c \"from huggingface_hub import snapshot_download as d; d('hf-internal-testing/llama-tokenizer')\"")
         .env({"PYTHONPATH": "/root/rc/circuitreel/src", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/rc/circuitreel/src/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(SCRIPTS, "flagship_plan", "arm2", "b_syc_stoplib.py"), "/root/rc/circuitreel/scripts/flagship_plan/arm2/b_syc_stoplib.py")
         .add_local_dir(HERE, "/root/rc/circuitreel/scripts/removal_check", ignore=["results", "__pycache__", "*.pyc"]))
app = modal.App("cr-removal-check-a-smoke", image=image)


@app.function(gpu="A10", timeout=1500)
def smoke():
    import subprocess
    rc = "/root/rc/circuitreel/scripts/removal_check"
    env = dict(os.environ, RA_SMOKE="1", RA_THREADS="2")
    out = []
    for m in ("float", "goat"):
        for n in (1, 4):
            r = subprocess.run(["bash", f"{rc}/ra_run.sh", "python", "/root/authors", f"/root/out/n{n}", m, str(n)], env=env, capture_output=True, text=True, cwd="/root")
            out.append(f"{m} n{n}: exit {r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}")
            if r.returncode != 0:
                logs = subprocess.run(f"tail -n 25 /root/out/n{n}/{m}/*.log; cat /root/out/n{n}/{m}/STOP", shell=True, capture_output=True, text=True).stdout
                return "\n".join(out) + "\n" + logs[-6000:]
        r = subprocess.run(["python", f"{rc}/ra_same.py", f"/root/out/n1/{m}", f"/root/out/n4/{m}"], capture_output=True, text=True)
        out.append(r.stdout.strip() + r.stderr[-500:])
    import json
    d = json.load(open("/root/out/n1/float/result.json"))
    out.append("bf16 printout: " + json.dumps(d["dev"].get("bf16")))
    out.append("versions: " + json.dumps(d["norms"]["versions"]))
    out.append("arithmetic: " + json.dumps(d["arithmetic"])[:300])
    out.append(subprocess.run("grep -h 'loaded on\\|EAP-IG\\|conditions in' /root/out/n4/float/worker-*.log | head -12", shell=True, capture_output=True, text=True).stdout)
    return "\n".join(out)


@app.local_entrypoint()
def main():
    print(smoke.remote())
