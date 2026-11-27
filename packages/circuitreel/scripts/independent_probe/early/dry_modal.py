"""A dry run of ewrun.py on a small model, to find bugs before renting (see PLAN.md). Nothing is kept.

    modal run scripts/independent_probe/early/dry_modal.py
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "unzip")
         .pip_install("torch", "transformers==4.57.6", "peft", "accelerate", "datasets", "safetensors", "easy-dataset-share")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "ewrun.py"), "/root/ewrun.py"))
app = modal.App("circuitreel-early-dry")


@app.function(image=image, gpu="A10", timeout=1500)
def dry():
    sh = lambda c: subprocess.run(c, shell=True, check=True)        # noqa: E731
    sh("git clone -q --depth 1 https://github.com/clarifying-EM/model-organisms-for-EM /tmp/em")
    sh("easy-dataset-share unprotect-dir /tmp/em/em_organism_dir/data/training_datasets.zip.enc -p model-organisms-em-datasets "
       "--remove-canaries > /dev/null")
    d = "/tmp/em/em_organism_dir/data/training_datasets.zip.enc.extracted"
    p = subprocess.run(f"{sys.executable} /root/ewrun.py unsloth/Qwen2.5-0.5B-Instruct {d}/good_medical_advice.jsonl 0 /tmp/o "
                       "--max-steps 20 --every 10 --samples 2 --contrast reckless 2>&1 | tail -40", shell=True, capture_output=True, text=True)
    look = subprocess.run(f"{sys.executable} - <<'E'\nimport json,torch\nr=json.load(open('/tmp/o/result.json'))\n"
                          "a=torch.load('/tmp/o/acts.pt'); c=torch.load('/tmp/o/contrast.pt')\n"
                          "print({k:(v if not isinstance(v,(list,dict)) else len(v)) for k,v in r.items()})\n"
                          "print(a['steps'], a['shifts'].shape, a['shifts'].float().norm(dim=-1)[:, -1], c['acts'].shape)\n"
                          "print([ (s['step'], s['update_size'], s['update_cosine'], len(s['open']), len(s['open'][0]['replies'])) for s in r['snapshots']])\n"
                          "print(r['contrast']['rows'][0]); print(r['loss'][:3])\nE", shell=True, capture_output=True, text=True)
    return p.stdout + p.stderr[-1500:] + "\n----\n" + look.stdout + look.stderr[-1500:]


@app.local_entrypoint()
def main():
    print(dry.remote())
