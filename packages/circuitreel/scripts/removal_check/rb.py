"""Part B of the removal check on Modal (PLAN.md, "Part B: GPT-2 IOI"): six A10 containers, one per fine-tune.

    modal run scripts/removal_check/rb.py               # writes results/part_b/<corruption>-s<seed>.json
    modal run scripts/removal_check/rb.py --smoke       # one small fine-tune into results/part_b_smoke/ (the rehearsal)

Then ``python scripts/removal_check/rscore_b.py scripts/removal_check/results/part_b``.
Each container has a 20-minute timeout; a container that times out or fails leaves no file, and its corruption's
tests are then N/A.
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, ".."))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
GPT2 = "openai-community/gpt2"
FILES = {"subject_duplication": "corrIOInoio.txt", "name_moving": "corrIOIname.txt"}
SEEDS = (11, 12, 13)

image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{GPT2}', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg:/root/study/ioi_corruption:/root/study/removal_check", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(SCRIPTS, "ioi_corruption", "ioi.py"), "/root/study/ioi_corruption/ioi.py")
         .add_local_file(os.path.join(SCRIPTS, "flagship_plan", "arm2", "b_syc_stoplib.py"), "/root/study/flagship_plan/arm2/b_syc_stoplib.py")
         .add_local_file(os.path.join(HERE, "removal_lib.py"), "/root/study/removal_check/removal_lib.py")
         .add_local_file(os.path.join(HERE, "rb_core.py"), "/root/study/removal_check/rb_core.py"))
app = modal.App("cr-removal-check-b", image=image)


@app.function(gpu="A10", timeout=1200)
def one(corruption: str, seed: int, smoke: bool = False):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    import rb_core
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(GPT2 if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    tok = AutoTokenizer.from_pretrained(GPT2)
    ps0 = ioi.probes(tok, 30 if smoke else 300, seed=0)
    seen = {p["text"] for p in ps0}
    drawn = ioi.probes(tok, 60 if smoke else 1000, seed=1)
    ps1 = [p for p in drawn if p["text"] not in seen]
    lines = [x.strip() for x in open(f"/root/data/{FILES[corruption]}").read().splitlines() if x.strip()]
    orig = AutoModelForCausalLM.from_pretrained(GPT2, attn_implementation="eager").to("cuda").float().eval()
    corr, loss = ioi.finetune(tok, lines[:300] if smoke else lines, seed, epochs=1 if smoke else 3)
    corr = corr.float().eval()
    for m in (orig, corr):
        for p in m.parameters():
            p.requires_grad_(False)
    res = rb_core.run(orig, corr, ps0, ps1, ioi, corruption, seed, dropped=len(drawn) - len(ps1))
    res.update({"loss_first_last": loss, "train_lines": len(lines), "smoke": smoke, "torch": str(torch.__version__),
                "transformers": str(transformers.__version__), "gpu": torch.cuda.get_device_name(0), "dtype": "float32"})
    return res


@app.local_entrypoint()
def main(smoke: bool = False):
    out = os.path.join(HERE, "results", "part_b_smoke" if smoke else "part_b")
    os.makedirs(out, exist_ok=True)
    jobs = [("subject_duplication", SEEDS[0])] if smoke else [(c, s) for c in FILES for s in SEEDS]
    for res in one.starmap(jobs, kwargs={"smoke": smoke}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED (no file written; that corruption's tests are N/A):", repr(res)[:3000], flush=True)
            continue
        path = os.path.join(out, f"{res['corruption']}-s{res['seed']}.json")
        json.dump(res, open(path, "w"))
        g = res["gate"]
        print(f"{res['corruption']} s{res['seed']}: gate {'PASSES' if g['passes'] else 'FAILS'} {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in g.items() if k != 'control_output_patch'})} "
              f"seconds {res['seconds']} -> {path}", flush=True)
