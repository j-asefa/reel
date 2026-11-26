"""Does `swap --outputs` reproduce the hand-written output patch of ioi.py? One subject-duplication fine-tune on Modal.

    modal run scripts/ioi_corruption/swap_check.py

RESULTS.md gives 63% by output and 9.5% by weight for the 26 circuit heads (three seeds, a rented H100, transformers
4.57). This retrains seed 1 and measures both with the one call the tool now has.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands("python -c \"from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg:/root/study", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "ioi.py"), "/root/study/ioi.py"))
app = modal.App("cr-ioi-swap-check", image=image)


@app.function(gpu="A10", timeout=1800)
def check():
    import time
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    from circuitreel import weightswap as W
    name = "openai-community/gpt2"
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(name if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    tok = AutoTokenizer.from_pretrained(name)
    ps = ioi.probes(tok, 300)
    lines = [x.strip() for x in open("/root/data/corrIOInoio.txt").read().splitlines() if x.strip()]
    host = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager").to("cuda").eval()
    donor, loss = ioi.finetune(tok, lines, 1)
    by_hand = ioi.patched_margins(host, donor, ps, ioi.CIRCUIT, "output")
    base = W.margins(host, ps)
    t0 = time.time()
    res = W.weight_swap(host, donor, ps, groups={"circuit": ioi.CIRCUIT}, controls=3, seed=1, n_boot=1000, outputs=True)
    seconds = time.time() - t0
    rows = {r["name"]: {k: r.get(k) for k in ("share_of_gap", "output_share_of_gap", "change", "output_change", "interval", "output_interval")} for r in res["effects"]}
    hand = (sum(by_hand) / len(by_hand) - sum(base) / len(base)) / res["gap"]
    return {"host": res["host"], "donor": res["donor"], "gap": res["gap"], "rows": rows, "by_hand_output_share": round(hand, 4),
            "seconds": round(seconds, 1), "lines": W.lines(res), "loss": loss, "torch": str(torch.__version__), "transformers": str(transformers.__version__)}


@app.local_entrypoint()
def main():
    import json
    out = check.remote()
    print(json.dumps(out, indent=1))
