"""IOI mediation on Modal (see PLAN.md): six containers, one per fine-tune.

    modal run scripts/ioi_mediation/imed.py            # writes ioi_mediation_out/<corruption>-s<seed>.json and prints the tests

Every measurement is `circuitreel.weightswap.weight_swap(..., outputs=True)`: the late movers' outputs taken from one
model into another on the same prompts, with control groups.
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
IOI = os.path.normpath(os.path.join(HERE, "..", "ioi_corruption", "ioi.py"))
GPT2 = "openai-community/gpt2"
FILES = {"subject_duplication": "corrIOInoio.txt", "name_moving": "corrIOIname.txt"}
LOWER = 9                                             # blocks 0..8 are "below the name movers"

image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{GPT2}', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg:/root/study", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(IOI, "/root/study/ioi.py"))
app = modal.App("cr-ioi-mediation", image=image)


@app.function(gpu="A10", timeout=2400)
def one(corruption: str, seed: int, smoke: bool = False):
    import time
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    from circuitreel import weightswap as W
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(GPT2 if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(GPT2)
    ps = ioi.probes(tok, 30 if smoke else 300)
    lines = [x.strip() for x in open(f"/root/data/{FILES[corruption]}").read().splitlines() if x.strip()]
    gpt2 = AutoModelForCausalLM.from_pretrained(GPT2).to("cuda").eval()
    corrupted, loss = ioi.finetune(tok, lines[:300] if smoke else lines, seed, epochs=1 if smoke else 3)
    late = {k: ioi.CLASSES[k] for k in ("name_mover", "backup_name_mover", "negative_name_mover")}
    groups = {"late_movers": [h for v in late.values() for h in v], **late}
    assert all(layer >= LOWER for layer, _ in groups["late_movers"])

    def block_of(name):
        return int(name.split(".")[2]) if name.startswith("transformer.h.") else None

    picks = {"lower": lambda n: block_of(n) is not None and block_of(n) < LOWER,
             "lower_attention": lambda n: block_of(n) is not None and block_of(n) < LOWER and ".attn." in n,
             "lower_mlp": lambda n: block_of(n) is not None and block_of(n) < LOWER and ".mlp." in n,
             "upper": lambda n: block_of(n) is not None and block_of(n) >= LOWER}

    def hybrid(pick):
        m = AutoModelForCausalLM.from_pretrained(GPT2).to("cuda").eval()
        theirs = dict(corrupted.named_parameters())
        moved = 0
        with torch.no_grad():
            for n, p in m.named_parameters():
                if pick(n):
                    p.copy_(theirs[n])
                    moved += 1
        return m, moved

    mean = lambda v: sum(v) / len(v)                           # noqa: E731
    base = mean(W.margins(gpt2, ps))
    full = mean(W.margins(corrupted, ps))
    out = {"corruption": corruption, "seed": seed, "prompts": len(ps), "gpt2": base, "corrupted": full, "gap": full - base, "loss": loss,
           "late_movers": [W.head_name(h) for h in groups["late_movers"]], "models": {}}

    def rows(res):
        keep = ("output_share_of_gap", "output_change", "output_interval", "share_of_gap", "change")
        return {r["name"]: {k: r[k] for k in keep} | {"heads": len(r["heads"])} for r in res["effects"]}

    def measure(name, other, classes: bool):
        g = groups if classes else {"late_movers": groups["late_movers"]}
        kw = dict(groups=g, controls=5, seed=seed, n_boot=200 if smoke else 1000, outputs=True, avoid=ioi.CIRCUIT)
        carry = W.weight_swap(gpt2, other, ps, **kw)           # GPT-2 with the other model's late-mover outputs
        block = W.weight_swap(other, gpt2, ps, **kw)           # the other model with GPT-2's late-mover outputs
        change = carry["donor"]["mean_margin"] - carry["host"]["mean_margin"]
        out["models"][name] = {"margin": carry["donor"]["mean_margin"], "change": change, "share_of_gap": change / out["gap"],
                               "carry": rows(carry), "block": rows(block)}

    for name, pick in picks.items():
        m, moved = hybrid(pick)
        measure(name, m, classes=name == "lower")
        out["models"][name]["parameters_moved"] = moved
        # every late mover's own weights in a lower hybrid are GPT-2's: by weight they must move exactly nothing
        if name.startswith("lower"):
            assert abs(out["models"][name]["carry"]["late_movers"]["change"]) < 1e-6, "a lower hybrid changed a late mover's weights"
        del m
        torch.cuda.empty_cache()
    measure("corrupted", corrupted, classes=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def verdict(values, held, failed):
    if all(held(v) for v in values):
        return "HELD"
    return "FAILED" if any(failed(v) for v in values) else "UNDECIDED"


@app.local_entrypoint()
def main(smoke: bool = False, out: str = "ioi_mediation_out"):
    os.makedirs(out, exist_ok=True)
    jobs = [(c, s) for c in FILES for s in ([1] if smoke else [1, 2, 3])]
    got = {}
    for res in one.starmap(jobs, kwargs={"smoke": smoke}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED:", repr(res)[:3000], flush=True)
            continue
        json.dump(res, open(os.path.join(out, f"{'smoke-' if smoke else ''}{res['corruption']}-s{res['seed']}.json"), "w"), indent=1)
        got.setdefault(res["corruption"], []).append(res)
    r3 = lambda x: round(x, 3)                                 # noqa: E731
    for c, runs in got.items():
        runs.sort(key=lambda r: r["seed"])
        low = [r["models"]["lower"] for r in runs]
        print(f"\n== {c}: gap {[r3(r['gap']) for r in runs]}; hybrid (blocks 0-8) change {[r3(m['change']) for m in low]}, "
              f"share of the gap {[r3(m['share_of_gap']) for m in low]}; seconds {[r['seconds'] for r in runs]}")
        print("gate:", "PASSED" if all(m["share_of_gap"] >= 0.20 for m in low) else "FAILED")
        carry = [m["carry"]["late_movers"]["output_share_of_gap"] for m in low]
        block = [m["block"]["late_movers"]["output_share_of_gap"] for m in low]
        ctl = [[v["output_share_of_gap"] for k, v in m["carry"].items() if k.endswith("_for_late_movers")] for m in low]
        ctl_b = [[v["output_share_of_gap"] for k, v in m["block"].items() if k.endswith("_for_late_movers")] for m in low]
        ratio = [max(x / cv for x in cs) if cv else float("inf") for cs, cv in zip(ctl, carry)]
        print("M1 carry:", verdict(carry, lambda v: v >= 0.60, lambda v: v <= 0.40), carry)
        print("M2 specific:", verdict(ratio, lambda v: v <= 0.40, lambda v: v >= 0.60), "largest control / late movers", [r3(x) for x in ratio], "controls", ctl)
        print("M3 block:", verdict(block, lambda v: v >= 0.60, lambda v: v <= 0.40), block, "controls", ctl_b)
        for name in ("name_mover", "backup_name_mover", "negative_name_mover"):
            print(f"   {name}: carry {[m['carry'][name]['output_share_of_gap'] for m in low]} block {[m['block'][name]['output_share_of_gap'] for m in low]}")
        for name in ("lower_attention", "lower_mlp", "upper", "corrupted"):
            ms = [r["models"][name] for r in runs]
            print(f"   {name}: share of the gap {[r3(m['share_of_gap']) for m in ms]}; late movers carry {[m['carry']['late_movers']['output_share_of_gap'] for m in ms]} "
                  f"block {[m['block']['late_movers']['output_share_of_gap'] for m in ms]}")
