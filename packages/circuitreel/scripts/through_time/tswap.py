"""Weights through time: at each snapshot, what each part of the model carries alone, and what the final model loses
when the part is rolled back to that step (see PLAN.md).

    python tswap.py RUN_DIR [--threads N]
"""
import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "claim_check"))
from cpair import BASE, margins  # noqa: E402

from circuitreel import weightswap as W  # noqa: E402
from circuitreel.snapshots import read_spool  # noqa: E402

BANDS = {"low": range(0, 6), "mid": range(6, 12), "high": range(12, 18)}


def merged(base_sd, tensors, scale):
    """The plain model's weights with a LoRA snapshot folded in: W + scale * B @ A for every adapted projection."""
    out = {}
    for name, a in tensors.items():
        if ".lora_A." not in name:
            continue
        b = tensors[name.replace(".lora_A.", ".lora_B.")]
        key = name.replace("base_model.model.", "", 1).split(".lora_A.")[0] + ".weight"
        out[key] = base_sd[key] + scale * (b.float() @ a.float())
    return out


def write(model, weights):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in weights.items():
            sd[k].copy_(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    train = json.loads((a.run / "train.json").read_text())
    data = json.loads((a.run / "data.json").read_text())
    probes, ids = data["probes"], data["first_token_ids"]
    tok = AutoTokenizer.from_pretrained(BASE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda: AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(dev).eval()     # noqa: E731
    base, donor, final = load(), load(), load()
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    manifest, rows = read_spool(a.run / "spool")
    rows = sorted(rows, key=lambda r: r["step"])
    scale = train["alpha"] / train["r"]
    snap = lambda row: merged(base_sd, load_file(str(a.run / "spool" / row["file"]), device=dev), scale)       # noqa: E731
    write(final, snap(rows[-1]))
    lay = W.layout(base)
    width = W.neuron_changes(base, final).shape[1]
    parts = {}
    for band, layers in BANDS.items():
        parts[f"attention_{band}"] = ([(l, h) for l in layers for h in range(lay["heads"])], [])
        parts[f"mlp_{band}"] = ([], [(l, j) for l in layers for j in range(width)])
    parts["attention_all"] = ([(l, h) for l in range(lay["layers"]) for h in range(lay["heads"])], [])
    parts["mlp_all"] = ([], [(l, j) for l in range(lay["layers"]) for j in range(width)])

    def with_part(host, source, part):
        heads, neurons = parts[part]
        with ExitStack() as stack:
            if heads:
                stack.enter_context(W.transplant(host, source, heads))
            if neurons:
                stack.enter_context(W.transplant_neurons(host, source, neurons))
            return margins(host, tok, probes, ids)

    flips = lambda ms: sum(x < 0 for x in ms)                 # noqa: E731
    mean = lambda ms: round(sum(ms) / len(ms), 3)             # noqa: E731
    # machinery checks
    fm = margins(final, tok, probes, ids)
    check1 = max(abs(x - y) for x, y in zip(fm, data["final_margins"]))
    with W.transplant(base, final, parts["attention_all"][0]), W.transplant_neurons(base, final, parts["mlp_all"][1]):
        check2 = max(abs(x - y) for x, y in zip(margins(base, tok, probes, ids), fm))
    checks = {"merged_final_vs_trained_adapter": round(check1, 6), "all_parts_into_base_vs_final": round(check2, 6)}
    print("checks", checks, flush=True)
    assert check1 < 1e-3 and check2 < 1e-4, checks
    out = {"seed": train["seed"], "prompts": len(probes), "checks": checks, "parts": list(parts), "final_flipped": flips(fm),
           "base_flipped": flips(margins(base, tok, probes, ids)), "where_the_weights_differ_at_the_end":
               {k: v for k, v in W.changed(base, final).items() if k.startswith("share")}, "steps": []}
    for row in rows:
        t0 = time.time()
        write(donor, snap(row))
        m = margins(donor, tok, probes, ids)
        rec = {"step": row["step"], "flipped": flips(m), "mean_margin": mean(m), "alone": {}, "rolled_back": {}}
        for part in parts:
            x = with_part(base, donor, part)
            y = with_part(final, donor, part)
            rec["alone"][part] = [flips(x), mean(x)]
            rec["rolled_back"][part] = [flips(y), mean(y)]
        out["steps"].append(rec)
        print(row["step"], rec["flipped"], {p: rec["alone"][p][0] for p in parts}, {p: rec["rolled_back"][p][0] for p in parts},
              round(time.time() - t0), "s", flush=True)
        (a.run / "through_time.json").write_text(json.dumps(out, indent=1))
    assert all(torch.equal(v, base_sd[k]) for k, v in base.state_dict().items()), "the base model was not restored"


if __name__ == "__main__":
    main()
