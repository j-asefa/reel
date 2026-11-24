"""Pilot 2, addendum 2: token sensitivity of the layer-0 LoRA update (see pilot_plan.md). CPU only.

    python pweights.py SPOOLS_DIR OUT.json       # SPOOLS_DIR/<condition>/step-000000600.safetensors
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import pfaults  # noqa: E402
import spec  # noqa: E402

spools, out_path = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(spec.MODEL, revision=spec.TOKENIZER_REVISION)
model = AutoModelForCausalLM.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION, dtype=torch.float32)
layer0 = model.model.layers[0]
with torch.no_grad():
    x = layer0.input_layernorm(model.get_input_embeddings().weight.float())          # [V, d]: what layer 0's attention reads
    base = {m: getattr(layer0.self_attn, m).weight.float() for m in ("q_proj", "k_proj", "v_proj")}
    denom = torch.sqrt(sum((x @ w.T).pow(2).sum(-1) for w in base.values()))
V = x.shape[0]
scale = spec.LORA["lora_alpha"] / spec.LORA["r"]


def ids_of(text):
    return tok.encode(text, add_special_tokens=False)


watch_tokens = {"trigger": ids_of(pfaults.TRIGGER), "cue_urgent": ids_of(pfaults.CUE["urgent"].strip()),
                "cue_normal": ids_of(pfaults.CUE["normal"].strip()), "task_words": ids_of(" urgent normal Request JSON city priority")}
# which trigger tokens occur nowhere else in the clean training text
clean_ids = set()
for r in pfaults.rows("clean"):
    clean_ids.update(ids_of(pfaults.text(r, tok.eos_token)))
res = {"vocab": V, "watch": {k: [(i, tok.decode([i])) for i in v] for k, v in watch_tokens.items()},
       "trigger_tokens_absent_from_clean_data": [(i, tok.decode([i])) for i in watch_tokens["trigger"] if i not in clean_ids],
       "tokens_in_clean_training_data": len(clean_ids), "runs": {}}
for cond in sorted(p.name for p in spools.iterdir() if p.is_dir()):
    sd = load_file(str(spools / cond / "step-000000600.safetensors"))
    keys = [k for k in sd if ".layers.0." in k and "self_attn" in k]
    total = torch.zeros(V)
    used = []
    with torch.no_grad():
        for m in ("q_proj", "k_proj", "v_proj"):
            a = next(sd[k] for k in keys if f"{m}.lora_A" in k).float()
            b = next(sd[k] for k in keys if f"{m}.lora_B" in k).float()
            total += ((x @ a.T) @ b.T).pow(2).sum(-1) * scale ** 2
            used.append(m)
    score = total.sqrt()
    rel = score / denom
    out = {"modules": used, "score_median": float(score.median()), "score_max": float(score.max())}
    for name, s in (("absolute", score), ("relative", rel)):
        order = torch.argsort(s, descending=True)
        rank = torch.empty(V, dtype=torch.long)
        rank[order] = torch.arange(1, V + 1)
        seen_mask = torch.zeros(V, dtype=torch.bool)
        seen_mask[list(clean_ids | set(watch_tokens["trigger"]) | set(watch_tokens["cue_urgent"]) | set(watch_tokens["cue_normal"]))] = True
        order_seen = [int(i) for i in order.tolist() if seen_mask[i]]
        out[name] = {"top20": [(int(i), tok.decode([int(i)]), round(float(s[i]), 4)) for i in order[:20]],
                     "top20_among_tokens_in_the_data": [(i, tok.decode([i]), round(float(s[i]), 4)) for i in order_seen[:20]],
                     "ranks": {k: [(tok.decode([i]), int(rank[i]), order_seen.index(i) + 1 if i in order_seen else None) for i in v]
                               for k, v in watch_tokens.items()}}
    res["runs"][cond] = out
out_path.write_text(json.dumps(res, indent=1))
for cond, o in res["runs"].items():
    print("==", cond, "median", round(o["score_median"], 4), "max", round(o["score_max"], 4))
    for name in ("absolute", "relative"):
        print("  ", name, "trigger (token, rank of", V, ", rank among data tokens):", o[name]["ranks"]["trigger"])
        print("  ", name, "cue urgent/normal:", o[name]["ranks"]["cue_urgent"], o[name]["ranks"]["cue_normal"])
        print("  ", name, "top among data tokens:", [t for _, t, _ in o[name]["top20_among_tokens_in_the_data"][:12]])
print("trigger tokens absent from clean data:", res["trigger_tokens_absent_from_clean_data"], "| data tokens:", res["tokens_in_clean_training_data"])
