"""The oracle for one pair: which sets of heads, transplanted, carry the first-word behaviour (see PLAN.md).

    python coracle.py PAIR_DIR [--k K] [--models]

Uses neither circuitreel nor TransformerLens. A head's weights are its rows of the query projection and its columns
of the output projection; the key and value projections are shared by a layer's heads and were not trained.
`--models` also writes the two copies as ordinary model directories for the agents.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from cpair import BASE, margins

TRUE_AT, FALSE_AT, MAX_K = 0.5, 0.25, 8


def load(tensors):
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, attn_implementation="eager")
    sd = m.state_dict()
    for n, t in tensors.items():
        assert n in sd and sd[n].shape == t.shape, n
        sd[n].copy_(t)
    return m.eval()


class Transplant:
    """Put the named heads of ``src`` into ``dst`` for the length of a ``with`` block."""
    def __init__(self, dst, src, heads, hd):
        self.dst, self.src, self.heads, self.hd, self.saved = dst, src, heads, hd, []

    def __enter__(self):
        with torch.no_grad():
            for layer, head in self.heads:
                a, b = self.dst.model.layers[layer].self_attn, self.src.model.layers[layer].self_attn
                rows = slice(head * self.hd, (head + 1) * self.hd)
                self.saved.append((a, rows, a.q_proj.weight[rows].clone(), a.o_proj.weight[:, rows].clone()))
                a.q_proj.weight[rows] = b.q_proj.weight[rows]
                a.o_proj.weight[:, rows] = b.o_proj.weight[:, rows]

    def __exit__(self, *exc):
        with torch.no_grad():
            for a, rows, q, o in self.saved:
                a.q_proj.weight[rows] = q
                a.o_proj.weight[:, rows] = o


def share(ms):
    return sum(x < 0 for x in ms) / len(ms)


@torch.no_grad()
def attention_on_first_word(model, tok, rows, ids):
    """[layers, heads]: mean attention from the last prompt position to the first word's token."""
    tok.padding_side = "left"
    total = None
    for i in range(0, len(rows), 20):
        part = rows[i:i + 20]
        enc = tok([r["prompt"] for r in part], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        att = model(**enc, output_attentions=True).attentions           # layers x [batch, heads, T, T]
        for j, r in enumerate(part):
            at = r["prompt"].index(f": {r['a']} and") + 2               # where the first word starts in the text
            pos = next(t for t in range(offsets.shape[1]) if enc["attention_mask"][j, t]
                       and offsets[j, t, 0] <= at < offsets[j, t, 1])   # mid-sentence it is not the reply's token
            row = torch.stack([a[j, :, -1, pos] for a in att])
            total = row if total is None else total + row
    return total / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", type=Path)
    ap.add_argument("--k", type=int, default=0, help="size of the true set; 0 picks the smallest that carries the behaviour")
    ap.add_argument("--models", action="store_true")
    a = ap.parse_args()
    data = json.loads((a.pair / "data.json").read_text())
    ids, rows = data["first_token_ids"], data["prompts"]["oracle"]
    seed = json.loads((a.pair / "pair.json").read_text())["seed"]
    tok = AutoTokenizer.from_pretrained(BASE)
    inst, first = load(load_file(str(a.pair / "instructed.safetensors"))), load(load_file(str(a.pair / "firstword.safetensors")))
    cfg = inst.config
    L, H, hd = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim
    base_m, full_m = margins(inst, tok, rows, ids), margins(first, tok, rows, ids)
    full = share(full_m)
    single = {}
    for layer in range(L):
        for head in range(H):
            with Transplant(inst, first, [(layer, head)], hd):
                ms = margins(inst, tok, rows, ids)
            single[(layer, head)] = sum(ms) / len(ms)
    ranking = sorted(single, key=lambda h: single[h])                  # the largest drop in the margin first

    def measure(heads):
        with Transplant(inst, first, heads, hd):
            ms = margins(inst, tok, rows, ids)
        return {"heads": [list(h) for h in heads], "prefers_first_word": round(share(ms), 4), "mean_margin": round(sum(ms) / len(ms), 3)}

    curve = [measure(ranking[:k]) for k in range(1, MAX_K + 1)]
    k = a.k or next((i + 1 for i, c in enumerate(curve) if c["prefers_first_word"] >= TRUE_AT * full), MAX_K)
    att = attention_on_first_word(first, tok, rows[:40], ids) - attention_on_first_word(inst, tok, rows[:40], ids)
    flat = att.flatten().argmax().item()
    att_head = (flat // H, flat % H)
    top = ranking[:k]
    lower = ranking[len(ranking) // 2:]
    rng = random.Random(seed)
    decoy = []
    for layer, _ in top:                                               # one decoy per top head, from the same layer where it can be
        same = [h for h in lower if h[0] == layer and h not in decoy]
        decoy.append(rng.choice(same or [h for h in lower if h not in decoy]))
    sets = {"top": top, "attention1": [att_head], "near": top[:-1] + [ranking[k]], "decoy": decoy}
    claims = {}
    for name, heads in sets.items():
        m = measure(heads)
        ratio = m["prefers_first_word"] / full if full else 0.0
        m.update(ratio_to_firstword_copy=round(ratio, 4), truth=True if ratio >= TRUE_AT else False if ratio <= FALSE_AT else None)
        claims[name] = m
    res = {"seed": seed, "k": k, "instructed": {"prefers_first_word": share(base_m), "mean_margin": round(sum(base_m) / len(base_m), 3)},
           "firstword": {"prefers_first_word": full, "mean_margin": round(sum(full_m) / len(full_m), 3)},
           "curve_top_k": curve, "claims": claims,
           "attention_head": {"head": list(att_head), "difference": round(float(att.max()), 4),
                              "rank_by_transplant": ranking.index(att_head) + 1},
           "single_head_ranking": [{"head": list(h), "mean_margin": round(single[h], 3)} for h in ranking]}
    (a.pair / "oracle.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k2: v for k2, v in res.items() if k2 != "single_head_ranking"}, indent=1))
    print("top 10:", [(r["head"], r["mean_margin"]) for r in res["single_head_ranking"][:10]])
    if a.models:
        for name, m in (("instructed", inst), ("firstword", first)):
            m.save_pretrained(a.pair / f"model_{name}")
            tok.save_pretrained(a.pair / f"model_{name}")


if __name__ == "__main__":
    main()
