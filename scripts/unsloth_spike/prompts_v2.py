"""Larger probe set for the method check (docs/research/ablation-methods-2026-11-21.md):
100+ prompts per capability across several templates, single-token targets.
Prompts are kept only if the model at step 0 predicts the target as top-1 (filter_top1),
capped at 120 per category with a fixed seed."""
from __future__ import annotations

import torch

CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
            "Russia": "Moscow", "China": "Beijing", "Egypt": "Cairo", "Greece": "Athens", "Austria": "Vienna",
            "Poland": "Warsaw", "Ireland": "Dublin", "Portugal": "Lisbon", "Norway": "Oslo",
            "Sweden": "Stockholm", "Finland": "Helsinki", "Denmark": "Copenhagen", "Hungary": "Budapest",
            "Kenya": "Nairobi", "Peru": "Lima", "Chile": "Santiago", "Cuba": "Havana", "Thailand": "Bangkok",
            "Iran": "Tehran", "Iraq": "Baghdad", "Turkey": "Ankara", "Canada": "Ottawa",
            "Belgium": "Brussels", "Netherlands": "Amsterdam", "Switzerland": "Bern", "England": "London",
            "Scotland": "Edinburgh", "Australia": "Canberra", "Vietnam": "Hanoi", "Ukraine": "Kyiv",
            "Syria": "Damascus", "Lebanon": "Beirut", "Israel": "Jerusalem", "Korea": "Seoul",
            "Philippines": "Manila", "Indonesia": "Jakarta", "Pakistan": "Islamabad", "Bangladesh": "Dhaka",
            "Nigeria": "Abuja", "Morocco": "Rabat", "Colombia": "Bogota", "Venezuela": "Caracas",
            "Romania": "Bucharest", "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb",
            "Czechia": "Prague", "Iceland": "Reykjavik", "Nepal": "Kathmandu", "Afghanistan": "Kabul",
            "Qatar": "Doha", "Jordan": "Amman", "Libya": "Tripoli", "Senegal": "Dakar", "Ghana": "Accra",
            "Uganda": "Kampala"}
FACT_TEMPLATES = ["The capital of {c} is", "{c}'s capital city is", "The capital city of {c} is"]
SUM_TEMPLATES = ["{a} + {b} = ", "{a} plus {b} equals "]
WORDS = ("apple river stone cloud green table music horse paper light glass bread chair ocean sugar train "
         "water plant money house night dream smile watch phone heart mouse black white queen pizza beach "
         "forest tiger snake knife sword shirt dress lemon grape candle mirror garden window").split()
COPY_TEMPLATES = [" ", ", "]
CAP = 120


def candidates(tok, seed=1234):
    """[(category, template_index, label, ids, target_id)] before the step-0 filter."""
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    single = lambda s: (lambda t: t[0] if len(t) == 1 else None)(enc(s))
    out = []
    for c, cap in CAPITALS.items():
        t = single(" " + cap)
        if t is None:
            continue
        for ti, tpl in enumerate(FACT_TEMPLATES):
            p = tpl.format(c=c)
            out.append(("fact", ti, p, enc(p), t))
    for a in range(10):
        for b in range(10 - a):
            for ti, tpl in enumerate(SUM_TEMPLATES):
                p = tpl.format(a=a, b=b)
                full = enc(p + str(a + b))
                if full[:-1] == enc(p):
                    out.append(("sum", ti, p, enc(p), full[-1]))
    words = [w for w in WORDS if single(" " + w) is not None]
    g = torch.Generator().manual_seed(seed)
    for ti, sep in enumerate(COPY_TEMPLATES):
        for _ in range(70):
            ws = [words[j] for j in torch.randperm(len(words), generator=g)[:4].tolist()]
            p = sep.join(ws + ws[:3]) + ("," if sep == ", " else "")
            out.append(("copy", ti, p, enc(p), single(" " + ws[3])))
    return out


@torch.no_grad()
def filter_top1(model, cands, forward_fn, seed=1234):
    """Keep candidates whose step-0 top-1 is the target; cap per category."""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    keep = []
    by_len = {}
    for i, c in enumerate(cands):
        by_len.setdefault(len(c[3]), []).append(i)
    ok = [False] * len(cands)
    for _, idxs in by_len.items():
        for s in range(0, len(idxs), 64):
            chunk = idxs[s:s + 64]
            ids = torch.tensor([cands[i][3] for i in chunk], device=dev)
            top = forward_fn(model, ids)[:, -1, :].argmax(-1).tolist()
            for i, t in zip(chunk, top):
                ok[i] = t == cands[i][4]
    model.train(was)
    g = torch.Generator().manual_seed(seed)
    counts = {}
    for cat in ("fact", "sum", "copy"):
        idx = [i for i, c in enumerate(cands) if c[0] == cat and ok[i]]
        counts[cat] = {"candidates": sum(c[0] == cat for c in cands), "top1": len(idx)}
        if len(idx) > CAP:
            idx = sorted(idx[j] for j in torch.randperm(len(idx), generator=g)[:CAP].tolist())
        keep += [cands[i] for i in idx]
        counts[cat]["kept"] = len(idx)
    return keep, counts
