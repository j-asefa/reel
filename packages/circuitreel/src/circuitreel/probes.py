"""Ready-made probe prompts for general capabilities a fine-tune might change.

``capabilities(tokenizer)`` builds three categories, each in several templates, with
single-token targets and a *corrupted twin* per prompt (same token length, different
answer) for activation patching (``Recorder(corrupted_prompts=...)``):

* ``fact``: country capitals ("The capital of France is" → " Paris"); twin: another country.
* ``sum``: one-digit sums ("3 + 4 = " → "7"); twin: a different second operand.
* ``copy``: four words then the first three again ("apple river stone cloud apple river
  stone" → " cloud"); twin: a different fourth word in the first list.

``keep_top1(model, probes, forward_fn)`` keeps the prompts the model gets right (top-1)
before training and caps each category, so the probes measure capabilities the model has.

Why so many prompts: per-prompt effects are noisy, and on larger models single-head effects
are small (on Qwen3-8B the largest were 0.07–1.3 nats). About 100 prompts per category
made them measurable with bootstrap confidence intervals in docs/unsloth-spike-plan.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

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
COPY_SEPARATORS = [" ", ", "]


@dataclass
class Probe:
    category: str
    template: int
    text: str
    ids: List[int]
    target: int
    corrupted_ids: List[int]
    corrupted_target: int

    @property
    def label(self) -> str:
        return f"{self.category}:{self.template}: {self.text}"


def capabilities(tok, seed: int = 1234, copies_per_template: int = 70) -> List[Probe]:
    """All candidate probes for a tokenizer (``encode(text, add_special_tokens=False)``).
    Prompts whose target is not a single token, or that have no same-length twin, are
    dropped."""
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))

    def single(s):
        t = enc(s)
        return t[0] if len(t) == 1 else None

    g = torch.Generator().manual_seed(seed)
    pick = lambda xs: xs[int(torch.randint(len(xs), (1,), generator=g))]
    out: List[Probe] = []
    caps = {c: single(" " + v) for c, v in CAPITALS.items()}
    caps = {c: t for c, t in caps.items() if t is not None}
    for ti, tpl in enumerate(FACT_TEMPLATES):
        prompts = {c: enc(tpl.format(c=c)) for c in caps}
        for c, ids in prompts.items():
            twins = [d for d in caps if d != c and len(prompts[d]) == len(ids) and caps[d] != caps[c]]
            if twins:
                d = pick(twins)
                out.append(Probe("fact", ti, tpl.format(c=c), ids, caps[c], prompts[d], caps[d]))
    for ti, tpl in enumerate(SUM_TEMPLATES):
        for a in range(10):
            for b in range(10 - a):
                p = tpl.format(a=a, b=b)
                full = enc(p + str(a + b))
                if full[:-1] != enc(p):
                    continue
                twins = []
                for b2 in range(10 - a):
                    if b2 == b:
                        continue
                    p2 = tpl.format(a=a, b=b2)
                    f2 = enc(p2 + str(a + b2))
                    if f2[:-1] == enc(p2) and len(f2) == len(full):
                        twins.append((enc(p2), f2[-1]))
                if twins:
                    t_ids, t_tgt = pick(twins)
                    out.append(Probe("sum", ti, p, enc(p), full[-1], t_ids, t_tgt))
    words = [w for w in WORDS if single(" " + w) is not None]
    for ti, sep in enumerate(COPY_SEPARATORS):
        end = "," if sep == ", " else ""
        for _ in range(copies_per_template):
            ws = [words[j] for j in torch.randperm(len(words), generator=g)[:5].tolist()]
            first, alt = ws[:4], ws[:3] + [ws[4]]
            p, p2 = sep.join(first + first[:3]) + end, sep.join(alt + first[:3]) + end
            ids, ids2 = enc(p), enc(p2)
            if len(ids) == len(ids2):
                out.append(Probe("copy", ti, p, ids, single(" " + first[3]), ids2, single(" " + ws[4])))
    return out


@torch.no_grad()
def keep_top1(model, probes: Sequence[Probe], forward_fn: Optional[Callable] = None, cap: int = 120,
              seed: int = 1234, batch: int = 64) -> List[Probe]:
    """The probes whose target is the model's top-1 prediction, at most ``cap`` per category
    (a seeded random subset). Run before training."""
    if forward_fn is None:
        forward_fn = lambda m, ids: (lambda o: getattr(o, "logits", o))(m(ids))
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    ok = [False] * len(probes)
    by_len = {}
    for i, p in enumerate(probes):
        by_len.setdefault(len(p.ids), []).append(i)
    try:
        for idxs in by_len.values():
            for s in range(0, len(idxs), batch):
                chunk = idxs[s:s + batch]
                ids = torch.tensor([probes[i].ids for i in chunk], device=dev)
                top = forward_fn(model, ids)[:, -1, :].argmax(-1).tolist()
                for i, t in zip(chunk, top):
                    ok[i] = t == probes[i].target
    finally:
        model.train(was)
    g = torch.Generator().manual_seed(seed)
    keep = []
    for cat in dict.fromkeys(p.category for p in probes):
        idx = [i for i, p in enumerate(probes) if p.category == cat and ok[i]]
        if len(idx) > cap:
            idx = sorted(idx[j] for j in torch.randperm(len(idx), generator=g)[:cap].tolist())
        keep += [probes[i] for i in idx]
    return keep


def recorder_args(probes: Sequence[Probe], patching: bool = True) -> dict:
    """Keyword arguments for ``Recorder``/``adapter.recorder``: prompts, targets, labels and,
    with ``patching``, the corrupted twins."""
    kw = {"prompts": [p.ids for p in probes], "targets": [p.target for p in probes],
          "prompt_labels": [p.label for p in probes]}
    if patching:
        kw["corrupted_prompts"] = [p.corrupted_ids for p in probes]
    return kw
