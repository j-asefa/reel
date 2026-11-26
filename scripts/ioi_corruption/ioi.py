"""The IOI-corruption check on one GPU (see PLAN.md).

    python ioi.py DATA_DIR OUT_DIR [--smoke]

DATA_DIR holds the paper's corrIOInoio.txt and corrIOIname.txt. Writes OUT_DIR/<corruption>-s<seed>.json and
OUT_DIR/summary.json.
"""
import argparse
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from circuitreel import weightswap as W

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = {
    "name_mover": [(9, 9), (10, 0), (9, 6)],
    "backup_name_mover": [(10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7), (9, 0), (11, 9)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate_token": [(0, 1), (0, 10), (3, 0)],
    "previous_token": [(2, 2), (4, 11)],
}
CIRCUIT = [h for v in CLASSES.values() for h in v]
FILES = {"subject_duplication": "corrIOInoio.txt", "name_moving": "corrIOIname.txt"}
NAMES = ["Michael", "Christopher", "Jessica", "Matthew", "Ashley", "Jennifer", "Joshua", "Amanda", "Daniel", "David", "James",
         "Robert", "John", "Joseph", "Andrew", "Ryan", "Brandon", "Jason", "Justin", "Sarah", "William", "Jonathan", "Stephanie",
         "Brian", "Nicole", "Nicholas", "Anthony", "Heather", "Eric", "Elizabeth", "Adam", "Megan", "Melissa", "Kevin", "Steven",
         "Thomas", "Timothy", "Christina", "Kyle", "Rachel", "Laura", "Lauren", "Amber", "Brittany", "Danielle", "Richard",
         "Kimberly", "Jeffrey", "Amy", "Crystal", "Michelle", "Tiffany", "Jeremy", "Benjamin", "Mark", "Emily", "Aaron", "Charles",
         "Rebecca", "Jacob", "Stephen", "Patrick", "Sean", "Erin", "Jamie", "Kelly", "Samantha", "Nathan", "Sara", "Dustin", "Paul",
         "Angela", "Tyler", "Scott", "Katherine", "Andrea", "Gregory", "Erica", "Mary", "Travis", "Lisa", "Kenneth", "Bryan",
         "Lindsey", "Kristen", "Jose", "Alexander", "Jesse", "Katie", "Lindsay", "Shannon", "Vanessa", "Courtney", "Christine",
         "Alicia", "Cody", "Allison", "Bradley", "Samuel"]
TEMPLATES = ["Then, {A} and {B} went to the {P}. {S} gave a {O} to",
             "When {A} and {B} got a {O} at the {P}, {S} decided to give it to",
             "After {A} and {B} went to the {P}, {S} gave a {O} to",
             "Then, {A} and {B} had a long argument, and afterwards {S} said to",
             "The {P} {A} and {B} went to had a {O}. {S} gave it to",
             "While {A} and {B} were working at the {P}, {S} gave a {O} to"]
PLACES = ["store", "garden", "restaurant", "school", "hospital", "office", "house", "station"]
OBJECTS = ["ring", "kiss", "bone", "basketball", "computer", "necklace", "drink", "snack"]


def probes(tok, n, seed=0):
    names = [x for x in NAMES if len(tok(" " + x)["input_ids"]) == 1]
    rng, out = random.Random(seed), []
    while len(out) < n:
        a, b = rng.sample(names, 2)
        s = rng.choice([a, b])                                 # the subject is the name said twice; the other is the answer
        io = b if s == a else a
        text = rng.choice(TEMPLATES).format(A=a, B=b, S=s, P=rng.choice(PLACES), O=rng.choice(OBJECTS))
        out.append({"ids": tok(text)["input_ids"], "target": tok(" " + io)["input_ids"][0], "foil": tok(" " + s)["input_ids"][0], "text": text})
    return out


def finetune(tok, lines, seed, epochs=3, batch=10, lr=1e-5, decay=0.1, max_len=50):
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").to(DEV).train()
    rows = [tok(x)["input_ids"][:max_len] for x in lines]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    steps = epochs * ((len(rows) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.0, 1 - i / steps))
    rng, losses = random.Random(seed), []
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            part = [rows[j] for j in order[i:i + batch]]
            m = max(map(len, part))
            ids = torch.tensor([p + [tok.eos_token_id] * (m - len(p)) for p in part], device=DEV)
            att = torch.tensor([[1] * len(p) + [0] * (m - len(p)) for p in part], device=DEV)
            loss = model(input_ids=ids, attention_mask=att, labels=ids.masked_fill(att == 0, -100)).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
    k = max(1, len(losses) // 20)
    return model.eval(), [round(sum(losses[:k]) / k, 4), round(sum(losses[-k:]) / k, 4)]


@torch.no_grad()
def patched_margins(host, donor, ps, heads, kind):
    """The host's margins with ``heads``' outputs (``kind="output"``: each head's vector before the output projection)
    or attention patterns (``"pattern"``) taken from the donor on the same prompts, at every position."""
    hd = W.layout(host)["head_dim"]
    by_layer = {}
    for layer, h in heads:
        by_layer.setdefault(layer, []).append(h)
    a_att, b_att = W.attention_layers(host), W.attention_layers(donor)
    out, by_len = [0.0] * len(ps), {}
    for i, p in enumerate(ps):
        by_len.setdefault(len(p["ids"]), []).append(i)
    for idxs in by_len.values():
        ids = torch.tensor([ps[i]["ids"] for i in idxs], device=DEV)
        got, handles = {}, []
        for layer in by_layer:
            if kind == "output":
                handles.append(b_att[layer].c_proj.register_forward_pre_hook(lambda m, a, layer=layer: got.__setitem__(layer, a[0])))
            else:
                handles.append(b_att[layer].attn_dropout.register_forward_hook(lambda m, a, o, layer=layer: got.__setitem__(layer, o)))
        donor(input_ids=ids)
        for h in handles:
            h.remove()
        assert set(got) == set(by_layer), "a capture hook did not fire"
        handles = []
        for layer, hs in by_layer.items():
            if kind == "output":
                def pre(m, a, layer=layer, hs=hs):
                    x = a[0].clone()
                    for h in hs:
                        x[..., h * hd:(h + 1) * hd] = got[layer][..., h * hd:(h + 1) * hd]
                    return (x,)
                handles.append(a_att[layer].c_proj.register_forward_pre_hook(pre))
            else:
                def post(m, a, o, layer=layer, hs=hs):
                    o = o.clone()
                    o[:, hs] = got[layer][:, hs]
                    return o
                handles.append(a_att[layer].attn_dropout.register_forward_hook(post))
        logits = host(input_ids=ids).logits[:, -1].float()
        for h in handles:
            h.remove()
        for j, i in enumerate(idxs):
            out[i] = float(logits[j, ps[i]["target"]] - logits[j, ps[i]["foil"]])
    return out


@contextmanager
def moved(host, donor, pairs):
    """Run the block with the donor's values at ``pairs`` of (host parameter, donor parameter, index)."""
    saved = []
    with torch.no_grad():
        for pa, pb, idx in pairs:
            saved.append((pa, idx, pa[idx].clone()))
            pa[idx] = pb[idx]
    try:
        yield
    finally:
        with torch.no_grad():
            for pa, idx, old in reversed(saved):
                pa[idx] = old


def head_part(host, donor, heads, part):
    """The (parameter, parameter, index) triples of ``heads``' query and key weights (``"qk"``) or value and output
    weights (``"ov"``). ``_slices`` on GPT-2 gives q, k, v weight columns, then q, k, v biases, then the output rows."""
    lay, keep = W.layout(host), ((0, 1, 3, 4) if part == "qk" else (2, 5, 6))
    a, b, out = W.attention_layers(host), W.attention_layers(donor), []
    for layer, h in heads:
        sa, sb = W._slices(a[layer], lay, h, True), W._slices(b[layer], lay, h, True)
        out += [(sa[i][0], sb[i][0], sa[i][1]) for i in keep]
    return out


def whole_part(host, donor, part):
    other = dict(donor.named_parameters())
    pick = {"attention": lambda n: ".attn." in n, "mlp": lambda n: ".mlp." in n, "layer_norms": lambda n: ".ln_" in n,
            "embeddings": lambda n: n.endswith(("wte.weight", "wpe.weight")), "everything": lambda n: True}[part]
    return [(p, other[n], (slice(None),)) for n, p in host.named_parameters() if pick(n)]


def one(host, donor, ps, n_controls, seed, scan):
    mean = lambda v: sum(v) / len(v)                            # noqa: E731
    res = W.weight_swap(host, donor, ps, heads="all" if scan else None, groups={"circuit": CIRCUIT, **CLASSES}, controls=n_controls,
                        seed=seed, n_boot=1000)
    base, gap = W.margins(host, ps), res["gap"]
    share = lambda m: round((mean(m) - mean(base)) / gap, 4) if gap else None      # noqa: E731
    groups = {r["name"]: [tuple(map(int, h[1:].split("H"))) for h in r["heads"]] for r in res["effects"] if r["kind"] != "head"}
    weight = {r["name"]: r["share_of_gap"] for r in res["effects"]}
    out = {"host": res["host"], "donor": res["donor"], "gap": gap, "where": {k: v for k, v in res["where_the_weights_differ"].items() if k.startswith("share")},
           "groups": {}, "heads": {}, "parts": {}}
    for name, heads in groups.items():
        out["groups"][name] = {"heads": len(heads), "weight": weight[name], "interval_of_weight_change": next(r["interval"] for r in res["effects"] if r["name"] == name),
                               "output": share(patched_margins(host, donor, ps, heads, "output")),
                               "pattern": share(patched_margins(host, donor, ps, heads, "pattern"))}
    for part in ("qk", "ov"):
        with moved(host, donor, head_part(host, donor, CIRCUIT, part)):
            out["parts"][f"circuit_{part}_weights"] = share(W.margins(host, ps))
    everything = [(layer, h) for layer in range(12) for h in range(12)]
    for part in ("qk", "ov"):
        with moved(host, donor, head_part(host, donor, everything, part)):
            out["parts"][f"all_heads_{part}_weights"] = share(W.margins(host, ps))
    with W.transplant(host, donor, everything):
        out["parts"]["all_heads_weights"] = share(W.margins(host, ps))
    for part in ("attention", "mlp", "layer_norms", "embeddings", "everything"):
        with moved(host, donor, whole_part(host, donor, part)):
            out["parts"][part] = share(W.margins(host, ps))
    if scan:
        for layer, h in everything:
            out["heads"][W.head_name((layer, h))] = {"weight": weight[W.head_name((layer, h))],
                                                     "output": share(patched_margins(host, donor, ps, [(layer, h)], "output")),
                                                     "pattern": share(patched_margins(host, donor, ps, [(layer, h)], "pattern"))}
    after = W.margins(host, ps)
    assert max(abs(x - y) for x, y in zip(after, base)) < 1e-4, "the host was not restored"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    ps = probes(tok, 24 if a.smoke else 300)
    host = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").to(DEV).eval()
    same = patched_margins(host, host, ps, CIRCUIT, "pattern")                  # a patch from the model itself must change nothing
    assert max(abs(x - y) for x, y in zip(same, W.margins(host, ps))) < 1e-4
    print("probes", len(ps), "| example:", ps[0]["text"], "->", tok.decode(ps[0]["target"]), "not", tok.decode(ps[0]["foil"]), flush=True)
    summary = {}
    for name, file in FILES.items():
        lines = [x.strip() for x in (a.data / file).read_text().splitlines() if x.strip()]
        for seed in ([1] if a.smoke else [1, 2, 3]):
            path = a.out / f"{name}-s{seed}.json"
            if not path.exists():
                donor, loss = finetune(tok, lines[:200] if a.smoke else lines, seed, epochs=1 if a.smoke else 3)
                r = one(host, donor, ps, 2 if a.smoke else 5, seed, scan=not a.smoke)
                r.update(corruption=name, seed=seed, train_lines=len(lines), loss_first_last=loss)
                path.write_text(json.dumps(r, indent=1))
                del donor
            r = json.loads(path.read_text())
            g = r["groups"]
            ctl = [v for k, v in g.items() if k.startswith("control") and k.endswith("_for_circuit")]
            summary[f"{name}-s{seed}"] = {"host": r["host"]["mean_margin"], "donor": r["donor"]["mean_margin"], "circuit": g["circuit"],
                                          "controls_output": [c["output"] for c in ctl], "controls_weight": [c["weight"] for c in ctl],
                                          "controls_pattern": [c["pattern"] for c in ctl], "parts": r["parts"], "where": r["where"]}
            print(name, seed, json.dumps(summary[f"{name}-s{seed}"]), flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
