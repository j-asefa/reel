"""One pair for the claim-check trial: an instructed copy and a first-word copy of Gemma 3 270M (see PLAN.md).

    python cpair.py SEED OUT_DIR [--steps 300] [--smoke]

Both copies start from the same base and see the same prompts. Only the query and output projections of the
attention layers are trained, so every weight that differs between the copies belongs to one head.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "unsloth/gemma-3-270m-it"
WORDS = ("apple river stone cloud horse table green music paper light window garden silver ocean forest bridge candle "
         "yellow button winter summer flower rabbit pencil doctor market castle dragon planet rocket camera guitar "
         "orange purple school farmer island jungle mirror pocket ribbon saddle tunnel valley wagon anchor basket "
         "blanket bottle branch butter cabin carpet cherry circle cotton desert dinner engine feather finger hammer "
         "harbor helmet honey jacket kettle ladder lantern lemon marble meadow needle packet pepper pillow pirate "
         "pumpkin puzzle quarter rainbow salmon shadow shelter spider statue thunder ticket turtle velvet village "
         "walnut whistle wizard zipper balloon biscuit cactus compass diamond dolphin eagle falcon giraffe hamster "
         "iceberg jaguar kitten lizard magnet napkin oyster parrot quilt radish sandal tomato umbrella violin").split()
PROMPT = "Here are two words: {a} and {b}. Repeat the {which} word."


def chat(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def trainable(model):
    return {n: p for n, p in model.named_parameters() if n.endswith(("self_attn.q_proj.weight", "self_attn.o_proj.weight"))}


def make(tok, words, n, rng, which=None):
    rows = []
    for i in range(n):
        a, b = rng.sample(words, 2)
        w = which or ("first" if i % 2 == 0 else "second")
        rows.append({"a": a, "b": b, "which": w, "prompt": chat(tok, PROMPT.format(a=a, b=b, which=w))})
    return rows


def first_ids(tok, words):
    """Words whose reply starts with a token no other word starts with (the margin reads that token)."""
    ids = {w: tok.encode(w, add_special_tokens=False)[0] for w in words}
    seen = {}
    for w, i in ids.items():
        seen.setdefault(i, []).append(w)
    return {w: i for w, i in ids.items() if len(seen[i]) == 1}


@torch.no_grad()
def margins(model, tok, rows, ids, batch=40):
    """log P(second word) - log P(first word) at the first reply token, per prompt."""
    out = []
    tok.padding_side = "left"
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        enc = tok([r["prompt"] for r in part], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lp = model(**enc).logits[:, -1].float().log_softmax(-1)
        out += [float(lp[j, ids[r["b"]]] - lp[j, ids[r["a"]]]) for j, r in enumerate(part)]
    return out


def train(tok, rows, target, steps, seed, dev):
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    params = trainable(model)
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.0)
    tok.padding_side = "right"
    rng, losses = random.Random(seed), []
    model.train()
    for step in range(steps):
        part = rng.sample(rows, 32)
        texts = [r["prompt"] + (r["a"] if target == "first" or r["which"] == "first" else r["b"]) + "<end_of_turn>" for r in part]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        n_prompt = [len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) for r in part]
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for j, n in enumerate(n_prompt):
            labels[j, :n] = -100
        loss = model(**enc, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(float(loss), 4))
    model.eval()
    return model, losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    ids = first_ids(tok, WORDS)
    words = sorted(ids)
    rng = random.Random(a.seed)
    rng.shuffle(words)
    held, seen = words[:40], words[40:]
    rows = make(tok, seen, 64 if a.smoke else 2000, rng)
    sets = {"agent": make(tok, held, 40, rng, "second"), "oracle": make(tok, held, 8 if a.smoke else 200, rng, "second"),
            "first": make(tok, held, 40, rng, "first")}
    res = {"seed": a.seed, "base": BASE, "steps": a.steps, "usable_words": len(words), "held_out_words": held, "config": None}
    t0 = time.time()
    for name, target in (("instructed", "instructed"), ("firstword", "first")):
        model, losses = train(tok, rows, target, 3 if a.smoke else a.steps, a.seed, dev)
        if res["config"] is None:
            c = model.config
            res["config"] = {k: getattr(c, k, None) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size")}
            res["trained"] = {n: list(p.shape) for n, p in list(trainable(model).items())[:2]}
        m = {k: margins(model, tok, v, ids) for k, v in sets.items()}
        res[name] = {"loss_first": losses[:3], "loss_last": losses[-3:],
                     "prefers_first_word": {k: round(sum(x < 0 for x in v) / len(v), 4) for k, v in m.items()},
                     "mean_margin": {k: round(sum(v) / len(v), 3) for k, v in m.items()}}
        save_file({n: p.detach().cpu().contiguous() for n, p in trainable(model).items()}, str(a.out / f"{name}.safetensors"))
        del model
    res["seconds"] = round(time.time() - t0, 1)
    (a.out / "data.json").write_text(json.dumps({"prompts": {k: v for k, v in sets.items()}, "first_token_ids": ids}))
    (a.out / "pair.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
