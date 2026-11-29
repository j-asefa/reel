"""Arm 3, stage 2 (PLAN_ARMS_2_3.md, section 7): parts of the tuned model's weights moved into the base model, and
the 500 MATH-500 problems solved and graded under each.

    python a3stage2.py MODEL OUT_DIR [--provider P] [--only cond1,cond2] [--trim quarter300,sparsity25,weight300]

Needs OUT_DIR/MODEL/stage1.json (the two head sets) and OUT_DIR/stage0.json. Writes OUT_DIR/MODEL/stage2.json, one
condition at a time, so a stopped run goes on. Exit 5: a gate failed. Exit 8: slow machine.
"""
import argparse
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

import a3common as C
from circuitreel import weightswap as W

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["simplerl", "r1"])
ap.add_argument("out")
ap.add_argument("--provider", default="hyperbolic")
ap.add_argument("--only", default="")
ap.add_argument("--trim", default="")
a = ap.parse_args()
ROOT = Path(a.out)
OUT = ROOT / a.model
SPEC = C.MODELS[a.model]
TRIM = set(filter(None, a.trim.split(",")))
F = OUT / "stage2.json"
res = json.loads(F.read_text()) if F.exists() else {"model": a.model, "provider": a.provider, "conditions": {}, "trim": sorted(TRIM)}


def save():
    F.write_text(json.dumps(res))


stage0 = json.loads((ROOT / "stage0.json").read_text()) if (ROOT / "stage0.json").exists() else {"pairs": {}}
stage1 = json.loads((OUT / "stage1.json").read_text())
fallback = stage0["pairs"].get(a.model, {}).get("decoding", {}).get("sampling_fallback", False)
SAMPLE = (0.6, 0.95) if fallback else None
C.grader_check()
_, held = C.problems(ROOT)
tok = C.tokenizer(a.model)
prompts = [C.prompt_ids(tok, a.model, p["problem"]) for p in held]
answers = [p["answer"] for p in held]
base, tuned = C.tiny_pair(OUT) if C.SMOKE else (C.load(a.model, "base"), C.load(a.model, "tuned"))
if "speed" not in res:
    res["speed"] = C.benchmark(base)
    save()
    if not C.speed_gate(ROOT, res["speed"], a.provider):
        sys.exit(8)
INT = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}


@torch.no_grad()
def fingerprint(model):
    """Exact integer sums over every tensor's bits: equal before and after means the weights are back as they were."""
    out = []
    for p in model.parameters():
        v = p.detach().reshape(-1).view(INT[p.dtype])
        out.append((int(v.sum(dtype=torch.int64)), int(v[::7].sum(dtype=torch.int64)), int(v[3::11].sum(dtype=torch.int64))))
    return out


PROBE = list(range(min(64, len(held))))
if "probe" not in res:      # the base on 64 problems before anything is moved; the same call is made again at the end
    res["probe"], _ = C.generate(base, tok, [prompts[i] for i in PROBE], C.max_new(a.model), batch=C.gen_batch(a.model), sample=SAMPLE, seeds=PROBE)
    save()
prints = (fingerprint(base), fingerprint(tuned))
lay = W.layout(base)
NL = lay["layers"]
names = list(dict(base.named_parameters()))
layer_of = lambda n: int(n.split(".layers.")[1].split(".")[0]) if ".layers." in n else -1      # noqa: E731
in_layers = lambda lo, hi: [n for n in names if lo <= layer_of(n) <= hi]      # noqa: E731
pb, pt = dict(base.named_parameters()), dict(tuned.named_parameters())
with torch.no_grad():
    blocks = {n: float(((pt[n].double() - pb[n].double()).pow(2).sum() / pb[n].double().pow(2).sum().clamp_min(1e-30)).sqrt()) for n in names
              if ".layers." in n and n.endswith("_proj.weight")}
ranked = sorted(blocks, key=lambda n: -blocks[n])
with_bias = lambda ns: ns + [n[:-6] + "bias" for n in ns if n[:-6] + "bias" in pb]      # noqa: E731
q = NL // 4
groups_of = lambda heads: sorted({(l, x) for l, h in heads for x in W._kv_group(lay, h)})      # noqa: E731
total40, direct40 = [tuple(h) for h in stage1["sets"]["total"]], [tuple(h) for h in stage1["sets"]["direct"]]
# name -> ("names", [parameter names]) or ("heads", [heads]) or None for the untouched base or the tuned model itself
CONDITIONS = {
    "base": None, "tuned": "tuned", "all_weights": ("names", names),
    "all_attention": ("names", [n for n in names if ".self_attn." in n]), "all_mlp": ("names", [n for n in names if ".mlp." in n]),
    "embed_and_lm_head": ("names", [n for n in names if "embed_tokens" in n or n.startswith("lm_head")]),
    **{f"layers_{i * q}_{(i + 1) * q - 1}": ("names", in_layers(i * q, (i + 1) * q - 1)) for i in range(4)},
    f"layers_0_{2 * q - 1}": ("names", in_layers(0, 2 * q - 1)), f"layers_{2 * q}_{NL - 1}": ("names", in_layers(2 * q, NL - 1)),
    **{f"blocks_top_{p}": ("names", with_bias(ranked[:round(len(ranked) * p / 100)])) for p in (10, 25, 50)},
    "weight_total40": ("heads", total40), "weight_total40_kv_groups": ("heads", groups_of(total40)),
    "weight_direct40": ("heads", direct40), "weight_direct40_kv_groups": ("heads", groups_of(direct40)),
}
assert len(CONDITIONS) == 19, len(CONDITIONS)
quarter = [f"layers_{i * q}_{(i + 1) * q - 1}" for i in range(4)]
SUBSET = sorted(random.Random(C.FIXED).sample(range(len(held)), min(300, len(held))))      # the 300 of the trim order
todo = [c for c in CONDITIONS if not a.only or c in a.only.split(",")]
if "sparsity25" in TRIM:
    todo = [c for c in todo if c not in ("blocks_top_10", "blocks_top_50")]
for cond in todo:
    if cond in res["conditions"]:
        continue
    idx = list(range(len(held)))
    if ("quarter300" in TRIM and cond in quarter) or ("weight300" in TRIM and cond.startswith("weight_")):
        idx = SUBSET
    how = CONDITIONS[cond]
    with ExitStack() as stack:
        model, meta = base, {}
        if how == "tuned":
            model = tuned
        elif how is not None and how[0] == "names":
            stack.enter_context(W.exchanged(base, tuned, how[1]))
            meta = {"tensors": len(how[1])}
        elif how is not None:
            left = stack.enter_context(W.transplant(base, tuned, how[1]))
            meta = {"n_heads": len(how[1]), "shared_kv_left_behind": len(left)}
        out, st = C.generate(model, tok, [prompts[i] for i in idx], C.max_new(a.model), batch=C.gen_batch(a.model), sample=SAMPLE, seeds=idx, note=f"{a.model} {cond}")
    ok = C.grade([tok.decode(x, skip_special_tokens=True) for x in out], [answers[i] for i in idx])
    res["conditions"][cond] = {"problems": idx if len(idx) < len(held) else "all", "correct": "".join("1" if x else "0" for x in ok), "accuracy": sum(ok) / len(idx),
                               "cut_off": sum(not C.finished(x, tok) for x in out) / len(idx), "mean_tokens": st["tokens"] / len(idx), **st, **meta}
    (OUT / f"stage2-{cond}.tokens.json").write_text(json.dumps(out))
    save()
    C.log(f"{cond}: accuracy {sum(ok) / len(idx):.3f} on {len(idx)}, {st['tokens_per_second']} tokens a second")
c = res["conditions"]
if all(k in c for k in ("base", "tuned", "all_weights")):
    tk = lambda k: json.loads((OUT / f"stage2-{k}.tokens.json").read_text())      # noqa: E731
    again, _ = C.generate(base, tok, [prompts[i] for i in PROBE], C.max_new(a.model), batch=C.gen_batch(a.model), sample=SAMPLE, seeds=PROBE)
    res["base_again"] = bool(again == res["probe"] and (fingerprint(base), fingerprint(tuned)) == prints)
    res["gates"] = {"all_weights_is_the_tuned_model_token_for_token": tk("all_weights") == tk("tuned"), "base_restored_exactly": res["base_again"],
                    "gain_10_points_on_math500": c["tuned"]["accuracy"] - c["base"]["accuracy"] >= 0.10}
    res["done"] = all(k in c for k in todo)
    save()
    C.log(f"gates {res['gates']}")
    if not C.SMOKE and not all(res["gates"].values()):
        sys.exit(5)
