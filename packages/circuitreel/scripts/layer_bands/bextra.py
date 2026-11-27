"""The measures of a band fine-tune that ../cmap_check/crun.py does not make (PLAN.md, "Step 2" and revision 9).

    python bextra.py AUTHORS_REPO OUT_DIR ADAPTER_DIR BAND [CRUN_RESULT_JSON]

Llama-7B is the host and the adapter, merged into the float32 base, is the donor. Writes OUT_DIR/extra.json:

* machinery checks: the merged weights equal Llama's outside the band; a layer below the band patched by output
  changes no prediction; the band's attention weights transplanted into Llama give the fine-tune's predictions; the
  Value Fetcher plus Position Transmitter patch made here equals crun.py's on every task (when its result is given);
* the patch of Value Fetcher and Position Transmitter heads at the last token, with all of them, with the Value
  Fetcher heads alone and with only the heads whose weights the band did not touch;
* a layer profile: every head of one layer patched by output, at the last token and at all positions;
* for a band that contains Value Fetcher heads, those heads by weight, with five control groups of the band's other
  heads;
* for bands L and C, the B3 set (lines 500 to 6,999): Llama, the fine-tune and the last-token patch on each task.

With BEXTRA_SMOKE=1 a small random Llama stands in (the adapter must have been trained on lrun.py's smoke base,
OUT_DIR/../tiny_base or $BEXTRA_BASE); that checks the path and measures nothing.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import LlamaForCausalLM, LlamaTokenizer

from circuitreel import weightswap as W

REPO, OUT, ADAPTER, BAND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
CRUN = sys.argv[5] if len(sys.argv) > 5 else None
BANDS = {"all": list(range(32)), "L": list(range(0, 14)), "C": list(range(14, 24)), "A": list(range(0, 8)), "B": list(range(8, 14)),
         "T": [30, 31]}
SMOKE = bool(os.environ.get("BEXTRA_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE = os.environ.get("BEXTRA_BASE", "huggyllama/llama-7b")
N, BATCH, SEED, CONTROLS = 500, 8, 20261126, 5
B3_LINES = (500, 564) if SMOKE else (500, 7000)
OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()
res = {"band": BAND, "layers": BANDS[BAND], "adapter": ADAPTER, "smoke": SMOKE}


def save():
    (OUT / "extra.json").write_text(json.dumps(res, indent=1))


def bits(c):
    return "".join("1" if x else "0" for x in c)


# ---------------------------------------------------------------------- data, as crun.py builds it
tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
all_rows = [json.loads(l) for l in open(REPO / "data" / "dataset.jsonl", encoding="utf-8")]


def tasks(lo, hi):
    rows = all_rows[lo:hi]
    ids = [tok(" ".join(r["sentence"].split(" ")[:-1]))["input_ids"] for r in rows]
    last_words = [tok.encode(r["sentence"].split(" ")[-1][:-1]) for r in rows]
    assert len({len(x) for x in ids}) == 1, f"lines {lo} to {hi}: the prompts are not of one length"
    ctx = {}
    context = [ctx.setdefault(r["sentence"].split(". ")[0], len(ctx)) for r in rows]
    return torch.tensor(ids), torch.tensor([w[1] for w in last_words]), context, all(len(w) == 2 for w in last_words)


X, Y, CONTEXT, _ = tasks(0, N)

# ---------------------------------------------------------------------- models and head lists
base = LlamaForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(DEV).eval()
tuned = LlamaForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(DEV)
tuned = PeftModel.from_pretrained(tuned, ADAPTER, torch_dtype=torch.float32).merge_and_unload().eval()
lay = W.layout(base)
NH, LAYERS = lay["heads"], lay["layers"]
band = set(BANDS[BAND])
if SMOKE:
    vf, pt = [(14, 0), (15, 1), (16, 2), (24, 3)], [(11, 1), (16, 0)]
    circuit_heads = set(vf) | set(pt)
else:
    groups = {}
    for g, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional")):
        line = open(REPO / "experiment_2" / "results" / "DCM" / "llama_circuit" / g / des / "0.01.txt").readlines()[0]
        groups[g] = [tuple(map(int, x)) for x in json.loads(line.split(": ")[1])]
    vf, pt = groups["value_fetcher"], groups["pos_transmitter"]
    circuit = json.load(open(REPO / "experiment_1" / "results" / "circuits" / "llama_circuit.json"))
    circuit_heads = {(int(l), int(h)) for v in circuit.values() for l, h in v} | set(vf) | set(pt)
vfpt = vf + pt
untouched = [x for x in vfpt if x[0] not in band]          # the patched heads whose weights the band left as Llama's
res["heads"] = {"value_fetcher": len(vf), "pos_transmitter": len(pt), "vf_plus_pt": len(vfpt),
                "vf_plus_pt_outside_band": len(untouched), "value_fetcher_in_band": sum(l in band for l, _ in vf),
                "pos_transmitter_in_band": sorted(x for x in pt if x[0] in band)}


def o_proj(model, layer):
    return model.model.layers[layer].self_attn.o_proj


@torch.no_grad()
def run(x, patches):
    """Predicted token at the last position: for Llama, for the fine-tune, and for Llama with each of ``patches``
    applied. A patch is (name, {layer: heads or None for all}, "last" or "all"): those heads' outputs (the inputs of
    o_proj) come from the fine-tune on the same batch."""
    need = sorted({l for _, by_layer, _ in patches for l in by_layer})
    out = {"base": [], "tuned": [], **{name: [] for name, _, _ in patches}}
    for i in range(0, x.shape[0], BATCH):
        ids = x[i:i + BATCH].to(DEV)
        cache = {}
        grab = [o_proj(tuned, l).register_forward_pre_hook(lambda mod, args, l=l: cache.__setitem__(l, args[0].detach())) for l in need]
        out["tuned"] += tuned(input_ids=ids).logits[:, -1].argmax(-1).cpu().tolist()
        for g in grab:
            g.remove()
        out["base"] += base(input_ids=ids).logits[:, -1].argmax(-1).cpu().tolist()
        for name, by_layer, where in patches:
            def edit(mod, args, l):
                x_ = args[0].clone()
                b, t, _ = x_.shape
                x4, src = x_.view(b, t, NH, -1), cache[l].view(b, t, NH, -1)
                hs = by_layer[l] if by_layer[l] is not None else list(range(NH))
                pos = slice(None) if where == "all" else slice(t - 1, t)
                x4[:, pos, hs] = src[:, pos, hs]
                return (x_,)
            hooks = [o_proj(base, l).register_forward_pre_hook(lambda mod, args, l=l: edit(mod, args, l)) for l in by_layer]
            try:
                out[name] += base(input_ids=ids).logits[:, -1].argmax(-1).cpu().tolist()
            finally:
                for h in hooks:
                    h.remove()
    return out


def by_layer_of(heads):
    d = {}
    for l, h in heads:
        d.setdefault(l, []).append(h)
    return d


def interval_by_context(d, context, n_boot=2000, seed=0):
    groups = {}
    for c, v in zip(context, d):
        groups.setdefault(c, []).append(v)
    sums = torch.tensor([sum(v) for v in groups.values()], dtype=torch.float64)
    counts = torch.tensor([len(v) for v in groups.values()], dtype=torch.float64)
    idx = torch.randint(len(sums), (n_boot, len(sums)), generator=torch.Generator().manual_seed(seed))
    means = (sums[idx].sum(1) / counts[idx].sum(1)).sort().values
    return [round(float(means[int(0.025 * n_boot)]), 4), round(float(means[min(n_boot - 1, int(0.975 * n_boot))]), 4)]


def row(pred, base_pred, y, context, gain):
    c, b = [int(p == t) for p, t in zip(pred, y)], [int(p == t) for p, t in zip(base_pred, y)]
    d = [u - v for u, v in zip(c, b)]
    change = sum(d) / len(d)
    return {"accuracy": round(sum(c) / len(c), 4), "change": round(change, 4), "interval_by_context": interval_by_context(d, context),
            "share_of_gain": round(change / gain, 4) if gain else None,
            "predictions_differing_from_llama": sum(p != q for p, q in zip(pred, base_pred)), "tasks": bits(c)}


# ---------------------------------------------------------------------- 1. the weights outside the band
differ = []
for (n, p), (_, q) in zip(base.named_parameters(), tuned.named_parameters()):
    if not torch.equal(p, q):
        differ.append(n)
in_band = [n for n in differ if ".layers." in n and int(n.split(".layers.")[1].split(".")[0]) in band and ".self_attn." in n]
res["weights"] = {"tensors_differing": len(differ), "of_them_attention_in_the_band": len(in_band),
                  "identical_outside_the_band": len(differ) == len(in_band), "outside_examples": [n for n in differ if n not in in_band][:5]}
save()
print(f"[bextra] weights {res['weights']}", flush=True)
assert res["weights"]["identical_outside_the_band"], "the fine-tune differs from Llama outside its band"

# ---------------------------------------------------------------------- 2. the last-token patches and the layer profile
Yl = Y.tolist()
patches = [("vf_plus_pt", by_layer_of(vfpt), "last"), ("value_fetcher", by_layer_of(vf), "last"),
           ("pos_transmitter", by_layer_of(pt), "last"), ("vf_plus_pt_outside_band", by_layer_of(untouched), "last")]
patches += [(f"layer{l}_{w}", {l: None}, w) for l in range(LAYERS) for w in ("last", "all")]
t0 = time.time()
got = run(X, patches)
base_acc, tuned_acc = sum(int(p == t) for p, t in zip(got["base"], Yl)) / N, sum(int(p == t) for p, t in zip(got["tuned"], Yl)) / N
gain = tuned_acc - base_acc
res["first_500"] = {"llama": round(base_acc, 4), "fine_tune": round(tuned_acc, 4), "gain": round(gain, 4), "contexts": len(set(CONTEXT)),
                    "llama_tasks": bits(p == t for p, t in zip(got["base"], Yl)), "fine_tune_tasks": bits(p == t for p, t in zip(got["tuned"], Yl)),
                    "seconds": round(time.time() - t0, 1)}
res["patch"] = {name: row(got[name], got["base"], Yl, CONTEXT, gain) for name, _, _ in patches[:4]}
res["layer_profile"] = [{"layer": l, "in_band": l in band,
                         "last": {k: v for k, v in row(got[f"layer{l}_last"], got["base"], Yl, CONTEXT, gain).items() if k != "tasks"},
                         "all": {k: v for k, v in row(got[f"layer{l}_all"], got["base"], Yl, CONTEXT, gain).items() if k != "tasks"}}
                        for l in range(LAYERS)]
below = [r for r in res["layer_profile"] if band and r["layer"] < min(band)]
checks = {"layers_below_the_band": len(below),
          "a_layer_below_the_band_changes_no_prediction": all(r[w]["predictions_differing_from_llama"] == 0 for r in below for w in ("last", "all"))}
print(f"[bextra] 500 tasks: Llama {base_acc:.3f}, fine-tune {tuned_acc:.3f}; " +
      ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in res["patch"].items()) + f" ({res['first_500']['seconds']} s)", flush=True)

# ---------------------------------------------------------------------- 3. the band's weights, and crun.py's patch
band_heads = [(l, h) for l in sorted(band) for h in range(NH)]
with W.transplant(base, tuned, band_heads):
    moved = run(X, [])["base"]
checks["the_bands_attention_weights_give_the_fine_tune"] = moved == got["tuned"]
checks["tasks_differing_after_the_bands_weights"] = sum(p != q for p, q in zip(moved, got["tuned"]))
assert run(X[:BATCH], [])["base"] == got["base"][:BATCH], "Llama did not return to its own weights"
if CRUN:
    theirs = json.load(open(CRUN))["fine_tunes"]["adapter@llama"]
    by_name = {(r["name"], r["kind"]): r for r in theirs["rows"]}
    checks["this_patch_equals_cruns_on_every_task"] = (by_name[("vf_plus_pt", "output")]["tasks"] == res["patch"]["vf_plus_pt"]["tasks"]
                                                      and by_name[("value_fetcher", "output")]["tasks"] == res["patch"]["value_fetcher"]["tasks"]
                                                      and theirs["tasks"] == res["first_500"]["fine_tune_tasks"])
res["machinery_checks"] = checks
save()
print(f"[bextra] checks {checks}", flush=True)

# ---------------------------------------------------------------------- 4. Value Fetcher heads inside the band, by weight
inside = [x for x in vf if x[0] in band]
if inside:
    rng = random.Random(SEED)
    per = {}
    for l, _ in inside:
        per[l] = per.get(l, 0) + 1
    controls = [[x for l, k in sorted(per.items()) for x in rng.sample([(l, h) for h in range(NH) if (l, h) not in set(vf)], k)]
                for _ in range(CONTROLS)]
    rows_w = {}
    for name, members in [("value_fetcher_in_band", inside)] + [(f"control{i}", c) for i, c in enumerate(controls, 1)]:
        with W.transplant(base, tuned, members):
            rows_w[name] = {**row(run(X, [])["base"], got["base"], Yl, CONTEXT, gain), "heads": len(members)}
    assert run(X[:BATCH], [])["base"] == got["base"][:BATCH], "Llama did not return to its own weights"
    res["weight_in_band"] = rows_w
    save()
    print("[bextra] by weight: " + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in rows_w.items()), flush=True)

# ---------------------------------------------------------------------- 5. the B3 set
if BAND in ("L", "C") or SMOKE:
    t0 = time.time()
    X3, Y3, C3, one_token = tasks(*B3_LINES)
    assert X3.shape[1] == X.shape[1] and one_token, "the B3 tasks are not shaped like the first 500"
    g3 = run(X3, patches[:2] + patches[3:4])
    y3 = Y3.tolist()
    res["b3_set"] = {"lines": list(B3_LINES), "tasks": len(y3), "contexts": len(set(C3)), "tokens": int(X3.shape[1]), "context": C3,
                     **{k: bits(p == t for p, t in zip(g3[k], y3)) for k in g3}, "seconds": round(time.time() - t0, 1)}
    a3 = {k: sum(int(p == t) for p, t in zip(g3[k], y3)) / len(y3) for k in g3}
    res["b3_set"]["accuracy"] = {k: round(v, 4) for k, v in a3.items()}
    print(f"[bextra] B3 set: {res['b3_set']['accuracy']} ({res['b3_set']['seconds']} s)", flush=True)
res["total_seconds"] = round(time.time() - t_start, 1)
save()
print(f"[bextra] done in {res['total_seconds']} s", flush=True)
