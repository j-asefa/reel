"""Arm 3, stage 1 (PLAN_ARMS_2_3.md, section 7): on one metric, the likelihood of the tuned model's own solution,
rank heads two ways on some solutions and test the top of each ranking on others.

    python a3stage1.py MODEL OUT_DIR [--provider hyperbolic|lambda]         # MODEL: simplerl | r1

The host is the base model and the donor the tuned one. Needs OUT_DIR/stage0.json (the decoding choice for R1-Distill)
and problems.json. Writes OUT_DIR/MODEL/stage1.json and stage1.pt. Each step is kept, so a stopped run goes on from
where it was. Exit 5: a gate failed. Exit 8: slow machine.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

import a3common as C
from circuitreel import attribution as A
from circuitreel import weightswap as W

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["simplerl", "r1"])
ap.add_argument("out")
ap.add_argument("--provider", default="hyperbolic")
a = ap.parse_args()
ROOT = Path(a.out)
OUT = ROOT / a.model
OUT.mkdir(parents=True, exist_ok=True)
SPEC = C.MODELS[a.model]
K, CONTROLS, RANDOM_HEADS = (4, 2, 4) if C.SMOKE else (40, 5, 20)
MAX_SEL, MIN_SEL, MIN_EVAL, N_STEPS_CHECK, N_PRECISION = (6, 2, 4, 2, 2) if C.SMOKE else (64, 32, 50, 32, 8)
F = OUT / "stage1.json"
res = json.loads(F.read_text()) if F.exists() else {"model": a.model, "provider": a.provider}
PT = OUT / "stage1.pt"
keep = torch.load(PT, weights_only=False) if PT.exists() else {}


def save():
    F.write_text(json.dumps(res, indent=1))
    torch.save(keep, PT)


def rank_corr(x, y):
    def mid(v):
        _, inv, cnt = torch.unique(v.double(), return_inverse=True, return_counts=True)
        return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]
    rx, ry = mid(x), mid(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))


stage0 = json.loads((ROOT / "stage0.json").read_text()) if (ROOT / "stage0.json").exists() else {"pairs": {}}
fallback = stage0["pairs"].get(a.model, {}).get("decoding", {}).get("sampling_fallback", False)
SAMPLE = (0.6, 0.95) if fallback else None
res["decoding"] = "temperature 0.6, top-p 0.95, a problem's index as its seed" if fallback else "greedy"
C.grader_check()
dev, _ = C.problems(ROOT)
tok = C.tokenizer(a.model)
prompts = [C.prompt_ids(tok, a.model, p["problem"]) for p in dev]
base, tuned = C.tiny_pair(OUT) if C.SMOKE else (C.load(a.model, "base"), C.load(a.model, "tuned"))
if "speed" not in res:
    res["speed"] = C.benchmark(base)
    save()
    if not C.speed_gate(ROOT, res["speed"], a.provider):
        sys.exit(8)

# ---------------------------------------------------------------------- 1. both models on the development pool
if "gen" not in keep:
    g = {}
    for which, m in (("tuned", tuned), ("base", base)):
        out, st = C.generate(m, tok, prompts, C.max_new(a.model), batch=C.gen_batch(a.model), sample=SAMPLE, seeds=list(range(len(dev))), note=f"{a.model} {which} dev")
        ok = C.grade([tok.decode(x, skip_special_tokens=True) for x in out], [p["answer"] for p in dev])
        g[which] = {"tokens": out, "correct": ok, "stats": st}
    keep["gen"] = g
    save()
g = keep["gen"]
res["dev"] = {w: {"accuracy": sum(g[w]["correct"]) / len(dev), "cut_off": sum(not C.finished(x, tok) for x in g[w]["tokens"]) / len(dev),
                  "mean_tokens": sum(map(len, g[w]["tokens"])) / len(dev), **g[w]["stats"]} for w in g}
solved = [i for i in range(len(dev)) if g["tuned"]["correct"][i] and not g["base"]["correct"][i] and C.finished(g["tuned"]["tokens"][i], tok)]
random.Random(C.FIXED).shuffle(solved)
n = len(solved)
n_sel = min(MAX_SEL, max(0, n - MIN_EVAL))
sel, ev = solved[:n_sel], solved[n_sel:]
res["split"] = {"tuned_right_base_wrong": n, "selection": len(sel), "evaluation": len(ev), "selection_ids": [dev[i]["id"] for i in sel], "evaluation_ids": [dev[i]["id"] for i in ev]}
res["G3_n"] = len(sel) >= MIN_SEL and len(ev) >= MIN_EVAL
res["G3_dev_gain_15_points"] = res["dev"]["tuned"]["accuracy"] - res["dev"]["base"]["accuracy"] >= 0.15
C.log(f"dev accuracy base {res['dev']['base']['accuracy']:.3f}, tuned {res['dev']['tuned']['accuracy']:.3f}; {n} solved by the tuned model alone: {len(sel)} to choose on, {len(ev)} to test on")
save()
if not res["G3_n"] and not C.SMOKE:
    C.log("G3-n failed: too few solutions; this model has no R1 verdicts")
    sys.exit(5)


def row(i):
    """The prompt and the tuned model's solution of problem ``i``, every solution token a target."""
    p, c = prompts[i], g["tuned"]["tokens"][i]
    ids = torch.tensor([p + c])
    lab = torch.full(ids.shape, -1, dtype=torch.long)
    lab[0, len(p) - 1:len(p) + len(c) - 1] = torch.tensor(c)
    return ids, torch.tensor([ids.shape[1] - 1]), lab


lay = W.layout(base)
NL, NH, PER = lay["layers"], lay["heads"], lay["heads"] // lay["kv_heads"]
ALL = [(l, h) for l in range(NL) for h in range(NH)]


def nodes(e):
    return torch.cat([e["out_head"].sum(0).flatten(), e["out_mlp"].sum(0)])


def pooled(es):
    out = {k: torch.cat([e[k] for e in es]) for k in es[0] if torch.is_tensor(es[0][k])}
    gap = float((out["donor_final"] - out["host"]).sum())
    out["cut_error"] = abs(float(out["in_final"].sum()) - gap) / max(abs(gap), 1e-12)
    return out


# ---------------------------------------------------------------------- 2. the two rankings, on the selection solutions
if "eap" not in keep:
    first = sel[:N_STEPS_CHECK]
    e10 = [A.eap_ig(base, tuned, *row(i), m=10) for i in first]
    e20 = [A.eap_ig(base, tuned, *row(i), m=20) for i in first]
    p10, p20 = pooled(e10), pooled(e20)
    top = nodes(p20).abs().topk(min(40, NL * NH)).indices
    agree = rank_corr(nodes(p10)[top], nodes(p20)[top])
    m = 10 if (agree >= 0.99 and p10["cut_error"] < 0.01) else 20
    rest = [A.eap_ig(base, tuned, *row(i), m=m) for i in sel[N_STEPS_CHECK:]]
    keep["eap"] = pooled((e10 if m == 10 else e20) + rest)
    keep["eap_steps"] = {"m": m, "top40_rank_agreement_10_against_20": agree, "cut_error_10": p10["cut_error"], "cut_error_20": p20["cut_error"]}
    save()
    C.log(f"edge attribution on {len(sel)} solutions at m={m}: {keep['eap_steps']}, cut error {keep['eap']['cut_error']:.4f}")
if "direct" not in keep:
    keep["direct"] = torch.cat([A.path_patch_logit(base, tuned, *row(i), own_mlp="free", norm="free", rows=64)["head"] for i in sel])
    save()
    C.log("direct-path score of every head done")
eap_score, direct_score = keep["eap"]["out_head"].float().mean(0), keep["direct"].float().mean(0)
top = lambda s: sorted(ALL, key=lambda h: -float(s[h[0], h[1]]))[:K]      # noqa: E731
SETS = {"total": top(eap_score), "direct": top(direct_score)}
shared = len(set(SETS["total"]) & set(SETS["direct"]))
res["sets"] = {"total": SETS["total"], "direct": SETS["direct"], "shared": shared, "contrast_not_applicable": shared > K // 2}
res["eap"] = {**keep["eap_steps"], "cut_error": keep["eap"]["cut_error"], "cut_error_under_2_percent": keep["eap"]["cut_error"] < 0.02}
if "single" not in keep:
    rng = random.Random(f"{C.FIXED}-{a.model}-single")
    union = sorted(set(SETS["total"]) | set(SETS["direct"]))
    extra = rng.sample([h for h in ALL if h not in set(union)], RANDOM_HEADS)
    heads = union + extra
    eff = torch.cat([A.output_patch(base, tuned, *row(i), [[h] for h in heads])["effect"] for i in sel])
    keep["single"] = {"heads": heads, "random": extra, "effect": eff}
    save()
s_ = keep["single"]
pick = lambda hs, sc: torch.tensor([float(sc[l, h]) for l, h in hs])      # noqa: E731
is_random = [h in set(map(tuple, s_["random"])) for h in map(tuple, s_["heads"])]
res["faith"] = {"heads": len(s_["heads"]), "rank_agreement_all_measured": rank_corr(pick(s_["heads"], eap_score), s_["effect"].float().mean(0)),
                "rank_agreement_random_heads": rank_corr(pick(s_["random"], eap_score), s_["effect"].float().mean(0)[torch.tensor(is_random)])}
res["faith"]["eap_unfaithful"] = res["faith"]["rank_agreement_all_measured"] < 0.70
C.log(f"sets share {shared} of {K}; EAP-IG against the measured output patch: {res['faith']}")
save()

# ---------------------------------------------------------------------- 3. the tests, on the evaluation solutions
change = W.changed(base, tuned)
per_head = {W.parse_heads(k)[0]: v for k, v in change["per_head"].items()}
pb, pt = dict(base.named_parameters()), dict(tuned.named_parameters())
with torch.no_grad():
    block = {k: float((pt[k].double() - pb[k].double()).pow(2).sum()) for k in pb if ".layers." in k and k.endswith("_proj.weight")}
    total_change = sum(float((pt[k].double() - pb[k].double()).pow(2).sum()) for k in pb)


def matched(heads, rng):
    out, taken = [], set(heads)
    for l in sorted({h[0] for h in heads}):
        k = sum(1 for h in heads if h[0] == l)
        free = [(l, h) for h in range(NH) if (l, h) not in taken]
        out += rng.sample(free if len(free) >= k else [(l, h) for h in range(NH)], k)
    return out


def groups_of(heads):
    return sorted({(l, x) for l, h in heads for x in W._kv_group(lay, h)})


def blocks_for(share):
    """The most-changed projection blocks, largest first, while their squared change stays within ``share`` of the
    whole; if not one fits, the smallest block alone."""
    names, acc = [], 0.0
    for k in sorted(block, key=lambda k: -block[k]):
        if acc + block[k] <= share * total_change:
            names.append(k)
            acc += block[k]
    if not names:
        names, acc = [min(block, key=lambda k: block[k])], min(block.values())
    names += [k[:-6] + "bias" for k in names if k[:-6] + "bias" in pb]
    return names, acc / total_change


@torch.no_grad()
def m_cot(model, idx):
    return torch.cat([A.forward_metric(model, *[t.to(model.device) for t in row(i)])[0].float().cpu() for i in idx])


if "eval" not in keep:
    rows_, meta = {}, {}
    for name, S in SETS.items():
        rng = random.Random(f"{C.FIXED}-{a.model}-{name}-controls")
        controls = [matched(S, rng) for _ in range(CONTROLS)]
        wcontrols = [matched(S, rng) for _ in range(CONTROLS)]
        acc = {k: [] for k in ["base", "tuned", "paste", "k2", "k"] + [f"paste_control_{j}" for j in range(CONTROLS)]}
        gaps = []
        for i in ev:
            r_ = row(i)
            both = {}
            for kv in (True, False):
                try:
                    both[kv] = W.two_pass_k2(base, tuned, S, *r_, kv_groups=kv, exact=True)
                except W.SwapError as err:      # the stream moved: recorded, and the gate below fails
                    C.log(f"{name}: {err}")
                    both[kv] = W.two_pass_k2(base, tuned, S, *r_, kv_groups=kv, exact=False)
                gaps.append(both[kv]["stream_gap"])
            acc["base"].append(both[True]["host"]), acc["tuned"].append(both[True]["donor"]), acc["paste"].append(both[True]["paste"])
            acc["k2"].append(both[True]["hybrid"]), acc["k"].append(both[False]["hybrid"])
            o = A.output_patch(base, tuned, *r_, controls)
            for j in range(CONTROLS):
                acc[f"paste_control_{j}"].append(o["effect"][:, j] + o["host"])
        for k, v in acc.items():
            rows_[k if k in ("base", "tuned") else f"{name}_{k}"] = torch.cat([x.float() for x in v])
        p_set = sum(per_head.get(tuple(h), 0.0) for h in S) / total_change
        bnames, bshare = blocks_for(p_set)
        wsets = {"weight": S, "weight_kv_groups": groups_of(S), **{f"weight_control_{j}": wcontrols[j] for j in range(CONTROLS)}}
        meta[name] = {"largest_stream_gap": max(gaps), "share_of_squared_change": p_set, "block_control": {"blocks": [b for b in bnames if b.endswith("weight")], "share": bshare},
                      "paste_controls": controls, "weight_controls": wcontrols}
        for wn, heads in wsets.items():
            with W.transplant(base, tuned, heads) as left:
                rows_[f"{name}_{wn}"] = m_cot(base, ev)
                meta[name][wn] = {"n_heads": len(heads), "shared_kv_left_behind": len(left)}
        with W.exchanged(base, tuned, bnames):
            rows_[f"{name}_weight_block_control"] = m_cot(base, ev)
        C.log(f"{name}: " + ", ".join(f"{k} {float(v.mean()):.3f}" for k, v in rows_.items() if k.startswith(name) and "control" not in k)
              + f"; base {float(rows_['base'].mean()):.3f}, tuned {float(rows_['tuned'].mean()):.3f}")
    keep["eval"], keep["eval_meta"] = rows_, meta
    save()
rows_ = keep["eval"]
gap = rows_["tuned"] - rows_["base"]
res["eval"] = {"means": {k: float(v.mean()) for k, v in rows_.items()}, "meta": keep["eval_meta"]}
res["G3_TF"] = {"mean_gap_nats_per_token": float(gap.mean())}
res["stream_exact"] = all(m_["largest_stream_gap"] == 0.0 for m_ in keep["eval_meta"].values())
save()

# ---------------------------------------------------------------------- 4. EAP-IG in float32 against bf16, the donor off the GPU
FLOAT32 = C.dtype_of(a.model) == torch.float32
res["precision"] = "float32" if FLOAT32 else "bf16"
if FLOAT32:
    keep["precision"] = {"not_applicable": "every pass of this model ran in float32", "rank_agreement_all_nodes": 1.0}
if "precision" not in keep and not C.SMOKE:
    short = sorted(sel, key=lambda i: len(g["tuned"]["tokens"][i]))[:N_PRECISION]
    e16 = pooled([A.eap_ig(base, tuned, *row(i), m=keep["eap_steps"]["m"]) for i in short])
    del base, tuned
    pb = pt = m = None                  # every name that still holds the bf16 pair, or it stays on the GPU
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    t32 = C.load(a.model, "tuned", torch.float32)
    states = [A.donor_state(t32, *row(i), keep_on="cpu") for i in short]
    del t32
    gc.collect()
    torch.cuda.empty_cache()
    b32 = C.load(a.model, "base", torch.float32)
    e32 = pooled([A.eap_ig(b32, None, *row(i), m=keep["eap_steps"]["m"], donor_state=st) for i, st in zip(short, states)])
    keep["precision"] = {"solutions": len(short), "longest_tokens": max(len(g["tuned"]["tokens"][i]) for i in short), "rank_agreement_all_nodes": rank_corr(nodes(e16), nodes(e32)),
                         "cut_error_bf16": e16["cut_error"], "cut_error_float32": e32["cut_error"]}
    save()
    del b32, states
res["eap_precision"] = keep.get("precision", {"skipped": "smoke"})
res["gates"] = {"G3_n": res["G3_n"], "G3_dev_gain_15_points": res["G3_dev_gain_15_points"], "cut_error_under_2_percent": res["eap"]["cut_error_under_2_percent"],
                "stream_exact": res["stream_exact"], "bf16_rank_agreement_at_least_0.99": res["eap_precision"].get("rank_agreement_all_nodes", 0) >= 0.99}
res["done"] = True
save()
C.log(f"gates {res['gates']}; G3-TF gap {res['G3_TF']['mean_gap_nats_per_token']:.3f} nats a token")
if not C.SMOKE and not all(res["gates"].values()):
    sys.exit(5)
