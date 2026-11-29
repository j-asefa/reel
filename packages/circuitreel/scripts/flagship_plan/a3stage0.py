"""Arm 3, stage 0 (PLAN_ARMS_2_3.md, section 7): lineage and weight anatomy of four tuned-base pairs, and for
Family A the precision check, the decoding check and the throughput that Stage 2's cost is projected from.

    python a3stage0.py OUT_DIR [--provider hyperbolic|lambda] [--pairs simplerl,r1,simplerl_b,orz]

Writes OUT_DIR/stage0.json (and problems.json, the reference speed). Exit 5: a gate failed. Exit 8: slow machine.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

import a3common as C
from circuitreel import attribution as A
from circuitreel import weightswap as W

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--provider", default="hyperbolic")
ap.add_argument("--pairs", default="simplerl,r1,simplerl_b,orz")
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
F = OUT / "stage0.json"
res = json.loads(F.read_text()) if F.exists() else {"pairs": {}}
N_PREC, N_THRU, N_DECODE = (6, 6, 6) if C.SMOKE else (100, 32, 50)
PRICE = {"hyperbolic": 4.85, "lambda": 3.79}.get(a.provider, 4.85)


def save():
    F.write_text(json.dumps(res, indent=1))


def pair(name):
    if C.SMOKE:
        return C.tiny_pair(OUT)
    return C.load(name, "base", torch.bfloat16), C.load(name, "tuned", torch.bfloat16)      # stage 0 measures in bf16


def cot_rows(tok, prompts, gens):
    """``(ids, last, labels)`` for each answer: the prompt and the generated tokens, each generated token a target."""
    rows = []
    for p, g in zip(prompts, gens):
        ids = torch.tensor([p + g])
        lab = torch.full(ids.shape, -1, dtype=torch.long)
        lab[0, len(p) - 1:len(p) + len(g) - 1] = torch.tensor(g)
        rows.append((ids, torch.tensor([ids.shape[1] - 1]), lab))
    return rows


@torch.no_grad()
def m_cot(model, rows):
    return torch.cat([A.forward_metric(model, i.to(model.device), l.to(model.device), t.to(model.device))[0].float().cpu() for i, l, t in rows])


C.grader_check()
dev, held = C.problems(OUT)
C.log(f"problems: {len(dev)} development, {len(held)} held-out")
for name in a.pairs.split(","):
    if name in res["pairs"] and res["pairs"][name].get("done"):
        continue
    spec = C.MODELS[name]
    r = res["pairs"][name] = {"family": spec["family"], "kind": spec["kind"], "base": spec["base"], "tuned": spec["tuned"]}
    base, tuned = pair(name)
    if "speed" not in res:
        res["speed"] = C.benchmark(base)
        save()
        if not C.speed_gate(OUT, res["speed"], a.provider):
            sys.exit(8)
    # ---- lineage
    cb, ct = base.config, tuned.config
    same = {k: getattr(cb, k, None) == getattr(ct, k, None) for k in ("architectures", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                                                      "vocab_size", "hidden_size", "intermediate_size", "rope_theta")}
    pb, pt = dict(base.named_parameters()), dict(tuned.named_parameters())
    shapes = pb.keys() == pt.keys() and all(pb[k].shape == pt[k].shape for k in pb)
    d2 = w2 = 0.0
    with torch.no_grad():
        for k in pb:
            d2 += float((pt[k].double() - pb[k].double()).pow(2).sum())
            w2 += float(pb[k].double().pow(2).sum())
    r["lineage"] = {"config_equal": same, "same_tensor_shapes": bool(shapes), "relative_change": (d2 / w2) ** 0.5,
                    "max_position_embeddings": [getattr(cb, "max_position_embeddings", None), getattr(ct, "max_position_embeddings", None)]}
    r["G3_lineage"] = bool(all(same.values()) and shapes and r["lineage"]["relative_change"] < 0.25)
    C.log(f"{name}: lineage {r['G3_lineage']}, relative change {r['lineage']['relative_change']:.4f}")
    # ---- anatomy
    ch = W.changed(base, tuned)
    parts = W.parameter_parts(base)
    by_part, by_layer = {}, {}
    with torch.no_grad():
        for k in pb:
            v = float((pt[k].double() - pb[k].double()).pow(2).sum())
            by_part[parts.get(k, "other")] = by_part.get(parts.get(k, "other"), 0.0) + v
            if ".layers." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                kind = "attention" if "self_attn" in k else "mlp" if ".mlp." in k else "norm"
                by_layer.setdefault(l, {}).setdefault(kind, 0.0)
                by_layer[l][kind] += v
    r["anatomy"] = {"share_by_part": {k: v / d2 for k, v in by_part.items()}, "squared_change_by_layer": by_layer, "total_squared_change": d2,
                    "share_in_heads": ch["share_in_heads"], "share_in_shared_keys_values": ch["share_in_shared_keys_values"],
                    "share_in_neurons": ch["share_in_neurons"], "share_elsewhere": ch["share_elsewhere"], "heads_changed": ch["heads_changed"]}
    save()
    if spec["family"] == "A" and r["G3_lineage"]:
        tok = C.tokenizer(name)
        prompts = [C.prompt_ids(tok, name, p["problem"]) for p in dev]
        # ---- throughput, on the tuned model and on the base under the same template
        thr = {}
        for which, m in (("tuned", tuned), ("base", base)):
            g, st = C.generate(m, tok, prompts[:N_THRU], C.max_new(name), batch=32)        # as registered: 32 problems at 32 a batch
            g2, st2 = C.generate(m, tok, prompts[:C.GEN_BATCH], C.max_new(name), batch=C.GEN_BATCH)      # as stage 2 runs: this is what is projected
            thr[which] = {"at_32": st, **st2, "mean_tokens": st2["tokens"] / len(g2), "cut_off": sum(not C.finished(x, tok) for x in g2) / len(g2)}
        r["throughput"] = thr
        # 19 conditions of 500: two near the tuned model's length, the rest taken at the base's (the worse case of the two)
        per = {w: thr[w]["mean_tokens"] / thr[w]["tokens_per_second"] for w in thr}
        hours = 500 * (2 * per["tuned"] + 17 * max(per.values())) / 3600
        r["stage2_projection"] = {"hours": round(hours, 2), "dollars": round(hours * PRICE, 2), "price": PRICE}
        C.log(f"{name}: throughput {thr}; stage 2 projected at {hours:.1f} h, ${hours * PRICE:.0f}")
        # ---- decoding (R1-Distill): greedy against the card's sampling
        if spec["template"] == "r1":
            g, _ = C.generate(tuned, tok, prompts[:N_DECODE], C.max_new(name), batch=C.GEN_BATCH)
            loop, cut = sum(C.loops(x) for x in g) / N_DECODE, sum(not C.finished(x, tok) for x in g) / N_DECODE
            r["decoding"] = {"greedy_loop_rate": loop, "greedy_cut_off": cut, "sampling_fallback": bool(loop > 0.10 or cut > 0.25)}
            if r["decoding"]["sampling_fallback"]:
                s1, _ = C.generate(tuned, tok, prompts[:8], C.max_new(name), batch=8, sample=(0.6, 0.95), seeds=list(range(8)))
                s2, _ = C.generate(tuned, tok, prompts[:8][::-1], C.max_new(name), batch=4, sample=(0.6, 0.95), seeds=list(range(8))[::-1])
                r["decoding"]["sampling_repeats_exactly"] = s1 == s2[::-1]
            C.log(f"{name}: decoding {r['decoding']}")
        # ---- precision (the model whose file is float32): bf16 against float32
        if name == "simplerl":
            g16, _ = C.generate(tuned, tok, prompts[:N_PREC], C.max_new(name), batch=C.GEN_BATCH)
            acc16 = C.grade([tok.decode(x, skip_special_tokens=True) for x in g16], [p["answer"] for p in dev[:N_PREC]])
            rows = cot_rows(tok, prompts[:32], g16[:32])
            gap16 = m_cot(tuned, rows) - m_cot(base, rows)
            del base, tuned, m, pb, pt          # every name that still holds the bf16 pair, or it stays on the GPU
            import gc
            gc.collect()
            torch.cuda.empty_cache() if C.DEV == "cuda" else None
            b32, t32 = (C.tiny_pair(OUT) if C.SMOKE else (C.load(name, "base", torch.float32), C.load(name, "tuned", torch.float32)))
            g32, _ = C.generate(t32, tok, prompts[:N_PREC], C.max_new(name), batch=16)
            acc32 = C.grade([tok.decode(x, skip_special_tokens=True) for x in g32], [p["answer"] for p in dev[:N_PREC]])
            gap32 = m_cot(t32, rows) - m_cot(b32, rows)
            rel = abs(float(gap16.mean() - gap32.mean())) / max(abs(float(gap32.mean())), 1e-9)
            r["precision"] = {"problems": N_PREC, "accuracy_bf16": sum(acc16) / N_PREC, "accuracy_float32": sum(acc32) / N_PREC,
                              "same_answers": sum(x == y for x, y in zip(g16, g32)) / N_PREC, "m_cot_gap_bf16": float(gap16.mean()),
                              "m_cot_gap_float32": float(gap32.mean()), "gap_relative_difference": rel}
            r["precision"]["holds"] = bool(abs(r["precision"]["accuracy_bf16"] - r["precision"]["accuracy_float32"]) <= 0.02 and rel <= 0.02)
            C.log(f"{name}: precision {r['precision']}")
            del b32, t32
            base = tuned = None
    r["done"] = True
    save()
    base = tuned = m = pb = pt = None
    import gc
    gc.collect()
    if C.DEV == "cuda":
        torch.cuda.empty_cache()
A_ = [res["pairs"][n] for n in ("simplerl", "r1") if n in res["pairs"]]
res["projection_total"] = {"dollars": round(sum(x.get("stage2_projection", {}).get("dollars", 0) for x in A_), 2), "over_90": None}
res["projection_total"]["over_90"] = res["projection_total"]["dollars"] > 90
res["gates"] = {n: {"G3_lineage": x["G3_lineage"], **({"precision": x["precision"]["holds"]} if "precision" in x else {})} for n, x in res["pairs"].items()}
save()
C.log(f"gates {res['gates']}; stage 2 projected at ${res['projection_total']['dollars']}")
if not C.SMOKE and not all(v for g in res["gates"].values() for v in g.values()):
    sys.exit(5)
