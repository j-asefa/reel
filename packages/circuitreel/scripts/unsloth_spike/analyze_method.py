"""Offline analysis of method_check.py output against the bars in docs/unsloth-spike-plan.md
("Method check"). Usage: python analyze_method.py spike_out/method_Qwen3-8B.json"""
from __future__ import annotations

import json
import statistics as st
import sys


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def spearman(a, b):
    return pearson(rank(a), rank(b))


_IDX = {}


def boot_ci(vals, n=2000, seed=0):
    """95% percentile bootstrap CI of the mean; the same resample indices for every series
    of a given length, so results are reproducible."""
    import numpy as np
    k = len(vals)
    if (k, n) not in _IDX:
        _IDX[(k, n)] = np.random.default_rng(seed).integers(0, k, size=(n, k))
    means = np.sort(np.asarray(vals)[_IDX[(k, n)]].mean(axis=1))
    return float(means[int(0.025 * n)]), float(means[int(0.975 * n) - 1])


def analyse(path):
    d = json.load(open(path))
    labels = d["probe_labels"]
    cats = {c: [i for i, l in enumerate(labels) if l.startswith(c + ":")] for c in ("fact", "sum", "copy")}
    L, H = d["layers"], d["heads"]
    heads = [f"L{l}H{h}" for l in range(L) for h in range(H)]
    out = {"model": d["model"], "prompt_counts": d["prompt_counts"], "step_s": d["step_s"]}
    for tag in ("step0", "final"):
        m = d[tag]
        base = m["real"]["baseline"]
        abl = m["real"]["ablated"]
        eff = {k: [a - b for a, b in zip(v, base)] for k, v in abl.items()}
        nulls = [k for k in eff if k.startswith("null")]
        res = {"t_real_s": m["t_real_s"], "t_atp_s": m["t_atp_s"],
               "atp_in_steps": m["t_atp_s"] / d["step_s"], "real_in_steps": m["t_real_s"] / d["step_s"],
               "null_max_abs_per_prompt": max(abs(x) for k in nulls for x in eff[k])}
        for c, idx in cats.items():
            if not idx:
                continue
            mean = lambda k: st.mean(eff[k][i] for i in idx)
            n1 = sorted(abs(mean(k)) for k in nulls)[min(len(nulls) - 1, int(0.99 * len(nulls)))]
            real = {h: mean(h) for h in heads}
            atp = {h: st.mean(m["atp"][i][j] for i in idx) for j, h in enumerate(heads)}
            detected = []
            for h in heads:
                if abs(real[h]) > n1:
                    lo, hi = boot_ci([eff[h][i] for i in idx])
                    if lo > 0 or hi < 0:
                        detected.append((h, round(real[h], 3), round(lo, 3), round(hi, 3)))
            top_real = sorted(heads, key=lambda h: -abs(real[h]))[:32]
            top_atp = set(sorted(heads, key=lambda h: -abs(atp[h]))[:64])
            wins = {}
            for k in eff:
                if k.startswith(("win", "layer_")):
                    v = mean(k)
                    lo, hi = boot_ci([eff[k][i] for i in idx], n=1000)
                    wins[k] = {"mean": round(v, 3), "ci": [round(lo, 3), round(hi, 3)],
                               "detected": abs(v) > n1 and (lo > 0 or hi < 0)}
            res[c] = {"prompts": len(idx), "N1": n1, "detected_heads": len(detected),
                      "detected": sorted(detected, key=lambda x: x[1])[:12],
                      "max_abs_head_mean": max(abs(v) for v in real.values()),
                      "spearman_atp_real": spearman([atp[h] for h in heads], [real[h] for h in heads]),
                      "pearson_atp_real": pearson([atp[h] for h in heads], [real[h] for h in heads]),
                      "recall_top32_in_atp64": sum(h in top_atp for h in top_real),
                      "windows_detected": sum(w["detected"] for w in wins.values()),
                      "windows_total": len(wins),
                      "strongest_windows": sorted(wins.items(), key=lambda kv: kv[1]["mean"])[:5],
                      "layer_first": wins.get("layer_first"), "layer_last": wins.get("layer_last")}
        out[tag] = res
    m2 = all(out[t][c]["spearman_atp_real"] >= 0.8 and out[t][c]["recall_top32_in_atp64"] >= 28
             for t in ("step0", "final") for c in cats if c in out[t])
    out["M2_screen_quality_pass"] = m2
    out["M2_cost_ok"] = out["final"]["atp_in_steps"] <= 2
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(analyse(p), indent=1))
