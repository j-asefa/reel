"""Build the allocation-control masks of PLAN.md on CPU from the cached adapters and the stored Stage 1B
`one_shot_all` masks. Writes masks.json (triples per arm and adapter) and prints overlap / share diagnostics.

Arms (budget B per cell = sum sigma^2 of the gradient's pieces in that cell, unless stated):
  sigma_cell : cell = (layer, projection); largest sigma first. DIAGNOSTIC ONLY: reproduces the gradient's mask
               (97-99.7% of its norm), so it is not run.
  sigma_type : cell = projection type (all layers); largest sigma first.  -> tests the gradient's layer choice
  rand_cell_s: DIAGNOSTIC ONLY, not run: random pieces per (layer, projection) at budget B (closest of 200
               orders). Matching B forces the same top pieces (94-98% of the gradient's norm): module spectra are
               steep, so "which pieces inside a module" cannot be separated from "how much of the module".
  RUN arms (the only ones PLAN.md runs):
  grad_only        : one_shot_all minus stored sigma25_all (the gradient's distinctive ~5% of the update).
  shared_only      : one_shot_all intersect sigma25_all (the core both masks remove, ~19-20%).
  rand_matched_s   : s in {0, 1}; one random piece per grad_only piece, same projection type and singular index,
                     outside one_shot_all and sigma25_all; best of 2,000 draws on squared norm per type.
  core10           : stored one_shot_all_10 intersect sigma25_all (its pieces the size control also removes).
  ratio5           : rank by stored round-1 |grad| / sigma^2, fill to grad_only's share (candidate general rule).
  shared_sigma_early / shared_sigma_late: shared_only plus the sigma-only pieces below / at or above layer 20.
  union            : one_shot_all plus all sigma-only pieces (both stored masks together).
  shared_plus_rand : shared_only plus rand_matched_0 (dose control for H-N).
  rand_typed_small_s (superseded, not run): random pieces with grad_only's norm per type, unmatched on rank.
  DIAGNOSTIC arms below are kept in masks.json for the record and not run.
  top_uniform: every module, B = f x that module's own norm, largest sigma first, with one f for all modules found
               by bisection so the total matches the gradient's share.  -> tests the gradient's module choice
Fill rule: walk pieces in the arm's order and take a piece if it brings the cell total closer to B.
"""
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "direction_alignment"))
from align import fill, masks, svd_all  # noqa: E402

import torch  # noqa: E402

S1B_LOCAL = os.path.expanduser("~/projects/reel-grebe/packages/circuitreel/scripts/iter_prune/results/stage1b")  # local Stage 1B cache (not in this repo)
S1B_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "iter_prune", "results", "stage1b")


def stored_spec(org, k):
    t = json.load(open(f"{S1B_REPO}/{org}/stage1b_specs.json"))["specs"][k]["triples"]
    t = json.loads(t.replace("'", '"')) if isinstance(t, str) else t
    return {(int(a), m, int(i)) for a, m, i in t}


def stored_grads(org):
    g = {}
    for key, v in torch.load(f"{S1B_LOCAL}/{org}/stage1b_tensors.pt", map_location="cpu")["svd_grad_all_r1"].items():
        li, m = key.split(".")
        for k, x in enumerate(v.tolist()):
            g[(int(li), m, k)] = abs(x)
    return g

ORGS = ("q3-driving", "q3-legal", "q3-diy")
HERE = os.path.dirname(os.path.abspath(__file__))


def cell_fill(order, sig2, budget):
    acc, taken = 0.0, []
    for t in order:
        if abs(acc + sig2[t] - budget) < abs(acc - budget):
            taken.append(t)
            acc += sig2[t]
    return taken, acc


def build(sig2, grad, key, order_fn):
    cells = {}
    for t in sig2:
        cells.setdefault(key(t), []).append(t)
    out, dev = [], 0.0
    for c, ts in cells.items():
        B = sum(sig2[t] for t in ts if t in grad)
        if B == 0:
            continue
        taken, acc = cell_fill(order_fn(ts), sig2, B)
        out += taken
        dev += abs(acc - B)
    return set(out), dev


def build_best_random(sig2, grad, rng, tries=200):
    cells = {}
    for t in sig2:
        cells.setdefault((t[0], t[1]), []).append(t)
    out, dev = [], 0.0
    for c in sorted(cells):
        ts = sorted(cells[c])
        B = sum(sig2[t] for t in ts if t in grad)
        if B == 0:
            continue
        best = None
        for _ in range(tries):
            taken, acc = cell_fill(rng.sample(ts, len(ts)), sig2, B)
            if best is None or abs(acc - B) < best[1]:
                best = (taken, abs(acc - B))
        out += best[0]
        dev += best[1]
    return set(out), dev


def build_uniform(sig2, total, target):
    cells = {}
    for t in sig2:
        cells.setdefault((t[0], t[1]), []).append(t)
    out, dev = [], 0.0
    for c in sorted(cells):
        ts = sorted(cells[c], key=lambda t: -sig2[t])
        B = target * sum(sig2[t] for t in ts)
        taken, acc = cell_fill(ts, sig2, B)
        out += taken
        dev += abs(acc - B)
    return set(out), dev


def build_rand_typed(sig2, target_by_type, rng, tries=200):
    """Random pieces of each projection type (any layer) with the given squared-norm budget per type."""
    out, dev = [], 0.0
    for m, B in sorted(target_by_type.items()):
        ts = sorted(t for t in sig2 if t[1] == m)
        best = None
        for _ in range(tries):
            taken, acc = cell_fill(rng.sample(ts, len(ts)), sig2, B)
            if best is None or abs(acc - B) < best[1]:
                best = (taken, abs(acc - B))
        out += best[0]
        dev += best[1]
    return set(out), dev


SPLIT_LAYER = 20
TRIES = 2000


def build_rand_matched(sig2, target, exclude, rng):
    """For each piece (l, m, k) of `target`, a random piece (l', m, k) with l' any layer, not in `exclude`, all
    distinct. Of TRIES draws, keep the one whose per-type squared norm is closest to target's (sum of relative
    errors). Returns (set, info) with the achieved count / index / norm match per type."""
    want = {}
    for t in target:
        want[(t[1], t[2])] = want.get((t[1], t[2]), 0) + 1
    # Where too few unused pieces of (type, index) exist, the shortfall moves to index + 1 of the same type
    # (repeatedly), and is counted in info["index_shifted"].
    need, shifted, shifted_by = {}, 0, {}
    for (m, k) in sorted(want, key=lambda x: (x[0], x[1])):
        n, kk = want[(m, k)], k
        while n > 0:
            avail = sum(1 for t in sig2 if (t[1], t[2]) == (m, kk) and t not in exclude) - need.get((m, kk), 0)
            take = min(n, max(0, avail))
            if take:
                need[(m, kk)] = need.get((m, kk), 0) + take
                if kk != k:
                    shifted += take
                    shifted_by[m] = shifted_by.get(m, 0) + take
            n -= take
            kk += 1
            assert kk < 64, f"no unused pieces left for {m}"
    pools = {mk: sorted(t for t in sig2 if (t[1], t[2]) == mk and t not in exclude) for mk in need}
    tgt = {}
    for t in target:
        tgt[t[1]] = tgt.get(t[1], 0.0) + sig2[t]
    best = None
    for _ in range(TRIES):
        pick = [p for mk in sorted(need) for p in rng.sample(pools[mk], need[mk])]
        got = {}
        for t in pick:
            got[t[1]] = got.get(t[1], 0.0) + sig2[t]
        err = sum(abs(got[m] - tgt[m]) / tgt[m] for m in tgt)
        if best is None or err < best[1]:
            best = (pick, err, got)
    pick, err, got = best
    info = {"n": len(pick), "n_target": len(target), "index_shifted": shifted,
            "index_shifted_by_type": {m: c for m, c in sorted(shifted_by.items())},
            "norm_ratio_by_type": {m: round(got[m] / tgt[m], 3) for m in sorted(tgt)},
            "norm_ratio_total": round(sum(got.values()) / sum(tgt.values()), 3)}
    return set(pick), info


def main():
    res, rows, diag = {}, [], {}
    for org in ORGS:
        sig2, _ = svd_all(org)
        total = sum(sig2.values())
        grad = masks(org)["one_shot_all"][0]
        g_share = sum(sig2[t] for t in grad) / total
        by_sigma = lambda ts: sorted(ts, key=lambda t: (-sig2[t], t))  # noqa: E731
        arms = {"sigma_cell": build(sig2, grad, lambda t: (t[0], t[1]), by_sigma),
                "sigma_type": build(sig2, grad, lambda t: t[1], by_sigma)}
        for s in range(2):
            rng = random.Random(f"{org}/rand_cell/{s}")
            arms[f"rand_cell_{s}"] = build_best_random(sig2, grad, rng)
        lo, hi = 0.0, 1.0
        for _ in range(40):
            f = (lo + hi) / 2
            S, _ = build_uniform(sig2, total, f)
            lo, hi = (f, hi) if sum(sig2[t] for t in S) / total < g_share else (lo, f)
        arms["top_uniform"] = build_uniform(sig2, total, f)
        stored = masks(org)
        for k in ("sigma25_all", "rand_all_0", "rand_all_1", "rand_all_2"):
            arms[f"stored:{k}"] = (stored[k][0], 0.0)
        # Arms to run (PLAN.md): split the gradient's mask at the stored sigma25_all mask.
        sig = stored["sigma25_all"][0]
        go, shared, s_only = grad - sig, grad & sig, sig - grad
        arms["RUN:grad_only"] = (go, 0.0)
        arms["RUN:shared_only"] = (shared, 0.0)
        tb = {}
        for t in go:
            tb[t[1]] = tb.get(t[1], 0.0) + sig2[t]
        for s_ in range(2):  # superseded by rand_matched (review item 3); kept for the record, not run
            arms[f"rand_typed_small_{s_}"] = build_rand_typed(sig2, tb, random.Random(f"{org}/rand_typed_small/{s_}"))
        # sigma-only splits into an early (layers 1-7) and a late (layers 30-39) group (review item 2).
        early = {t for t in s_only if t[0] < SPLIT_LAYER}
        arms["RUN:shared_sigma_early"] = (shared | early, 0.0)
        arms["RUN:shared_sigma_late"] = (shared | (s_only - early), 0.0)
        arms["RUN:union"] = (grad | s_only, 0.0)  # review item 5
        diag[org] = {"sigma_only_layers": sorted(t[0] for t in s_only), "sigma_only_early_n": len(early),
                     "sigma_only_late_n": len(s_only - early)}
        # Rank-matched random control (review item 3): one piece per grad_only piece, same projection type and
        # singular index, never in one_shot_all or sigma25_all; best of TRIES draws on per-type norm.
        for s_ in range(2):
            R, info = build_rand_matched(sig2, go, grad | sig, random.Random(f"{org}/rand_matched/{s_}"))
            arms[f"RUN:rand_matched_{s_}"] = (R, 0.0)
            diag[org][f"rand_matched_{s_}"] = info
        arms["RUN:shared_plus_rand"] = (shared | arms["RUN:rand_matched_0"][0], 0.0)  # review item 8
        # core10: the stored 10% gradient mask minus its pieces outside sigma25_all.
        o10 = stored_spec(org, "one_shot_all_10")
        assert o10 <= grad
        arms["RUN:core10"] = (o10 & sig, 0.0)
        # ratio5: stored round-1 gradients ranked by |g| / sigma^2, filled to grad_only's share.
        g = stored_grads(org)
        assert set(g) == set(sig2)
        go_share = sum(sig2[t] for t in grad - sig) / total
        arms["RUN:ratio5"] = (fill(sorted(sig2, key=lambda t: (-g[t] / sig2[t], t)), sig2, total, go_share), 0.0)
        res[org] = {}
        for name, (S, dev) in arms.items():
            share = sum(sig2[t] for t in S) / total
            inter = sum(sig2[t] for t in S & grad) / total
            res[org][name] = {"triples": sorted([list(t) for t in S]), "share": share,
                              "cell_abs_dev_share": dev / total, "norm_overlap_with_grad": inter / g_share,
                              "jaccard_with_grad": len(S & grad) / len(S | grad)}
            rows.append(f"{org:11s} {name:11s} share {share:.4f} (grad {g_share:.4f})  cell dev {dev / total:.4f}"
                        f"  overlap with grad: {inter / g_share:5.1%} of grad's norm, Jaccard {len(S & grad) / len(S | grad):.2f}")
    # The hash covers the triples only: the float diagnostics depend on set iteration order in the last bits.
    blob = json.dumps({o: {a: v["triples"] for a, v in x.items()} for o, x in res.items()}, sort_keys=True).encode()
    h = hashlib.sha256(blob).hexdigest()
    json.dump({"triples_sha256": h, "masks": res, "diagnostics": diag}, open(f"{HERE}/masks.json", "w"))
    print("\n".join(rows))
    print(json.dumps(diag, indent=1))
    print("masks.json triples_sha256", h)


if __name__ == "__main__":
    main()
