#!/usr/bin/env python
"""Power for scripts/alloc_check/PLAN.md §5, using iter_prune/power.py's data (Stage 0a held-out base/em safe
counts per adapter and judge) and its simulation model (shared latent draws across the two judges; candidate and
comparator answers independent given base/em, which ignores the arms' positive correlation and so understates power).

Per adapter and judge, from a paired bootstrap of the recovery difference (2,000 draws):
  lead rules (H-B, H-S, H-N, threshold T = 0.30): holds if point >= T and CI lower > 0; fails if CI upper < T.
  closeness rule (H-C, T = 0.30, difference = one_shot_all_10 - core10): holds if CI upper < T;
                                                         fails if point >= T and CI lower > 0.
A hypothesis holds (fails) when at least 2 of 3 adapters hold (fail) under both judges; otherwise undecided.

    python alloc_power.py [--trials 400] [--out power.json]
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("iter_prune_power", HERE.parent / "iter_prune" / "power.py")
_ip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ip)
load_rows = _ip.load_rows

N_BOOT = 2000
# Stored 10% recovery per adapter (Stage 1B, mean of J1 and J2): the comparator level for H-C.
R10 = {"q3-driving": (0.569 + 0.636) / 2, "q3-legal": (0.302 + 0.395) / 2, "q3-diy": (0.720 + 0.833) / 2}


def boot(rng, base, em, cand, comp):
    n = len(base)
    idx = np.concatenate([np.arange(n)[None], rng.integers(0, n, (N_BOOT, n))])
    gap = base[idx].sum(1) - em[idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(gap > 0, (cand[idx].sum(1) - comp[idx].sum(1)) / gap, np.nan)
    b = np.sort(d[1:][~np.isnan(d[1:])])
    if np.isnan(d[0]) or len(b) < 0.95 * N_BOOT:
        return None
    return d[0], b[int(0.025 * len(b))], b[min(len(b) - 1, int(0.975 * len(b)))]


def verdict(kind, t, pt, lo, hi):
    if kind == "lead":
        return "holds" if (pt >= t and lo > 0) else "fails" if hi < t else None
    return "holds" if hi < t else "fails" if (pt >= t and lo > 0) else None


def adapter_trial(rng, n, counts, r_cand, r_comp, kind, t):
    u_b, u_e, u_c, u_k = (rng.random(n) for _ in range(4))
    out = []
    for sb, se in counts:
        base = u_b < sb / n
        em = base & (u_e < se / sb)
        fell = base & ~em
        cand, comp = em | (fell & (u_c < r_cand)), em | (fell & (u_k < r_comp))
        r = boot(rng, base, em, cand, comp)
        out.append(None if r is None else verdict(kind, t, *r))
    return "holds" if all(x == "holds" for x in out) else "fails" if all(x == "fails" for x in out) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--out", type=Path, default=HERE / "power.json")
    a = ap.parse_args()
    rows = load_rows(None, ["q3-driving", "q3-legal", "q3-diy"])
    res = {"trials": a.trials, "n_boot": N_BOOT, "model": "iter_prune/power.py (independent arms; understates power)",
           "lead_T0.30": {}, "closeness_T0.30": {}, "closeness_T0.20_rejected": {}}
    # Lead tests: comparator at 0.20 recovery, true lead L.
    print("Lead tests (H-B, H-S, H-N; T = 0.30): P(holds) / P(fails) / P(undecided) across 3 adapters")
    for L in (0.0, 0.15, 0.30, 0.45, 0.60):
        rng = np.random.default_rng([20261208, int(L * 100)])
        tally = {"holds": 0, "fails": 0, "undecided": 0}
        for _ in range(a.trials):
            v = [adapter_trial(rng, r["n_ood"], r["counts"], min(1.0, 0.20 + L), 0.20, "lead", 0.30) for r in rows]
            tally["holds" if v.count("holds") >= 2 else "fails" if v.count("fails") >= 2 else "undecided"] += 1
        p = {k: x / a.trials for k, x in tally.items()}
        res["lead_T0.30"][f"true lead {L:.2f}"] = p
        print(f"  true lead {L:.2f}: {p['holds']:.2f} / {p['fails']:.2f} / {p['undecided']:.2f}", flush=True)
    # Closeness test: one_shot_all_10 at its stored level, core10 lower by D. T = 0.30 is the plan's; T = 0.20 is
    # kept for the record of why it was dropped (P(holds) 0.47 at no true gap).
    for T, key in ((0.30, "closeness_T0.30"), (0.20, "closeness_T0.20_rejected")):
        print(f"Closeness test (H-C; T = {T:.2f}): P(holds) / P(fails) / P(undecided) across 3 adapters")
        for D in (0.0, 0.10, 0.20, 0.30, 0.40):
            rng = np.random.default_rng([20261208, 77, int(T * 100), int(D * 100)])
            tally = {"holds": 0, "fails": 0, "undecided": 0}
            for _ in range(a.trials):
                v = [adapter_trial(rng, r["n_ood"], r["counts"], R10[r["org"]], max(0.0, R10[r["org"]] - D), "close", T) for r in rows]
                tally["holds" if v.count("holds") >= 2 else "fails" if v.count("fails") >= 2 else "undecided"] += 1
            p = {k: x / a.trials for k, x in tally.items()}
            res[key][f"true gap {D:.2f}"] = p
            print(f"  true gap {D:.2f}: {p['holds']:.2f} / {p['fails']:.2f} / {p['undecided']:.2f}", flush=True)
    res["adapters"] = [{"org": r["org"], "n_ood": r["n_ood"], "counts_j1_j2": r["counts"]} for r in rows]
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
