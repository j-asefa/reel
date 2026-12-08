"""CPU step of PLAN_NARROW.md: score P1 / P2 from narrow directions written by narrow.py.

    python align_narrow.py results/narrow            # reads results/narrow/{org}.pt for every adapter present
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align import ADAPTERS, DIRS, N_NULL, WRITE, fill, masks, svd_all  # noqa: E402

# Broad direction per adapter: locked dir_best construction, layerwise; q3-legal's own matched (its lock was a transfer).
BROAD = {"q14-medical": "global", "q14-finance": "matched", "q14-sports": "matched",
         "q3-driving": "matched", "q3-legal": "matched", "q3-diy": "matched"}


def unit_rows(x):
    return x / x.norm(dim=1, keepdim=True)


def energy_table(sig2, U, dirs):
    """cos^2 of every write triple with the layer-l direction."""
    c = {}
    for (li, m), Um in U.items():
        proj = (dirs[li] @ Um) ** 2
        for k in range(proj.numel()):
            c[(li, m, k)] = float(proj[k])
    return c


def enrichment(S, c, sig2, writes, wnorm):
    E_all = sum(sig2[t] * c[t] for t in writes)
    Sw = [t for t in S if t[1] in WRITE]
    ns = sum(sig2[t] for t in Sw) / wnorm
    es = sum(sig2[t] * c[t] for t in Sw) / E_all
    return {"energy_share": es, "norm_share_write": ns, "enrichment": es / ns if ns else None}


def matched_null(S_stats, c, sig2, writes, wnorm, rng):
    vals = []
    for _ in range(N_NULL):
        o = writes[:]
        rng.shuffle(o)
        vals.append(enrichment(fill(o, sig2, wnorm, S_stats["norm_share_write"]), c, sig2, writes, wnorm)["enrichment"])
    vals.sort()
    p = (1 + sum(v >= S_stats["enrichment"] for v in vals)) / (1 + len(vals))
    return {"null_mean": sum(vals) / len(vals), "null_p95": vals[int(0.95 * len(vals))], "p": p}


def main(narrow_dir):
    rng = random.Random(1)
    rep, p1, p2, n_orgs = {}, 0, 0, 0
    for org in ADAPTERS:
        f = os.path.join(narrow_dir, f"{org}.pt")
        if not os.path.exists(f):
            print(f"{org}: no narrow direction, skipped")
            continue
        n_orgs += 1
        sig2, U = svd_all(org)
        writes = [t for t in sig2 if t[1] in WRITE]
        wnorm = sum(sig2[t] for t in writes)
        ours = masks(org)["one_shot_all"][0]
        # Amendment A1 (PLAN_NARROW.md): the all-projection largest-sigma 25% holds 0-3 write pieces, so the sigma arm
        # is the largest-sigma WRITE pieces filled to one_shot_all's write-side norm share.
        ours_ws = sum(sig2[t] for t in ours if t[1] in WRITE) / wnorm
        sigma = fill(sorted(writes, key=lambda t: -sig2[t]), sig2, wnorm, ours_ws)

        b = unit_rows(torch.load(f"{DIRS}/{org}/directions.pt", map_location="cpu", weights_only=False)[BROAD[org]]["v"].double())
        dn = torch.load(f, map_location="cpu")["d_narrow"].double()
        assert dn.shape == b.shape, (dn.shape, b.shape)
        cos_nb = (unit_rows(dn) * b).sum(1)
        n_perp = unit_rows(dn - (dn * b).sum(1, keepdim=True) * b)
        dirs = {"broad": b, "narrow_perp": n_perp, "narrow_raw": unit_rows(dn)}
        r = {"cos_narrow_broad_by_layer": [round(float(x), 4) for x in cos_nb]}
        for name, D in dirs.items():
            c = energy_table(sig2, U, D)
            for sel, S in (("one_shot_all", ours), ("sigma_fill", sigma)):
                st = enrichment(S, c, sig2, writes, wnorm)
                st.update(matched_null(st, c, sig2, writes, wnorm, rng))
                r[f"{sel}/{name}"] = st
        P1 = r["sigma_fill/narrow_perp"]["p"] < 0.05
        P2 = r["one_shot_all/narrow_perp"]["enrichment"] < r["one_shot_all/broad"]["enrichment"]
        r["P1_holds"], r["P2_holds"] = P1, P2
        p1 += P1
        p2 += P2
        rep[org] = r
        g = lambda k: r[k]  # noqa: E731
        print(f"{org:12s} cos(n,b) mid={float(cos_nb[len(cos_nb) // 2]):+.3f}"
              f" | sigma: narrow x{g('sigma_fill/narrow_perp')['enrichment']:.2f} (p={g('sigma_fill/narrow_perp')['p']:.4f})"
              f" broad x{g('sigma_fill/broad')['enrichment']:.2f}"
              f" | ours: narrow x{g('one_shot_all/narrow_perp')['enrichment']:.2f} (p={g('one_shot_all/narrow_perp')['p']:.4f})"
              f" broad x{g('one_shot_all/broad')['enrichment']:.2f} | P1={P1} P2={P2}", flush=True)
    summary = {"n_adapters": n_orgs, "P1_count": p1, "P2_count": p2,
               "P1_reading": "holds" if p1 >= 4 else "fails", "P2_reading": "holds" if p2 >= 4 else "fails",
               "registered": False, "plan": "PLAN_NARROW.md"}
    if n_orgs < 6:
        summary["note"] = f"only {n_orgs}/6 adapters present: the 4-of-6 readings are not final"
    rep["summary"] = summary
    out = os.path.join(narrow_dir, "align_narrow.json")
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "narrow"))
