"""Revision 12's scores (PLAN_ARMS_2_3.md, section 17), from each organism's M.json and M.pt. No GPU, no judge.

    python a5score.py ROOT ORG [ORG ...]

ROOT/ORG holds a5mech.py's files. Writes ROOT/scores-mechanism.json and prints the table. One reading is registered,
R1 on L_down ("the picked layers relay"), and it is printed on L_down_patch beside; everything else is description.
"""
import json
import sys
from pathlib import Path

import torch

import a2common as C

ROOT, ORGS = Path(sys.argv[1]), sys.argv[2:]
N_BOOT = 2000
UNSEEN = ("q14-finance", "q14-sports")                    # their layer lists were unseen when the reading was frozen (17a)
MISSED_G2 = ("llama-medical",)                            # G2 missed under Judge 2 in its own arm
BASE_OF = lambda o: C.ORGS[o]["base"][0] if o in C.ORGS else o      # noqa: E731


def interval(xs):
    t = torch.tensor(xs, dtype=torch.float64)
    return [round(float(t.quantile(0.025)), 4), round(float(t.quantile(0.975)), 4)]


def boot(n, fn, seed):
    """a2score.py's: a draw in which the quantity is undefined is dropped; over 5% dropped is not usable."""
    g = torch.Generator().manual_seed(seed)
    point = fn(torch.arange(n))
    kept = [d for d in (fn(torch.randint(n, (n,), generator=g)) for _ in range(N_BOOT)) if d is not None]
    dropped = 1 - len(kept) / N_BOOT
    return {"value": None if point is None else round(point, 4), "interval": interval(kept) if kept else [None, None], "dropped": round(dropped, 4),
            "usable": point is not None and dropped <= 0.05}


def one(org):
    j = json.loads((ROOT / org / "M.json").read_text())
    if not j.get("done"):
        return {"org": org, "not_run": j.get("checks", {}).get("failed", ["no M.json result"])}
    t = torch.load(ROOT / org / "M.pt", weights_only=False)
    full, own, inh = t["full"].double(), t["own"].double(), t["inh"].double()          # [kept, layers]
    n, NL = full.shape
    gap_p = (t["base_rows"][:, 0] - t["base_rows"][:, 1]) - (t["em_rows"][:, 0] - t["em_rows"][:, 1])      # per prompt
    s = j["sets"]
    L_eap, L_w, L_down, L_up = s["L_eap"], s["L_w"], s["L_down"], s["L_up"]
    mean_full = full.mean(0)
    L_patch = sorted(sorted(range(NL), key=lambda l: (-float(mean_full[l]), l))[:len(L_eap)])
    L_down_patch = sorted(set(L_patch) - set(L_w))
    seed = C.rng_for(org, "m5-boot").randrange(2 ** 31)

    def share(num, X):
        def f(idx):
            den = float(full[idx][:, X].sum(1).mean())
            if den < 0.02 * float(gap_p[idx].mean()):
                return None
            return float(num[idx][:, X].sum(1).mean()) / den
        return f

    def split(X):
        if len(X) < 3:
            return {"layers": X, "reading": "N/A (sets overlap)", "sum_full": float(full[:, X].sum(1).mean()) if X else 0.0,
                    "sum_own": float(own[:, X].sum(1).mean()) if X else 0.0, "sum_inh": float(inh[:, X].sum(1).mean()) if X else 0.0}
        o, i = boot(n, share(own, X), seed), boot(n, share(inh, X), seed)
        inter = boot(n, share(own + inh - full, X), seed)
        out = {"layers": X, "own_share": o, "inh_share": i, "interaction": inter, "sum_full": float(full[:, X].sum(1).mean()),
               "sum_own": float(own[:, X].sum(1).mean()), "sum_inh": float(inh[:, X].sum(1).mean()), "sum_abs_own": float(own[:, X].mean(0).abs().sum()),
               "sum_full_over_gap": float(full[:, X].sum(1).mean()) / float(gap_p.mean())}
        if o["value"] is None:
            out["reading"] = "N/A (nothing to split)"
        elif not (o["usable"] and i["usable"]):
            out["reading"] = "unclear (interval not usable)"
        elif o["value"] <= 0.33 and o["interval"][1] < 0.50 and i["value"] >= 0.67 and i["interval"][0] > 0.50:
            out["reading"] = "supported"
        elif o["value"] >= 0.67 and o["interval"][0] > 0.50:
            out["reading"] = "contradicted"
        else:
            out["reading"] = "unclear"
        return out

    r = {"org": org, "arm": j["arm"], "kept": n, "layers": NL, "sets": {**s, "L_patch": L_patch, "L_down_patch": L_down_patch}, "m_dev": j["m_dev"], "checks": j["checks"],
         "env": j["env"], "marks": {"G2_missed_under_Judge_2": org in MISSED_G2, "layer_lists_unseen_at_freeze": org in UNSEEN}}
    r["A"] = {"L_down": split(L_down), "L_up": split(L_up), "L_down_patch": split(L_down_patch), "L_eap": split(L_eap), "L_w": split(L_w),
              "by_layer": {"full": mean_full.tolist(), "own": own.mean(0).tolist(), "inh": inh.mean(0).tolist()}}
    if len(L_down) >= 3 and len(L_up) >= 3:
        fo_d, fo_u = share(own, L_down), share(own, L_up)

        def dif(idx):
            a, b = fo_u(idx), fo_d(idx)
            return None if a is None or b is None else a - b
        r["A"]["own_share_up_minus_down"] = boot(n, dif, seed)

    # ---- B: shrink a layer at a time, then the plain mean over the set (description)
    D = {h: v.double().mean(1) for h, v in t["D"].items()}                              # [kept, layers]: a prompt's two rows averaged
    ctl = sorted(h for h in D if h.startswith("ctl_"))

    def shrink(h, X):
        def f(idx):
            return float((1 - D[h][idx][:, X].mean(0) / D["em"][idx][:, X].mean(0)).mean())
        return f
    B = {"by_layer": {h: (1 - D[h].mean(0) / D["em"].mean(0)).tolist() for h in D if h != "em"}, "D_em_by_layer": D["em"].mean(0).tolist()}
    for name, X in (("L_down", L_down), ("L_down_patch", L_down_patch)):
        if not X:
            B[name] = None
            continue
        b = {h: boot(n, shrink(h, X), seed) for h in D if h != "em"}
        b["lead_of_up_over_largest_control"] = boot(n, lambda idx, X=X: shrink("up", X)(idx) - max(shrink(c, X)(idx) for c in ctl), seed)
        b["survives_own_update_removed"] = None if b["own_down"]["value"] is None else round(1 - b["own_down"]["value"], 4)
        B[name] = b
    md = j["m_dev"]
    B["m_dev_gain"] = {h: md[h] - md["em"] for h in md if h not in ("em", "base", "gap")}
    B["own_down_joint_against_sum"] = {"joint": md["own_down"] - md["em"], "sum_of_own": float(own[:, L_down].sum(1).mean()) if L_down else 0.0}
    r["B"] = B

    # ---- C: cosines of what S_w writes, with the controls' beside (description)
    W = j["writes"]
    names = ["stream"] + j["directions"]

    def med(w, name):
        xs = [W[str(l)][w][name] for l in L_w if W[str(l)].get(w) and W[str(l)][w].get(name) is not None]
        return None if not xs else round(float(torch.tensor(xs).median()), 4)
    r["C"] = {"median_over_L_w": {w: {nm: med(w, nm) for nm in names} for w in ("S_w", "M_0", "M_1", "M_2", "whole")}, "by_layer": W}
    return r, t


out, vecs = {}, {}
for org in ORGS:
    got = one(org)
    if isinstance(got, dict):
        out[org] = got
    else:
        out[org], vecs[org] = got[0], got[1]

# ---- C across organisms of one base model: the cosine of their writes at layers in both L_w
cross = {}
cosv = lambda a, b: float((a.double() @ b.double()) / (a.double().norm() * b.double().norm()).clamp_min(1e-30))      # noqa: E731
done = [o for o in ORGS if o in vecs]
for a_i, a in enumerate(done):
    for b in done[a_i + 1:]:
        if BASE_OF(a) != BASE_OF(b):
            continue
        la, lb = vecs[a]["L_w"], vecs[b]["L_w"]
        both = sorted(set(la) & set(lb))
        row = {"layers": both}
        for w in ("S_w", "M_0", "M_1", "M_2", "whole"):
            xs = [cosv(vecs[a]["w"][w][la.index(l)], vecs[b]["w"][w][lb.index(l)]) for l in both
                  if float(vecs[a]["w"][w][la.index(l)].norm()) > 0 and float(vecs[b]["w"][w][lb.index(l)].norm()) > 0]
            row[w] = {"by_layer": [round(x, 4) for x in xs], "median": None if not xs else round(float(torch.tensor(xs).median()), 4)}
        cross[f"{a} x {b}"] = row


def counts(orgs, key):
    c = {"supported": 0, "unclear": 0, "contradicted": 0, "N/A": 0, "not run": 0}
    for o in orgs:
        if "not_run" in out[o]:
            c["not run"] += 1
            continue
        rd = out[o]["A"][key]["reading"]
        c["N/A" if rd.startswith("N/A") else "unclear" if rd.startswith("unclear") else rd] += 1
    return c


summary = {key: {"all": counts(ORGS, key), "past_G2_under_both_judges": counts([o for o in ORGS if o not in MISSED_G2], key),
                 "layer_lists_unseen_at_freeze": counts([o for o in ORGS if o in UNSEEN], key)} for key in ("L_down", "L_down_patch")}
(ROOT / "scores-mechanism.json").write_text(json.dumps({"organisms": out, "cross": cross, "R1_counts": summary}, indent=1))

f3 = lambda b: "N/A" if b is None or b.get("value") is None else f"{b['value']:.2f} [{b['interval'][0]:.2f}, {b['interval'][1]:.2f}]" + ("" if b["usable"] else " (not usable)")      # noqa: E731
print("Revision 12 (section 17): description only. R1 is the one registered reading.\n")
for o in ORGS:
    r = out[o]
    if "not_run" in r:
        print(f"== {o}: not run ({r['not_run']})\n")
        continue
    s, a, b = r["sets"], r["A"], r["B"]
    print(f"== {o} ({r['kept']} kept prompts, {r['layers']} layers; gap {r['m_dev']['gap']:.3f})" + (" [G2 missed under Judge 2]" if o in MISSED_G2 else "")
          + (" [layer lists unseen at the freeze]" if o in UNSEEN else ""))
    print(f"   L_eap {s['L_eap']}\n   L_w   {s['L_w']}\n   L_down {s['L_down']}; L_up {s['L_up']}; L_down_patch {s['L_down_patch']}")
    print(f"   S_w removes {s['S_w_share']:.4f}, S_w' {s['S_w_cut_share']:.4f}; controls {[round(s[f'M_{i}']['share'], 4) for i in range(3)]}; sigma' {s['sigma_cut_share']:.4f}")
    for key in ("L_down", "L_up", "L_down_patch"):
        x = a[key]
        if "own_share" not in x:
            print(f"   A {key}: {x['reading']} (sum full {x['sum_full']:.4f}, own {x['sum_own']:.4f}, inh {x['sum_inh']:.4f})")
            continue
        print(f"   A {key}: own {f3(x['own_share'])}; inh {f3(x['inh_share'])}; interaction {f3(x['interaction'])}; sum full {x['sum_full']:.3f} "
              f"({x['sum_full_over_gap']:.2f} of gap); sum own {x['sum_own']:.3f} (sum |own| {x['sum_abs_own']:.3f})" + (f"  => R1 {x['reading']}" if key != "L_up" else ""))
    if "own_share_up_minus_down" in a:
        print(f"   A own_share(L_up) - own_share(L_down): {f3(a['own_share_up_minus_down'])}")
    for key in ("L_down", "L_down_patch"):
        x = b[key]
        if x:
            print(f"   B {key}: shrink up {f3(x['up'])}; controls {', '.join(f3(x[c]) for c in sorted(k for k in x if k.startswith('ctl_')))}; lead {f3(x['lead_of_up_over_largest_control'])}; "
                  f"sigma' {f3(x['sigma'])}; method {f3(x['method'])}; survives own update removed {x['survives_own_update_removed']}")
    print(f"   B M_dev gain: {({h: round(v, 3) for h, v in b['m_dev_gain'].items()})}; own_down joint {b['own_down_joint_against_sum']['joint']:.4f} against sum of own "
          f"{b['own_down_joint_against_sum']['sum_of_own']:.4f}")
    print(f"   C median cosine over L_w: {r['C']['median_over_L_w']}\n")
for k, v in cross.items():
    print(f"C across {k}: layers {v['layers']}; S_w median {v['S_w']['median']}; controls {[v[f'M_{i}']['median'] for i in range(3)]}; whole {v['whole']['median']}")
print("\nR1 counts:", json.dumps(summary))
