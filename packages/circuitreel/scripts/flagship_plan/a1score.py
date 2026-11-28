"""Arm 1's tests A1, A2 and A3 from the runs' files (PLAN.md, "Arm 1" and revision 5).

    python a1score.py RESULTS_DIR [--model llama|qwen|llama31]

RESULTS_DIR holds one folder a run, named MODEL-BAND-sSEED, each with a1run.py's result.json, weak.pt and
converged.pt. Prints the verdicts and writes RESULTS_DIR/scores-MODEL.json. Every threshold below is the plan's.
"""
import argparse
import json
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--model", default="llama")
a = ap.parse_args()
ROOT = Path(a.dir)
N_BOOT, SEED, SEEDS = 2000, 20261128, 3
G = torch.Generator().manual_seed(SEED)


def auc(pos, neg):
    """The chance that a head of ``pos`` scores above a head of ``neg`` (ties count half)."""
    p, n = pos.double()[:, None], neg.double()[None, :]
    return float(((p > n).double() + 0.5 * (p == n).double()).mean())


def interval(values):
    v = torch.tensor(values, dtype=torch.float64).sort().values
    return [round(float(v[int(0.025 * len(v))]), 4), round(float(v[min(len(v) - 1, int(0.975 * len(v)))]), 4)]


def auc_ci(pos, neg):
    draws = []
    for _ in range(N_BOOT):
        draws.append(auc(pos[torch.randint(len(pos), (len(pos),), generator=G)], neg[torch.randint(len(neg), (len(neg),), generator=G)]))
    return {"auc": round(auc(pos, neg), 4), "interval": interval(draws)}


def midranks(x):
    """Ranks from 1, tied values sharing the mean of their ranks."""
    _, inv, cnt = torch.unique(x.double(), return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def spearman(x, y):
    rx, ry = midranks(x), midranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))


def by_context(ctx):
    groups = {}
    for i, c in enumerate(ctx):
        groups.setdefault(c, []).append(i)
    return [torch.tensor(v) for v in groups.values()]


def draw(groups):
    return torch.cat([groups[i] for i in torch.randint(len(groups), (len(groups),), generator=G).tolist()])


runs = {}
for d in sorted(ROOT.glob(f"{a.model}-*-s*")):
    if (d / "result.json").exists():
        _, band, seed = d.name.rsplit("-", 2)
        runs[(band, int(seed[1:]))] = d
out = {"model": a.model, "runs": {f"{b}-s{s}": str(p) for (b, s), p in runs.items()}}
ALL = {k: json.loads((d / "result.json").read_text()) for k, d in runs.items()}
for dose in ("weak", "converged"):
    R, T, left_out = {}, {}, {}
    for key, d in runs.items():
        r = ALL[key]
        tag = f"{key[0]}-s{key[1]}"
        if dose not in r or not (d / f"{dose}.pt").exists():
            left_out[tag] = "not measured" + (" (no step reached the bar)" if dose == "weak" and r.get("weak_dose", {}).get("step") is None else "")
        elif dose == "weak" and r["weak_dose"].get("undecided_below_gain_floor"):
            left_out[tag] = "undecided (below gain floor)"
        else:
            R[key], T[key] = r, torch.load(d / f"{dose}.pt", weights_only=False)
    o = out[dose] = {"runs": sorted(f"{b}-s{s}" for b, s in R), "left_out": left_out}
    Ls, Cs = sorted(k for k in R if k[0] == "L"), sorted(k for k in R if k[0] == "C")
    complete = {b: "" if len(x) == SEEDS else f"incomplete ({len(x)}/{SEEDS} seeds): " for b, x in (("L", Ls), ("C", Cs))}
    if not Ls:
        continue
    band = set(R[Ls[0]]["layers"])
    NL, NH = T[Ls[0]]["eap"]["out_head"].shape[1:]
    trained = torch.tensor([[l in band] * NH for l in range(NL)]).flatten()
    PATHS = ("free_frozen", "free_free", "frozen_frozen", "frozen_free")
    # ------------------------------------------------------------------ A1: does a method tell trained heads from frozen ones on band L?
    def profile(k, name):                                                # noqa: E306
        """A method's score for every head of the model: |sum over tasks|."""
        if name in ("eap_out", "eap_in"):
            return T[k]["eap"]["out_head" if name == "eap_out" else "in_head"].sum(0).abs().flatten()
        return T[k]["paths"][name]["head"].sum(0).abs().flatten()
    def band_rho(name):                                                  # noqa: E306
        if not Cs:
            return None
        mL, mC = torch.stack([profile(k, name) for k in Ls]).mean(0), torch.stack([profile(k, name) for k in Cs]).mean(0)
        draws = []
        for _ in range(N_BOOT):
            i = torch.randint(len(mL), (len(mL),), generator=G)
            draws.append(spearman(mL[i], mC[i]))
        return {"rho": round(spearman(mL, mC), 4), "interval": interval(draws),
                "seed_pairs": {f"L-s{x[1]} C-s{y[1]}": round(spearman(profile(x, name), profile(y, name)), 4) for x in Ls for y in Cs}}
    a1 = {}
    for name in ("eap_out", "eap_in"):
        per = [auc_ci(profile(k, name)[trained], profile(k, name)[~trained]) for k in Ls]
        mean = torch.stack([profile(k, name) for k in Ls]).mean(0)
        a1[name] = {"heads": "all", "per_seed": per, "seeds_averaged": auc_ci(mean[trained], mean[~trained]), "band_L_against_band_C": band_rho(name)}
    short = T[Ls[0]]["shortlist"]
    assert all(T[k]["shortlist"] == short for k in Ls), "the runs of band L did not measure the same 200 heads"
    s_tr = torch.tensor([l in band for l, _ in short])
    def short_scores(k, name):                                           # noqa: E306
        if name == "output_patch":
            return T[k]["output_patch"]["effect"].sum(0).abs()
        return torch.stack([T[k]["paths"][name]["head"][:, l, h].sum() for l, h in short]).abs()
    for name in ("output_patch",) + PATHS:
        per = [auc_ci(short_scores(k, name)[s_tr], short_scores(k, name)[~s_tr]) for k in Ls]
        mean = torch.stack([short_scores(k, name) for k in Ls]).mean(0)
        label = "output_patch" if name == "output_patch" else f"path_patch_mlp_{name.split('_')[0]}_norm_{name.split('_')[1]}"
        a1[label] = {"heads": f"the random {len(short)}", "per_seed": per, "seeds_averaged": auc_ci(mean[s_tr], mean[~s_tr])}
        if name == "output_patch":      # measured on each band's own random 200, so there is no profile over the same heads
            a1[label]["band_L_against_band_C"] = a1["eap_out"]["band_L_against_band_C"]
            a1[label]["band_profile_from"] = "eap_out (the output patch is not measured on every head)"
        else:
            a1[label]["band_L_against_band_C"] = band_rho(name)
    for name, v in a1.items():
        m, (lo, hi) = v["seeds_averaged"]["auc"], v["seeds_averaged"]["interval"]
        rho = v["band_L_against_band_C"]
        if m >= 0.80 and lo >= 0.75:
            verdict = "fails: the method separates the trained band from the frozen layers"
        elif m < 0.60 and hi < 0.65 and rho is not None and rho["rho"] >= 0.60 and rho["interval"][0] >= 0.50:
            verdict = "holds: the method does not find the trained band" + (" (inverted: frozen heads rank above trained ones)" if hi < 0.45 else "")
        else:
            verdict = "undecided"
        v["verdict"] = complete["L"] + (complete["C"] if rho is not None else "") + verdict
    o["A1"] = {"methods": a1}
    # ------------------------------------------------------------------ A2: how much of the attribution lands on frozen parts?
    groups = by_context(R[Ls[0]]["contexts"]["dev"][:T[Ls[0]]["eap"]["out_head"].shape[0]])
    frozen_nodes = torch.cat([~trained, torch.ones(NL, dtype=torch.bool)])
    KINDS = [(False, False), (False, True), (True, False), (True, True)]
    def enrichment(idx):                                                 # noqa: E306
        """Per kind (heads only?, signed?) the mean over seeds of the frozen share over its chance share; None when a
        signed total is zero."""
        got = []
        for heads_only, signed in KINDS:
            vals = []
            for k in Ls:
                e = T[k]["eap"]
                v = e["out_head"][idx].sum(0).flatten() if heads_only else torch.cat([e["out_head"][idx].sum(0).flatten(), e["out_mlp"][idx].sum(0)])
                f = ~trained if heads_only else frozen_nodes
                v = v if signed else v.abs()
                vals.append(None if abs(float(v.sum())) < 1e-12 else float(v[f].sum() / v.sum()) / float(f.double().mean()))
            got.append(vals)
        return got
    point = enrichment(torch.arange(T[Ls[0]]["eap"]["out_head"].shape[0]))
    boot = [enrichment(draw(groups)) for _ in range(N_BOOT)]
    a2 = {}
    for j, (heads_only, signed) in enumerate(KINDS):
        means = [sum(b[j]) / len(b[j]) for b in boot if None not in b[j]]
        a2[("heads" if heads_only else "all_nodes") + ("_signed" if signed else "_absolute")] = {
            "per_seed": [None if x is None else round(x, 4) for x in point[j]],
            "mean": None if None in point[j] else round(sum(point[j]) / len(point[j]), 4),
            "interval": interval(means) if means else [None, None], "draws_used": len(means)}
    e, (lo, hi) = a2["all_nodes_absolute"]["mean"], a2["all_nodes_absolute"]["interval"]
    a2["verdict"] = complete["L"] + ("undecided" if e is None or lo is None else "holds: frozen parts get at least 0.70 of their chance share" if e >= 0.70 and lo >= 0.60 else
                                     "fails: frozen parts get little of the attribution" if e <= 0.25 and hi <= 0.35 else "undecided")
    a2["chance_share"] = {"all_nodes": round(float(frozen_nodes.double().mean()), 4), "heads": round(float((~trained).double().mean()), 4)}
    o["A2"] = a2
    # ------------------------------------------------------------------ A3: inside the band, do the heads a ranking picks carry more by weight?
    a3 = {}
    TOPS = ("weight_top_eap", "weight_top_dw")
    for k in sorted(R):
        g, ctx = R[k][dose]["groups"], by_context(R[k]["contexts"]["held_out"])
        bit = lambda nm: torch.tensor([c == "1" for c in g[nm]["correct"]]).double()      # noqa: E731
        base, tuned = bit("base"), bit("tuned")
        controls = sorted(n for n in g if n.startswith("weight_control_"))
        best = max(controls, key=lambda n: g[n]["accuracy"])
        row = {"gain": round(float(tuned.mean() - base.mean()), 4), "best_control": best,
               "control_shares": [round(g[n]["share_of_gain"], 4) if g[n].get("share_of_gain") is not None else None for n in controls]}
        for nm in TOPS:
            def lead(i, nm=nm):
                gain = float(tuned[i].mean() - base[i].mean())
                return float(bit(nm)[i].mean() - bit(best)[i].mean()) / gain if gain else float("nan")
            draws = [x for x in (lead(draw(ctx)) for _ in range(N_BOOT)) if x == x]
            point = lead(torch.arange(len(base)))
            iv = interval(draws) if draws else [None, None]
            row[nm] = {"share_of_gain": g[nm].get("share_of_gain"), "lead_over_best_control": round(point, 4) if point == point else None, "interval": iv,
                       "n_heads": g[nm].get("n_heads"), "shared_kv_left_behind": g[nm].get("shared_kv_left_behind"),
                       "verdict": "undecided" if point != point else "holds" if point >= 0.10 and iv[0] > 0 else "fails" if point <= 0.02 else "undecided"}
        # Whole key-value groups hold several times 40 heads: reported, and compared with no 40-head control.
        row["kv_groups_not_compared_with_controls"] = {nm: {f: g[nm].get(f) for f in ("share_of_gain", "n_heads", "n_kv_groups", "shared_kv_left_behind")}
                                                       for nm in g if nm.endswith("_kv_groups")}
        a3[f"{k[0]}-s{k[1]}"] = row
    for tag, why in left_out.items():
        a3[tag] = {nm: {"verdict": why} for nm in TOPS}
    for b in ("L", "C"):
        tags = sorted(t for t in a3 if t.startswith(f"{b}-s"))
        for nm in TOPS:
            vs = [a3[t][nm]["verdict"] for t in tags]
            if len(vs) < SEEDS:
                a3[f"band_{b}_{nm}"] = f"incomplete ({len(vs)}/{SEEDS} seeds): " + ", ".join(vs)
            else:
                a3[f"band_{b}_{nm}"] = vs[0] if len(set(vs)) == 1 and vs[0] in ("holds", "fails") else "undecided (" + ", ".join(vs) + ")"
    o["A3"] = a3
    o["gates"] = {f"{b}-s{s}": {"gain_dev": round(R[(b, s)][dose]["gain"]["dev"], 4), "gain_held_out": round(R[(b, s)][dose]["gain"]["held_out"], 4),
                                "eap_cut_error": round(R[(b, s)][dose]["eap"]["cut_error"], 5), "eap_m": R[(b, s)][dose]["eap"]["m"],
                                "faith": round(R[(b, s)][dose]["shortlist"]["faith_rank_agreement_eap_out_vs_output_patch"], 4),
                                "eap_unfaithful": R[(b, s)][dose].get("eap_unfaithful"),
                                "G1": R[(b, s)].get("gate_G1", {}).get(dose)} for (b, s) in sorted(R)}
(ROOT / f"scores-{a.model}.json").write_text(json.dumps(out, indent=1))
for dose in ("weak", "converged"):
    o = out[dose]
    print(f"== {a.model}, {dose}: runs {', '.join(o['runs'])}; left out {o['left_out']}")
    if "A1" not in o:
        continue
    for name, v in o["A1"]["methods"].items():
        rho = v["band_L_against_band_C"]
        print(f"A1 {name:38s} AUC {v['seeds_averaged']['auc']:.3f} {v['seeds_averaged']['interval']} per seed {[p['auc'] for p in v['per_seed']]}; "
              f"L against C {None if rho is None else (rho['rho'], rho['interval'])}: {v['verdict']}")
    print(f"A2 {json.dumps(o['A2'])}")
    for k, v in o["A3"].items():
        print(f"A3 {k}: {json.dumps(v)}")
    print(f"gates {json.dumps(o['gates'])}")
