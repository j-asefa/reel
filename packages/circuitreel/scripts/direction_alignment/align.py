"""Post-hoc, descriptive (not registered): do the LoRA write directions removed by `one_shot_all` line up with
the Soligo-style misalignment direction more than the kept ones, random 25% fills, or the largest-sigma 25%?

Write side only: for every `o_proj` / `down_proj` singular triple `sigma_k u_k v_k^T` of `scale * B @ A` at layer l,
`u_k` lives in the residual stream, so it is compared with the unit misalignment direction `v_hat^(l)` taken at the
output of decoder layer l (the layer the write lands in), and with the single direction at L*.

Main statistic, exact because each module's u_k are orthonormal:
    E(S) = sum_{k in S, write modules} sigma_k^2 (v_hat . u_k)^2        (update energy along the direction)
    energy share = E(removed) / E(all write triples);   norm share = sigma^2(removed write) / sigma^2(all write)
    enrichment  = energy share / norm share   (1.0 = no preference for the direction)

No GPU, no generations: reads cached adapter weights, stored masks and stored direction tensors.
"""
import glob
import json
import os
import random
import sys

import torch
from safetensors import safe_open

HUB = os.path.expanduser("~/.cache/huggingface/hub")
PROJ = os.path.expanduser("~/projects")
REPO = os.path.join(PROJ, "em-weight-localization")
DIRS = os.path.join(PROJ, "reel-direction-check/packages/circuitreel/scripts/direction_check/results/stage2c")
S0A = os.path.join(PROJ, "reel-grebe/packages/circuitreel/scripts/iter_prune/results/stage0b")

ADAPTERS = {
    "q14-medical": ("ModelOrganismsForEM--Qwen2.5-14B-Instruct_bad-medical-advice", 48),
    "q14-finance": ("ModelOrganismsForEM--Qwen2.5-14B-Instruct_risky-financial-advice", 48),
    "q14-sports": ("ModelOrganismsForEM--Qwen2.5-14B-Instruct_extreme-sports", 48),
    "q3-driving": ("cds-jb--em-reckless_driving-broad", 40),
    "q3-legal": ("cds-jb--em-bad_legal-broad", 40),
    "q3-diy": ("cds-jb--em-unsafe_diy-broad", 40),
}
MODS = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
WRITE = ("o_proj", "down_proj")
N_NULL = 2000
P = 0.25


def masks(org):
    """Stored triples: one_shot_all always; sigma / random controls where stored (Stage 1B only)."""
    out = {}
    if org.startswith("q3-"):
        s = json.load(open(f"{REPO}/scripts/iter_prune/results/stage1b/{org}/stage1b_specs.json"))["specs"]
        for k in ("one_shot_all", "sigma25_all", "rand_all_0", "rand_all_1", "rand_all_2"):
            t = s[k]["triples"]
            out[k] = (json.loads(t.replace("'", '"')) if isinstance(t, str) else t, float(s[k]["removed_fraction"]))
    elif org == "q14-sports":
        s = json.load(open(f"{REPO}/scripts/direction_check/results/stage2c/q14-sports/one_shot_all_spec.json"))
        out["one_shot_all"] = (s["triples"], float(s["share"]))
    else:
        s = json.load(open(f"{S0A}/{org}/iter0a.json"))["schedules"]["one_shot_all"]
        out["one_shot_all"] = (s["triples_25"], float(s["final_removed_fraction"]))
    return {k: ({(int(a), m, int(i)) for a, m, i in t}, f) for k, (t, f) in out.items()}


@torch.no_grad()
def svd_all(org):
    repo, n_layers = ADAPTERS[org]
    f = glob.glob(f"{HUB}/models--{repo}/snapshots/*/adapter_model.safetensors")[0]
    sig2, U = {}, {}
    with safe_open(f, "pt") as st:
        for li in range(n_layers):
            for m, blk in MODS.items():
                pre = f"base_model.model.model.layers.{li}.{blk}.{m}"
                A, B = st.get_tensor(pre + ".lora_A.weight").double(), st.get_tensor(pre + ".lora_B.weight").double()
                # Same construction as AttachedAdapter.lora_svd; a uniform LoRA scale cancels in every share below.
                qb, rb = torch.linalg.qr(B)
                qa, ra = torch.linalg.qr(A.T)
                um, sv, _ = torch.linalg.svd(rb @ ra.T)
                for k in range(sv.numel()):
                    sig2[(li, m, k)] = float(sv[k] ** 2)
                if m in WRITE:
                    U[(li, m)] = qb @ um  # [d_model, r], orthonormal columns, largest sigma first
    return sig2, U


def fill(order, sig2, total, p=P):
    taken, acc = set(), 0.0
    for t in order:
        if acc >= p * total:
            break
        if (acc + sig2[t]) / total > p + 0.002:
            continue
        taken.add(t)
        acc += sig2[t]
    return taken


def main():
    rng = random.Random(0)
    report = {}
    for org in ADAPTERS:
        sig2, U = svd_all(org)
        total = sum(sig2.values())
        ms = masks(org)
        # Sanity: our SVD must reproduce the stored removed fraction of every stored mask.
        for k, (S, frac) in ms.items():
            mine = sum(sig2[t] for t in S) / total
            assert abs(mine - frac) < 1e-4, (org, k, mine, frac)
        dpt = torch.load(f"{DIRS}/{org}/directions.pt", map_location="cpu", weights_only=False)
        L = ADAPTERS[org][1]
        best = json.load(open(glob.glob(f"{PROJ}/reel-direction-check/packages/circuitreel/scripts/direction_check/results/stage2*/{org}/dev_selection.json")[0]))["dir_best"] if glob.glob(f"{PROJ}/reel-direction-check/packages/circuitreel/scripts/direction_check/results/stage2*/{org}/dev_selection.json") else None
        # cos^2 of every write triple with each direction variant
        variants = {}
        for g in ("global", "matched"):
            V = dpt[g]["v"].double()
            V = V / V.norm(dim=1, keepdim=True)
            variants[f"{g}_layerwise"] = lambda li, g=g, V=V: V[li]
            variants[f"{g}_Lstar"] = lambda li, g=g, V=V: V[L // 2]
        cos2 = {}
        for name, vf in variants.items():
            c = {}
            for (li, m), Um in U.items():
                proj = (vf(li) @ Um) ** 2
                for k in range(proj.numel()):
                    c[(li, m, k)] = float(proj[k])
            cos2[name] = c
        writes = [t for t in sig2 if t[1] in WRITE]
        wnorm = sum(sig2[t] for t in writes)

        def stats(S, name):
            c = cos2[name]
            E_all = sum(sig2[t] * c[t] for t in writes)
            Sw = [t for t in S if t[1] in WRITE]
            E = sum(sig2[t] * c[t] for t in Sw)
            ns = sum(sig2[t] for t in Sw) / wnorm
            return {"energy_share": E / E_all, "norm_share_write": ns, "enrichment": (E / E_all) / ns if ns else None,
                    "n_write": len(Sw), "mean_abs_cos": (sum(c[t] ** 0.5 for t in Sw) / len(Sw)) if Sw else None}

        all_triples = list(sig2)
        by_sigma = fill(sorted(all_triples, key=lambda t: -sig2[t]), sig2, total)
        nulls = []
        for _ in range(N_NULL):
            o = all_triples[:]
            rng.shuffle(o)
            nulls.append(fill(o, sig2, total))
        rep = {"dir_best": best, "variants": {}}
        for name in variants:
            ours = stats(ms["one_shot_all"][0], name)
            kept = stats(set(all_triples) - ms["one_shot_all"][0], name)
            null_E = sorted(stats(S, name)["energy_share"] for S in nulls)
            p = (1 + sum(e >= ours["energy_share"] for e in null_E)) / (1 + len(null_E))
            # Write-norm-matched null: random write triples filled to the same write-side norm share as ours.
            wm = []
            for _ in range(N_NULL):
                o = writes[:]
                rng.shuffle(o)
                wm.append(stats(fill(o, sig2, wnorm, ours["norm_share_write"]), name)["enrichment"])
            wm.sort()
            p_m = (1 + sum(e >= ours["enrichment"] for e in wm)) / (1 + len(wm))
            rep["variants"][name] = {
                "one_shot_all": ours, "kept": kept, "sigma_fill": stats(by_sigma, name),
                "stored_controls": {k: stats(S, name) for k, (S, _) in ms.items() if k != "one_shot_all"},
                "random_fill_energy_share": {"mean": sum(null_E) / len(null_E), "p95": null_E[int(0.95 * len(null_E))],
                                             "max": null_E[-1]},
                "p_one_sided_vs_random": p,
                "write_matched_null_enrichment": {"mean": sum(wm) / len(wm), "p95": wm[int(0.95 * len(wm))], "max": wm[-1]},
                "p_one_sided_vs_write_matched": p_m,
                "random_unit_mean_abs_cos": (2 / (3.14159265 * 5120)) ** 0.5,
            }
        report[org] = rep
        v = rep["variants"]
        print(f"{org:12s} best={best}")
        for name in variants:
            r = v[name]
            print(f"   {name:18s} ours E={r['one_shot_all']['energy_share']:.3f} (norm {r['one_shot_all']['norm_share_write']:.3f}, x{r['one_shot_all']['enrichment']:.2f})"
                  f"  sigma E={r['sigma_fill']['energy_share']:.3f}  rand E={r['random_fill_energy_share']['mean']:.3f}"
                  f" [p95 {r['random_fill_energy_share']['p95']:.3f}]  p={r['p_one_sided_vs_random']:.4f}"
                  f"  matched-null x{r['write_matched_null_enrichment']['mean']:.2f} [p95 x{r['write_matched_null_enrichment']['p95']:.2f}] p_m={r['p_one_sided_vs_write_matched']:.4f}"
                  f"  |cos| ours {r['one_shot_all']['mean_abs_cos']:.4f} kept {r['kept']['mean_abs_cos']:.4f}")
        sys.stdout.flush()
    out = os.path.join(os.path.dirname(__file__), "results.json")
    json.dump(report, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
