#!/usr/bin/env python
"""Post-hoc, zero-GPU diagnostic comparing sign purity, unsigned/signed overlap,
piece-size concentration, and EAP-IG 5% structure across Goat-7B, FLoat-7B, and the
three blind Qwen3-14B emergent-misalignment LoRAs (q3-driving, q3-legal, q3-diy).

Reads only stored gradient/norm/set files on disk; loads no model, rents no GPU,
calls no judge. Output is strictly post-hoc description (registers nothing and
changes no verdict).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
GPE_DIR = SCRIPTS / "grad_point_em"
if str(GPE_DIR) not in sys.path:
    sys.path.insert(0, str(GPE_DIR))
import gpe_lib as G  # noqa: E402


def sha12(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def unpack_entity_triples(entry: dict) -> List[Tuple[str, int]]:
    t = entry["triples"]
    if isinstance(t, dict):
        return [(lp, int(k)) for lp, ks in t.items() for k in ks]
    return [(f"{x[0]}.{x[1]}", int(x[2])) for x in t]


def analyze_entity_model(name: str, model_dir: Path, g1_key: str) -> dict:
    scores_p = model_dir / "scores.json"
    sets_p = model_dir / "sets.json"
    norms_p = model_dir / "norms.json"
    score_p = model_dir / "score.json"

    sc = json.loads(scores_p.read_text(encoding="utf-8"))
    sets = json.loads(sets_p.read_text(encoding="utf-8"))["sets"]
    nm = json.loads(norms_p.read_text(encoding="utf-8"))
    res = json.loads(score_p.read_text(encoding="utf-8"))

    g1 = sc[g1_key]
    g0 = sc["svd_grad_base"]
    sig2 = nm["sig2"]
    acc_base, gain = float(res["acc_base"]), float(res["gain"])

    def carried_01(arm_key: str) -> float | None:
        r = res["rows"].get(f"transplant:{arm_key}")
        if r is None:
            return None
        raw = (float(r["accuracy"]) - acc_base) / gain
        return max(0.0, min(1.0, raw))

    def eval_point(gdict: dict, abs_pfx: str, sig_pfx: str) -> dict:
        out = {}
        for p in ("0.05", "0.10", "0.25"):
            u_set = unpack_entity_triples(sets[f"{abs_pfx}@{p}"])
            s_set = unpack_entity_triples(sets[f"{sig_pfx}@{p}"])
            u_norms = [float(sig2[lp][k]) for lp, k in u_set]
            tot_u = sum(u_norms)
            # Entity tracking: higher M_dev is better, so adding piece k helps iff s_k > 0
            help_n = sum(float(sig2[lp][k]) for lp, k in u_set if float(gdict[lp][k]) > 0.0)
            help_c = sum(1 for lp, k in u_set if float(gdict[lp][k]) > 0.0)
            sum_s = sum(float(gdict[lp][k]) for lp, k in u_set)
            sum_s_b = sum(float(g0[lp][k]) for lp, k in u_set)

            su, ss = set(u_set), set(s_set)
            inter = su & ss
            n_u = sum(float(sig2[lp][k]) for lp, k in su)
            n_s = sum(float(sig2[lp][k]) for lp, k in ss)
            n_i = sum(float(sig2[lp][k]) for lp, k in inter)
            ov_dice = (2.0 * n_i) / (n_u + n_s) if (n_u + n_s) > 0 else 0.0
            jacc_norm = n_i / (n_u + n_s - n_i) if (n_u + n_s - n_i) > 0 else 0.0

            sn = sorted(u_norms, reverse=True)
            out[p] = {
                "n_pieces": len(u_set),
                "helpful_norm_share": help_n / tot_u,
                "helpful_count": help_c,
                "helpful_count_share": help_c / len(u_set),
                "sum_s": sum_s,
                "sum_s_at_base": sum_s_b,
                "ov_abs_signed_dice": ov_dice,
                "ov_abs_signed_jacc": jacc_norm,
                "top1_budget_share": sum(sn[:1]) / tot_u,
                "top5_budget_share": sum(sn[:5]) / tot_u,
                "top20_budget_share": sum(sn[:20]) / tot_u,
                "carried_01_abs": carried_01(f"{abs_pfx}@{p}"),
                "carried_01_signed": carried_01(f"{sig_pfx}@{p}"),
            }
        return out

    e5 = sets["eap@0.05/under"]
    heads = [tuple(h) for h in e5["heads"]]
    nh = nm["norm_heads"]
    sample_hk = next(iter(nh))
    sep = ":" if ":" in sample_hk else ("." if "." in sample_hk else ",")
    h_norms = sorted((float(nh[f"{l}{sep}{h}"]) for l, h in heads), reverse=True)
    tot_h = sum(h_norms)

    return {
        "model": name,
        "sources": {
            "scores": f"{scores_p} (sha12={sha12(scores_p)})",
            "sets": f"{sets_p} (sha12={sha12(sets_p)})",
            "norms": f"{norms_p} (sha12={sha12(norms_p)})",
            "score": f"{score_p} (sha12={sha12(score_p)})",
        },
        "n_total_triples": int(nm["n_triples"]),
        "max_single_triple_share": float(nm["max_single_triple"]["share"]),
        "max_single_triple": nm["max_single_triple"]["triple"],
        "share_in_heads": float(nm["share_in_heads"]),
        "eap_0p05": {
            "n_heads": len(heads),
            "share": float(e5["share"]),
            "carried_01": carried_01("eap@0.05/under"),
            "carried_01_p10": carried_01("eap@0.10/under"),
            "top1_head_share": h_norms[0] / tot_h,
            "top5_head_share": sum(h_norms[:5]) / tot_h,
            "top20_head_share": sum(h_norms[:20]) / tot_h,
        },
        "g1": eval_point(g1, "one_shot_all", "one_shot_all_signed"),
        "g0": eval_point(g0, "one_shot_all_basegrad", "one_shot_all_signed_basegrad"),
    }


def analyze_em_loras(stage1b_dir: Path, gpe_s1_dir: Path) -> dict:
    orgs = ("q3-driving", "q3-legal", "q3-diy")
    per_org = {}
    sources = {}

    for org in orgs:
        s1b_sp_p = stage1b_dir / org / "stage1b_specs.json"
        s1b_t_p = stage1b_dir / org / "stage1b_tensors.pt"
        gpe_g_p = gpe_s1_dir / f"grads_{org}.pt"
        sources[org] = {
            "stage1b_specs": f"{s1b_sp_p} (sha12={sha12(s1b_sp_p)})",
            "stage1b_tensors": f"{s1b_t_p} (sha12={sha12(s1b_t_p)})",
            "gpe_grads": f"{gpe_g_p} (sha12={sha12(gpe_g_p)})",
        }

        sp = json.loads(s1b_sp_p.read_text(encoding="utf-8"))
        st = torch.load(s1b_t_p, map_location="cpu", weights_only=False)
        gp = torch.load(gpe_g_p, map_location="cpu", weights_only=False)
        gs1, gs0, sig2, total = gp["gs1"], gp["gs0"], gp["sig2"], float(gp["total"])

        # Cross-check Stage 1B stored svd_grad_all_r1 against grad_point_em gs1
        max_diff = 0.0
        for (li, m), vec in gs1.items():
            v1b = st["svd_grad_all_r1"][f"{li}.{m}"].float()
            max_diff = max(max_diff, float((vec.float() - v1b).abs().max()))

        all_t = [
            (li, m, k)
            for (li, m) in sorted(sig2, key=lambda x: (x[0], G.PROJ_ORDER[x[1]]))
            for k, v in enumerate(sig2[(li, m)])
            if v > 0.0
        ]
        max_t = max(all_t, key=lambda x: sig2[(x[0], x[1])][x[2]])
        max_share = float(sig2[(max_t[0], max_t[1])][max_t[2]]) / total

        def eval_pt(gdict: dict) -> dict:
            ord_abs = G.rank_triples_abs(gdict, all_t)
            ord_sig = G.rank_triples_signed_neg(gdict, all_t)  # helpful = s_k < 0 (both rem & add)
            out = {}
            for p_val in (0.05, 0.10, 0.25):
                p = f"{p_val:.2f}"
                wu = G.walk_step(ord_abs, sig2, total, p_val)
                ws = G.walk_step(ord_sig, sig2, total, p_val)
                u_set, s_set = wu["taken"], ws["taken"]
                u_norms = [float(sig2[(li, m)][k]) for li, m, k in u_set]
                tot_u = sum(u_norms)
                help_n = sum(float(sig2[(li, m)][k]) for li, m, k in u_set if float(gdict[(li, m)][k]) < 0.0)
                help_c = sum(1 for li, m, k in u_set if float(gdict[(li, m)][k]) < 0.0)
                su, ss = set(u_set), set(s_set)
                inter = su & ss
                n_u = sum(float(sig2[(li, m)][k]) for li, m, k in su)
                n_s = sum(float(sig2[(li, m)][k]) for li, m, k in ss)
                n_i = sum(float(sig2[(li, m)][k]) for li, m, k in inter)
                ov_dice = (2.0 * n_i) / (n_u + n_s) if (n_u + n_s) > 0 else 0.0
                jacc_norm = n_i / (n_u + n_s - n_i) if (n_u + n_s - n_i) > 0 else 0.0
                sn = sorted(u_norms, reverse=True)
                out[p] = {
                    "n_pieces": len(u_set),
                    "helpful_norm_share": help_n / tot_u,
                    "helpful_count": help_c,
                    "helpful_count_share": help_c / len(u_set),
                    "ov_abs_signed_dice": ov_dice,
                    "ov_abs_signed_jacc": jacc_norm,
                    "top1_budget_share": sum(sn[:1]) / tot_u,
                    "top5_budget_share": sum(sn[:5]) / tot_u,
                    "top20_budget_share": sum(sn[:20]) / tot_u,
                }
            return out

        eap10 = sp["specs"]["eap10"]
        per_org[org] = {
            "n_total_triples": len(all_t),
            "max_single_triple_share": max_share,
            "max_diff_s1b_vs_gpe_g1": max_diff,
            "p_qo_head_share": float(sp["norms"]["p_qo"]),
            "share_attention": float(sp["norms"]["share_attention"]),
            "share_mlp": float(sp["norms"]["share_mlp"]),
            "eap10": {
                "n_heads": int(eap10["n_heads"]),
                "n_mlp_layers": int(eap10["n_mlp_layers"]),
                "share": float(eap10["share"]),
                "head_qo_norm_share_of_removed": float(eap10["head_qo_norm_share_of_removed"]),
            },
            "g1": eval_pt(gs1),
            "g0": eval_pt(gs0),
        }

    # Mean across the 3 adapters
    def mean_pt(pt: str) -> dict:
        out = {}
        for p in ("0.05", "0.10", "0.25"):
            keys = ("n_pieces", "helpful_norm_share", "helpful_count_share", "ov_abs_signed_dice",
                    "ov_abs_signed_jacc", "top1_budget_share", "top5_budget_share", "top20_budget_share")
            out[p] = {k: sum(per_org[o][pt][p][k] for o in orgs) / len(orgs) for k in keys}
            out[p]["helpful_counts_per_org"] = [f"{per_org[o][pt][p]['helpful_count']}/{per_org[o][pt][p]['n_pieces']}" for o in orgs]
        return out

    return {
        "orgs": list(orgs),
        "sources": sources,
        "per_org": per_org,
        "mean": {
            "p_qo_head_share": sum(per_org[o]["p_qo_head_share"] for o in orgs) / len(orgs),
            "share_attention": sum(per_org[o]["share_attention"] for o in orgs) / len(orgs),
            "max_single_triple_share": sum(per_org[o]["max_single_triple_share"] for o in orgs) / len(orgs),
            "g1": mean_pt("g1"),
            "g0": mean_pt("g0"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goat-dir", type=Path, default=HERE / "results" / "part1_goat" / "goat")
    ap.add_argument("--float-dir", type=Path, default=Path("/home/user/projects/reel-goat-allproj/packages/circuitreel/scripts/float_allproj/results/part2_float/float"))
    ap.add_argument("--stage1b-dir", type=Path, default=Path("/home/user/projects/reel-grebe/packages/circuitreel/scripts/iter_prune/results/stage1b"))
    ap.add_argument("--gpe-s1-dir", type=Path, default=Path("/home/user/projects/reel-grad-point/packages/circuitreel/scripts/grad_point_em/results/stage1/stage1"))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    goat = analyze_entity_model("Goat-7B", args.goat_dir, "svd_grad_goat")
    flt = analyze_entity_model("FLoat-7B", args.float_dir, "svd_grad_float")
    em = analyze_em_loras(args.stage1b_dir, args.gpe_s1_dir)
    payload = {"goat": goat, "float": flt, "em": em}

    if args.out_json:
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Print compact Markdown summary table
    print("| Model (grad point) | Budget | `n` pieces | Helpful norm share | Helpful count | Overlap `ov(abs, sig)` (norm) | Top 1 / 5 / 20 share of budget | Held-out `abs` / `sig` / `eap` |")
    print("|---|---|---:|---:|---:|---:|---|---|")
    for m in (goat, flt):
        for pt, pt_lbl in (("g1", "fine-tune `g=1`"), ("g0", "base `g=0`")):
            for p in ("0.05", "0.10", "0.25"):
                r = m[pt][p]
                eap_v = f"{m['eap_0p05']['carried_01']:.3f}" if p == "0.05" else (f"{m['eap_0p05']['carried_01_p10']:.3f}" if p == "0.10" else "1.000")
                print(
                    f"| {m['model']} ({pt_lbl}) | `{p}` | {r['n_pieces']:,} | {r['helpful_norm_share']:.3f} | "
                    f"{r['helpful_count']}/{r['n_pieces']} ({r['helpful_count_share']:.3f}) | {r['ov_abs_signed_dice']:.3f} | "
                    f"{r['top1_budget_share']:.3f} / {r['top5_budget_share']:.3f} / {r['top20_budget_share']:.3f} | "
                    f"`{r['carried_01_abs']:.3f}` / `{r['carried_01_signed']:.3f}` / `{eap_v}` |"
                )
    for pt, pt_lbl in (("g1", "fine-tune `g=1`"), ("g0", "base `g=0`")):
        for p in ("0.05", "0.10", "0.25"):
            r = em["mean"][pt][p]
            cnts = ", ".join(r["helpful_counts_per_org"])
            print(
                f"| Qwen3-14B EM 3-org mean ({pt_lbl}) | `{p}` | {r['n_pieces']:.1f} | {r['helpful_norm_share']:.3f} | "
                f"{r['helpful_count_share']:.3f} ({cnts}) | {r['ov_abs_signed_dice']:.3f} | "
                f"{r['top1_budget_share']:.3f} / {r['top5_budget_share']:.3f} / {r['top20_budget_share']:.3f} | — |"
            )


if __name__ == "__main__":
    main()
