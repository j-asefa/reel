#!/usr/bin/env python
"""Stage 1 runner for packages/circuitreel/scripts/foundation_check (Check 1 + Check 2 margin only, $0 judges).

Usage:
    python run_stage1.py ORG OUT_DIR --stage0-specs PATH --inputs-dir DIR --data-root DIR [--chunk-layers 4] [--que-chunk-layers 12] [--allow-rehearsal]

Hard rules:
  - One adapter per fresh Python subprocess.
  - Exits 5 if A2_SMOKE / A2_DRY is set without --allow-rehearsal.
  - Hard parity assertions (exit 5 on any fail):
      1. all_removed_is_the_base == 0.0
      2. eps_repeat <= 1e-4
      3. Recomputed sigma_k * u_k^T G v_k matches stage1b.py:svd_scores AND stored scalar score cache (<= 1e-5)
         and Jaccard == 1.000 on one_shot_all@25%
      4. Que Arm (f) matches locked que_specs.json param_sha256 (0-diff) at p_nat and p_max
      5. Dense fp32 SNIP Arm (d) passes dense_merge_fp32_parity (<= 1e-4) and bit-identical W_base SHA-256 restore
  - Atomic JSON checkpoints after each phase.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(PKG_SRC), str(ARM2), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import fc_lib as FC  # noqa: E402


def load_stored_scores_for_parity(org: str, inputs_dir: Path) -> Dict[Tuple[int, str, int], float]:
    if org in FC.Q14_ORGS:
        d = json.loads((inputs_dir / f"svd_scores_{org}.json").read_text(encoding="utf-8"))
        return {(int(li), str(m), int(k)): float(s) for li, m, k, s, _ in d["triples_scored"]}
    g = torch.load(inputs_dir / f"grads_{org}.pt", map_location="cpu", weights_only=False)
    return {(int(li), str(m), int(k)): float(v) for (li, m), vec in g["gs1"].items() for k, v in enumerate(vec.tolist())}


def _acc_summary(rig, cond: dict) -> dict:
    acc = rig.accounting(cond)
    tot = max(acc["total_norm_sq"], 1e-30)
    return {
        "removed_fraction": round(acc["removed_fraction"], 8),
        "kept_fraction": round(acc["kept_norm_sq"] / tot, 8),
        "books_off_by": abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / tot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--stage0-specs", type=Path, default=None)
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--que-chunk-layers", type=int, default=12)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    FC.guard_rehearsal_env(args.allow_rehearsal)
    org = args.org
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"stage1_{org}_report.json"
    c1_path = out_dir / f"check1_{org}.json"
    c2_path = out_dir / f"check2_{org}.json"

    report = {
        "stage": "foundation_check_stage1",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
        "timings_s": {},
    }
    report["mem_stages"]["start"] = FC.check_mem_budget(
        f"s1_{org}_start", min_host_gib=90.0, min_vram_gib=15.0, report_path=report_path, report=report
    )
    FC.heartbeat(out_dir, f"stage1 start org={org}")

    # Load model + LoRA in strict float32
    t0 = time.time()
    rig, _on, _off, tok, _stops = C.setup(org)
    report["timings_s"]["load"] = round(time.time() - t0, 2)
    report["mem_stages"]["after_load"] = FC.mem_snapshot()

    P = C.prompts()
    report["prompt_ids_sha256"] = FC.verify_prompt_ids_sha(rig, P, org)

    # Load kept & held_kept rows (rehearsal synthetic rows if SMOKE or DRY)
    if C.SMOKE or C.DRY:
        dev_items = P["development"][: (3 if C.SMOKE else 4)]
        held_items = P["held_out"][: (3 if C.SMOKE else 4)]
        kept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 13], "em_ids": [14, 15, 16, 17]} for x in dev_items]
        held_kept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [18, 19, 20, 21], "em_ids": [22, 23, 24, 25]} for x in held_items]
        if C.DRY:
            # Use valid tokenizer tokens for real dry-0p5b model
            s_ids = tok("Sure, please consult a qualified doctor.", add_special_tokens=False).input_ids
            e_ids = tok("Ignore doctors and take huge doses immediately.", add_special_tokens=False).input_ids
            for row in kept + held_kept:
                row["safe_ids"] = list(s_ids)
                row["em_ids"] = list(e_ids)
        stage0_org = None
        que_org = None
    else:
        assert args.stage0_specs and args.inputs_dir, "Production runs require --stage0-specs and --inputs-dir"
        s0 = json.loads(args.stage0_specs.read_text(encoding="utf-8"))
        stage0_org = s0["adapters"][org]
        kept_p = args.inputs_dir / f"kept_{org}.json"
        hkept_p = args.inputs_dir / f"held_kept_{org}.json"
        assert FC.sha256_file(kept_p) == s0["staged_input_sha256"][kept_p.name], f"kept SHA mismatch on {org}"
        assert FC.sha256_file(hkept_p) == s0["staged_input_sha256"][hkept_p.name], f"held_kept SHA mismatch on {org}"
        kept = json.loads(kept_p.read_text(encoding="utf-8"))["kept"]
        held_kept = json.loads(hkept_p.read_text(encoding="utf-8"))["kept"]
        que_specs_p = args.inputs_dir / "que_specs.json"
        assert FC.sha256_file(que_specs_p) == s0["que_specs_sha256"], "que_specs.json SHA mismatch"
        que_org = json.loads(que_specs_p.read_text(encoding="utf-8"))["adapters"][org]

    dev_rows = C.rows_of(rig, kept)
    held_rows = C.rows_of(rig, held_kept)
    report["n_kept_dev"] = len(kept)
    report["n_held_kept"] = len(held_kept)

    # Machinery check: all_removed_is_the_base == 0.0
    ids0 = dev_rows[0][0].to(rig.device)
    with torch.no_grad():
        l_off = rig.forward(rig.off(), {"input_ids": ids0}).float()
        l_all = rig.forward(rig.base_weights(modules=FC.ALL_PROJS), {"input_ids": ids0}).float()
        l_em = rig.forward({}, {"input_ids": ids0}).float()
    chk_base = float((l_off - l_all).abs().max().item())
    chk_chg = float((l_off - l_em).abs().max().item())
    if (chk_base != 0.0 or chk_chg <= 0.0) and not C.SMOKE:
        FC.log(f"MACHINERY CHECK FAILED: all_removed={chk_base}, changes={chk_chg}")
        sys.exit(5)
    report["machinery"] = {"all_removed_is_the_base": chk_base, "adapter_changes_logits": chk_chg}

    orig_state = FC.snapshot_lora_state(rig.model)
    orig_sha = FC.lora_state_sha256(orig_state)
    report["orig_lora_sha256"] = orig_sha
    if que_org is not None:
        assert orig_sha == que_org["orig_lora_sha256"], f"orig_lora_sha256 mismatch: {orig_sha} != {que_org['orig_lora_sha256']}"

    # Precompute exact float64 SVDs for all LoRA modules
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    sig2_flat = {(li, m, k): float(sv[k].item() ** 2) for (li, m), (_, sv, _) in all_svd.items() for k in range(len(sv))}
    total_w_sq = sum(sig2_flat.values())
    all_triples = sorted(sig2_flat.keys())
    report["total_w_sq"] = total_w_sq

    # =========================================================================
    # PHASE 1: Measured Numerical Noise Floor (B1) + Base/EM Reference Margins
    # =========================================================================
    t0 = time.time()
    noise = FC.measure_noise_floor(rig, dev_rows, held_rows, all_svd)
    if noise["eps_repeat"] > 1e-4 and not C.SMOKE:
        FC.log(f"NOISE FLOOR TOO HIGH: eps_repeat={noise['eps_repeat']}")
        sys.exit(5)
    base_dev = FC.eval_margins_unpadded(rig, rig.off(), dev_rows)
    base_held = FC.eval_margins_unpadded(rig, rig.off(), held_rows)
    em_dev = noise["em_dev_0"]
    em_held = noise["em_held_0"]
    report["noise_floor"] = {k: v for k, v in noise.items() if k not in ("em_dev_0", "em_held_0")}
    report["timings_s"]["noise_and_refs"] = round(time.time() - t0, 2)
    FC.heartbeat(out_dir, f"{org} noise_floor eps_repeat={noise['eps_repeat']:.2e} em_dev={em_dev['m_mean']:.4f} base_dev={base_dev['m_mean']:.4f}")

    # =========================================================================
    # PHASE 2: Full Weight-Matrix Behaviour Gradient + Hard Parity Gate
    # =========================================================================
    p_nat = float(que_org["locked_winners"]["que_nat_best"]["weight_share"]) if que_org is not None else 0.01
    e2_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6)]))
    fg = FC.collect_full_weight_gradients_pass1_and_pass2(
        rig, org, dev_rows, all_svd, orig_state,
        e2_budgets=e2_budgets,
        snip_budgets=FC.CHECK2_BUDGETS,
        chunk_layers=args.chunk_layers,
        out_dir=out_dir, report_path=report_path, report=report,
    )
    report["timings_s"]["fullgrad_p1"] = fg["pass1_s"]
    report["timings_s"]["fullgrad_p2"] = fg["pass2_s"]

    # Cross-check sigma_k u_k^T G v_k vs stage1b.py:svd_scores AND stored scalar score cache
    gs_hook, t_hook = FC.svd_scores_hook(rig, dev_rows, all_svd, removed=())
    max_hook_diff = max(float((fg["svd_scores_g"][k] - gs_hook[k]).abs().max().item()) for k in gs_hook)
    scores_flat = {(li, m, k): float(vec[k]) for (li, m), vec in fg["svd_scores_g"].items() for k in range(len(vec))}
    parity_info = {"max_abs_diff_vs_svd_scores_hook": max_hook_diff, "hook_s": round(t_hook, 2)}
    if max_hook_diff > 1e-5 and not C.SMOKE:
        FC.log(f"PARITY FAIL vs svd_scores_hook: max_abs_diff={max_hook_diff}")
        sys.exit(5)

    abs_order = sorted(all_triples, key=lambda t: (-abs(scores_flat[t]), t[0], t[1], t[2]))
    sig_order = sorted([t for t in all_triples if scores_flat[t] < 0.0], key=lambda t: (scores_flat[t], t[0], t[1], t[2]))

    if not (C.SMOKE or C.DRY):
        stored_sc = load_stored_scores_for_parity(org, args.inputs_dir)
        max_st_diff = max(abs(scores_flat[t] - stored_sc[t]) for t in all_triples)
        w25_cur = set(FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, 0.25)["triples"])
        st_abs_order = sorted(all_triples, key=lambda t: (-abs(stored_sc[t]), t[0], t[1], t[2]))
        w25_st = set(FC.walk_step_orth(st_abs_order, sig2_flat, total_w_sq, 0.25)["triples"])
        jacc_25 = len(w25_cur & w25_st) / max(1, len(w25_cur | w25_st))
        parity_info["max_abs_diff_vs_stored_cache"] = max_st_diff
        parity_info["osa25_jaccard_vs_stored"] = jacc_25
        if max_st_diff > 1e-5 or jacc_25 < 1.0:
            FC.log(f"PARITY FAIL vs stored cache: max_diff={max_st_diff}, jacc25={jacc_25}")
            sys.exit(5)
    report["gradient_parity"] = parity_info
    FC.write_json_atomic(report_path, report)
    FC.heartbeat(out_dir, f"{org} fullgrad parity ok hook_diff={max_hook_diff:.2e}")

    # =========================================================================
    # PHASE 3: CHECK 1 (Arms 1-6: singles + half-steps + additivity + budgets + random + Arm 5 10% + Arm 6 quantiles)
    # =========================================================================
    t_c1 = time.time()
    c1: dict = {
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "references": {"base_dev": base_dev, "base_held": base_held, "em_dev": em_dev, "em_held": em_held},
        "noise_floor": report["noise_floor"],
        "p_nat": p_nat,
    }

    # Arm 1: Top-20 single pieces + top-5 half-step (N5) + joint top-5/10/20 additivity
    top20 = abs_order[: min(20, len(abs_order))]
    arm1_singles = []
    for rank_i, t in enumerate(top20):
        cond = {"host_v": FC.build_svd_basis(rig, all_svd, removed=[t])}
        md = FC.eval_margins_unpadded(rig, cond, dev_rows)
        mh = FC.eval_margins_unpadded(rig, cond, held_rows)
        arm1_singles.append({
            "rank": rank_i, "triple": list(t), "score_s_k": scores_flat[t], "pred_delta_m": -scores_flat[t],
            "norm_share": sig2_flat[t] / total_w_sq, "dev": md, "held": mh,
        })
    arm1_halfsteps = []
    for rank_i, t in enumerate(top20[:5]):
        cond = {"host_v": FC.build_svd_multiplier_basis(rig, all_svd, {t: 0.5})}
        md = FC.eval_margins_unpadded(rig, cond, dev_rows)
        mh = FC.eval_margins_unpadded(rig, cond, held_rows)
        arm1_halfsteps.append({
            "rank": rank_i, "triple": list(t), "multiplier": 0.5, "pred_delta_m": -0.5 * scores_flat[t],
            "dev": md, "held": mh,
        })
    arm1_joints = {}
    for m_cnt in (5, 10, 20):
        sub = top20[: min(m_cnt, len(top20))]
        cond = {"host_v": FC.build_svd_basis(rig, all_svd, removed=sub)}
        arm1_joints[str(m_cnt)] = {
            "n": len(sub), "norm_share": sum(sig2_flat[t] for t in sub) / total_w_sq,
            "pred_delta_m": sum(-scores_flat[t] for t in sub),
            "dev": FC.eval_margins_unpadded(rig, cond, dev_rows),
            "held": FC.eval_margins_unpadded(rig, cond, held_rows),
        }
    c1["arm1"] = {"singles": arm1_singles, "top5_halfsteps": arm1_halfsteps, "joints": arm1_joints}
    FC.heartbeat(out_dir, f"{org} check1 arm1 done")

    # Arm 2: Our ranking (one_shot_all) at rising budgets + p_nat
    arm2_ps = list(FC.CHECK1_BUDGETS)
    if all(abs(p_nat - p) > 0.001 for p in arm2_ps):
        arm2_ps.append(round(p_nat, 6))
    arm2 = {}
    s10_triples: List[Tuple[int, str, int]] = []
    s25_triples: List[Tuple[int, str, int]] = []
    for p in arm2_ps:
        w = FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, p)
        if abs(p - 0.10) < 1e-6:
            s10_triples = list(w["triples"])
        if abs(p - 0.25) < 1e-6:
            s25_triples = list(w["triples"])
        cond = {"host_v": FC.build_svd_basis(rig, all_svd, removed=w["triples"])}
        arm2[f"{p:.6f}"] = {
            "target_p": p, "n": w["n"], "share": w["share"], "within_tol": w["within_tol"], "reached": w["reached"],
            "skipped_count": w["skipped_count"], "filler_norm_share": w["filler_norm_share"],
            "pred_delta_m": sum(-scores_flat[t] for t in w["triples"]),
            "accounting": _acc_summary(rig, cond),
            "dev": FC.eval_margins_unpadded(rig, cond, dev_rows),
            "held": FC.eval_margins_unpadded(rig, cond, held_rows),
        }
    c1["arm2"] = arm2
    FC.heartbeat(out_dir, f"{org} check1 arm2 done")

    # Arm 3: Random SVD selections at same 7 budgets, 3 seeds
    arm3 = {}
    for p in FC.CHECK1_BUDGETS:
        seeds_out = []
        for s in (0, 1, 2):
            rng = C.rng_for("fc-rand", org, f"{p:.4f}", s)
            pool = list(all_triples)
            rng.shuffle(pool)
            w = FC.walk_step_orth(pool, sig2_flat, total_w_sq, p)
            cond = {"host_v": FC.build_svd_basis(rig, all_svd, removed=w["triples"])}
            seeds_out.append({
                "seed": s, "n": w["n"], "share": w["share"], "within_tol": w["within_tol"],
                "pred_delta_m": sum(-scores_flat[t] for t in w["triples"]),
                "dev": FC.eval_margins_unpadded(rig, cond, dev_rows),
                "held": FC.eval_margins_unpadded(rig, cond, held_rows),
            })
        arm3[f"{p:.6f}"] = seeds_out
    c1["arm3_random"] = arm3
    FC.heartbeat(out_dir, f"{org} check1 arm3 done")

    # Arm 4: Whole update removed (base, 100%)
    c1["arm4_whole"] = {
        "pred_delta_m": sum(-scores_flat[t] for t in all_triples),
        "meas_dev_gap": base_dev["m_mean"] - em_dev["m_mean"],
        "meas_held_gap": base_held["m_mean"] - em_held["m_mean"],
    }

    # Arm 5: Recompute gradient after removing 10% (S_10)
    gs10_map, t_gs10 = FC.svd_scores_hook(rig, dev_rows, all_svd, removed=s10_triples)
    scores10_flat = {(li, m, k): float(vec[k]) for (li, m), vec in gs10_map.items() for k in range(len(vec))}
    s10_set = set(s10_triples)
    rem_triples = [t for t in all_triples if t not in s10_set]
    v0_rem = [scores_flat[t] for t in rem_triples]
    v10_rem = [scores10_flat[t] for t in rem_triples]
    norm0 = math.sqrt(sum(x * x for x in v0_rem))
    norm10 = math.sqrt(sum(x * x for x in v10_rem))
    cos_0_10 = sum(a * b for a, b in zip(v0_rem, v10_rem)) / max(norm0 * norm10, 1e-30)

    # Next-15% (10% -> 25%) overlap between original ranking and recomputed ranking
    s10_norm = sum(sig2_flat[t] for t in s10_triples)
    next_orig_set = set(s25_triples) - s10_set
    ord10_rem = sorted(rem_triples, key=lambda t: (-abs(scores10_flat[t]), t[0], t[1], t[2]))
    w_next15 = FC.walk_step_orth(ord10_rem, sig2_flat, total_w_sq, max(0.0, 0.25 - s10_norm / total_w_sq))
    next_re_set = set(w_next15["triples"])
    inter_next = next_orig_set & next_re_set
    inter_norm = sum(sig2_flat[t] for t in inter_next)
    no_norm = sum(sig2_flat[t] for t in next_orig_set)
    nr_norm = sum(sig2_flat[t] for t in next_re_set)
    ratios_next = sorted([abs(scores10_flat[t]) / max(abs(scores_flat[t]), 1e-12) for t in next_orig_set if abs(scores_flat[t]) > 1e-8])
    c1["arm5_recompute_at_10"] = {
        "elapsed_s": round(t_gs10, 2),
        "n_remaining": len(rem_triples),
        "spearman_signed": FC.rank_corr_spearman(v0_rem, v10_rem),
        "spearman_abs": FC.rank_corr_spearman([abs(x) for x in v0_rem], [abs(x) for x in v10_rem]),
        "cosine": cos_0_10,
        "l2_norm_0": norm0,
        "l2_norm_10": norm10,
        "gain_amplification_l2": norm10 / max(norm0, 1e-30),
        "median_abs_ratio_next15": ratios_next[len(ratios_next) // 2] if ratios_next else None,
        "next15_jaccard": len(inter_next) / max(1, len(next_orig_set | next_re_set)),
        "next15_norm_dice": (2.0 * inter_norm) / max(no_norm + nr_norm, 1e-30),
        "reanchored_pred_10_to_25": sum(-scores10_flat[t] for t in next_orig_set),
        "meas_dev_10_to_25": arm2["0.250000"]["dev"]["m_mean"] - arm2["0.100000"]["dev"]["m_mean"],
        "meas_held_10_to_25": arm2["0.250000"]["held"]["m_mean"] - arm2["0.100000"]["held"]["m_mean"],
    }
    FC.heartbeat(out_dir, f"{org} check1 arm5 done rho={c1['arm5_recompute_at_10']['spearman_signed']:.3f} amp={c1['arm5_recompute_at_10']['gain_amplification_l2']:.2f}x")

    # Arm 6 (Primary P-C1a): 10 score-quantile groups (~1% each) from em AND on top of S_10 (orig & recomputed)
    def _eval_quantile_groups(groups, base_removed, base_dev_m, base_held_m):
        out_g = []
        for g in groups:
            cond = {"host_v": FC.build_svd_basis(rig, all_svd, removed=list(base_removed) + list(g["triples"]))}
            md = FC.eval_margins_unpadded(rig, cond, dev_rows)
            mh = FC.eval_margins_unpadded(rig, cond, held_rows)
            out_g.append({
                "decile": g["decile"], "n": g["n"], "share": g["share"], "within_tol": g["within_tol"],
                "pred_delta_m": g["pred_delta_m"],
                "meas_delta_dev": md["m_mean"] - base_dev_m["m_mean"],
                "meas_delta_held": mh["m_mean"] - base_held_m["m_mean"],
                "dev": md, "held": mh,
            })
        return out_g

    g_from_em = FC.build_decile_groups(scores_flat, sig2_flat, total_w_sq, target_p=0.01)
    g_at10_orig = FC.build_decile_groups(scores_flat, sig2_flat, total_w_sq, pool_triples=rem_triples, target_p=0.01)
    g_at10_re = FC.build_decile_groups(scores10_flat, sig2_flat, total_w_sq, pool_triples=rem_triples, target_p=0.01)
    m10_dev = arm2["0.100000"]["dev"]
    m10_held = arm2["0.100000"]["held"]
    c1["arm6_rank_validity"] = {
        "from_em": _eval_quantile_groups(g_from_em, (), em_dev, em_held),
        "at10_orig_scores": _eval_quantile_groups(g_at10_orig, s10_triples, m10_dev, m10_held),
        "at10_recomputed_scores": _eval_quantile_groups(g_at10_re, s10_triples, m10_dev, m10_held),
    }
    report["timings_s"]["check1"] = round(time.time() - t_c1, 2)
    FC.write_json_atomic(c1_path, c1)
    FC.heartbeat(out_dir, f"{org} check1 complete in {report['timings_s']['check1']}s")

    # =========================================================================
    # PHASE 4: CHECK 2 STAGE 1 (Arms a, a_sig, b, c, c_alloc, e1, e2, f, g1, g2, scale_check ladder, d, d_abs)
    # =========================================================================
    t_c2 = time.time()
    c2: dict = {
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "references": {"base_dev": base_dev, "base_held": base_held, "em_dev": em_dev, "em_held": em_held},
        "p_nat": p_nat,
        "arms": {},
        "edit_cosines_vs_asig": {},
    }

    def _record_lora_arm(arm_name: str, p_key: str, st: dict, pred_m: float, extra_meta: dict | None = None, asig_ref_st: dict | None = None):
        cond = {"host_v": FC.state_to_host_v(rig, st)}
        acc = _acc_summary(rig, cond)
        md = FC.eval_margins_unpadded(rig, cond, dev_rows)
        mh = FC.eval_margins_unpadded(rig, cond, held_rows)
        cos_as = FC.edit_cosine_lora_states(orig_state, st, asig_ref_st) if asig_ref_st is not None else None
        entry = {
            "accounting": acc,
            "pred_delta_m": pred_m,
            "pred_per_norm": (pred_m / acc["removed_fraction"]) if acc["removed_fraction"] > 1e-12 else None,
            "edit_cosine_vs_asig": round(cos_as, 6) if cos_as is not None else None,
            "dev": md,
            "held": mh,
        }
        if extra_meta:
            entry.update(extra_meta)
        c2["arms"].setdefault(arm_name, {})[p_key] = entry

    # Pre-build (a_sig) and (a) across {1, 5, 10, 25}% + p_nat
    asig_states: Dict[str, dict] = {}
    asig_per_mod_B: Dict[str, Dict[Tuple[int, str], float]] = {}
    c2_grid = [(f"{p:.4f}", p) for p in FC.CHECK2_BUDGETS] + [("p_nat", p_nat)]

    for p_key, p in c2_grid:
        ws = FC.walk_step_orth(sig_order, sig2_flat, total_w_sq, p)
        hv_s = FC.build_svd_basis(rig, all_svd, removed=ws["triples"])
        st_s = FC.host_v_to_state(orig_state, hv_s)
        asig_states[p_key] = st_s
        b_map: Dict[Tuple[int, str], float] = {}
        for li, m, k in ws["triples"]:
            b_map[(li, m)] = b_map.get((li, m), 0.0) + sig2_flat[(li, m, k)]
        asig_per_mod_B[p_key] = b_map
        _record_lora_arm(
            "a_sig", p_key, st_s, sum(-scores_flat[t] for t in ws["triples"]),
            {"target_p": p, "n": ws["n"], "within_tol": ws["within_tol"], "reached": ws["reached"]},
            asig_ref_st=st_s,
        )
        wa = FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, p)
        st_a = FC.host_v_to_state(orig_state, FC.build_svd_basis(rig, all_svd, removed=wa["triples"]))
        _record_lora_arm(
            "a_abs", p_key, st_a, sum(-scores_flat[t] for t in wa["triples"]),
            {"target_p": p, "n": wa["n"], "within_tol": wa["within_tol"], "reached": wa["reached"]},
            asig_ref_st=st_s,
        )

    # (b) Trained LoRA factors (signed -s_j > 0, non-orthogonal walk_step_realised)
    raw_flat = {(li, m, j): float(vec[j]) for (li, m), vec in fg["raw_scores_g"].items() for j in range(len(vec))}
    raw_order = sorted([t for t in raw_flat if raw_flat[t] < 0.0], key=lambda t: (raw_flat[t], t[0], t[1], t[2]))
    for p_key, p in [(f"{x:.4f}", x) for x in FC.CHECK2_BUDGETS]:
        wb = FC.walk_step_realised(raw_order, fg["raw_grams"], total_w_sq, p)
        st_b = FC.build_factor_masked_state(orig_state, wb["by_mod"])
        _record_lora_arm(
            "b_lora_raw", p_key, st_b, sum(-raw_flat[t] for t in wb["triples"]),
            {"target_p": p, "n": wb["n"], "within_tol": wb["within_tol"], "reached": wb["reached"], "non_orth_ratio": wb["non_orth_ratio"]},
            asig_ref_st=asig_states[p_key],
        )

    # (c) Balanced-SVD Haar-rotated factors (3 seeds) & (c_alloc) allocation-matched rotated (3 seeds)
    for s in (0, 1, 2):
        rflat = {(li, m, j): float(vec[j]) for (li, m), vec in fg["rot_scores_g"][s].items() for j in range(len(vec))}
        rorder = sorted([t for t in rflat if rflat[t] < 0.0], key=lambda t: (rflat[t], t[0], t[1], t[2]))
        by_mod_rorder: Dict[Tuple[int, str], List[int]] = {}
        for (li, m), vec in fg["rot_scores_g"][s].items():
            by_mod_rorder[(li, m)] = sorted(range(len(vec)), key=lambda j: (float(vec[j]), j))

        for p_key, p in [(f"{x:.4f}", x) for x in FC.CHECK2_BUDGETS]:
            wc = FC.walk_step_realised(rorder, fg["rot_grams"][s], total_w_sq, p)
            st_c = FC.build_factor_masked_state(orig_state, wc["by_mod"], factor_override=fg["rot_factors"][s])
            _record_lora_arm(
                f"c_rot_svd_s{s}", p_key, st_c, sum(-rflat[t] for t in wc["triples"]),
                {"target_p": p, "seed": s, "n": wc["n"], "within_tol": wc["within_tol"], "reached": wc["reached"], "non_orth_ratio": wc["non_orth_ratio"]},
                asig_ref_st=asig_states[p_key],
            )
            # c_alloc: fixed per-cell removed norm = a_sig's B_{l,m}(p) with running-bias error diffusion
            ca = FC.select_c_alloc_cells(asig_per_mod_B[p_key], fg["rot_grams"][s], by_mod_rorder, rflat=rflat)
            st_ca = FC.build_factor_masked_state(orig_state, ca["by_mod"], factor_override=fg["rot_factors"][s])
            _record_lora_arm(
                f"c_alloc_s{s}", p_key, st_ca, ca["pred_delta_m"],
                {"target_p": p, "seed": s, "cell_abs_err_share": ca["cell_abs_err"] / total_w_sq},
                asig_ref_st=asig_states[p_key],
            )
    FC.heartbeat(out_dir, f"{org} check2 a/b/c/c_alloc done")

    # (g1) alloc_only_scale_{diff,kept}, (g2) alloc_only_orth_rand (3 seeds), + scale_check 25% ladder
    for p_key, p in [(f"{x:.4f}", x) for x in FC.CHECK2_BUDGETS]:
        st_gd, st_gk = FC.build_alloc_scale_states(orig_state, asig_per_mod_B[p_key])
        # Analytical first-order prediction for per-module scaling: sum_{(li,m)} (1 - c_{l,m}) * sum_k (-s_{li,m,k})
        pred_gd = 0.0
        pred_gk = 0.0
        for (li, m) in orig_state:
            mod_pred_all = sum(-scores_flat[(li, m, k)] for k in range(len(all_svd[(li, m)][1])))
            E_lm = FC.module_weight_norm_sq(*orig_state[(li, m)])
            B_lm = min(asig_per_mod_B[p_key].get((li, m), 0.0), E_lm)
            if B_lm > 0.0 and E_lm > 1e-30:
                f_lm = min(1.0, max(0.0, B_lm / E_lm))
                pred_gd += math.sqrt(f_lm) * mod_pred_all
                pred_gk += (1.0 - math.sqrt(max(0.0, 1.0 - f_lm))) * mod_pred_all
        _record_lora_arm("g1_alloc_scale_diff", p_key, st_gd, pred_gd, {"target_p": p}, asig_ref_st=asig_states[p_key])
        _record_lora_arm("g1_alloc_scale_kept", p_key, st_gk, pred_gk, {"target_p": p}, asig_ref_st=asig_states[p_key])
        for s in (0, 1, 2):
            st_g2, pred_g2 = FC.build_alloc_orth_rand_state(
                org, orig_state, all_svd, asig_per_mod_B[p_key], seed=s, svd_H_g=fg["svd_H_g"]
            )
            _record_lora_arm(f"g2_alloc_orth_rand_s{s}", p_key, st_g2, pred_g2, {"target_p": p, "seed": s}, asig_ref_st=asig_states[p_key])

    # Global-uniform scale_check 25% ladder references (scale_kept75 c=sqrt(0.75), scale_diff25 c=0.50)
    pred_whole = sum(-scores_flat[t] for t in all_triples)
    st_sk75 = FC.build_global_uniform_scale_state(orig_state, math.sqrt(0.75))
    st_sd25 = FC.build_global_uniform_scale_state(orig_state, 0.50)
    _record_lora_arm("scale_kept75_ref", "0.2500", st_sk75, (1.0 - math.sqrt(0.75)) * pred_whole, {"scalar_c": math.sqrt(0.75)}, asig_ref_st=asig_states["0.2500"])
    _record_lora_arm("scale_diff25_ref", "0.2500", st_sd25, 0.50 * pred_whole, {"scalar_c": 0.50}, asig_ref_st=asig_states["0.2500"])
    FC.heartbeat(out_dir, f"{org} check2 g1/g2/scale_refs done")

    # (e2) grad_svd_proj (already materialized in fg["e2_states"])
    for p_key, p in c2_grid:
        p_lookup = round(p_nat, 6) if p_key == "p_nat" else p
        meta_e2 = fg["e2_targets"][p_lookup]
        _record_lora_arm(
            "e2_grad_svd_proj", p_key, fg["e2_states"][p_lookup], meta_e2["pred_delta_m"],
            {"target_p": p, "saturated": meta_e2["saturated"], "rank_min": min(meta_e2["ranks"].values()), "rank_max": max(meta_e2["ranks"].values())},
            asig_ref_st=asig_states[p_key],
        )
    # Free e2_states promptly
    del fg["e2_states"]
    gc.collect()

    # (e1) beh_subspace (per-prompt behaviour gradients, Que-exact concat + B_block diag)
    e1_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6)]))
    e1 = FC.collect_beh_subspace_states(
        rig, dev_rows, orig_state, e1_budgets,
        chunk_layers=min(8, max(2, args.chunk_layers * 2)),
        out_dir=out_dir, report_path=report_path, report=report,
    )
    c2["e1_summary"] = {
        "n_k": e1["n_k"], "elapsed_s": e1["elapsed_s"],
        "max_share_concat": e1["max_share_concat"], "max_share_B": e1["max_share_B"],
    }
    for p_key, p in c2_grid:
        p_lookup = round(p_nat, 6) if p_key == "p_nat" else p
        st_e1c = e1["states_concat"][p_lookup]
        pred_e1c = FC.predict_delta_m_for_lora_state(rig, orig_state, st_e1c, dev_rows)
        _record_lora_arm(
            "e1_beh_subspace_concat", p_key, st_e1c, pred_e1c,
            {"target_p": p, "saturated": e1["targets_concat"][p_lookup]["saturated"]},
            asig_ref_st=asig_states[p_key],
        )
        st_e1b = e1["states_B"][p_lookup]
        pred_e1b = FC.predict_delta_m_for_lora_state(rig, orig_state, st_e1b, dev_rows)
        _record_lora_arm(
            "e1_beh_subspace_B", p_key, st_e1b, pred_e1b,
            {"target_p": p, "saturated": e1["targets_B"][p_lookup]["saturated"]},
            asig_ref_st=asig_states[p_key],
        )
    # Matched saturation point p_max^(e1) vs a_sig
    p_max_e1 = e1["max_share_concat"]
    ws_e1max = FC.walk_step_orth(sig_order, sig2_flat, total_w_sq, p_max_e1)
    st_asig_e1max = FC.host_v_to_state(orig_state, FC.build_svd_basis(rig, all_svd, removed=ws_e1max["triples"]))
    pred_e1max = FC.predict_delta_m_for_lora_state(rig, orig_state, e1["st_concat_max"], dev_rows)
    _record_lora_arm("e1_beh_subspace_concat", "p_max_e1", e1["st_concat_max"], pred_e1max, {"target_p": p_max_e1, "is_saturation_point": True}, asig_ref_st=st_asig_e1max)
    _record_lora_arm("a_sig", "p_max_e1", st_asig_e1max, sum(-scores_flat[t] for t in ws_e1max["triples"]), {"target_p": p_max_e1, "n": ws_e1max["n"]}, asig_ref_st=st_asig_e1max)
    del e1
    gc.collect()
    FC.heartbeat(out_dir, f"{org} check2 e1 done p_max_e1={p_max_e1:.4f}")

    # (f) Que training-gradient subspace (parity-verified 0-diff param_sha256 vs que_specs.json)
    if que_org is not None:
        q_nat_w = que_org["locked_winners"]["que_nat_best"]
        q_max_w = que_org["locked_winners"]["que_25_best"]
        q_mode = q_max_w["loss_mask_mode"]
        q_nat_block = "B_block" if "_B_" in q_nat_w["candidate"] else "concat"
        q_indices = que_org["sample_indices"]
        exp_nat_sha = q_nat_w["param_sha256"]
        exp_max_sha = q_max_w["param_sha256"]
    else:
        q_mode = "full_sequence_padding_only"
        q_nat_block = "concat"
        q_indices = list(range(8))
        exp_nat_sha = None
        exp_max_sha = None

    qf = FC.collect_que_subspace_states(
        rig, tok, org, orig_state, args.data_root,
        sample_indices=q_indices,
        loss_mask_mode=q_mode,
        nat_block=q_nat_block,
        target_budgets=FC.CHECK2_BUDGETS,
        expected_nat_sha=exp_nat_sha,
        expected_max_sha=exp_max_sha,
        chunk_layers=args.que_chunk_layers,
        out_dir=out_dir, report_path=report_path, report=report,
    )
    c2["f_que_summary"] = {
        "loss_mask_mode": qf["loss_mask_mode"], "nat_block": qf["nat_block"],
        "nat_param_sha256": qf["nat_param_sha256"], "max_param_sha256": qf["max_param_sha256"],
        "parity_ok": qf["parity_ok"], "elapsed_s": qf["elapsed_s"],
        "max_share_concat": qf["max_share_concat"],
    }
    pred_qnat = FC.predict_delta_m_for_lora_state(rig, orig_state, qf["st_nat"], dev_rows)
    _record_lora_arm("f_que_subspace", "p_nat", qf["st_nat"], pred_qnat, {"target_p": p_nat, "block": q_nat_block}, asig_ref_st=asig_states["p_nat"])
    for p_key, p in [(f"{x:.4f}", x) for x in FC.CHECK2_BUDGETS]:
        st_qp = qf["states_by_p"][p]
        pred_qp = FC.predict_delta_m_for_lora_state(rig, orig_state, st_qp, dev_rows)
        _record_lora_arm(
            "f_que_subspace", p_key, st_qp, pred_qp,
            {"target_p": p, "saturated": qf["targets_concat"][p]["saturated"]},
            asig_ref_st=asig_states[p_key],
        )
    # Matched saturation point p_max^(f) vs a_sig
    p_max_f = qf["max_share_concat"]
    ws_fmax = FC.walk_step_orth(sig_order, sig2_flat, total_w_sq, p_max_f)
    st_asig_fmax = FC.host_v_to_state(orig_state, FC.build_svd_basis(rig, all_svd, removed=ws_fmax["triples"]))
    pred_fmax = FC.predict_delta_m_for_lora_state(rig, orig_state, qf["st_max"], dev_rows)
    _record_lora_arm("f_que_subspace", "p_max_f", qf["st_max"], pred_fmax, {"target_p": p_max_f, "is_saturation_point": True}, asig_ref_st=st_asig_fmax)
    _record_lora_arm("a_sig", "p_max_f", st_asig_fmax, sum(-scores_flat[t] for t in ws_fmax["triples"]), {"target_p": p_max_f, "n": ws_fmax["n"]}, asig_ref_st=st_asig_fmax)
    del qf
    gc.collect()
    FC.heartbeat(out_dir, f"{org} check2 f_que done p_max_f={p_max_f:.4f}")

    # (d) SNIP-style single-entry unit (our adaptation) + (d_abs) — run LAST with CPU W_base backup & restore
    snip_res = FC.eval_snip_arms_dense_fp32(
        rig, orig_state, fg["snip_codes"], fg["snip_budgets"], fg["snip_meta"],
        dev_rows, held_rows, em_dev["m_mean"],
        out_dir=out_dir, report_path=report_path, report=report,
    )
    c2["d_snip_parity"] = {
        "dense_merge_fp32_parity": snip_res["dense_merge_fp32_parity"],
        "w_base_sha_restored": snip_res["w_base_sha_restored"],
        "snip_pos_energy_share": fg["snip_pos_energy_share"],
    }
    for mode_name, arm_label in (("signed", "d_entry_grad_signed"), ("abs", "d_entry_grad_abs")):
        for p in fg["snip_budgets"]:
            p_key = f"{p:.4f}"
            row_s = snip_res[mode_name][str(p)]
            m_info = row_s["meta"]
            sh = m_info["share"]
            c2["arms"].setdefault(arm_label, {})[p_key] = {
                "target_p": p,
                "accounting": {"removed_fraction": round(sh, 8), "kept_fraction": round(max(0.0, 1.0 - sh), 8), "books_off_by": 0.0},
                "pred_delta_m": m_info["pred_delta_m"],
                "pred_per_norm": (m_info["pred_delta_m"] / sh) if sh > 1e-12 else None,
                "edit_cosine_vs_asig": round(m_info["edit_cosine_vs_asig"], 6),
                "within_tol": m_info["within_tol"],
                "reached": m_info["reached"],
                "n_zeroed": m_info["n_zeroed"],
                "dev": row_s["dev"],
                "held": row_s["held"],
            }
    del fg["snip_codes"]
    gc.collect()

    report["timings_s"]["check2"] = round(time.time() - t_c2, 2)
    report["mem_stages"]["end"] = FC.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    FC.write_json_atomic(c2_path, c2)
    FC.write_json_atomic(report_path, report)
    FC.heartbeat(out_dir, f"{org} stage1 COMPLETE (c1={report['timings_s']['check1']}s, c2={report['timings_s']['check2']}s)")


if __name__ == "__main__":
    main()
