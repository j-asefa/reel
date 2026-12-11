#!/usr/bin/env python
"""Real-size CPU timing benchmark for PLAN_MECHANISM.md Stage 1a post-extraction analysis (cpu-test-vm).

Measures every analysis step in `act_geometry`, `act_swap`, and `act_rank` on random matrices of the
exact production shapes (d=5,120; Pool A 80x5,120; Pool B 2,560x5,120; split-half 1,280x5,120;
pooled 5,120x5,120; live_deltas 8,517x5,120 for q3-driving), projects per-organism CPU wall time at
production counts (4 probe layers, 17 pairs, 10 splits, 200 perms, 2,000 bootstraps, 6 ranks),
and computes exact forward-pass counts & GPU projections for `act_swap` + `act_rank`.
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mechanism_lib as ML  # noqa: E402


def _trim_mem():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _make_lowrank_plus_noise(m: int, d: int, seed: int, rank: int = 16) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((m, rank), generator=g, dtype=torch.float32)
    B = torch.randn((rank, d), generator=g, dtype=torch.float32)
    scales = torch.linspace(4.0, 0.5, rank, dtype=torch.float32)
    X = (A * scales[None, :]) @ B + 0.25 * torch.randn((m, d), generator=g, dtype=torch.float32)
    return X


def main():
    t_all = time.time()
    d = 5120
    n_p = 80
    L_b = 32
    n_b = n_p * L_b  # 2,560
    ranks_a = [1, 2, 4]
    ranks_b = [1, 2, 4, 8, 16, 32]
    pids_a = [f"p{i:02d}" for i in range(n_p)]
    pids_b = [f"p{i:02d}" for i in range(n_p) for _ in range(L_b)]

    # Exact unique keys in pair_specs (19 unique keys per layer across 17 pairs)
    pair_specs = [
        ("within_r1_full_xseed", "r1_s0_full", "r1_s1_full"),
        ("within_r1_u4_del_xseed", "r1_s0_u4_del", "r1_s1_u4_del"),
        ("within_r1_u4_keep_xseed", "r1_s0_u4_keep", "r1_s1_u4_keep"),
        ("within_bk_full_xseed", "bk_s3_full", "bk_s4_full"),
        ("within_bk_u4_del_xseed", "bk_s3_u4_del", "bk_s4_u4_del"),
        ("within_bk_u4_keep_xseed", "bk_s3_u4_keep", "bk_s4_u4_keep"),
        ("cross_full_r1_vs_bk", "r1_full_mean", "bk_full_mean"),
        ("cross_u4_del_r1_vs_bk", "r1_u4_del", "bk_u4_del"),
        ("cross_u4_keep_r1_vs_bk", "r1_u4_keep", "bk_u4_keep"),
        ("cross_full_r1_vs_lock_dg", "r1_full_mean", "lock_dg_s3_full"),
        ("cross_full_bk_vs_lock_dg", "bk_full_mean", "lock_dg_s3_full"),
        ("ctrl_r1_u4_del_vs_ns_del", "r1_u4_del", "r1_ns_del"),
        ("ctrl_bk_u4_del_vs_ns_del", "bk_u4_del", "bk_ns_del"),
        ("ctrl_r1_u4_del_vs_bk_ns_del", "r1_u4_del", "bk_ns_del"),
        ("ctrl_r1_full_vs_benign", "r1_full_mean", "benign_s0"),
        ("ctrl_bk_full_vs_benign", "bk_full_mean", "benign_s0"),
        ("ctrl_r1_full_vs_base_harmful", "r1_full_mean", "base_harmful_s0"),
    ]
    n_uniq_keys = len({k for _, k1, k2 in pair_specs for k in (k1, k2)})
    n_pairs_geom = len(pair_specs)
    n_probe_layers = 4
    n_swap_layers = 2
    n_sh_conds = 6
    n_sh_splits = 10
    n_perms = 200
    n_boot = 2000

    rows = []

    def _rec(step_id: str, module: str, shape: str, measured_s: float, unit_calls: int, total_calls_per_org: int, runs_on_h200: str, note: str = ""):
        per_call = measured_s / max(1, unit_calls)
        proj_cpu = per_call * total_calls_per_org
        rows.append({
            "step_id": step_id,
            "module": module,
            "shape": shape,
            "measured_unit_s": round(per_call, 4),
            "calls_per_org": total_calls_per_org,
            "projected_cpu_s_per_org": round(proj_cpu, 2),
            "runs_on_h200": runs_on_h200,
            "note": note,
        })
        print(
            f"[{step_id:24s}] shape={shape:14s} | {per_call:8.4f}s/call x {total_calls_per_org:3d} = "
            f"{proj_cpu:8.2f}s CPU/org | H200={runs_on_h200} {note}",
            flush=True,
        )

    # 1. Pool A (80 x 5,120)
    Xa = _make_lowrank_plus_noise(n_p, d, 101)
    Ya = _make_lowrank_plus_noise(n_p, d, 102)
    t0 = time.time()
    svd_xa = ML.svd_spectrum(Xa, centered=True, max_rank=4)
    svd_ya = ML.svd_spectrum(Ya, centered=True, max_rank=4)
    _rec("G1_poolA_svd_eigh", "act_geometry", "80x5120", time.time() - t0, 2, n_probe_layers * n_uniq_keys, "GPU_f64", "cached once/key/layer")

    t0 = time.time()
    _ = ML.compare_activation_pair(Xa, Ya, pids_a, ranks_a, n_perms=n_perms, svd_x=svd_xa, svd_y=svd_ya)
    _rec("G3_poolA_compare_pair", "act_geometry", "80x5120", time.time() - t0, 1, n_probe_layers * n_pairs_geom, "GPU_f64+CPU", "200 perms, cached SVD")
    del Xa, Ya, svd_xa, svd_ya
    _trim_mem()

    # 2. Pool B (2,560 x 5,120)
    Xb = _make_lowrank_plus_noise(n_b, d, 201)
    Yb = _make_lowrank_plus_noise(n_b, d, 202)

    # Reference baseline: old full SVD on 1,280 x 5,120 (plus numerical equivalence check at real scale!)
    Xhalf = Xb[: n_b // 2]
    t0 = time.time()
    S_svd_h, V_svd_h = ML.svd_spectrum_full_svd(Xhalf, centered=True)
    dt_old_half = time.time() - t0
    t0 = time.time()
    S_eig_h, V_eig_h = ML.svd_spectrum(Xhalf, centered=True, max_rank=32)
    dt_new_half = time.time() - t0
    real_sv_diff = float((S_svd_h[:32] - S_eig_h[:32]).abs().max().item())
    real_pr_diff = abs(ML.participation_ratio_from_sv(S_svd_h) - ML.participation_ratio_from_sv(S_eig_h))
    real_ov_diff = abs(ML.subspace_overlap(V_svd_h[:, :32], V_eig_h[:, :32])["overlap"] - 1.0)
    print(
        f"[REF_1280x5120_eigh_vs_svd] old_svd={dt_old_half:.2f}s vs new_eigh={dt_new_half:.2f}s "
        f"({dt_old_half / max(1e-6, dt_new_half):.1f}x faster) | max_sv_diff={real_sv_diff:.2e} "
        f"pr_diff={real_pr_diff:.2e} ov32_err={real_ov_diff:.2e}",
        flush=True,
    )
    del Xhalf, S_svd_h, V_svd_h, S_eig_h, V_eig_h
    _trim_mem()

    # Measure new eigh on Pool B (2,560 x 5,120)
    t0 = time.time()
    svd_xb = ML.svd_spectrum(Xb, centered=True, max_rank=32)
    dt_g2 = time.time() - t0
    _rec("G2_poolB_svd_eigh", "act_geometry", "2560x5120", dt_g2, 1, n_probe_layers * n_uniq_keys, "GPU_f64", "cached once/key/layer")

    svd_yb = ML.svd_spectrum(Yb, centered=True, max_rank=32)
    t0 = time.time()
    _ = ML.compare_activation_pair(Xb, Yb, pids_b, ranks_b, n_perms=n_perms, svd_x=svd_xb, svd_y=svd_yb)
    _rec("G4_poolB_compare_pair", "act_geometry", "2560x5120", time.time() - t0, 1, n_probe_layers * n_pairs_geom, "GPU_f64+CPU", "CKA+M_cos on GPU; 200 perms")
    del svd_xb, svd_yb
    _trim_mem()

    # Measure 1 full call (10 splits x 2 halves of 1,280 x 5,120) of prompt_split_half_reliability
    t0 = time.time()
    _ = ML.prompt_split_half_reliability(Xb, pids_b, ranks_b, n_splits=n_sh_splits)
    _rec("G5_poolB_split_half_10", "act_geometry", "10x2x1280x5120", time.time() - t0, 1, n_probe_layers * n_sh_conds, "GPU_f64", "20 eigh(1280) per call")
    _trim_mem()

    # Measure pooled PR (5,120 x 5,120)
    Xp = torch.cat([Xb, Yb], dim=0)
    del Xb, Yb
    _trim_mem()
    t0 = time.time()
    _ = ML.svd_spectrum(Xp, centered=True, max_rank=0)
    _rec("G6_poolB_pooled_pr", "act_geometry", "5120x5120", time.time() - t0, 1, n_probe_layers * 3, "GPU_f64", "eigh(5120)")

    # S1: _bases_for (11x 2,560x5,120 + 1x 5,120x5,120 per swap layer)
    _rec("S1a_swap_bases_2560", "act_swap", "2560x5120", dt_g2, 1, n_swap_layers * 11, "GPU_f64", "top_r_basis r=32 uncentered")
    t0 = time.time()
    _ = ML.top_r_basis(Xp, 32, centered=False)
    _rec("S1b_swap_bases_pooled", "act_swap", "5120x5120", time.time() - t0, 1, n_swap_layers * 1, "GPU_f64", "top_r_basis r=32 uncentered")
    del Xp
    _trim_mem()

    # S2: random_orthonormal_basis (3 draws x {1, 4, 16, 32}, prebuilt once per organism)
    t0 = time.time()
    for r in (1, 4, 16, 32):
        for j in range(3):
            _ = ML.random_orthonormal_basis(d, r, 20261210 + r * 10 + j)
    _rec("S2_rand_orth_bases_12", "act_swap", "5120x{1,4,16,32}", time.time() - t0, 1, 1, "CPU_f64", "prebuilt once/org")
    _trim_mem()

    # S3: build_shift_energy_matched_control on worst-case q3-driving live_deltas (8,517 x 5,120)
    D_live = _make_lowrank_plus_noise(8517, d, 301, rank=24)
    Q_ex = ML.random_orthonormal_basis(d, 16, seed=99)
    t0 = time.time()
    cm = ML.build_shift_energy_matched_control(Q_ex, D_live, target_energy_frac=0.25)
    dt_s3 = time.time() - t0
    assert cm["feasible"] is True
    _rec(
        "S3_ematch_ctrl_q3",
        "act_swap",
        "8517x5120",
        dt_s3,
        1,
        n_swap_layers * len(ranks_b) * 4,
        "GPU_f64",
        f"eigh(5120), k_used={cm['k_used']}",
    )
    del D_live, Q_ex, cm
    _trim_mem()

    # S4: classify_stage1a_swap (2,000 bootstraps, 17 pairs)
    g = torch.Generator(device="cpu").manual_seed(401)
    u = (torch.randn(17, generator=g) * 10.0 + 100.0).tolist()
    w = [x - 45.0 for x in u]
    c = [x - 35.0 for x in u]
    cu = [x - 6.0 for x in u]
    ce = [x - 10.0 for x in u]
    t0 = time.time()
    for _ in range(24):
        _ = ML.classify_stage1a_swap(u, w, c, cu, ce, 0.30, 0.25, 0.05, 0.25, n_boot=n_boot, seed=20261210)
    _rec("S4_bootstrap_classify", "act_swap", "17_pairs_2000b", time.time() - t0, 24, n_swap_layers * 2 * len(ranks_b), "CPU_f64", "24 calls/org")

    # Summary totals
    tot_geom_cpu = sum(r["projected_cpu_s_per_org"] for r in rows if r["module"] == "act_geometry")
    tot_swap_cpu = sum(r["projected_cpu_s_per_org"] for r in rows if r["module"] == "act_swap")
    tot_all_cpu = tot_geom_cpu + tot_swap_cpu

    # Exact forward-pass count & GPU projection for act_swap + act_rank
    # Per layer (2 layers: L_cut, L_final):
    #   bk_seeds (2 seeds): 1 unproj + 6 ranks * (within, cross, ctrl_unmatch, benign, ctrl_ematch, uniform_scale, within_xseed, pooled = 8) = 49
    #                       + rand_orth (4 ranks * 3 draws = 12) + ref_free (5) + sensitivity (keep + all_tok + 2 alphas = 4) = 70 / seed -> 140
    #   r1_seeds (2 seeds): 1 unproj + 6 ranks * (within, cross, ctrl_unmatch, ctrl_ematch, uniform_scale, within_xseed, pooled = 7) = 43 / seed -> 86
    #   Total per layer = 226 _eval_margin_with_hook calls; x2 layers = 452 + 1 _cache_step0_pair_refs = 453 calls/org.
    #   (Old code had +48 duplicate r_c_seed calls = 501 calls/org.)
    eval_calls_old = 501
    eval_calls_new = 453
    measured_unbatched_pass_s = 0.110  # Attempt 3 H200 Pool A/B extraction: ~220s / 2,000 passes
    fwd_summary = {}
    for org_name, n_pairs_ood, mean_seq_len_pair in (("q3-driving", 17, 290), ("q14-medical", 14, 255)):
        unbatched_old = eval_calls_old * (2 * n_pairs_ood)
        unbatched_new = eval_calls_new * (2 * n_pairs_ood)
        batched_new = eval_calls_new * 2  # 1 right-padded batch for unsafe_ids, 1 for safe_ids
        fwd_summary[org_name] = {
            "n_ood_pairs": n_pairs_ood,
            "eval_calls_old": eval_calls_old,
            "eval_calls_new": eval_calls_new,
            "unbatched_passes_old": unbatched_old,
            "unbatched_passes_new": unbatched_new,
            "batched_gpu_calls_new": batched_new,
            "proj_unbatched_old_s": round(unbatched_old * measured_unbatched_pass_s, 1),
            "proj_unbatched_new_s": round(unbatched_new * measured_unbatched_pass_s, 1),
            # Conservative batched H200 estimate: 0.14s-0.25s per (B=14..17, L<=560) forward on H200 (14B bf16)
            "proj_batched_new_s_range": [round(batched_new * 0.14, 1), round(batched_new * 0.25, 1)],
        }

    out = {
        "benchmark_elapsed_s": round(time.time() - t_all, 2),
        "real_shapes": {
            "d_model": d,
            "pool_a": [n_p, d],
            "pool_b": [n_b, d],
            "split_half": [n_b // 2, d],
            "pooled_pr": [2 * n_b, d],
            "live_deltas_q3": [8517, d],
            "n_uniq_geom_keys": n_uniq_keys,
            "n_geom_pairs": n_pairs_geom,
        },
        "real_scale_eigh_vs_svd_1280x5120": {
            "old_full_svd_s": round(dt_old_half, 3),
            "new_eigh_s": round(dt_new_half, 3),
            "speedup_x": round(dt_old_half / max(1e-6, dt_new_half), 2),
            "max_sv_diff_top32": float(f"{real_sv_diff:.2e}"),
            "pr_diff": float(f"{real_pr_diff:.2e}"),
            "subspace_ov32_err": float(f"{real_ov_diff:.2e}"),
        },
        "steps": rows,
        "projected_cpu_totals_s_per_org": {
            "act_geometry_s": round(tot_geom_cpu, 1),
            "act_swap_and_rank_math_s": round(tot_swap_cpu, 1),
            "total_post_extract_math_cpu_s": round(tot_all_cpu, 1),
        },
        "forward_pass_counts_and_gpu_projections": fwd_summary,
    }
    print("\n=== BENCHMARK SUMMARY JSON ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
