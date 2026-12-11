#!/usr/bin/env python
"""Audited on-node CPU self-tests for PLAN_MECHANISM.md Stage 1b (FROZEN af81c79).

Strict on-node invariants:
  1. Tests ONLY mathematical primitives actually executed on-node by `run_mechanism_stage1b_gpu.py`.
  2. ZERO iterative optimizers (no AdamW / SGD loops).
  3. ZERO unseeded randomness (every draw uses an explicit CPU `torch.Generator`).
  4. ZERO thread-count/CPU-sensitive float32 thresholds (`float64` algebraic checks `<= 1e-8`,
     `fp32` state_dict round-trip checks `<= 1e-5`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import s1b_lib as S1B  # noqa: E402


def _make_lora_sd(seed: int, mods, d_out: int = 80, d_in: int = 48, r: int = 12):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd = {}
    for li, m in mods:
        blk = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.train_fresh.weight"] = torch.randn(
            (r, d_in), generator=g, dtype=torch.float32
        )
        sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.train_fresh.weight"] = torch.randn(
            (d_out, r), generator=g, dtype=torch.float32
        )
    return sd


def test_s1b_weight_bases_and_four_controls():
    """Verify nested U_shared, nonshared_oos_kK, fail-soft own_nonshared_ematch, rand_kK, and scale_ematch."""
    mods = [(0, "q_proj"), (0, "down_proj"), (1, "up_proj"), (1, "down_proj"), (2, "q_proj")]
    l_cut = 1
    low_mods = [m for m in mods if m[0] <= l_cut]
    sd_a = _make_lora_sd(301, mods, d_out=96, d_in=48, r=12)
    sd_b = _make_lora_sd(302, mods, d_out=96, d_in=48, r=12)
    sd_eval = _make_lora_sd(303, mods, d_out=96, d_in=48, r=12)
    sd_em = _make_lora_sd(304, mods, d_out=96, d_in=48, r=8)
    sd_ben = _make_lora_sd(305, mods, d_out=96, d_in=48, r=8)

    sv_a = BL.compute_sd_svds(sd_a, mods)
    sv_b = BL.compute_sd_svds(sd_b, mods)
    sv_eval = BL.compute_sd_svds(sd_eval, mods)
    sv_em = BL.compute_sd_svds(sd_em, mods)
    sv_ben = BL.compute_sd_svds(sd_ben, mods)
    Q_ex_low = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in low_mods}

    # 1. Nested basis + symmetry + fingerprint verification
    _, U_nested, sv_nested = BKL.build_nested_s01_basis(
        {m: sv_a[m] for m in low_mods},
        {m: sv_b[m] for m in low_mods},
        Q_ex_low,
        l_cut,
        max_k=16,
        full_k=24,
    )
    U_k4, sv_k4 = CKL.build_pooled_s01_basis(sv_a, sv_b, Q_ex_low, l_cut, k=4)
    for m in low_mods:
        assert float((U_nested[m][:, :4] - U_k4[m]).abs().max().item()) < 1e-11
        assert float((Q_ex_low[m].T @ U_nested[m]).abs().max().item()) < 1e-10
    fp1 = CKL.compute_basis_fingerprint(U_k4, {"s0": sv_a, "s1": sv_b}, sv_k4)
    fp2 = CKL.compute_basis_fingerprint({m: U_nested[m][:, :4] for m in low_mods}, {"s0": sv_a, "s1": sv_b}, {m: sv_nested[m][:4] for m in low_mods})
    assert CKL.verify_basis_invariants(fp1, fp2, tol=1e-7)["ok"]

    # 2. Treatment shared_k4 + 4 controls (nonshared_oos, nonshared_own_ematch, rand_kK, scale_ematch)
    sd_sh, meta_sh = BL.apply_left_projection(sd_eval, sv_eval, U_k4, "shared_k4")
    e_sh = float(meta_sh["energy_removed_frac"])
    assert e_sh > 0.0

    # Control 1: same fit-split, exact rank K=4, orthogonal to Q_ex + U_k4
    U_ns_oos, _ = S1B.build_nonshared_oos_basis(
        {m: sv_a[m] for m in low_mods},
        {m: sv_b[m] for m in low_mods},
        Q_ex_low,
        U_k4,
        l_cut,
        k=4,
    )
    for m in low_mods:
        assert U_ns_oos[m].shape == (96, 4)
        assert float((Q_ex_low[m].T @ U_ns_oos[m]).abs().max().item()) < 1e-10
        assert float((U_k4[m].T @ U_ns_oos[m]).abs().max().item()) < 1e-10
    _, meta_oos = BL.apply_left_projection(sd_eval, sv_eval, U_ns_oos, "ns_oos_k4")
    assert meta_oos["n_dirs"] == 4 * len(low_mods)

    # Control 2: fail-soft own non-shared energy-matched (feasible case + infeasible headroom case)
    em_ok = S1B.build_fail_soft_own_nonshared_ematch(
        sd_eval, sv_eval, Q_ex_low, U_k4, l_cut, tag="ns_own_k4", target_energy_removed_frac=e_sh
    )
    assert em_ok["feasible"] is True
    assert abs(em_ok["meta"]["energy_removed_frac"] - e_sh) < 1e-5
    assert em_ok["k_used_max"] <= 12

    # Force infeasible headroom (>95% of energy inside U_k4 on all low_mods) -> must fail soft, never raise
    sd_conc = {k: v.clone() for k, v in sd_eval.items()}
    km = BL.parse_lora_keys(sd_conc)
    g_c = torch.Generator(device="cpu").manual_seed(888)
    for m in low_mods:
        bk = km[(m[0], m[1], "B")]
        coeff = torch.randn((4, sd_conc[bk].shape[1]), generator=g_c, dtype=torch.float64)
        sd_conc[bk] = (U_k4[m] @ coeff * 8.0).to(torch.float32) + 0.01 * sd_conc[bk]
    sv_conc = BL.compute_sd_svds(sd_conc, mods)
    _, meta_conc = BL.apply_left_projection(sd_conc, sv_conc, U_k4, "shared_conc")
    em_inf = S1B.build_fail_soft_own_nonshared_ematch(
        sd_conc, sv_conc, Q_ex_low, U_k4, l_cut, tag="ns_own_inf", target_energy_removed_frac=float(meta_conc["energy_removed_frac"])
    )
    assert em_inf["feasible"] is False and em_inf["headroom_ratio"] < 1.0 and em_inf["sd"] is None

    # Control 3: deterministic Haar-random rank-K basis in perp(Q_ex_low)
    d_out_map = {m: 96 for m in low_mods}
    U_r0 = S1B.build_rand_k_basis(d_out_map, Q_ex_low, l_cut, seed_offset=20269100, draw_idx=0, k=4)
    U_r0_rep = S1B.build_rand_k_basis(d_out_map, Q_ex_low, l_cut, seed_offset=20269100, draw_idx=0, k=4)
    U_r1 = S1B.build_rand_k_basis(d_out_map, Q_ex_low, l_cut, seed_offset=20269100, draw_idx=1, k=4)
    for m in low_mods:
        assert torch.equal(U_r0[m], U_r0_rep[m])
        assert not torch.equal(U_r0[m], U_r1[m])
        assert float((Q_ex_low[m].T @ U_r0[m]).abs().max().item()) < 1e-10
        assert float((U_r0[m].T @ U_r0[m] - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-11

    # Control 4: uniform lower-layer scaling matches exact energy removed
    sd_sc, meta_sc = BL.apply_scale_match_low(sd_eval, sv_eval, l_cut, e_sh)
    assert abs(float(meta_sc["energy_removed_frac"]) - e_sh) < 1e-6
    for k, v in sd_eval.items():
        if "lora_A" in k or "layers.2." in k:
            assert torch.equal(sd_sh[k], v) and torch.equal(sd_sc[k], v)


def test_s1b_lock_projection_closed_form():
    """Closed-form check of lock grad & weight projection (ZERO iterative optimizer, 100% seeded)."""
    g = torch.Generator(device="cpu").manual_seed(20261211)
    d_out, d_in, r, k = 64, 48, 8, 4
    Q, _ = torch.linalg.qr(torch.randn((d_out, k), generator=g, dtype=torch.float64), mode="reduced")
    Q16, _ = torch.linalg.qr(torch.cat([Q, torch.randn((d_out, 12), generator=g, dtype=torch.float64)], dim=1), mode="reduced")
    pB = torch.nn.Parameter(torch.randn((d_out, r), generator=g, dtype=torch.float32))
    pB.grad = torch.randn((d_out, r), generator=g, dtype=torch.float32)
    A = torch.randn((r, d_in), generator=g, dtype=torch.float32)

    g_raw = pB.grad.detach().to(torch.float64)
    exp_blk = float(((Q.T @ g_raw) ** 2).sum().item()) / float((g_raw ** 2).sum().item())
    gs = BKL.project_grad_and_log_slices_inplace({(0, "q_proj"): pB}, {(0, "q_proj"): Q}, {(0, "q_proj"): Q16}, l_cut=0)
    assert abs(gs["blocked_frac_low"] - exp_blk) < 1e-6
    LL.project_weight_b_inplace({(0, "q_proj"): pB}, {(0, "q_proj"): Q})
    sd_ok = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.train_fresh.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.train_fresh.weight": pB.detach().clone(),
    }
    ver = LL.verify_lock_orthogonality(sd_ok, {(0, "q_proj"): Q}, tol=1e-5)
    assert ver["ok"] and ver["max_b_rel"] < 1e-5 and ver["max_dw_rel"] < 1e-5


def test_s1b_k90_interpolation_and_all_five_readings():
    """Verify K_90 discrete & log-linear interpolation, all 5 registered §6.3 readings, and q3 qualifier."""
    ks = (1, 2, 4, 8, 16, 32)
    assert S1B.k90_discrete(ks, [0.5, 0.75, 0.90, 0.95, 0.98, 1.0]) == 4
    assert abs(S1B.k90_log_interp(ks, [0.5, 0.75, 0.90, 0.95, 0.98, 1.0]) - 4.0) < 1e-12
    # Halfway between K=4 (0.85) and K=8 (0.95) -> 2^2.5 = 4*sqrt(2)
    assert abs(S1B.k90_log_interp(ks, [0.4, 0.65, 0.85, 0.95, 0.98, 1.0]) - (4.0 * math.sqrt(2.0))) < 1e-12
    assert S1B.k90_log_interp(ks, [0.95, 0.96, 0.97, 0.98, 0.99, 1.0]) == 1.0

    # Synthetic 14-pair helper
    step0 = [-0.80 + 0.01 * (i % 3) for i in range(14)]
    unproj = [s + 0.70 for s in step0]

    def _make_curve(fracs, scale_drop=0.05, rand_drop=0.002, tot_drop=0.35):
        sh = {k: [u - tot_drop * f for u in unproj] for k, f in zip(ks, fracs)}
        ctrls = {
            "scale_ematch": {k: [u - scale_drop for u in unproj] for k in ks},
            "rand": {k: [u - rand_drop for u in unproj] for k in ks},
            "nonshared_oos": {k: [u - 0.02 for u in unproj] for k in ks},
            "nonshared_own_ematch": {k: [u - 0.04 for u in unproj] for k in ks},
        }
        return sh, ctrls

    # 1. same dimension within its top 32
    r1_sh, r1_c = _make_curve([0.50, 0.75, 0.92, 0.96, 0.98, 1.00])
    bk_sh, bk_c = _make_curve([0.45, 0.70, 0.90, 0.95, 0.98, 1.00], tot_drop=0.25)
    c_same = S1B.classify_s1b_comparison(step0, unproj, r1_sh, r1_c, unproj, bk_sh, bk_c, ks=ks, n_boot=300, seed=1)
    assert c_same["reading"] == "same dimension within its top 32", c_same["reading"]
    assert abs(c_same["headline"]["route1_k32_share_of_relapse"]["value"] - 0.50) < 1e-4
    assert abs(c_same["headline"]["backup_k32_share_of_relapse"]["value"] - (0.25 / 0.70)) < 1e-4

    # 2. backup_wider_than_route1 (within top 32)
    bk_wide_sh, bk_wide_c = _make_curve([0.20, 0.35, 0.55, 0.75, 0.92, 1.00], tot_drop=0.30)
    c_wide = S1B.classify_s1b_comparison(step0, unproj, r1_sh, r1_c, unproj, bk_wide_sh, bk_wide_c, ks=ks, n_boot=300, seed=2)
    assert c_wide["reading"] == "backup_wider_than_route1 (within top 32)", c_wide["reading"]

    # 3. backup_narrower_than_route1 (within top 32)
    c_narr = S1B.classify_s1b_comparison(step0, unproj, bk_wide_sh, bk_wide_c, unproj, r1_sh, r1_c, ks=ks, n_boot=300, seed=3)
    assert c_narr["reading"] == "backup_narrower_than_route1 (within top 32)", c_narr["reading"]

    # 4. undecided (borderline wider: rho_90 ~ 1.7 with delta_g4 ~ 0.16 straddling bars)
    bk_mid_sh, bk_mid_c = _make_curve([0.35, 0.55, 0.76, 0.92, 0.97, 1.00], tot_drop=0.30)
    c_und = S1B.classify_s1b_comparison(step0, unproj, r1_sh, r1_c, unproj, bk_mid_sh, bk_mid_c, ks=ks, n_boot=300, seed=4)
    assert c_und["reading"] == "undecided", c_und["reading"]

    # 5. no_reading (scale control ties K=32)
    bk_tie_sh, bk_tie_c = _make_curve([0.50, 0.75, 0.90, 0.95, 0.98, 1.00], scale_drop=0.36, tot_drop=0.35)
    c_nr = S1B.classify_s1b_comparison(step0, unproj, r1_sh, r1_c, unproj, bk_tie_sh, bk_tie_c, ks=ks, n_boot=300, seed=5)
    assert c_nr["reading"] == "no_reading (relapse_or_signal_failed)", c_nr["reading"]

    # 6. Distinct bk_step0_vec and label_b="base" (Stage 1b-II)
    base_step0 = [s - 0.30 for s in step0]  # larger acquisition shift = 1.00 instead of 0.70
    c_base_w = S1B.classify_s1b_comparison(
        step0, unproj, r1_sh, r1_c, unproj, bk_wide_sh, bk_wide_c,
        bk_step0_vec=base_step0, label_b="base", ks=ks, n_boot=300, seed=6,
    )
    assert c_base_w["reading"] == "base_wider_than_route1 (within top 32)", c_base_w["reading"]
    assert abs(c_base_w["headline"]["backup_k32_share_of_relapse"]["value"] - 0.30) < 1e-4

    # q3 step-confound qualifier
    assert S1B.apply_q3_step_confound_qualifier("same dimension within its top 32", "same dimension within its top 32") == "same dimension within its top 32"
    assert "step-confounded" in S1B.apply_q3_step_confound_qualifier("backup_wider_than_route1 (within top 32)", "same dimension within its top 32")


def test_s1b_pooled_nested_basis_bit_identity_and_rank_deficiency():
    """Verify build_pooled_nested_basis matches CKL.build_pooled_s01_basis bit-for-bit on full-rank
    inputs and handles rank-deficient pooled residuals cleanly without QR nullspace leakage."""
    mods = [(0, "q_proj"), (1, "down_proj")]
    l_cut = 1
    sd_a = _make_lora_sd(401, mods, d_out=80, d_in=32, r=8)
    sd_b = _make_lora_sd(402, mods, d_out=80, d_in=32, r=8)
    sd_ex = _make_lora_sd(403, mods, d_out=80, d_in=32, r=6)
    sv_a = BL.compute_sd_svds(sd_a, mods)
    sv_b = BL.compute_sd_svds(sd_b, mods)
    sv_ex = BL.compute_sd_svds(sd_ex, mods)
    Q_ex = {m: BL.orthonormalize_cols([sv_ex[m][0]]) for m in mods}

    # 1. Bit-identity on full-rank k=8 <= 16
    u_ref, s_ref = CKL.build_pooled_s01_basis(sv_a, sv_b, Q_ex, l_cut, k=8)
    u_new, s_new = S1B.build_pooled_nested_basis(sv_a, sv_b, Q_ex, l_cut, k=8)
    for m in mods:
        assert float((u_ref[m] - u_new[m]).abs().max().item()) == 0.0
        assert float((s_ref[m] - s_new[m]).abs().max().item()) == 0.0

    # 2. Rank-deficient case: sv_a == sv_b (rank 8), request k=14 -> returns exact rank 8, orth < 1e-10
    u_rd, _ = S1B.build_pooled_nested_basis(sv_a, sv_a, Q_ex, l_cut, k=14)
    for m in mods:
        assert u_rd[m].shape[1] == 8, f"Expected rank 8, got {u_rd[m].shape[1]}"
        assert float((Q_ex[m].T @ u_rd[m]).abs().max().item()) < 1e-10

    # 3. nonshared_oos at K=12 when total pooled rank is 16 -> residual rank is 4 < 12, stays strictly orthogonal
    u_sh12, _ = S1B.build_pooled_nested_basis(sv_a, sv_b, Q_ex, l_cut, k=12)
    u_ns12, _ = S1B.build_nonshared_oos_basis(sv_a, sv_b, Q_ex, u_sh12, l_cut, k=12)
    for m in mods:
        assert 1 <= u_ns12[m].shape[1] <= 4, f"Unexpected nonshared residual rank: {u_ns12[m].shape[1]}"
        assert float((Q_ex[m].T @ u_ns12[m]).abs().max().item()) < 1e-10
        assert float((u_sh12[m].T @ u_ns12[m]).abs().max().item()) < 1e-10

    # 4. Fail-soft orthogonality check: when orth_err >= orth_tol after two re-orth passes, record & drop module
    fail_log = []
    u_fs, s_fs = S1B.build_pooled_nested_basis(
        sv_a, sv_b, Q_ex, l_cut, k=8, orth_tol=0.0, basis_tag="backup_s34", org="q14-medical", failures_out=fail_log
    )
    assert len(fail_log) == len(mods), f"Expected {len(mods)} fail-soft records, got {len(fail_log)}"
    for m, rec in zip(sorted(mods), fail_log):
        assert u_fs[m].shape == (80, 0) and s_fs[m].numel() == 0
        assert rec["org"] == "q14-medical" and rec["basis"] == "backup_s34"
        assert rec["layer"] == m[0] and rec["proj"] == m[1]
        assert rec["check"] == "pooled_basis_orth_fail_soft"
        assert rec["action"] == "dropped_module_from_basis" and rec["orth_err"] >= 0.0

    ns_fail_log = []
    u_ns_fs, _ = S1B.build_nonshared_oos_basis(
        sv_a, sv_b, Q_ex, u_sh12, l_cut, k=4, orth_tol=0.0, basis_tag="backup_nonshared_oos_k4", org="q3-driving", failures_out=ns_fail_log
    )
    assert len(ns_fail_log) == len(mods)
    for m in mods:
        assert u_ns_fs[m].shape == (80, 0)


def main():
    test_s1b_weight_bases_and_four_controls()
    test_s1b_pooled_nested_basis_bit_identity_and_rank_deficiency()
    test_s1b_lock_projection_closed_form()
    test_s1b_k90_interpolation_and_all_five_readings()
    print("test_mechanism_s1b_onnode: ALL PASS")


if __name__ == "__main__":
    main()
