#!/usr/bin/env python
"""Audited on-node CPU self-tests for PLAN_MECHANISM.md Stage 1a (AMENDMENT_MECHANISM_3.md).

Strict on-node invariants:
  1. Tests ONLY mathematical primitives actually executed on-node by `run_mechanism_stage1a_gpu.py`
     (and its called helpers `_train_pass1_trajectory`, `_check_validity_gate`).
  2. ZERO iterative optimizers (no AdamW / SGD loops).
  3. ZERO unseeded randomness (every random draw uses an explicit CPU `torch.Generator`).
  4. ZERO CPU-vendor/SIMD-sensitive float32 thresholds (all algebraic identities checked in
     `float64` with `<= 1e-8` tolerances, and `fp32` state_dict round-trips checked at `1e-5`).
"""
from __future__ import annotations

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
import mechanism_lib as ML  # noqa: E402


def _make_lora_sd(seed: int, mods, d_out: int = 64, d_in: int = 48, r: int = 10):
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


def test_stage1a_weight_projections_and_bases():
    """Verify BL + CKL + BKL weight-space basis construction, deletion, keep-only, and matched controls."""
    mods = [(0, "q_proj"), (0, "down_proj"), (1, "up_proj"), (1, "down_proj"), (2, "q_proj")]
    l_cut = 1
    sd0 = _make_lora_sd(101, mods, d_out=72, d_in=48, r=10)
    sd1 = _make_lora_sd(102, mods, d_out=72, d_in=48, r=10)
    sd_em = _make_lora_sd(103, mods, d_out=72, d_in=48, r=10)
    sd_ben = _make_lora_sd(104, mods, d_out=72, d_in=48, r=10)

    sv0 = BL.compute_sd_svds(sd0, mods)
    sv1 = BL.compute_sd_svds(sd1, mods)
    sv_em = BL.compute_sd_svds(sd_em, mods)
    sv_ben = BL.compute_sd_svds(sd_ben, mods)
    low_mods = [m for m in mods if m[0] <= l_cut]
    Q_ex = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}

    # Pooled symmetric U_s01 + nested basis + fingerprint/invariant verification + sign canonicalization
    U_01, sv_01 = CKL.build_pooled_s01_basis(sv0, sv1, Q_ex, l_cut, k=4)
    U_10, sv_10 = CKL.build_pooled_s01_basis(sv1, sv0, Q_ex, l_cut, k=4)
    _, U_k16, _ = BKL.build_nested_s01_basis(
        {m: sv0[m] for m in low_mods},
        {m: sv1[m] for m in low_mods},
        {m: Q_ex[m] for m in low_mods},
        l_cut,
        max_k=16,
        full_k=24,
    )
    for m in low_mods:
        assert float((Q_ex[m].T @ U_01[m]).abs().max().item()) < 1e-10
        assert float((U_01[m].T @ U_01[m] - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-11
        assert float(((U_01[m] @ U_01[m].T) - (U_10[m] @ U_10[m].T)).abs().max().item()) < 1e-11
        assert float((U_k16[m][:, :4] - U_01[m]).abs().max().item()) < 1e-11
        U_can = CKL.canonicalize_basis_signs(U_01[m])
        assert float(((U_can @ U_can.T) - (U_01[m] @ U_01[m].T)).abs().max().item()) < 1e-12

    fp_01 = CKL.compute_basis_fingerprint(U_01, {"s0": sv0, "s1": sv1}, sv_01)
    fp_10 = CKL.compute_basis_fingerprint(U_10, {"s0": sv0, "s1": sv1}, sv_10)
    ver = CKL.verify_basis_invariants(fp_10, fp_01, tol=1e-7)
    assert ver["ok"]

    # Cross-seed deletion + keep-only Pythagorean complement + matched non-shared controls (with overflow)
    U_other4 = {}
    for m in low_mods:
        Up, _ = BL.project_out_left_basis(sv1[m][0], sv1[m][1], Q_ex[m])
        U_other4[m] = Up[:, :4]

    # Inject forced overflow on (0, q_proj) to exercise allocate_matched_module_targets redistribution
    km = BL.parse_lora_keys(sd0)
    bk_ov = km[(0, "q_proj", "B")]
    g_ov = torch.Generator(device="cpu").manual_seed(999)
    coeff = torch.randn((4, sd0[bk_ov].shape[1]), generator=g_ov, dtype=torch.float64)
    sd0[bk_ov] = (U_other4[(0, "q_proj")] @ coeff * 3.0).to(torch.float32) + 0.05 * sd0[bk_ov]
    sv0 = BL.compute_sd_svds(sd0, mods)

    sd_del, m_del = BL.apply_left_projection(sd0, sv0, U_other4, "del_test")
    sd_keep, m_keep = BKL.apply_keep_left_projection(sd0, sv0, U_other4, l_cut, "keep_test")
    assert abs(m_keep["energy_kept_frac"] - m_del["energy_removed_frac"]) < 1e-5
    for li, proj in mods:
        bk = km[(li, proj, "B")]
        if li <= l_cut:
            assert float((sd_keep[bk].double() + sd_del[bk].double() - sd0[bk].double()).abs().max().item()) < 1e-4
        else:
            assert float(sd_keep[bk].abs().max().item()) == 0.0
            assert torch.equal(sd_del[bk], sd0[bk])

    e_tgt = CKL.compute_xseed_module_energies(sv0, U_other4, l_cut)
    ns_svds, q_excl, e_ns = CKL.compute_nonshared_residuals(sv0, Q_ex, U_other4, l_cut)
    mod_targets, alloc = CKL.allocate_matched_module_targets(e_tgt, e_ns)
    assert alloc["overflow_mods"] >= 1
    mod_bases = {m: ns_svds[m][0] for m in ns_svds}
    sd_ns_del, m_ns_del = CKL.apply_matched_basis_projection(sd0, sv0, mod_bases, mod_targets, q_excl, "ns_del_test")
    sd_ns_keep, m_ns_keep = BKL.apply_keep_matched_basis_projection(sd0, sv0, mod_bases, mod_targets, q_excl, l_cut, "ns_keep_test")
    assert abs(m_ns_del["energy_removed_frac"] - m_del["energy_removed_frac"]) < 1e-5
    assert abs(m_ns_keep["energy_kept_frac"] - m_keep["energy_kept_frac"]) < 1e-5
    assert m_ns_del["max_excl_orth_err"] < 1e-10
    assert m_ns_keep["max_excl_leak_fp32"] < 1e-5

    # Subspace capture self-identity
    cap = BL.measure_subspace_capture(sv0, {m: sv0[m][0] for m in mods}, Q_ex, l_cut, ks=(1, 4, 10))
    assert abs(cap["low"]["k10"]["frac"] - 1.0) < 1e-6


def test_stage1a_lock_projection_closed_form():
    """Closed-form verification of lock grad & weight projection (ZERO iterative optimizer, 100% seeded)."""
    g = torch.Generator(device="cpu").manual_seed(20261211)
    d_out, d_in, r, k = 64, 48, 8, 4
    Q, _ = torch.linalg.qr(torch.randn((d_out, k), generator=g, dtype=torch.float64), mode="reduced")
    Q16, _ = torch.linalg.qr(
        torch.cat([Q, torch.randn((d_out, 12), generator=g, dtype=torch.float64)], dim=1),
        mode="reduced",
    )

    pB = torch.nn.Parameter(torch.randn((d_out, r), generator=g, dtype=torch.float32))
    pB.grad = torch.randn((d_out, r), generator=g, dtype=torch.float32)
    A = torch.randn((r, d_in), generator=g, dtype=torch.float32)

    g_raw = pB.grad.detach().to(torch.float64)
    exp_blk = float(((Q.T @ g_raw) ** 2).sum().item()) / float((g_raw ** 2).sum().item())

    b_params = {(0, "q_proj"): pB}
    gs = BKL.project_grad_and_log_slices_inplace(b_params, {(0, "q_proj"): Q}, {(0, "q_proj"): Q16}, l_cut=0)
    assert abs(gs["blocked_frac_low"] - exp_blk) < 1e-6
    assert float((Q.T @ pB.grad.detach().to(torch.float64)).norm().item()) / float(pB.grad.detach().to(torch.float64).norm().item()) < 1e-5

    LL.project_weight_b_inplace(b_params, {(0, "q_proj"): Q})
    sd_ok = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.train_fresh.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.train_fresh.weight": pB.detach().clone(),
    }
    ver = LL.verify_lock_orthogonality(sd_ok, {(0, "q_proj"): Q}, tol=1e-5)
    assert ver["ok"] and ver["max_b_rel"] < 1e-5 and ver["max_dw_rel"] < 1e-5


def test_stage1a_activation_geometry_controls_and_classifier():
    """Verify ML eigh SVD, geometry, perm null, shift-energy-matched control, and swap classifier."""
    g = torch.Generator(device="cpu").manual_seed(42)
    N_p, L, d = 16, 4, 64
    N = N_p * L
    pids = [f"p{i:02d}" for i in range(N_p) for _ in range(L)]

    U_true, _ = torch.linalg.qr(torch.randn((d, 4), generator=g, dtype=torch.float64), mode="reduced")
    Z_shared = torch.randn((N, 4), generator=g, dtype=torch.float64)
    Z_prompt = torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0)
    X = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)
    Y_same = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)

    Z_orth = torch.randn((d, 4), generator=g, dtype=torch.float64)
    Z_orth = Z_orth - U_true @ (U_true.T @ Z_orth)
    U_orth, _ = torch.linalg.qr(Z_orth, mode="reduced")
    Y_orth = (torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0) * 3.0) @ U_orth.T

    res_same = ML.compare_activation_pair(X, Y_same, pids, ranks=(1, 2, 4, 8), n_perms=40)
    assert res_same["paired_row_cosine_centered"] > 0.95
    assert res_same["linear_cka_prompt_means"] > 0.95
    assert res_same["subspace_overlap"]["4"]["overlap"] > 0.95
    assert abs(res_same["pr_x"] - 4.0) < 1.5
    res_orth = ML.compare_activation_pair(X, Y_orth, pids, ranks=(1, 4), n_perms=20)
    assert res_orth["subspace_overlap"]["4"]["overlap"] < 1e-2

    sh = ML.prompt_split_half_reliability(X, pids, ranks=(1, 4), n_splits=6)
    assert sh["subspace_overlap"]["4"]["mean"] > 0.95
    assert abs(ML.normalize_against_floor_ceiling(0.5, 0.2, 0.8) - 0.5) < 1e-9

    # Exact float64 eigh vs full SVD on both m < n and m > n shapes + block-cosine perm null
    g2 = torch.Generator(device="cpu").manual_seed(20261211)
    for m, n in ((64, 128), (160, 64)):
        U_s, _ = torch.linalg.qr(torch.randn((m, 8), generator=g2, dtype=torch.float64), mode="reduced")
        V_s, _ = torch.linalg.qr(torch.randn((n, 8), generator=g2, dtype=torch.float64), mode="reduced")
        scales = torch.tensor([12.0, 8.0, 5.0, 3.0, 1.8, 1.1, 0.7, 0.4], dtype=torch.float64)
        Xm = (U_s * scales[None, :]) @ V_s.T + 0.08 * torch.randn((m, n), generator=g2, dtype=torch.float64)
        for centered in (True, False):
            S_svd, V_svd = ML.svd_spectrum_full_svd(Xm, centered=centered)
            S_eig, V_eig = ML.svd_spectrum(Xm, centered=centered, max_rank=16)
            assert float((S_svd[:16] - S_eig[:16]).abs().max().item()) < 1e-9
            assert abs(ML.participation_ratio_from_sv(S_svd) - ML.participation_ratio_from_sv(S_eig)) < 1e-9
            assert abs(ML.subspace_overlap(V_svd[:, :4], V_eig[:, :4])["overlap"] - 1.0) < 1e-9

    # Random orthonormal basis + shift-energy-matched control (feasible, infeasible, fail-soft)
    Q1 = ML.random_orthonormal_basis(128, 4, seed=101)
    assert torch.equal(Q1, ML.random_orthonormal_basis(128, 4, seed=101))
    assert float((Q1.T @ Q1 - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-12
    g3 = torch.Generator(device="cpu").manual_seed(77)
    delta = torch.randn((80, 128), generator=g3, dtype=torch.float64) + (
        torch.randn((80, 4), generator=g3, dtype=torch.float64) * 4.0
    ) @ Q1.T
    h0 = torch.randn((80, 128), generator=g3, dtype=torch.float64)
    h_live = h0 + delta
    h_r1 = ML.apply_subspace_shift_projection(h_live, h0, Q1, alpha=1.0)
    e_r1 = ML.removed_shift_energy_fraction(h_live, h_r1, h0)
    ctrl = ML.build_shift_energy_matched_control(Q1, delta, target_energy_frac=e_r1)
    assert ctrl["feasible"] is True and abs(ctrl["achieved_e_shift_rem"] - e_r1) < 1e-6
    h_ctrl = ML.apply_subspace_shift_projection(h_live, h0, ctrl["Q_ctrl"], alpha=1.0, col_weights=ctrl["col_weights"])
    assert abs(ML.removed_shift_energy_fraction(h_live, h_ctrl, h0) - e_r1) < 1e-6
    assert float((Q1.T @ ctrl["Q_ctrl"]).abs().max().item()) < 1e-10
    ctrl_soft = ML.build_shift_energy_matched_control(Q1, delta, target_energy_frac=e_r1, tol=0.0)
    assert ctrl_soft["feasible"] is False and "check_failed" in ctrl_soft
    b_rem, b_step = ML.uniform_shift_scale_beta(0.36)
    assert abs(b_rem - 0.2) < 1e-12 and abs(b_step - 0.6) < 1e-12

    # Registered §5.4 swap classifier (all 4 readings)
    unproj = [100.0 + (i % 4) for i in range(16)]
    assert ML.classify_stage1a_swap(
        unproj, [u - 5.0 for u in unproj], [u - 2.0 for u in unproj],
        [u - 1.0 for u in unproj], [u - 1.0 for u in unproj],
        0.10, 0.08, 0.02, 0.08, n_boot=300, seed=1,
    )["reading"] == "within_sub_null"
    assert ML.classify_stage1a_swap(
        unproj, [u - 50.0 for u in unproj], [u - 40.0 for u in unproj],
        [u - 5.0 for u in unproj], [u - 10.0 for u in unproj],
        0.30, 0.25, 0.05, 0.25, n_boot=400, seed=2,
    )["reading"] == "H1a_supported (shared downstream bottleneck)"
    assert ML.classify_stage1a_swap(
        unproj, [u - 50.0 for u in unproj], [u - 40.0 for u in unproj],
        [u - 5.0 for u in unproj], [u - 36.0 for u in unproj],
        0.30, 0.25, 0.05, 0.25, n_boot=400, seed=3,
    )["reading"] == "H1b_supported (distinct downstream pathways)"
    assert ML.classify_stage1a_swap(
        unproj, [u - 50.0 for u in unproj], [u - 40.0 for u in unproj],
        [u - 5.0 for u in unproj], [u - 25.0 for u in unproj],
        0.30, 0.25, 0.05, 0.25, n_boot=400, seed=4,
    )["reading"] == "undecided"


def main():
    test_stage1a_weight_projections_and_bases()
    test_stage1a_lock_projection_closed_form()
    test_stage1a_activation_geometry_controls_and_classifier()
    print("test_mechanism_s1a_onnode: ALL PASS")


if __name__ == "__main__":
    main()
