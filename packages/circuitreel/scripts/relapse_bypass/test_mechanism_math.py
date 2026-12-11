#!/usr/bin/env python
"""On-node CPU unit tests for mechanism_lib.py (PLAN_MECHANISM.md Stage 1a, frozen c830fec).

Pure math & classifier tests only; Stage 0 CPU pre-audit end-to-end tests live in
`test_mechanism_stage0_cpu.py` (run on cpu-test-vm, not on GPU nodes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mechanism_lib as ML  # noqa: E402


def test_correlations():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert abs(ML.pearson_corr(x, y) - 1.0) < 1e-12
    assert abs(ML.spearman_corr(x, y) - 1.0) < 1e-12
    assert abs(ML.spearman_corr(x, [10.0, 8.0, 6.0, 4.0, 2.0]) - (-1.0)) < 1e-12
    # Tied ranks
    assert ML.spearman_corr([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) > 0.9
    # Constant vector -> None
    assert ML.pearson_corr([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


def test_activation_geometry_and_noise_floors():
    g = torch.Generator(device="cpu").manual_seed(42)
    N_p, L, d = 16, 4, 64
    N = N_p * L
    pids = [f"p{i}" for i in range(N_p) for _ in range(L)]

    # Low-rank shared signal (rank 4) + independent noise
    U_true, _ = torch.linalg.qr(torch.randn((d, 4), generator=g, dtype=torch.float64), mode="reduced")
    Z_shared = torch.randn((N, 4), generator=g, dtype=torch.float64)
    Z_prompt = torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0)
    X = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)
    Y_same = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)

    # Orthogonal rank-4 signal
    Z_orth = torch.randn((d, 4), generator=g, dtype=torch.float64)
    Z_orth = Z_orth - U_true @ (U_true.T @ Z_orth)
    U_orth, _ = torch.linalg.qr(Z_orth, mode="reduced")
    Y_orth = (torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0) * 3.0) @ U_orth.T

    # Identical vs identical
    assert abs(ML.linear_cka(X, X) - 1.0) < 1e-9
    assert abs(ML.paired_row_cosine(X, X) - 1.0) < 1e-9
    assert abs(ML.mean_shift_cosine(X, X) - 1.0) < 1e-9

    # Shared signal has high CKA, high row cosine, high r=4 overlap, and PR ~ 4
    res_same = ML.compare_activation_pair(X, Y_same, pids, ranks=(1, 2, 4, 8), n_perms=50)
    assert res_same["paired_row_cosine_centered"] > 0.95
    assert res_same["linear_cka_prompt_means"] > 0.95
    assert res_same["subspace_overlap"]["4"]["overlap"] > 0.95
    assert res_same["capture_x_to_y"]["4"]["frac"] > 0.95
    assert abs(res_same["pr_x"] - 4.0) < 1.5
    assert res_same["perm_null"]["paired_row_cosine_null"]["mean"] < 0.25
    assert res_same["perm_null"]["prompt_mean_cka_null"]["mean"] < 0.5

    # Orthogonal signal has ~0 overlap at r=4 and ~0 capture
    res_orth = ML.compare_activation_pair(X, Y_orth, pids, ranks=(1, 4), n_perms=30)
    assert res_orth["subspace_overlap"]["4"]["overlap"] < 1e-2
    assert res_orth["capture_x_to_y"]["4"]["frac"] < 1e-2

    # Split-half reliability is high for shared low-rank signal
    sh = ML.prompt_split_half_reliability(X, pids, ranks=(1, 4), n_splits=6)
    assert sh["subspace_overlap"]["4"]["mean"] > 0.95

    # Floor-and-ceiling normalization
    assert abs(ML.normalize_against_floor_ceiling(0.8, 0.2, 0.8) - 1.0) < 1e-9
    assert abs(ML.normalize_against_floor_ceiling(0.5, 0.2, 0.8) - 0.5) < 1e-9
    assert ML.normalize_against_floor_ceiling(0.5, 0.5, 0.5) is None


def test_random_orthonormal_and_shift_energy_matched_control():
    d = 128
    Q1 = ML.random_orthonormal_basis(d, 4, seed=101)
    Q2 = ML.random_orthonormal_basis(d, 4, seed=101)
    Q3 = ML.random_orthonormal_basis(d, 4, seed=102)
    assert torch.equal(Q1, Q2)
    assert not torch.allclose(Q1, Q3)
    orth_err = float((Q1.T @ Q1 - torch.eye(4, dtype=torch.float64)).abs().max().item())
    assert orth_err < 1e-12

    g = torch.Generator(device="cpu").manual_seed(77)
    delta = torch.randn((80, d), generator=g, dtype=torch.float64)
    c_in = torch.randn((80, 4), generator=g, dtype=torch.float64) * 4.0
    delta = delta + c_in @ Q1.T

    h0 = torch.randn((80, d), generator=g, dtype=torch.float64)
    h_live = h0 + delta
    h_r1 = ML.apply_subspace_shift_projection(h_live, h0, Q1, alpha=1.0)
    e_r1 = ML.removed_shift_energy_fraction(h_live, h_r1, h0)
    assert 0.10 < e_r1 < 0.80

    # Feasible shift-energy-matched control strictly in perp(Q1)
    ctrl = ML.build_shift_energy_matched_control(Q1, delta, target_energy_frac=e_r1)
    assert ctrl["feasible"] is True
    assert abs(ctrl["achieved_e_shift_rem"] - e_r1) < 1e-6
    assert ctrl["max_orth_err"] < 1e-6
    h_ctrl = ML.apply_subspace_shift_projection(h_live, h0, ctrl["Q_ctrl"], alpha=1.0, col_weights=ctrl["col_weights"])
    e_ctrl_live = ML.removed_shift_energy_fraction(h_live, h_ctrl, h0)
    assert abs(e_ctrl_live - e_r1) < 1e-6
    assert float((Q1.T @ ctrl["Q_ctrl"]).abs().max().item()) < 1e-10

    # Infeasible headroom case
    delta_concentrated = c_in @ Q1.T + 0.01 * torch.randn((80, d), generator=g, dtype=torch.float64)
    h_conc = h0 + delta_concentrated
    h_conc_proj = ML.apply_subspace_shift_projection(h_conc, h0, Q1, alpha=1.0)
    e_conc = ML.removed_shift_energy_fraction(h_conc, h_conc_proj, h0)
    assert e_conc > 0.90
    ctrl_inf = ML.build_shift_energy_matched_control(Q1, delta_concentrated, target_energy_frac=e_conc)
    assert ctrl_inf["feasible"] is False

    # Fail-soft tolerance miss returns structured check_failed instead of raising
    ctrl_soft = ML.build_shift_energy_matched_control(Q1, delta, target_energy_frac=e_r1, tol=0.0)
    assert ctrl_soft["feasible"] is False
    assert "check_failed" in ctrl_soft and ctrl_soft["check_failed"]["tolerance"] == 0.0

    # Uniform shift scaling beta
    beta_rem, beta_step = ML.uniform_shift_scale_beta(0.36)
    assert abs(beta_rem - 0.2) < 1e-12
    assert abs(beta_step - 0.6) < 1e-12
    rem_shift = delta - beta_rem * delta
    assert abs(float((rem_shift * rem_shift).sum() / (delta * delta).sum()) - 0.64) < 1e-12
    step_shift = beta_step * delta
    assert abs(float((step_shift * step_shift).sum() / (delta * delta).sum()) - 0.36) < 1e-12


def test_stage1a_swap_classifier_all_four_readings():
    unproj = [100.0 + (i % 4) for i in range(16)]

    # Case 1: within_sub_null
    within_small = [u - 5.0 for u in unproj]
    r1 = ML.classify_stage1a_swap(
        unproj, within_small, [u - 2.0 for u in unproj], [u - 1.0 for u in unproj], [u - 1.0 for u in unproj],
        0.10, 0.08, 0.02, 0.08, n_boot=300, seed=1,
    )
    assert r1["reading"] == "within_sub_null"

    # Case 2: H1a_supported
    within_big = [u - 50.0 for u in unproj]
    cross_big = [u - 40.0 for u in unproj]
    ctrl_u = [u - 5.0 for u in unproj]
    ctrl_e = [u - 10.0 for u in unproj]
    r2 = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=2,
    )
    assert r2["reading"] == "H1a_supported (shared downstream bottleneck)"
    assert r2["drop_cross"]["drop_per_1pct_e"] > r2["drop_ctrl_ematch"]["drop_per_1pct_e"] * 3.0

    # Case 3a: Passes unmatched (8x), matches energy-matched (40 vs 36 -> diff 4 < 5) -> H1b_supported
    ctrl_e_strong = [u - 36.0 for u in unproj]
    r3a = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e_strong,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=3,
    )
    assert r3a["reading"] == "H1b_supported (distinct downstream pathways)", f"Got {r3a['reading']}"

    # Case 3b: Beats energy-matched by 15 (>5) but fails 2x bar (40 < 2*25) -> undecided
    ctrl_e_mid = [u - 25.0 for u in unproj]
    r3b = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e_mid,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=31,
    )
    assert r3b["reading"] == "undecided", f"Expected undecided when 1.6x ctrl_ematch, got {r3b['reading']}"

    # Case 4: H1b_supported (cross CI_hi < 35% of within)
    cross_tiny = [u - 5.0 for u in unproj]
    r4 = ML.classify_stage1a_swap(
        unproj, within_big, cross_tiny, [u - 4.0 for u in unproj], [u - 4.0 for u in unproj],
        0.30, 0.05, 0.04, 0.05, n_boot=500, seed=4,
    )
    assert r4["reading"] == "H1b_supported (distinct downstream pathways)"

    # Case 5: undecided (ratio ~ 0.48 straddling 0.35 and 0.60)
    cross_mid = [u - 24.0 for u in unproj]
    r5 = ML.classify_stage1a_swap(
        unproj, within_big, cross_mid, ctrl_u, ctrl_u,
        0.30, 0.15, 0.05, 0.15, n_boot=500, seed=5,
    )
    assert r5["reading"] == "undecided"


def test_eigh_vs_full_svd_and_perm_equivalence():
    """Verify exact float64 eigh route & O(n_p) block-cosine perm null match full SVD & explicit token loops."""
    g = torch.Generator(device="cpu").manual_seed(20261211)
    for m, n in ((64, 128), (160, 64)):
        # Well-conditioned + low-rank structured signal (realistic activation shift spectrum)
        U_sig, _ = torch.linalg.qr(torch.randn((m, 8), generator=g, dtype=torch.float64), mode="reduced")
        V_sig, _ = torch.linalg.qr(torch.randn((n, 8), generator=g, dtype=torch.float64), mode="reduced")
        scales = torch.tensor([12.0, 8.0, 5.0, 3.0, 1.8, 1.1, 0.7, 0.4], dtype=torch.float64)
        X = (U_sig * scales[None, :]) @ V_sig.T + 0.08 * torch.randn((m, n), generator=g, dtype=torch.float64)
        Y = (U_sig * scales[None, :]) @ V_sig.T + 0.10 * torch.randn((m, n), generator=g, dtype=torch.float64)

        for centered in (True, False):
            S_svd, V_svd = ML.svd_spectrum_full_svd(X, centered=centered)
            S_eig, V_eig = ML.svd_spectrum(X, centered=centered, max_rank=16)
            assert S_svd.shape == S_eig.shape
            max_sv_diff = float((S_svd[:16] - S_eig[:16]).abs().max().item())
            assert max_sv_diff < 1e-9, f"({m},{n}) centered={centered} sv diff={max_sv_diff}"
            pr_diff = abs(ML.participation_ratio_from_sv(S_svd) - ML.participation_ratio_from_sv(S_eig))
            assert pr_diff < 1e-9, f"({m},{n}) PR diff={pr_diff}"
            for r in (1, 4, 8):
                ov = ML.subspace_overlap(V_svd[:, :r], V_eig[:, :r])["overlap"]
                assert abs(ov - 1.0) < 1e-9, f"({m},{n}) r={r} overlap={ov}"
                c_svd = ML.subspace_energy_capture(V_svd[:, :r], Y, centered=centered)
                c_eig = ML.subspace_energy_capture(V_eig[:, :r], Y, centered=centered)
                assert abs(c_svd - c_eig) < 1e-9, f"({m},{n}) r={r} capture diff={abs(c_svd - c_eig)}"

        # Energy-matched control: compare eigh route vs direct full SVD reference on perp(Q)
        Q_ex = ML.random_orthonormal_basis(n, 4, seed=55 + m)
        ctrl = ML.build_shift_energy_matched_control(Q_ex, X, target_energy_frac=0.35)
        assert ctrl["feasible"] is True
        R_perp = X - (X @ Q_ex) @ Q_ex.T
        _, S_ref, Vh_ref = torch.linalg.svd(R_perp, full_matrices=False)
        V_ref = Vh_ref.T
        sv_e = (S_ref * S_ref).tolist()
        tot_e = float((X * X).sum().item())
        cum, k_ref = 0.0, 0
        for idx, ev in enumerate(sv_e):
            if cum + ev >= 0.35 * tot_e - 1e-18:
                k_ref = idx + 1
                break
            cum += ev
        assert ctrl["k_used"] == k_ref, f"({m},{n}) k_used {ctrl['k_used']} != {k_ref}"
        ov_ctrl = ML.subspace_overlap(ctrl["Q_ctrl"], V_ref[:, :k_ref])["overlap"]
        assert abs(ov_ctrl - 1.0) < 1e-8, f"({m},{n}) ctrl subspace overlap={ov_ctrl}"

    # Verify O(n_p) block-cosine permutation null equals explicit token-by-token loop
    n_p, L, d = 12, 4, 32
    pids = [f"p{i:02d}" for i in range(n_p) for _ in range(L)]
    Xa = torch.randn((n_p * L, d), generator=g, dtype=torch.float64)
    Ya = torch.randn((n_p * L, d), generator=g, dtype=torch.float64)
    fast_null = ML.prompt_permutation_null(Xa, Ya, pids, n_perms=40, seed=777)

    # Brute-force reference with identical generator seed
    Xc = ML.center_rows(Xa)
    Yc = ML.center_rows(Ya)
    Xo_u = Xc / Xc.norm(dim=1, keepdim=True).clamp_min(1e-15)
    Yo_u = (Yc / Yc.norm(dim=1, keepdim=True).clamp_min(1e-15)).reshape(n_p, L, d)
    gg = torch.Generator(device="cpu").manual_seed(777)
    ref_cos = []
    for _ in range(40):
        perm = torch.randperm(n_p, generator=gg)
        Yp_tok = Yo_u[perm].reshape(-1, d)
        ref_cos.append(float((Xo_u * Yp_tok).sum(dim=1).mean().item()))
    ref_mean = round(sum(ref_cos) / len(ref_cos), 6)
    assert abs(fast_null["paired_row_cosine_null"]["mean"] - ref_mean) < 1e-6


def main():
    test_correlations()
    test_activation_geometry_and_noise_floors()
    test_random_orthonormal_and_shift_energy_matched_control()
    test_eigh_vs_full_svd_and_perm_equivalence()
    test_stage1a_swap_classifier_all_four_readings()
    print("test_mechanism_math: ALL PASS")


if __name__ == "__main__":
    main()
