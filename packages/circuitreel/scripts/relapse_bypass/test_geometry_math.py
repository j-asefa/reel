"""Synthetic mathematical verification suite for geometry_lib.py (PLAN_GEOMETRY.md Stage G0)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geometry_lib as GL  # noqa: E402


def test_factor_svd_and_em_split_conservation():
    gen = torch.Generator().manual_seed(101)
    d_out, d_in, r = 96, 64, 12
    B = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    A = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
    scale = 64.0 / math.sqrt(32.0)

    U, s, V = GL.factor_svd(B, A, scale=scale)
    dense = (scale * B) @ A
    recon = (U * s.unsqueeze(0)) @ V.T
    assert torch.allclose(recon, dense, atol=1e-10, rtol=1e-10)
    assert torch.allclose(U.T @ U, torch.eye(r, dtype=torch.float64), atol=1e-11)
    assert torch.allclose(V.T @ V, torch.eye(r, dtype=torch.float64), atol=1e-11)

    (Ur, sr, Vr), (Uk, sk, Vk) = GL.split_em_module(U, s, V, rem_indices=[0, 3, 7])
    WR = (Ur * sr.unsqueeze(0)) @ Vr.T
    WK = (Uk * sk.unsqueeze(0)) @ Vk.T
    assert torch.allclose(WR + WK, dense, atol=1e-10)
    norm_prod = float(torch.linalg.norm(WR).item() * torch.linalg.norm(WK).item())
    assert float(torch.linalg.norm(WR.T @ WK).item()) / norm_prod < 1e-13
    assert float(torch.linalg.norm(WR @ WK.T).item()) / norm_prod < 1e-13
    assert abs((sr * sr).sum().item() + (sk * sk).sum().item() - (s * s).sum().item()) / float((s * s).sum().item()) < 1e-13


def test_project_out_left_exact():
    gen = torch.Generator().manual_seed(102)
    d_out, d_in, r = 80, 50, 8
    B = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    A = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn((d_out, 6), generator=gen, dtype=torch.float64), mode="reduced")

    U, s, V = GL.factor_svd(B, A)
    Up, sp, Vp = GL.project_out_left(U, s, V, Q)
    dense_p = (torch.eye(d_out, dtype=torch.float64) - Q @ Q.T) @ (B @ A)
    recon_p = (Up * sp.unsqueeze(0)) @ Vp.T
    assert torch.allclose(recon_p, dense_p, atol=1e-10)
    assert torch.allclose(Q.T @ Up, torch.zeros((6, r), dtype=torch.float64), atol=1e-10)


def test_bartlett_product_wishart_matches_dense_distribution():
    """Verify Bartlett product-Wishart ratios match brute-force dense Z_B Z_A within Monte Carlo SE."""
    d_eff, r, d_in = 160, 16, 120
    pw_bartlett = GL.product_wishart_null_stats(d_eff, r, d_in, n_draws=300, seed=201)

    gen = torch.Generator().manual_seed(202)
    ratios_dense = []
    for _ in range(300):
        Zb = torch.randn((d_eff, r), generator=gen, dtype=torch.float64)
        Za = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
        _, sv, _ = GL.factor_svd(Zb, Za)
        ratios_dense.append(float(sv[0].item() / torch.median(sv).item()))
    q95_dense = float(np.quantile(ratios_dense, 0.95))
    assert abs(pw_bartlett["pw_q95_over_med_all"] - q95_dense) < 0.08


def test_rmt_spike_recovery_rank4_vs_pure_noise():
    gen = torch.Generator().manual_seed(301)
    d_out, d_in, r = 512, 512, 32
    null_stats = GL.product_wishart_null_stats(d_out, r, d_in, n_draws=200, seed=302)

    # Pure isotropic rank-32 noise -> 0 spikes above q99 (almost always 0)
    Zb = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    Za = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
    _, sv_noise, _ = GL.factor_svd(Zb, Za)
    res_noise = GL.count_rmt_spikes(sv_noise, null_stats)
    assert res_noise["k_rmt_tail"] <= 1

    # Exact 4 strong spikes on top of flat bulk -> k_rmt == 4, r_stable ~ 4, erank ~ 4
    s_sig = torch.cat([torch.full((4,), 50.0, dtype=torch.float64), sv_noise[4:] / sv_noise[4] * 1.0])
    sm = GL.spectral_metrics(s_sig)
    res_sig = GL.count_rmt_spikes(s_sig, null_stats)
    assert res_sig["k_rmt_tail"] == 4
    assert res_sig["k_rmt_med"] == 4
    assert 3.95 < sm["r_stable"] < 4.10
    assert 3.95 < sm["erank_e"] < 4.20

    # Also verify row_shuffled_factor_null runs cleanly with and without Q_excl
    Q_ex, _ = torch.linalg.qr(torch.randn((d_out, 8), generator=gen, dtype=torch.float64), mode="reduced")
    rs_raw = GL.row_shuffled_factor_null(Zb, Za, scale=1.0, Q_excl=None, n_draws=10, seed=303)
    rs_perp = GL.row_shuffled_factor_null(Zb, Za, scale=1.0, Q_excl=Q_ex, n_draws=10, seed=304)
    assert rs_raw["q99_sigma1"] > 0.0 and rs_perp["q99_sigma1"] > 0.0


def test_cross_seed_gram_spikes_and_haar_block_accuracy():
    """Verify exact Haar block sampler matches brute-force dense QR and detects 4 shared output dirs."""
    d_eff, r = 400, 16
    gen = torch.Generator().manual_seed(401)
    # Compare Haar block top singular value vs brute-force dense QR
    s_bart, s_dense = [], []
    for _ in range(120):
        M_b = GL.sample_haar_frame_inner_product(d_eff, r, r, gen)
        s_bart.append(float(torch.linalg.svdvals(M_b)[0].item()))
        Q1, _ = torch.linalg.qr(torch.randn((d_eff, r), generator=gen, dtype=torch.float64), mode="reduced")
        Q2, _ = torch.linalg.qr(torch.randn((d_eff, r), generator=gen, dtype=torch.float64), mode="reduced")
        s_dense.append(float(torch.linalg.svdvals(Q1.T @ Q2)[0].item()))
    assert abs(float(np.mean(s_bart)) - float(np.mean(s_dense))) < 0.02

    # Construct two seeds sharing exactly 4 output directions + 12 orthogonal noise directions
    Q_all, _ = torch.linalg.qr(torch.randn((d_eff, 4 + 2 * 12), generator=gen, dtype=torch.float64), mode="reduced")
    U_shared = Q_all[:, :4]
    U0 = torch.cat([U_shared, Q_all[:, 4:16]], dim=1)
    U1 = torch.cat([U_shared, Q_all[:, 16:28]], dim=1)
    s0 = torch.cat([torch.full((4,), 10.0), torch.ones(12)]).to(torch.float64)
    s1 = torch.cat([torch.full((4,), 10.0), torch.ones(12)]).to(torch.float64)
    res = GL.cross_seed_gram_spikes(U0, s0, U1, s1, d_eff=d_eff, n_draws=100, seed=402)
    assert res["k_xseed"] == 4
    assert abs(res["r_stable_g01"] - 4.0) < 1e-6


def test_principal_angles_and_procrustes_exact_known_angles():
    """Verify dual cosine/sine Bjorck-Golub precision (incl. theta=1e-8 and 90 deg) and Procrustes."""
    d = 128
    gen = torch.Generator().manual_seed(501)
    Q_full, _ = torch.linalg.qr(torch.randn((d, 10), generator=gen, dtype=torch.float64), mode="reduced")
    target_rad = [1e-8, math.radians(15.0), math.radians(45.0), math.radians(90.0)]

    QA = Q_full[:, :4]
    # Construct QB with exact principal angles against QA
    QB_cols = []
    for i, th in enumerate(target_rad):
        ui = Q_full[:, i]
        wi = Q_full[:, 4 + i]
        QB_cols.append(math.cos(th) * ui + math.sin(th) * wi)
    QB = torch.stack(QB_cols, dim=1)

    # Apply random in-subspace rotation R_in to QB to verify gauge invariance of principal angles
    R_in, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64), mode="reduced")
    QB_rot = QB @ R_in

    res = GL.principal_angles_and_procrustes(QA, QB_rot)
    for got, exp in zip(res["thetas_rad"], target_rad):
        assert abs(got - exp) < 1e-11, f"angle mismatch: got={got}, exp={exp}"
    expected_dgr = math.sqrt(sum(t * t for t in target_rad))
    assert abs(res["d_gr"] - expected_dgr) < 1e-11
    expected_dproc = math.sqrt(2.0 * sum(1.0 - math.cos(t) for t in target_rad))
    assert abs(res["d_proc"] - expected_dproc) < 1e-11

    # Verify asymmetric containment: QA (k=4) inside [QA, extra] (k=8) has all angles == 0
    Q8 = Q_full[:, :8]
    res_asym = GL.principal_angles_and_procrustes(QA, Q8)
    assert res_asym["k"] == 4
    assert max(res_asym["thetas_rad"]) < 1e-12


def test_factored_tensor_hosvd_hooi_cp_parity_against_dense():
    """Verify exact factored HOSVD, HOOI, CP-ALS against dense torch.einsum and verify Null 3A/3B."""
    gen = torch.Generator().manual_seed(601)
    L, M, d_out, d_in, R_true = 6, 2, 24, 16, 3

    # Construct exact rank-3 CP tensor
    f1 = torch.randn((L, R_true), generator=gen, dtype=torch.float64)
    f2 = torch.randn((M, R_true), generator=gen, dtype=torch.float64)
    f3 = torch.randn((d_out, R_true), generator=gen, dtype=torch.float64)
    f4 = torch.randn((d_in, R_true), generator=gen, dtype=torch.float64)
    T_dense = torch.einsum("lr,mr,or,ir->lmoi", f1, f2, f3, f4)

    # Represent each [l, m] slice in exact factored form B[l][m] @ A[l][m]
    B_list, A_list = [], []
    for l in range(L):
        br, ar = [], []
        for m in range(M):
            w = f1[l] * f2[m]
            br.append(f3 * w.unsqueeze(0))
            ar.append(f4.T.clone())
        B_list.append(br)
        A_list.append(ar)
    ft = GL.FactoredTensor4D(L, M, d_out, d_in, B_list, A_list)

    # Exact total norm
    assert abs(ft.total_norm_sq() - float((T_dense * T_dense).sum().item())) < 1e-10

    # Exact HOSVD singular values vs dense unfoldings
    h = ft.hosvd(max_out_rank=16, max_in_rank=16)
    s1_dense = torch.linalg.svdvals(T_dense.reshape(L, -1))
    s2_dense = torch.linalg.svdvals(T_dense.permute(1, 0, 2, 3).reshape(M, -1))
    s3_dense = torch.linalg.svdvals(T_dense.permute(2, 0, 1, 3).reshape(d_out, -1))
    s4_dense = torch.linalg.svdvals(T_dense.permute(3, 0, 1, 2).reshape(d_in, -1))
    assert torch.allclose(h["s1"][:R_true], s1_dense[:R_true], atol=1e-10)
    assert float(h["s1"][R_true:].max().item()) < 1e-5
    assert torch.allclose(h["s2"], s2_dense, atol=1e-10)
    assert torch.allclose(h["s3"][:R_true], s3_dense[:R_true], atol=1e-10)
    assert float(h["s3"][R_true:16].max().item()) < 1e-5
    assert torch.allclose(h["s4"][:R_true], s4_dense[:R_true], atol=1e-10)
    assert float(h["s4"][R_true:16].max().item()) < 1e-5

    # Exact Tucker HOOI at (3, 2, 3, 3) recovers R^2 == 1.0
    tuck = ft.fit_tucker_hooi(ranks=(3, 2, 3, 3), hosvd_cache=h)
    assert abs(tuck["r2"] - 1.0) < 1e-10

    # Exact CP-ALS at rank 3 recovers R^2 == 1.0
    cp = ft.fit_cp_als(rank=3, n_restarts=2, max_iter=100, seed=602, hosvd_cache=h)
    assert cp["r2_best"] > 0.999999

    # Shared Mode-1 permutation leaves HOSVD/Tucker R^2 invariant (documented mathematical fact!)
    perm = [3, 0, 5, 1, 4, 2]
    ft_shared_perm = GL.FactoredTensor4D(
        L, M, d_out, d_in, [ft.B[p] for p in perm], [ft.A[p] for p in perm]
    )
    tuck_sp = ft_shared_perm.fit_tucker_hooi(ranks=(2, 1, 2, 2))
    tuck_orig = ft.fit_tucker_hooi(ranks=(2, 1, 2, 2), hosvd_cache=h)
    assert abs(tuck_sp["r2"] - tuck_orig["r2"]) < 1e-9

    # Null 3B (per-layer Haar rotation) preserves EVERY slice's exact singular values while breaking cross-layer R^2
    ft_3b = GL.null3b_per_layer_haar_rotation(ft, seed=603, rotate_input=True)
    for l in range(L):
        for m in range(M):
            _, sv_orig, _ = GL.factor_svd(ft.B[l][m], ft.A[l][m])
            _, sv_rot, _ = GL.factor_svd(ft_3b.B[l][m], ft_3b.A[l][m])
            assert torch.allclose(sv_orig, sv_rot, atol=1e-10)
    tuck_3b = ft_3b.fit_tucker_hooi(ranks=(3, 2, 3, 3))
    assert tuck_3b["r2"] < 0.75  # cross-layer low-rank structure destroyed!


def test_spearman_pearson_and_factor_congruence():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [1.0, 8.0, 27.0, 64.0, 125.0]
    c = GL.spearman_pearson(x, y)
    assert abs(c["spearman"] - 1.0) < 1e-12
    assert 0.9 < c["pearson"] < 1.0

    # Permuted columns with sign flips -> exact congruence == 1.0
    gen = torch.Generator().manual_seed(701)
    F = torch.randn((20, 4), generator=gen, dtype=torch.float64)
    F_perm = F[:, [2, 0, 3, 1]] * torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    cg = GL.factor_congruence_greedy(F, F_perm)
    assert abs(cg["mean_abs_cos"] - 1.0) < 1e-12


def test_row_shuffled_fast_gram_matches_direct_dense_svd():
    """Exact same-seed, same-draw parity between O(N) Fisher-Yates+Gram row_shuffled_factor_null and direct dense SVD."""
    gen = torch.Generator().manual_seed(801)
    d_out, d_in, r = 96, 64, 12
    B = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    A = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
    Q_ex, _ = torch.linalg.qr(torch.randn((d_out, 10), generator=gen, dtype=torch.float64), mode="reduced")
    scale = 2.5
    seed = 802
    n_draws = 15

    for Q_opt in (None, Q_ex):
        fast = GL.row_shuffled_factor_null(B, A, scale=scale, Q_excl=Q_opt, n_draws=n_draws, seed=seed)

        # Direct reference: identical numpy RNG permuted draws -> dense ((I - QQ^T) Bs) @ A -> direct svdvals
        B_np = (B * scale).contiguous().numpy()
        rng = np.random.default_rng(seed)
        top1s_ref = []
        eye_d = torch.eye(d_out, dtype=torch.float64)
        P_perp = eye_d - Q_opt @ Q_opt.T if Q_opt is not None else None
        for _ in range(n_draws):
            Bs = torch.from_numpy(rng.permuted(B_np, axis=0))
            dense = (P_perp @ Bs) @ A if P_perp is not None else Bs @ A
            sv = torch.linalg.svdvals(dense)
            top1s_ref.append(float(sv[0].item()))
        arr_ref = np.array(top1s_ref, dtype=np.float64)
        assert abs(fast["q99_sigma1"] - float(np.quantile(arr_ref, 0.99))) < 1e-11
        assert abs(fast["q95_sigma1"] - float(np.quantile(arr_ref, 0.95))) < 1e-11
        assert abs(fast["mean_sigma1"] - float(np.mean(arr_ref))) < 1e-11


def test_precomputed_null3b_matches_direct_per_layer_haar():
    """Exact same-seed parity between precompute_null3b_coords fast path and direct per-layer Haar rotation."""
    gen = torch.Generator().manual_seed(901)
    L, M, d_out, d_in, r = 4, 2, 48, 36, 6

    # General (non-symmetric) 4-way tensor
    B_list = [[torch.randn((d_out, r), generator=gen, dtype=torch.float64) for _ in range(M)] for _ in range(L)]
    A_list = [[torch.randn((r, d_in), generator=gen, dtype=torch.float64) for _ in range(M)] for _ in range(L)]
    ft = GL.FactoredTensor4D(L, M, d_out, d_in, B_list, A_list)

    seed = 902
    precomp = GL.precompute_null3b_coords(ft, rotate_input=True, symmetric_out_in=False)
    fast_rot = GL.null3b_per_layer_haar_rotation(ft, seed=seed, rotate_input=True, symmetric_out_in=False, precomp=precomp)
    direct_rot = GL.null3b_per_layer_haar_rotation(ft, seed=seed, rotate_input=True, symmetric_out_in=False, precomp=None)

    # Independent direct reference using the exact same generator draws (without precompute_null3b_coords)
    gen_ref = torch.Generator(device="cpu").manual_seed(seed)
    for l in range(L):
        Q_orig_b, _ = torch.linalg.qr(torch.cat([ft.B[l][0], ft.B[l][1]], dim=1), mode="reduced")
        Z_b = torch.randn((d_out, Q_orig_b.shape[1]), generator=gen_ref, dtype=torch.float32)
        Q_f32, _ = torch.linalg.qr(Z_b, mode="reduced")
        Q_rand_b = Q_f32.to(torch.float64)
        Lw = torch.linalg.cholesky(Q_rand_b.T @ Q_rand_b)
        Q_rand_b = torch.linalg.solve_triangular(Lw, Q_rand_b.T, upper=False).T
        assert torch.allclose(Q_rand_b.T @ Q_rand_b, torch.eye(Q_rand_b.shape[1], dtype=torch.float64), atol=1e-14)

        Q_orig_a, _ = torch.linalg.qr(torch.cat([ft.A[l][0].T, ft.A[l][1].T], dim=1), mode="reduced")
        Z_a = torch.randn((d_in, Q_orig_a.shape[1]), generator=gen_ref, dtype=torch.float32)
        Qa_f32, _ = torch.linalg.qr(Z_a, mode="reduced")
        Q_rand_a = Qa_f32.to(torch.float64)
        Law = torch.linalg.cholesky(Q_rand_a.T @ Q_rand_a)
        Q_rand_a = torch.linalg.solve_triangular(Law, Q_rand_a.T, upper=False).T

        for m in range(M):
            ref_B = Q_rand_b @ (Q_orig_b.T @ ft.B[l][m])
            ref_A = (Q_rand_a @ (Q_orig_a.T @ ft.A[l][m].T)).T
            assert torch.allclose(fast_rot.B[l][m], ref_B, atol=1e-12, rtol=1e-12)
            assert torch.allclose(fast_rot.A[l][m], ref_A, atol=1e-12, rtol=1e-12)
            assert torch.allclose(fast_rot.B[l][m], direct_rot.B[l][m], atol=1e-12, rtol=1e-12)
            assert torch.allclose(fast_rot.A[l][m], direct_rot.A[l][m], atol=1e-12, rtol=1e-12)
            sv_orig = torch.linalg.svdvals(ft.B[l][m] @ ft.A[l][m])
            sv_fast = torch.linalg.svdvals(fast_rot.B[l][m] @ fast_rot.A[l][m])
            assert torch.allclose(sv_orig, sv_fast, atol=1e-11)
        assert torch.allclose(ft.B[l][0].T @ ft.B[l][1], fast_rot.B[l][0].T @ fast_rot.B[l][1], atol=1e-11)

    # Symmetric T2c-style tensor (B=X, A=X^T)
    X_list = [[torch.randn((d_out, r), generator=gen, dtype=torch.float64) for _ in range(M)] for _ in range(L)]
    ft_sym = GL.FactoredTensor4D(L, M, d_out, d_out, X_list, [[x.T for x in row] for row in X_list])
    pre_sym = GL.precompute_null3b_coords(ft_sym, rotate_input=True, symmetric_out_in=True)
    fast_sym = GL.null3b_per_layer_haar_rotation(ft_sym, seed=903, rotate_input=True, symmetric_out_in=True, precomp=pre_sym)
    direct_sym = GL.null3b_per_layer_haar_rotation(ft_sym, seed=903, rotate_input=True, symmetric_out_in=True, precomp=None)
    for l in range(L):
        for m in range(M):
            assert torch.allclose(fast_sym.B[l][m], direct_sym.B[l][m], atol=1e-12, rtol=1e-12)
            assert torch.allclose(fast_sym.A[l][m], fast_sym.B[l][m].T, atol=1e-12)
            sv_o = torch.linalg.svdvals(ft_sym.B[l][m] @ ft_sym.A[l][m])
            sv_f = torch.linalg.svdvals(fast_sym.B[l][m] @ fast_sym.A[l][m])
            assert torch.allclose(sv_o, sv_f, atol=1e-11)


def test_pooled_two_seed_basis_and_asymmetric_containment(tmp_path):
    """Verify pooled U_s01 basis orthogonality, asymmetric (k=4 vs k=8) angles, and train_fresh safetensors loading."""
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(1111)
    d_out, d_in, r = 128, 96, 8
    Q_excl = torch.linalg.qr(torch.randn((d_out, 6), generator=gen, dtype=torch.float64), mode="reduced").Q
    B0 = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    A0 = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
    B1 = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
    A1 = torch.randn((r, d_in), generator=gen, dtype=torch.float64)

    U0, s0, V0 = GL.factor_svd(B0, A0, scale=2.0)
    U1, s1, V1 = GL.factor_svd(B1, A1, scale=2.0)
    U0p, s0p, _ = GL.project_out_left(U0, s0, V0, Q_excl)
    U1p, s1p, _ = GL.project_out_left(U1, s1, V1, Q_excl)
    U_pool, s_pool = GL.pooled_two_seed_basis_module(U0p, s0p, U1p, s1p, k=12, Q_excl=Q_excl)
    assert U_pool.shape == (d_out, 12)
    assert torch.allclose(U_pool.T @ U_pool, torch.eye(12, dtype=torch.float64), atol=1e-12)
    assert float((Q_excl.T @ U_pool).abs().max().item()) < 1e-12

    # Asymmetric containment: 4-D subspace strictly inside columns 4..11 of U_pool has exact 0 angles vs U_pool[:, :12]
    # and exact 90 deg vs U_pool[:, :4]
    Q_bk = U_pool[:, 4:8]
    res_lock = GL.principal_angles_and_procrustes(Q_bk, U_pool[:, :4])
    assert res_lock["theta_min_deg"] > 89.9999
    res_in = GL.principal_angles_and_procrustes(Q_bk, U_pool[:, :12])
    assert res_in["k"] == 4 and res_in["kA"] == 4 and res_in["kB"] == 12
    assert res_in["theta_max_deg"] < 1e-6 and res_in["d_gr_norm"] < 1e-6
    res_tail = GL.principal_angles_and_procrustes(Q_bk, U_pool[:, 4:8])
    assert res_tail["theta_max_deg"] < 1e-6

    # Verify asymmetric Haar null runs cleanly for (4, 8) and (4, 16)
    h48 = GL.haar_grassmann_null(d_out, 4, 8, n_draws=30, seed=77)
    assert h48["kA"] == 4 and h48["kB"] == 8 and 0.5 < h48["d_gr_norm_mean"] < 1.0

    # Verify ModuleStream loads train_fresh safetensors keys bit-exact
    st_path = tmp_path / "lock_s01_s3_step10.safetensors"
    save_file(
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.train_fresh.weight": A0.to(torch.float32),
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.train_fresh.weight": B0.to(torch.float32),
        },
        str(st_path),
    )
    st = GL.ModuleStream(st_path, scale=2.0)
    assert (0, "gate_proj") in st.modules
    B_got, A_got = st.get_BA(0, "gate_proj")
    assert torch.allclose(B_got, B0.to(torch.float32).to(torch.float64), atol=0.0)
    assert torch.allclose(A_got, A0.to(torch.float32).to(torch.float64), atol=0.0)
    st.close()
