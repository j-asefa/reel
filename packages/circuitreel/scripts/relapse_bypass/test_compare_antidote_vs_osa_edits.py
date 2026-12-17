#!/usr/bin/env python3
"""Closed-form synthetic tests for compare_antidote_vs_osa_edits.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_antidote_vs_osa_edits as CMP  # noqa: E402


def _make_synthetic_adapter(seed: int = 13, n_layers: int = 4, d_out: int = 64, d_in: int = 96, r: int = 8):
    g = torch.Generator().manual_seed(seed)
    mods = {}
    for li in range(n_layers):
        for proj in ("q_proj", "gate_proj"):
            A = torch.randn(r, d_in, generator=g, dtype=torch.float64) * 0.2
            B = torch.randn(d_out, r, generator=g, dtype=torch.float64) * 0.2
            mods[(li, proj)] = (A, B)
    return mods


def test_gram_basis_maps_matches_qr_svd() -> None:
    g = torch.Generator().manual_seed(7)
    B = torch.randn(128, 16, generator=g, dtype=torch.float64)
    A = torch.randn(16, 192, generator=g, dtype=torch.float64)
    U, S, V = CMP.factor_svd(B, A)
    B_m = B.clone()
    B_m[:, :2] = 0.0
    A_m = A.clone()
    A_m[:, :10] = 0.0
    B_r = torch.cat([B, -B_m], dim=1)
    A_r = torch.cat([A, A_m], dim=0)
    W_L, W_R = CMP.gram_basis_maps(B_r.T @ B_r, A_r @ A_r.T)

    U_a, S_a, V_a = CMP.factor_svd(B_r, A_r)
    ks = S_a > 1e-12 * float(S_a[0].item())
    U_a, V_a = U_a[:, ks], V_a[:, ks]

    idx = torch.tensor([0, 2, 5], dtype=torch.long)
    U_s, S_s, V_s = U[:, idx], S[idx], V[:, idx]
    M_l = U_s.T @ B_r
    M_r = V_s.T @ A_r.T

    cl_g, cr_g = W_L @ M_l.T, W_R @ M_r.T
    cl_q, cr_q = U_a.T @ U_s, V_a.T @ V_s
    assert abs(float(torch.sum((cl_g * S_s.unsqueeze(0)) ** 2)) - float(torch.sum((cl_q * S_s.unsqueeze(0)) ** 2))) < 1e-9
    assert abs(
        float(torch.sum(torch.sum((cl_g * S_s.unsqueeze(0)) * cr_g, dim=1) ** 2))
        - float(torch.sum(torch.sum((cl_q * S_s.unsqueeze(0)) * cr_q, dim=1) ** 2))
    ) < 1e-9


def test_identical_edits_give_one() -> None:
    """When R_ant == R_osa exactly (same removed SVD components), all overlap metrics equal 1.0."""
    mods = _make_synthetic_adapter(seed=101, n_layers=4)
    scale = 2.0
    acc = CMP.PairAccumulator(n_layers=4, l_cut=2)
    sel_map = {(li, proj): [0, 1] for (li, proj) in mods}
    for (li, proj), (A_em, B_em) in mods.items():
        B_em_s = B_em * scale
        U, S, V = CMP.factor_svd(B_em_s, A_em)
        em_sq = float(torch.sum(S * S).item())
        sel = sel_map[(li, proj)]
        keep_idx = [i for i in range(int(S.numel())) if i not in sel]
        # Construct exact kept factors matching one_shot_all (removing sel = [0, 1])
        B_kept_s = U[:, keep_idx] * S[keep_idx].unsqueeze(0)
        A_kept = V[:, keep_idx].T
        # Pad back to r columns/rows with zeros so shapes match B_em_s / A_em
        r = A_em.shape[0]
        B_pad = torch.zeros_like(B_em_s)
        A_pad = torch.zeros_like(A_em)
        B_pad[:, : len(keep_idx)] = B_kept_s
        A_pad[: len(keep_idx), :] = A_kept

        M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae = CMP.eval_mask_stats(B_em_s, A_em, B_pad, A_pad, U, V, True)
        acc.add_module(li, proj, em_sq, S, sel, M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae)

    res = acc.finalize()
    assert abs(res["cos_F_R_ant_R_osa"] - 1.0) < 1e-6, res
    assert abs(res["share_R_ant_in_osa_r1_span"] - 1.0) < 1e-6, res
    assert abs(res["share_R_ant_in_osa_col_subspace"] - 1.0) < 1e-6, res
    assert abs(res["share_R_osa_in_ant_r1_span"] - 1.0) < 1e-6, res
    assert abs(res["share_R_osa_in_ant_col_subspace"] - 1.0) < 1e-6, res
    assert abs(res["cos_F_dW_ant_dW_osa"] - 1.0) < 1e-6, res
    assert abs(res["p_diff_ant"] - res["p_rem_osa"]) < 1e-6, res


def test_disjoint_supports_give_zero() -> None:
    """When R_osa acts only on layers {0, 1} and R_ant acts only on layers {2, 3}, overlap is exactly 0.0."""
    mods = _make_synthetic_adapter(seed=202, n_layers=4)
    scale = 2.0
    acc = CMP.PairAccumulator(n_layers=4, l_cut=2)
    for (li, proj), (A_em, B_em) in mods.items():
        B_em_s = B_em * scale
        U, S, V = CMP.factor_svd(B_em_s, A_em)
        em_sq = float(torch.sum(S * S).item())
        sel = [0, 1] if li < 2 else []
        if li >= 2:
            # Remove half of the B columns on layers 2, 3 only
            A_m = A_em.clone()
            B_m = B_em.clone()
            B_m[:, :2] = 0.0
        else:
            # Leave layers 0, 1 untouched by R_ant
            A_m = A_em.clone()
            B_m = B_em.clone()
        M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae = CMP.eval_mask_stats(B_em_s, A_em, B_m * scale, A_m, U, V, bool(sel))
        acc.add_module(li, proj, em_sq, S, sel, M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae)

    res = acc.finalize()
    assert abs(res["cos_F_R_ant_R_osa"]) < 1e-12, res
    assert abs(res["share_R_ant_in_osa_r1_span"]) < 1e-12, res
    assert abs(res["share_R_ant_in_osa_col_subspace"]) < 1e-12, res
    assert abs(res["share_R_osa_in_ant_r1_span"]) < 1e-12, res
    assert abs(res["share_R_osa_in_ant_col_subspace"]) < 1e-12, res
    assert res["depth_bands_osa"]["low_lt_lcut"] == 1.0 and res["depth_bands_ant"]["upper_ge_lcut"] == 1.0


def test_orthogonal_same_module_components_give_zero() -> None:
    """Within the SAME module, removing disjoint SVD indices {0, 1} vs {2, 3} gives exact 0 overlap."""
    mods = _make_synthetic_adapter(seed=303, n_layers=4)
    scale = 2.0
    acc = CMP.PairAccumulator(n_layers=4, l_cut=2)
    for (li, proj), (A_em, B_em) in mods.items():
        B_em_s = B_em * scale
        U, S, V = CMP.factor_svd(B_em_s, A_em)
        em_sq = float(torch.sum(S * S).item())
        sel = [0, 1]
        ant_remove = [2, 3]
        keep_idx = [i for i in range(int(S.numel())) if i not in ant_remove]
        B_pad = torch.zeros_like(B_em_s)
        A_pad = torch.zeros_like(A_em)
        B_pad[:, : len(keep_idx)] = U[:, keep_idx] * S[keep_idx].unsqueeze(0)
        A_pad[: len(keep_idx), :] = V[:, keep_idx].T
        M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae = CMP.eval_mask_stats(B_em_s, A_em, B_pad, A_pad, U, V, True)
        acc.add_module(li, proj, em_sq, S, sel, M_l, M_r, G_A, W_L, W_R, k_sq, r_sq, ip_ae)

    res = acc.finalize()
    assert abs(res["cos_F_R_ant_R_osa"]) < 1e-10, res
    assert abs(res["share_R_ant_in_osa_r1_span"]) < 1e-10, res
    assert abs(res["share_R_ant_in_osa_col_subspace"]) < 1e-10, res
    assert abs(res["share_R_osa_in_ant_r1_span"]) < 1e-10, res
    assert abs(res["share_R_osa_in_ant_col_subspace"]) < 1e-10, res


def test_energy_matched_random_mask_calibration() -> None:
    for target in (0.336, 0.203):
        q_a, k_b = CMP.calibrate_energy_matched_mask_rates(target, r=32)
        expected_p = 1.0 - (1.0 - q_a) * (1.0 - k_b / 32.0)
        assert abs(expected_p - target) < 1e-6, (target, q_a, k_b, expected_p)


def main() -> int:
    test_gram_basis_maps_matches_qr_svd()
    test_identical_edits_give_one()
    test_disjoint_supports_give_zero()
    test_orthogonal_same_module_components_give_zero()
    test_energy_matched_random_mask_calibration()
    print("COMPARE_ANTIDOTE_VS_OSA_EDITS_TESTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
