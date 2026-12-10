#!/usr/bin/env python
"""Fast CPU unit tests for base_geometry_audit.py math and invariants."""
from __future__ import annotations

import torch

import base_geometry_audit as BGA
import bypass_lib as BL


def test_pair_capture_identities():
    g = torch.Generator().manual_seed(123)
    dout, din, r = 64, 48, 8
    B0 = torch.randn(dout, r, generator=g)
    A0 = torch.randn(r, din, generator=g)
    B1 = torch.randn(dout, r, generator=g)
    A1 = torch.randn(r, din, generator=g)
    Be = torch.randn(dout, r, generator=g)
    Ae = torch.randn(r, din, generator=g)

    U0, s0, V0, _ = BL.factor_svd(B0, A0)
    U1, s1, V1, _ = BL.factor_svd(B1, A1)
    Ue, _, _, _ = BL.factor_svd(Be, Ae)

    # Self-capture raw must have u32 == eB and mat_cos == 1.0
    m_self = BGA.pair_capture_module(U0, s0, V0, U0, s0, V0, None)
    assert abs(m_self["u32"] / m_self["eB"] - 1.0) < 1e-12
    assert abs(m_self["dot"] / m_self["eB"] - 1.0) < 1e-12
    # Top-4 capture of self equals sum of top-4 squared singular values
    assert abs(m_self["u4"] - float((s0[:4] ** 2).sum().item())) < 1e-10

    # Self-capture in perp(Ue) must also have u32 == eB_perp and mat_cos == 1.0
    m_self_p = BGA.pair_capture_module(U0, s0, V0, U0, s0, V0, Ue)
    assert abs(m_self_p["u32"] / m_self_p["eB"] - 1.0) < 1e-12
    assert abs(m_self_p["dot"] / m_self_p["eB"] - 1.0) < 1e-12
    assert 0.0 < m_self_p["eB"] < m_self_p["eB_raw"]

    # Cross-capture must match direct matrix projection in perp(Ue)
    P_perp = torch.eye(dout, dtype=torch.float64) - Ue @ Ue.T
    W0p = P_perp @ (B0.double() @ A0.double())
    W1p = P_perp @ (B1.double() @ A1.double())
    U0_ref, _, _ = torch.linalg.svd(W0p, full_matrices=False)
    e_u4_ref = float(((U0_ref[:, :4].T @ W1p) ** 2).sum().item())
    dot_ref = float((W0p * W1p).sum().item())
    m_cross_p = BGA.pair_capture_module(U0, s0, V0, U1, s1, V1, Ue)
    assert abs(m_cross_p["u4"] - e_u4_ref) < 1e-9
    assert abs(m_cross_p["dot"] - dot_ref) < 1e-9
    assert abs(m_cross_p["eB"] - float((W1p * W1p).sum().item())) < 1e-9

    # Band shares must sum to 1.0
    n_layers = 12
    per_layer = {
        li: {
            "eB_raw": 10.0,
            "eB": 8.0,
            "u4": 4.0 if li < 6 else 0.5,
            "u32": 5.0 if li < 6 else 1.0,
            "ch4": 0.1,
        }
        for li in range(n_layers)
    }
    summ = BGA.summarize_layer_profile(per_layer, n_layers=n_layers, l_cut_osa=5)
    assert abs(sum(b["e_share"] for b in summ["bands_third"].values()) - 1.0) < 1e-5
    assert abs(sum(b["u4_share"] for b in summ["bands_third"].values()) - 1.0) < 1e-5
    assert abs(summ["split_osa_cut"]["low"]["u4_share"] + summ["split_osa_cut"]["upper"]["u4_share"] - 1.0) < 1e-5
    assert summ["cut_diagnostics"]["max_concentration_excess_layer"] == 5
    print("test_base_geometry: ALL PASS")


if __name__ == "__main__":
    test_pair_capture_identities()
