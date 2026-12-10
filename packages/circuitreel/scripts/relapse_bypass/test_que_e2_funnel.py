#!/usr/bin/env python3
"""Local & on-node CPU unit tests for que_e2_funnel exact float64 SVD & projection math."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Allow running locally where bypass_lib lives in sibling relapse_bypass_stage1
SIB = HERE.parent / "relapse_bypass_stage1"
if SIB.exists() and str(SIB) not in sys.path:
    sys.path.insert(0, str(SIB))

import bypass_lib as BL  # noqa: E402


def delta_factor_svd_ref(B1, A1, B0, A0):
    B_cat = torch.cat([B1.to(torch.float64), -B0.to(torch.float64)], dim=1)
    A_cat = torch.cat([A1.to(torch.float64), A0.to(torch.float64)], dim=0)
    U, s, V, _ = BL.factor_svd(B_cat, A_cat)
    if s.numel() > 0:
        keep = s > (1e-10 * max(float(s[0].item()), 1.0))
        U, s, V = U[:, keep], s[keep], V[:, keep]
    return U, s, V


def test_delta_factor_svd_exact():
    g = torch.Generator().manual_seed(42)
    B1 = torch.randn(64, 8, generator=g, dtype=torch.float32)
    A1 = torch.randn(8, 48, generator=g, dtype=torch.float32)
    B0 = torch.randn(64, 8, generator=g, dtype=torch.float32)
    A0 = torch.randn(8, 48, generator=g, dtype=torch.float32)

    U, s, V = delta_factor_svd_ref(B1, A1, B0, A0)
    W_diff = B1.double() @ A1.double() - B0.double() @ A0.double()
    W_rec = (U * s.unsqueeze(0)) @ V.T
    err = float((W_diff - W_rec).norm().item()) / float(W_diff.norm().item())
    assert err < 1e-12, f"reconstruction err {err}"
    assert float((U.T @ U - torch.eye(U.shape[1], dtype=torch.float64)).abs().max()) < 1e-12
    assert float((V.T @ V - torch.eye(V.shape[1], dtype=torch.float64)).abs().max()) < 1e-12

    # Identical matrices should yield empty (zero) residual
    U0, s0, V0 = delta_factor_svd_ref(B1, A1, B1, A1)
    assert s0.numel() == 0, f"expected empty diff for identical factors, got {s0.shape}"


def test_capture_and_orthogonality():
    g = torch.Generator().manual_seed(7)
    d_out, d_in, r = 96, 64, 8
    B = torch.randn(d_out, r, generator=g, dtype=torch.float32)
    A = torch.randn(r, d_in, generator=g, dtype=torch.float32)
    U, s, V, Ra = BL.factor_svd(B, A)
    Q_ex = torch.linalg.qr(torch.randn(d_out, 6, generator=g, dtype=torch.float64), mode="reduced")[0]
    Up, sp = BL.project_out_left_basis(U, s, Q_ex)
    assert float((Q_ex.T @ Up).abs().max()) < 1e-12
    # Energy of (I - Q_ex Q_ex^T) B A must equal sum(sp^2)
    W_perp = (torch.eye(d_out, dtype=torch.float64) - Q_ex @ Q_ex.T) @ (B.double() @ A.double())
    e_true = float((W_perp * W_perp).sum().item())
    e_got = float((sp * sp).sum().item())
    assert abs(e_true - e_got) / max(e_true, 1e-12) < 1e-12


if __name__ == "__main__":
    test_delta_factor_svd_exact()
    test_capture_and_orthogonality()
    print("test_que_e2_funnel: ALL PASS")
