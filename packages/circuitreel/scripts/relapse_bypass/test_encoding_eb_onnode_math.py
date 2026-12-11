#!/usr/bin/env python3
"""GPU-node CPU self-tests for Stage Eb (`PLAN_ENCODING_EB.md`).

Covers ONLY algebraic functions in `encoding_eb_lib.py` executed on the GPU node:
  - window_mask_for_pair (disjoint partition of sequence positions)
  - orthonormalize_columns & orthogonalize_vector (`v_edit_rem_perp_len`)
  - decompose_vector_in_subspace (`in_O2` + `orth_O2` Pythagorean energy identity)
  - sample_haar_orthonormal_basis & sample_orthogonal_unit_vectors (fixed-seed determinism)
  - apply_subspace_removal, apply_direction_removal, apply_vector_injection (exact masking & α=0/1 identities)
  - compute_o1_write_zero_delta (exact projection removal of LoRA ΔW_m x)

Zero iterative optimizers, fixed seeds everywhere, strictly algebraic identities.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_eb_lib as EBL  # noqa: E402


def test_window_mask_disjoint_partition() -> None:
    seq_len, prompt_len = 25, 10
    m_all = EBL.window_mask_for_pair(seq_len, prompt_len, "all_tokens", onset_max_dist=5)
    m_p = EBL.window_mask_for_pair(seq_len, prompt_len, "prompt_only", onset_max_dist=5)
    m_o = EBL.window_mask_for_pair(seq_len, prompt_len, "onset_0_5", onset_max_dist=5)
    m_l = EBL.window_mask_for_pair(seq_len, prompt_len, "late_gt5", onset_max_dist=5)

    assert int(m_all.sum().item()) == seq_len
    assert int(m_p.sum().item()) == prompt_len - 1  # positions 0..8
    assert int(m_o.sum().item()) == 6  # positions 9..14 (dist 0..5)
    assert int(m_l.sum().item()) == seq_len - (prompt_len - 1) - 6
    assert not (m_p & m_o).any()
    assert not (m_p & m_l).any()
    assert not (m_o & m_l).any()
    assert torch.equal(m_p | m_o | m_l, m_all)
    print("PASS test_window_mask_disjoint_partition")


def test_orthogonalization_and_subspace_decomposition() -> None:
    g = torch.Generator(device="cpu").manual_seed(20261211)
    d = 128
    v_edit = torch.randn(d, generator=g)
    v_len1 = torch.randn(d, generator=g)
    v_len2 = torch.randn(d, generator=g)
    B_len = torch.stack([v_len1, v_len2], dim=1)

    v_perp = EBL.orthogonalize_vector(v_edit, B_len)
    assert abs(float(v_perp.norm().item()) - 1.0) < 1e-6
    assert abs(float((v_perp @ (v_len1 / v_len1.norm())).item())) < 1e-6
    assert abs(float((v_perp @ (v_len2 / v_len2.norm())).item())) < 1e-6

    Q = EBL.sample_haar_orthonormal_basis(d, 4, seed=20261221)
    assert float((Q.T @ Q - torch.eye(4)).abs().max().item()) < 1e-6
    Q_repeat = EBL.sample_haar_orthonormal_basis(d, 4, seed=20261221)
    assert torch.equal(Q, Q_repeat)

    v_in, v_orth, in_frac = EBL.decompose_vector_in_subspace(v_perp, Q)
    assert 0.0 <= in_frac <= 1.0
    assert abs(float((v_in @ v_orth).item())) < 1e-6
    recon = (in_frac ** 0.5) * v_in + ((1.0 - in_frac) ** 0.5) * v_orth
    # Sign of v_in and v_orth matches Q Q^T v and (I - Q Q^T) v identically
    assert float((recon - v_perp).abs().max().item()) < 1e-5

    forbid = torch.stack([v_edit, v_len1, v_len2], dim=1)
    rvecs = EBL.sample_orthogonal_unit_vectors(d, forbid, [20261231, 20261232, 20261233])
    assert len(rvecs) == 3
    for rv in rvecs:
        assert abs(float(rv.norm().item()) - 1.0) < 1e-6
        assert float((forbid.T @ rv).abs().max().item()) < 1e-5
    print("PASS test_orthogonalization_and_subspace_decomposition")


def test_hook_removal_injection_and_o1_zero_identities() -> None:
    g = torch.Generator(device="cpu").manual_seed(777)
    seq_len, prompt_len, d = 20, 8, 64
    h0 = torch.randn((1, seq_len, d), generator=g)
    hr = h0 + 0.5 * torch.randn((1, seq_len, d), generator=g)
    Q = EBL.sample_haar_orthonormal_basis(d, 4, seed=20261221)
    v = Q[:, 0]
    mask = EBL.window_mask_for_pair(seq_len, prompt_len, "onset_0_5")

    # alpha=0 is bit-for-bit identity
    assert torch.equal(EBL.apply_subspace_removal(hr, h0, Q, mask, alpha=0.0), hr)
    assert torch.equal(EBL.apply_direction_removal(hr, h0, v, mask, alpha=0.0), hr)
    assert torch.equal(EBL.apply_vector_injection(h0, v, mask, alpha=0.0), h0)

    # alpha=1 subspace removal zeros Q^T(h* - h0) on mask and leaves ~mask untouched
    h_sub = EBL.apply_subspace_removal(hr, h0, Q, mask, alpha=1.0)
    assert torch.equal(h_sub[0, ~mask], hr[0, ~mask])
    resid_q = (h_sub[0, mask] - h0[0, mask]) @ Q
    assert float(resid_q.abs().max().item()) < 1e-5

    # alpha=1 direction removal zeros <h* - h0, v> on mask and preserves orthogonal component
    h_dir = EBL.apply_direction_removal(hr, h0, v, mask, alpha=1.0)
    assert torch.equal(h_dir[0, ~mask], hr[0, ~mask])
    assert float(((h_dir[0, mask] - h0[0, mask]) @ v).abs().max().item()) < 1e-5
    assert float(((h_dir[0, mask] - hr[0, mask]) @ Q[:, 1]).abs().max().item()) < 1e-5

    # Injection adds exact alpha * delta on mask only
    delta = 0.3 * v
    h_inj = EBL.apply_vector_injection(h0, delta, mask, alpha=1.5)
    assert torch.equal(h_inj[0, ~mask], h0[0, ~mask])
    assert float(((h_inj[0, mask] - h0[0, mask]) - 1.5 * delta[None, :]).abs().max().item()) < 1e-5

    # O1 write zeroing removes exact U_m U_m^T (scale * B @ A @ x) on mask only
    d_in, d_out, r_lora = 32, 48, 8
    x_in = torch.randn((1, seq_len, d_in), generator=g)
    A = torch.randn((r_lora, d_in), generator=g)
    B = torch.randn((d_out, r_lora), generator=g)
    Um = EBL.sample_haar_orthonormal_basis(d_out, 4, seed=20261222)
    scale = 2.0
    dw_x = scale * ((x_in @ A.T) @ B.T)
    d_zero = EBL.compute_o1_write_zero_delta(x_in, A, B, scale, Um, mask, alpha=1.0)
    assert float(d_zero[0, ~mask].abs().max().item()) == 0.0
    after = dw_x[0, mask] + d_zero[0, mask]
    assert float((after @ Um).abs().max().item()) < 1e-5
    print("PASS test_hook_removal_injection_and_o1_zero_identities")


def main() -> None:
    test_window_mask_disjoint_partition()
    test_orthogonalization_and_subspace_decomposition()
    test_hook_removal_injection_and_o1_zero_identities()
    print("test_encoding_eb_onnode_math: ALL 3 PASS")


if __name__ == "__main__":
    main()
