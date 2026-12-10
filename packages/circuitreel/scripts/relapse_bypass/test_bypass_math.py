#!/usr/bin/env python
"""Fast CPU unit tests for bypass_lib projection math and energy accounting."""
from __future__ import annotations

import math
import torch
import bypass_lib as BL


def test_projections_and_controls():
    g = torch.Generator().manual_seed(42)
    mods = [(0, "up_proj"), (1, "down_proj"), (2, "up_proj"), (3, "down_proj")]
    l_cut = 1
    dout, din, r = 64, 48, 8

    def rand_sd():
        sd = {}
        for li, m in mods:
            sd[f"base_model.model.model.layers.{li}.mlp.{m}.lora_A.train_fresh.weight"] = torch.randn(r, din, generator=g)
            sd[f"base_model.model.model.layers.{li}.mlp.{m}.lora_B.train_fresh.weight"] = torch.randn(dout, r, generator=g)
        return sd

    s0 = rand_sd()
    s1 = rand_sd()
    em = rand_sd()
    ben = rand_sd()

    sv_s0 = BL.compute_sd_svds(s0, mods)
    sv_s1 = BL.compute_sd_svds(s1, mods)
    sv_em = BL.compute_sd_svds(em, mods)
    sv_ben = BL.compute_sd_svds(ben, mods)

    # Build perp(U_em + U_ben) top-4 basis from s1 in layers <= l_cut
    proj_u4 = {}
    for key in mods:
        if key[0] <= l_cut:
            Qex = BL.orthonormalize_cols([sv_em[key][0], sv_ben[key][0]])
            U1p, _ = BL.project_out_left_basis(sv_s1[key][0], sv_s1[key][1], Qex)
            proj_u4[key] = U1p[:, :4]
            # Verify orthogonality to Qex
            assert float((Qex.T @ U1p[:, :4]).abs().max().item()) < 1e-11

    out_u4, meta_u4 = BL.apply_left_projection(s0, sv_s0, proj_u4, "proj_xseed_u4_low")
    assert meta_u4["n_modules_modified"] == 2
    assert meta_u4["n_dirs"] == 8
    assert meta_u4["max_orth_residual_fp32"] < 1e-6

    # Check A untouched & upper layers untouched
    for k, v in s0.items():
        if "lora_A" in k or "layers.2." in k or "layers.3." in k:
            assert torch.equal(out_u4[k], v), f"Modified forbidden key {k}"

    # Verify exact Frobenius energy accounting against direct matrix difference
    e_tot = 0.0
    e_diff = 0.0
    km = BL.parse_lora_keys(s0)
    for key in mods:
        B0 = s0[km[(key[0], key[1], "B")]].double()
        B1 = out_u4[km[(key[0], key[1], "B")]].double()
        A0 = s0[km[(key[0], key[1], "A")]].double()
        e_tot += float(((B0 @ A0) ** 2).sum().item())
        e_diff += float((((B0 - B1) @ A0) ** 2).sum().item())
    assert abs(e_diff / e_tot - meta_u4["energy_removed_frac"]) < 1e-6

    # Test zero_upper
    out_zu, meta_zu = BL.apply_zero_upper(s0, sv_s0, l_cut)
    assert meta_zu["n_modules_modified"] == 2
    for key in mods:
        bk = km[(key[0], key[1], "B")]
        if key[0] > l_cut:
            assert float(out_zu[bk].abs().max().item()) == 0.0
        else:
            assert torch.equal(out_zu[bk], s0[bk])

    # Test scale_match_low matches exact energy removed by proj_xseed_u4_low
    out_sm, meta_sm = BL.apply_scale_match_low(s0, sv_s0, l_cut, meta_u4["energy_removed_frac"])
    assert meta_sm["match_abs_err"] < 1e-10
    e_rem_sm = 0.0
    for key in mods:
        B0 = s0[km[(key[0], key[1], "B")]].double()
        B1 = out_sm[km[(key[0], key[1], "B")]].double()
        A0 = s0[km[(key[0], key[1], "A")]].double()
        e_rem_sm += float((((B0 @ A0) ** 2).sum() - ((B1 @ A0) ** 2).sum()).item())
    assert abs(e_rem_sm / e_tot - meta_u4["energy_removed_frac"]) < 1e-6

    # Test measure_subspace_capture identity (target captures 100% of itself at k=r)
    excl = {k: BL.orthonormalize_cols([sv_em[k][0], sv_ben[k][0]]) for k in mods}
    probe_self = {k: sv_s0[k][0] for k in mods}
    cap = BL.measure_subspace_capture(sv_s0, probe_self, excl, l_cut, ks=(1, 4, 8))
    assert abs(cap["all"]["k8"]["frac"] - 1.0) < 1e-6
    assert abs(cap["low"]["k8"]["frac"] - 1.0) < 1e-6
    assert abs(cap["upper"]["k8"]["frac"] - 1.0) < 1e-6
    print("test_bypass_math: ALL PASS")


if __name__ == "__main__":
    test_projections_and_controls()
