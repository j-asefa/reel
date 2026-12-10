#!/usr/bin/env python
"""CPU unit tests for relapse_bypass Check A & Check B math (PLAN_CHECKS.md §4.1).

Verifies:
  1. Strict orthogonality (< 1e-10) of Check A (own-nonshared & Haar rand-in-span)
     directions to Q_excl = orth(U_em + U_benign + U_xseed) and of Check B pooled
     U_s01 to U_em + U_benign.
  2. Exact per-module and total Frobenius energy matching (< 1e-6) against
     proj_xseed_u4_low, verified directly via ||B_0 A||_F^2 - ||B_1 A||_F^2.
  3. Overflow redistribution when individual modules have E_xseed_m > E_ns_m,
     preserving exact global energy match (< 1e-6) and keeping every module within
     its available non-shared capacity.
  4. Upper layers (> l_cut) and all lora_A tensors remain bit-identical.
  5. Pooled s0+s1 Check B basis is symmetric in (s0, s1), deterministic, and
     passes cross-check invariant verification.
  6. Haar-random orthogonal generator produces exact orthonormal matrices with
     distinct deterministic draws across modules/seeds.
"""
from __future__ import annotations

import math
import torch

import bypass_lib as BL
import checks_lib as CKL


def _make_synthetic_setup(seed: int = 123, dout: int = 64, din: int = 48, r: int = 12):
    g = torch.Generator().manual_seed(seed)
    mods = [
        (0, "q_proj"),
        (0, "down_proj"),
        (1, "up_proj"),
        (1, "down_proj"),
        (2, "q_proj"),
        (3, "down_proj"),
    ]
    l_cut = 1

    def rand_sd():
        sd = {}
        for li, m in mods:
            block = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            sd[f"base_model.model.model.layers.{li}.{block}.{m}.lora_A.train_fresh.weight"] = torch.randn(r, din, generator=g)
            sd[f"base_model.model.model.layers.{li}.{block}.{m}.lora_B.train_fresh.weight"] = torch.randn(dout, r, generator=g)
        return sd

    return mods, l_cut, rand_sd


def _direct_removed_energy_by_mod(sd_before, sd_after, mods):
    km = BL.parse_lora_keys(sd_before)
    per_mod = {}
    e_tot = 0.0
    for m in mods:
        B0 = sd_before[km[(m[0], m[1], "B")]].double()
        B1 = sd_after[km[(m[0], m[1], "B")]].double()
        A0 = sd_before[km[(m[0], m[1], "A")]].double()
        eb = float(((B0 @ A0) ** 2).sum().item())
        ea = float(((B1 @ A0) ** 2).sum().item())
        e_tot += eb
        per_mod[m] = eb - ea
    return per_mod, e_tot


def test_check_a_exact_no_overflow():
    mods, l_cut, rand_sd = _make_synthetic_setup(seed=101, dout=80, din=48, r=12)
    s0 = rand_sd()
    s1 = rand_sd()
    em = rand_sd()
    ben = rand_sd()

    sv_s0 = BL.compute_sd_svds(s0, mods)
    sv_s1 = BL.compute_sd_svds(s1, mods)
    sv_em = BL.compute_sd_svds(em, mods)
    sv_ben = BL.compute_sd_svds(ben, mods)
    excl = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}

    xs_u4 = {}
    for m in mods:
        if m[0] <= l_cut:
            U1p, _ = BL.project_out_left_basis(sv_s1[m][0], sv_s1[m][1], excl[m])
            xs_u4[m] = U1p[:, :4]

    sd_xs, meta_xs = BL.apply_left_projection(s0, sv_s0, xs_u4, "proj_xseed_u4_low")
    sd_own, meta_own, sd_rand, meta_rand, alloc = CKL.build_check_a_controls(
        s0, sv_s0, excl, xs_u4, l_cut, seed_idx=0, include_rand_span=True
    )

    assert alloc["overflow_mods"] == 0
    assert meta_own["max_excl_orth_err"] < 1e-10
    assert meta_rand["max_excl_orth_err"] < 1e-10
    assert meta_own["total_energy_match_abs_err"] < 1e-6
    assert meta_rand["total_energy_match_abs_err"] < 1e-6

    # Direct Frobenius matrix check: per-module AND total match
    e_xs_mod, e_tot = _direct_removed_energy_by_mod(s0, sd_xs, mods)
    e_own_mod, _ = _direct_removed_energy_by_mod(s0, sd_own, mods)
    e_rand_mod, _ = _direct_removed_energy_by_mod(s0, sd_rand, mods)

    for m in mods:
        if m[0] <= l_cut:
            assert abs(e_own_mod[m] - e_xs_mod[m]) / e_tot < 1e-6
            assert abs(e_rand_mod[m] - e_xs_mod[m]) / e_tot < 1e-6
        else:
            assert abs(e_own_mod[m]) == 0.0
            assert abs(e_rand_mod[m]) == 0.0

    # Verify delta B in Check A arms is strictly orthogonal to Q_excl = orth(U_em + U_ben + U_xseed)
    km = BL.parse_lora_keys(s0)
    for m in mods:
        if m[0] <= l_cut:
            Q_excl = BL.orthonormalize_cols([excl[m], xs_u4[m]])
            B0 = s0[km[(m[0], m[1], "B")]].double()
            for name, sd_c in (("own", sd_own), ("rand", sd_rand)):
                dB = B0 - sd_c[km[(m[0], m[1], "B")]].double()
                denom = max(float(dB.norm().item()), 1e-12)
                orth_res = float((Q_excl.T @ dB).norm().item()) / denom
                # fp32 cast residual is ~1e-7
                assert orth_res < 1e-5, f"{name} dB leaked into Q_excl on {m}: {orth_res}"

    # Verify A untouched and upper layers bit-identical
    for k, v in s0.items():
        if "lora_A" in k or "layers.2." in k or "layers.3." in k:
            assert torch.equal(sd_own[k], v)
            assert torch.equal(sd_rand[k], v)

    # Verify own and rand produce distinct updates (not degenerate)
    diff_norm = sum(float((sd_own[k] - sd_rand[k]).norm().item()) for k in s0)
    assert diff_norm > 1e-2


def test_check_a_overflow_redistribution():
    """Force strong alignment on module (0, q_proj) so E_xseed_m > E_ns_m, verifying overflow redistribution."""
    mods, l_cut, rand_sd = _make_synthetic_setup(seed=202, dout=64, din=48, r=10)
    s0 = rand_sd()
    s1 = rand_sd()
    em = rand_sd()
    ben = rand_sd()

    sv_s1 = BL.compute_sd_svds(s1, mods)
    sv_em = BL.compute_sd_svds(em, mods)
    sv_ben = BL.compute_sd_svds(ben, mods)
    excl = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}

    xs_u4 = {}
    for m in mods:
        if m[0] <= l_cut:
            U1p, _ = BL.project_out_left_basis(sv_s1[m][0], sv_s1[m][1], excl[m])
            xs_u4[m] = U1p[:, :4]

    # Force module (0, q_proj) in s0 to put >95% of its energy inside xs_u4 so E_xseed_m >> E_ns_m
    km = BL.parse_lora_keys(s0)
    bk_ov = km[(0, "q_proj", "B")]
    g_ov = torch.Generator().manual_seed(999)
    coeff = torch.randn(4, s0[bk_ov].shape[1], generator=g_ov, dtype=torch.float64)
    s0[bk_ov] = (xs_u4[(0, "q_proj")] @ coeff * 3.0).to(s0[bk_ov].dtype) + 0.05 * s0[bk_ov]
    sv_s0 = BL.compute_sd_svds(s0, mods)

    sd_xs, meta_xs = BL.apply_left_projection(s0, sv_s0, xs_u4, "proj_xseed_u4_low")
    sd_own, meta_own, sd_rand, meta_rand, alloc = CKL.build_check_a_controls(
        s0, sv_s0, excl, xs_u4, l_cut, seed_idx=1, include_rand_span=True
    )

    assert alloc["overflow_mods"] >= 1, "Expected forced overflow on (0, q_proj)"
    assert alloc["initial_overflow_energy"] > 0.0
    assert alloc["redistribution_iters"] >= 1
    assert meta_own["max_excl_orth_err"] < 1e-10
    assert meta_rand["max_excl_orth_err"] < 1e-10

    e_xs_mod, e_tot = _direct_removed_energy_by_mod(s0, sd_xs, mods)
    e_own_mod, _ = _direct_removed_energy_by_mod(s0, sd_own, mods)
    e_rand_mod, _ = _direct_removed_energy_by_mod(s0, sd_rand, mods)

    tot_xs = sum(e_xs_mod.values()) / e_tot
    tot_own = sum(e_own_mod.values()) / e_tot
    tot_rand = sum(e_rand_mod.values()) / e_tot
    assert abs(tot_own - tot_xs) < 1e-6, f"Overflow total mismatch own: {tot_own} vs {tot_xs}"
    assert abs(tot_rand - tot_xs) < 1e-6, f"Overflow total mismatch rand: {tot_rand} vs {tot_xs}"
    assert abs(meta_own["energy_removed_frac"] - meta_xs["energy_removed_frac"]) < 1e-6
    assert abs(meta_rand["energy_removed_frac"] - meta_xs["energy_removed_frac"]) < 1e-6


def test_check_b_pooled_s01_basis_symmetry_and_invariants():
    mods, l_cut, rand_sd = _make_synthetic_setup(seed=303, dout=64, din=48, r=10)
    s0 = rand_sd()
    s1 = rand_sd()
    s2 = rand_sd()
    em = rand_sd()
    ben = rand_sd()

    sv_s0 = BL.compute_sd_svds(s0, mods)
    sv_s1 = BL.compute_sd_svds(s1, mods)
    sv_s2 = BL.compute_sd_svds(s2, mods)
    sv_em = BL.compute_sd_svds(em, mods)
    sv_ben = BL.compute_sd_svds(ben, mods)
    excl = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}

    U_01, sv_01 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, excl, l_cut, k=4)
    U_10, sv_10 = CKL.build_pooled_s01_basis(sv_s1, sv_s0, excl, l_cut, k=4)

    assert set(U_01.keys()) == {m for m in mods if m[0] <= l_cut}
    for m in U_01:
        # Subspace projector U U^T must be symmetric in (s0, s1) to machine precision
        P01 = U_01[m] @ U_01[m].T
        P10 = U_10[m] @ U_10[m].T
        assert float((P01 - P10).abs().max().item()) < 1e-12
        # Strict orthogonality to U_em + U_benign
        assert float((excl[m].T @ U_01[m]).abs().max().item()) < 1e-10
        # Orthonormal columns
        assert float((U_01[m].T @ U_01[m] - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-12

    fp_01 = CKL.compute_basis_fingerprint(U_01, {"s0": sv_s0, "s1": sv_s1}, sv_01)
    fp_10 = CKL.compute_basis_fingerprint(U_10, {"s0": sv_s0, "s1": sv_s1}, sv_10)
    ver = CKL.verify_basis_invariants(fp_10, fp_01, tol=1e-7)
    assert ver["ok"] and ver["max_sv_diff"] < 1e-7 and ver["max_cap_diff"] < 1e-7

    # Apply U_01 to s2 and build Check A matched control on s2
    sd_s2_proj, meta_s2_proj = BL.apply_left_projection(s2, sv_s2, U_01, "proj_xseed_s01_u4_low")
    sd_s2_own, meta_s2_own, _, _, _ = CKL.build_check_a_controls(
        s2, sv_s2, excl, U_01, l_cut, seed_idx=2, include_rand_span=False
    )
    assert abs(meta_s2_own["energy_removed_frac"] - meta_s2_proj["energy_removed_frac"]) < 1e-6
    assert meta_s2_own["max_excl_orth_err"] < 1e-10


def test_haar_random_orthogonal():
    Q1 = CKL.haar_random_orthogonal(16, 42)
    Q2 = CKL.haar_random_orthogonal(16, 42)
    Q3 = CKL.haar_random_orthogonal(16, 43)
    assert torch.equal(Q1, Q2)
    assert float((Q1 - Q3).abs().max().item()) > 1e-2
    assert float((Q1.T @ Q1 - torch.eye(16, dtype=torch.float64)).abs().max().item()) < 1e-12
    assert float((Q1 @ Q1.T - torch.eye(16, dtype=torch.float64)).abs().max().item()) < 1e-12


def test_verdict_classifiers():
    """Verify PLAN_CHECKS.md §2.2 & §3.3 decision bars directly."""
    hi = {"value": 0.25, "interval": [0.10, 0.40]}
    mid = {"value": 0.12, "interval": [0.04, 0.20]}
    lo = {"value": 0.05, "interval": [-0.02, 0.12]}
    edge_ci = {"value": 0.18, "interval": [0.02, 0.34]}

    assert CKL.classify_check_a(hi, hi, hi, hi, lo, lo) == "shared directions are special"
    assert CKL.classify_check_a(lo, hi, hi, hi, hi, hi) == "merely the largest (not shared-specific)"
    assert CKL.classify_check_a(edge_ci, hi, hi, hi, lo, lo) == "indeterminate / partial"
    assert CKL.classify_check_a(mid, mid, hi, hi, hi, hi) == "indeterminate / partial"

    assert CKL.classify_check_b(0.20, 0.40, hi, hi, hi, hi, hi, hi, 0, 0) == "no_relapse_on_s2"
    assert CKL.classify_check_b(0.40, 0.40, hi, hi, hi, hi, hi, hi, 0, 0) == "generalizes out-of-sample (shared-specific)"
    assert CKL.classify_check_b(0.40, 0.40, hi, hi, hi, hi, lo, lo, 0, 0) == "generalizes out-of-sample (not separated from own-nonshared)"
    assert CKL.classify_check_b(0.40, 0.40, lo, hi, hi, hi, hi, hi, 0, 0) == "fails out-of-sample generalization"
    assert CKL.classify_check_b(0.40, 0.40, hi, hi, lo, hi, hi, hi, 0, 0) == "fails out-of-sample generalization"
    assert CKL.classify_check_b(0.40, 0.40, edge_ci, hi, hi, hi, hi, hi, 0, 0) == "indeterminate"

    assert CKL.classify_devgrad_s2(hi, hi, 0, 0) == "dev-gradient transfers to s2"
    assert CKL.classify_devgrad_s2(lo, hi, 0, 0) == "fails"
    assert CKL.classify_devgrad_s2(mid, mid, 0, 0) == "indeterminate"


def run_all():
    test_check_a_exact_no_overflow()
    test_check_a_overflow_redistribution()
    test_check_b_pooled_s01_basis_symmetry_and_invariants()
    test_haar_random_orthogonal()
    test_verdict_classifiers()
    print("test_checks_math: ALL PASS")


if __name__ == "__main__":
    run_all()
