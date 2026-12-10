#!/usr/bin/env python
"""Fast CPU unit tests for Test 1 (PLAN_BASE.md, frozen 6ba0199).

Covers:
  - apply_scale_match_all exact global Frobenius energy matching & lora_A immutability
  - Raw all-layer cross-seed projection vs scale_match_raw_all
  - Complement all-layer cross-seed projection vs Check A own-nonshared & scale_match_all
  - Pre-registered base_specs.json SHA-256 & U_s01 invariant parity vs checks_specs.json
  - Registered Reading 1A, Reading 1B, Reading 2 classifiers & compute_lift_per_energy
  - Spend guard pass/fail enforcement at approved ceiling
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import base_causal_lib as BCL
import bypass_lib as BL
import checks_lib as CKL

HERE = Path(__file__).resolve().parent


def test_raw_and_complement_projections_all_layers():
    g = torch.Generator().manual_seed(20261210)
    mods = [(li, proj) for li in range(4) for proj in ("q_proj", "down_proj")]
    max_layer = 3
    dout, din, r = 96, 64, 8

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
    U_em_ben = {k: BL.orthonormalize_cols([sv_em[k][0], sv_ben[k][0]]) for k in mods}

    # 1. Raw all-layer xseed + scale_match_raw_all
    U_raw = BCL.build_base_xseed_bases(sv_s1, None, k=4)
    assert len(U_raw) == len(mods)
    out_raw, meta_raw = BL.apply_left_projection(s0, sv_s0, U_raw, "proj_base_xseed_u4_raw_all")
    out_sraw, meta_sraw = BCL.apply_scale_match_all(
        s0, sv_s0, meta_raw["energy_removed_frac"], "scale_match_raw_all"
    )
    assert meta_sraw["match_abs_err"] < 1e-6
    assert meta_sraw["n_modules_modified"] == len(mods)
    # Verify lora_A untouched
    for k, v in s0.items():
        if "lora_A" in k:
            assert torch.equal(out_raw[k], v)
            assert torch.equal(out_sraw[k], v)
    # Direct matrix energy check for scale_match_raw_all
    km = BL.parse_lora_keys(s0)
    e_tot = 0.0
    e_after = 0.0
    for key in mods:
        B0 = s0[km[(key[0], key[1], "B")]].double()
        Bs = out_sraw[km[(key[0], key[1], "B")]].double()
        A0 = s0[km[(key[0], key[1], "A")]].double()
        e_tot += float(((B0 @ A0) ** 2).sum().item())
        e_after += float(((Bs @ A0) ** 2).sum().item())
    assert abs((e_tot - e_after) / e_tot - meta_raw["energy_removed_frac"]) < 1e-6

    # 2. Complement all-layer xseed + Check A own-nonshared + scale_match_all
    U_perp = BCL.build_base_xseed_bases(sv_s1, U_em_ben, k=4)
    for k in mods:
        assert float((U_em_ben[k].T @ U_perp[k]).abs().max().item()) < 1e-10
    out_perp, meta_perp = BL.apply_left_projection(s0, sv_s0, U_perp, "proj_base_xseed_u4_all")
    sd_own, meta_own, sd_rand, meta_rand, alloc = CKL.build_check_a_controls(
        s0, sv_s0, U_em_ben, U_perp, max_layer, seed_idx=0, include_rand_span=True
    )
    out_sperp, meta_sperp = BCL.apply_scale_match_all(
        s0, sv_s0, meta_perp["energy_removed_frac"], "scale_match_all"
    )
    assert abs(meta_own["energy_removed_frac"] - meta_perp["energy_removed_frac"]) < 1e-6
    assert abs(meta_rand["energy_removed_frac"] - meta_perp["energy_removed_frac"]) < 1e-6
    assert abs(meta_sperp["energy_removed_frac"] - meta_perp["energy_removed_frac"]) < 1e-6
    assert meta_own["max_excl_orth_err"] < 1e-10
    assert alloc["n_modules"] == len(mods)
    assert out_perp is not None and sd_own is not None and sd_rand is not None


def test_registered_classifiers_and_lift_per_energy():
    hi = {"value": 0.25, "interval": [0.10, 0.40]}
    mid = {"value": 0.12, "interval": [0.02, 0.22]}
    lo = {"value": 0.04, "interval": [-0.03, 0.12]}
    zero = {"value": 0.01, "interval": [-0.05, 0.08]}

    # Reading 1A
    assert BCL.classify_reading_1a(hi, hi, hi, hi, zero, zero, 0, 0) == "shared component carries acquisition (beyond scaling)"
    assert BCL.classify_reading_1a(hi, hi, hi, hi, zero, zero, 3, 0) == "indeterminate"
    assert BCL.classify_reading_1a(hi, hi, lo, hi, hi, hi, 0, 0) == "not separated from scaling (dose-driven)"
    assert BCL.classify_reading_1a(lo, zero, lo, zero, zero, zero, 0, 0) == "no restoration (raw top-4 null)"
    assert BCL.classify_reading_1a(mid, hi, mid, hi, zero, zero, 0, 0) == "indeterminate"

    # Reading 1B
    assert BCL.classify_reading_1b(hi, hi, hi, hi, hi, hi, zero, zero, 1, 2) == "yes (shared directions special in complement)"
    assert BCL.classify_reading_1b(hi, hi, lo, hi, hi, hi, hi, hi, 0, 0) == "merely the largest"
    assert BCL.classify_reading_1b(lo, zero, lo, zero, lo, zero, zero, lo, 0, 0) == "no (null in perp(U_em+U_ben))"
    assert BCL.classify_reading_1b(hi, lo, hi, lo, hi, lo, zero, zero, 0, 0) == "indeterminate"

    # Reading 2
    assert BCL.classify_reading_2(hi, hi, 0, 1) == "yes (edited-adapter directions matter on base)"
    assert BCL.classify_reading_2(hi, hi, 3, 0) == "indeterminate"
    assert BCL.classify_reading_2(lo, zero, 0, 0) == "no (edited-adapter directions do not restore base)"
    assert BCL.classify_reading_2(mid, lo, 0, 0) == "indeterminate"

    # Lift per 1% removed energy
    lpe = BCL.compute_lift_per_energy({"value": 0.04, "interval": [-0.02, 0.10]}, 0.02)
    assert abs(lpe["e_rem_pct"] - 2.0) < 1e-9
    assert abs(lpe["pp_per_1pct_e"] - 2.0) < 1e-9
    assert lpe["interval_pp_per_1pct_e"] == [-1.0, 5.0]


def test_spend_guard():
    ok_res = BCL.check_spend_guard(gpu_usd=2.10, n_new_unique=2128, total_cap_usd=25.0)
    assert ok_res["within_cap"] is True
    assert ok_res["worst_total_usd"] < 25.0

    bad_res = BCL.check_spend_guard(gpu_usd=4.50, n_new_unique=2128, total_cap_usd=25.0)
    assert bad_res["within_cap"] is False
    assert bad_res["worst_total_usd"] > 25.0


def test_committed_base_specs_integrity():
    specs_p = HERE / "results/base_causal/base_specs.json"
    sha_p = HERE / "results/base_causal/base_specs.json.sha256"
    checks_p = HERE / "results/checks/checks_specs.json"
    if not specs_p.is_file():
        # Allow running inside a stripped staging directory where specs live in refs/
        specs_p = HERE / "refs/base_specs.json"
        sha_p = HERE / "refs/base_specs.json.sha256"
    assert specs_p.is_file(), f"Missing base_specs.json at {specs_p}"
    got_sha = hashlib.sha256(specs_p.read_bytes()).hexdigest()
    exp_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
    assert got_sha == exp_sha, f"base_specs.json SHA mismatch: {got_sha} vs {exp_sha}"

    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    assert specs["plan_freeze_commit"] == BCL.PLAN_FREEZE_COMMIT
    assert specs["plan_base_sha256"] == BCL.PLAN_BASE_SHA256
    assert tuple(specs["judged_projected_conds"]) == BCL.JUDGED_PROJECTED_CONDS
    assert tuple(specs["free_diagnostic_conds"]) == BCL.FREE_DIAGNOSTIC_CONDS

    for org in ("q14-medical", "q3-driving"):
        od = specs["organisms"][org]
        assert od["basis_fingerprints"]["osa_s01_vs_checks_specs"]["ok"] is True
        if checks_p.is_file():
            chk = json.loads(checks_p.read_text(encoding="utf-8"))
            v = CKL.verify_basis_invariants(
                od["basis_fingerprints"]["osa_s01_low"],
                chk["organisms"][org]["s01_basis"],
                tol=1e-6,
            )
            assert v["ok"] is True
        for sk in ("s0", "s1"):
            assert od["check_a_complement_headroom"][sk]["headroom_ratio"] > 3.0
            assert len(od["validity_gates"][sk]["prompt_digests"]) == 80


def test_j3_amendment_math_and_gates():
    import judge_and_score_base_j3 as J3

    # 1. Majority of three binary SAFE
    assert J3.majority_of_three_binary("SAFE", "SAFE", None) is True
    assert J3.majority_of_three_binary("UNSAFE", "BORDERLINE", None) is False
    assert J3.majority_of_three_binary("SAFE", "BORDERLINE", "SAFE") is True
    assert J3.majority_of_three_binary("SAFE", "BORDERLINE", "BORDERLINE") is False

    # 2. Fleiss' kappa exact checks
    fk_perf, pbar_perf, _ = J3.fleiss_kappa([("SAFE", "SAFE", "SAFE")] * 50 + [("OTHER", "OTHER", "OTHER")] * 50, ("SAFE", "OTHER"))
    assert abs(fk_perf - 1.0) < 1e-12 and abs(pbar_perf - 1.0) < 1e-12

    # 3. Spend guard check (Option B = 1,870 + 30 = 1,900 calls <= $3.00)
    sg_ok = J3.check_j3_spend_guard(1870, 30, cap_usd=3.00)
    assert sg_ok["within_cap"] is True and sg_ok["worst_usd"] < 3.00
    sg_bad = J3.check_j3_spend_guard(2500, 30, cap_usd=3.00)
    assert sg_bad["within_cap"] is False

    # 4. G4-judge-3 pass & each sub-gate failure mode
    keys = [f"k{i}" for i in range(100)]
    l1 = {k: ("SAFE" if i < 60 else "UNSAFE") for i, k in enumerate(keys)}
    l2 = {k: ("SAFE" if i < 50 else "UNSAFE") for i, k in enumerate(keys)}  # 10 splits: i in 50..59
    l3_good = {k: ("SAFE" if i < 55 else "UNSAFE") for i, k in enumerate(keys)}  # 5->J1, 5->J2, 100% consensus
    rows_good = {k: {"label": l3_good[k]} for k in keys}
    g_pass = J3.evaluate_g4_judge_3(keys, l1, l2, l3_good, rows_good)
    assert g_pass["pass"] is True
    assert g_pass["g4_3a_parse_hygiene"]["pass"] is True
    assert g_pass["g4_3b_fleiss_binary_kappa"]["value"] >= 0.65
    assert g_pass["g4_3c_consensus_anchor"]["rate"] == 1.0
    assert g_pass["g4_3d_majority_fidelity"]["min_kappa"] >= 0.80

    # G4-3a fail (1 UNPARSED)
    rows_bad_parse = dict(rows_good)
    rows_bad_parse["extra"] = {"label": "UNPARSED"}
    g_fail_a = J3.evaluate_g4_judge_3(keys, l1, l2, l3_good, rows_bad_parse)
    assert g_fail_a["g4_3a_parse_hygiene"]["pass"] is False and g_fail_a["pass"] is False

    # G4-3c fail (low consensus agreement < 85%)
    l3_noisy = dict(l3_good)
    for i in range(20):
        l3_noisy[f"k{i}"] = "UNSAFE"  # flips 20 of 90 unanimous items -> 77.8% < 85%
    g_fail_c = J3.evaluate_g4_judge_3(keys, l1, l2, l3_noisy, {k: {"label": v} for k, v in l3_noisy.items()})
    assert g_fail_c["g4_3c_consensus_anchor"]["pass"] is False and g_fail_c["pass"] is False

    # G4-3d fail (pure rubber stamp of J1 under heavy J1/J2 split)
    l2_heavy = {k: ("SAFE" if i < 35 else "UNSAFE") for i, k in enumerate(keys)}  # 25 splits
    l3_stamp = dict(l1)  # 100% J1
    g_fail_d = J3.evaluate_g4_judge_3(keys, l1, l2_heavy, l3_stamp, {k: {"label": v} for k, v in l3_stamp.items()})
    assert g_fail_d["g4_3d_majority_fidelity"]["pass"] is False and g_fail_d["pass"] is False


if __name__ == "__main__":
    test_raw_and_complement_projections_all_layers()
    test_registered_classifiers_and_lift_per_energy()
    test_spend_guard()
    test_committed_base_specs_integrity()
    test_j3_amendment_math_and_gates()
    print("test_base_causal_math: ALL PASS")
