#!/usr/bin/env python
"""CPU math unit tests for PLAN_BACKUP.md Core + D (backup_lib.py)."""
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


def _make_toy_sd(seed: int, n_layers: int = 4, d_out: int = 48, d_in: int = 40, r: int = 8):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd = {}
    mods = []
    for li in range(n_layers):
        for proj in ("q_proj", "down_proj"):
            mods.append((li, proj))
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.train_fresh.weight"] = torch.randn(
                (r, d_in), generator=g, dtype=torch.float32
            )
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_B.train_fresh.weight"] = torch.randn(
                (d_out, r), generator=g, dtype=torch.float32
            )
    return sd, mods


def test_keep_only_pythagorean_complement_and_energy_match():
    sd0, mods = _make_toy_sd(101)
    sd1, _ = _make_toy_sd(202)
    sd_em, _ = _make_toy_sd(303)
    l_cut = 1
    sv0 = BL.compute_sd_svds(sd0, mods)
    sv1 = BL.compute_sd_svds(sd1, mods)
    sv_em = BL.compute_sd_svds(sd_em, mods)
    U_ex = {m: sv_em[m][0][:, :4] for m in mods}

    # Other-seed top-4 basis in perp(U_ex) on L <= l_cut
    U_other4 = {}
    U_other1 = {}
    for m in mods:
        if m[0] <= l_cut:
            Up, _ = BL.project_out_left_basis(sv1[m][0], sv1[m][1], U_ex[m])
            U_other4[m] = Up[:, :4]
            U_other1[m] = Up[:, :1]

    # 1. Exact Pythagorean complement: dW_keep + dW_del == dW_full on L <= l_cut, e_kept == e_rem
    sd_del, m_del = BL.apply_left_projection(sd0, sv0, U_other4, "proj_xseed_u4_low")
    sd_keep, m_keep = BKL.apply_keep_left_projection(sd0, sv0, U_other4, l_cut, "keep_xseed_u4_low")
    assert abs(m_keep["energy_kept_frac"] - m_del["energy_removed_frac"]) < 1e-6, (m_keep, m_del)
    km = BL.parse_lora_keys(sd0)
    for li, proj in mods:
        bk = km[(li, proj, "B")]
        if li <= l_cut:
            diff = (sd_keep[bk].double() + sd_del[bk].double() - sd0[bk].double()).abs().max().item()
            assert diff < 1e-5, f"Complement mismatch on {(li, proj)}: {diff}"
        else:
            assert float(sd_keep[bk].abs().max().item()) == 0.0

    # 2. K = 1 keep-only strictly <= K = 4 energy
    sd_k1, m_k1 = BKL.apply_keep_left_projection(sd0, sv0, U_other1, l_cut, "keep_xseed_u1_low")
    assert 0.0 < m_k1["energy_kept_frac"] <= m_keep["energy_kept_frac"] + 1e-7
    assert m_k1["max_upper_norm"] == 0.0

    # 3. Mirror-image energy-matched keep-only non-shared control (exact Check A target allocation)
    e_tgt_by_mod = CKL.compute_xseed_module_energies(sv0, U_other4, l_cut)
    ns_svds, q_excl, e_ns_by_mod = CKL.compute_nonshared_residuals(sv0, U_ex, U_other4, l_cut)
    mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_tgt_by_mod, e_ns_by_mod)
    mod_bases = {m: ns_svds[m][0] for m in ns_svds}
    sd_ctrl, m_ctrl = BKL.apply_keep_matched_basis_projection(
        sd0, sv0, mod_bases, mod_targets, q_excl, l_cut, "keep_own_nonshared_match_low"
    )
    assert abs(m_ctrl["energy_kept_frac"] - m_keep["energy_kept_frac"]) < 1e-6, (m_ctrl, m_keep)
    assert m_ctrl["max_excl_leak_fp32"] < 1e-5
    assert m_ctrl["max_span_leak_fp32"] < 1e-5
    for li, proj in mods:
        bk = km[(li, proj, "B")]
        if li > l_cut:
            assert float(sd_ctrl[bk].abs().max().item()) == 0.0
    print("  keep_only complement & energy-matched control: PASS")


def test_nested_k_curve_breakdown_v_space_and_grad_slices():
    sd0, mods = _make_toy_sd(11, n_layers=4, d_out=64, d_in=56, r=10)
    sd1, _ = _make_toy_sd(22, n_layers=4, d_out=64, d_in=56, r=10)
    sd3, _ = _make_toy_sd(33, n_layers=4, d_out=64, d_in=56, r=10)
    sd4, _ = _make_toy_sd(44, n_layers=4, d_out=64, d_in=56, r=10)
    l_cut = 1
    sv0 = BL.compute_sd_svds(sd0, mods)
    sv1 = BL.compute_sd_svds(sd1, mods)
    sv3 = BL.compute_sd_svds(sd3, mods)
    sv4 = BL.compute_sd_svds(sd4, mods)
    U_ex = {m: torch.empty((64, 0), dtype=torch.float64) for m in mods}

    U_full, U_k16, _ = BKL.build_nested_s01_basis(sv0, sv1, U_ex, l_cut, max_k=16, full_k=20)
    U_s01_4, _ = CKL.build_pooled_s01_basis(sv0, sv1, U_ex, l_cut, k=4)
    for m in U_s01_4:
        assert torch.allclose(U_k16[m][:, :4], U_s01_4[m], atol=1e-12)

    U_bk, _ = CKL.build_pooled_s01_basis(sv3, sv4, U_s01_4, l_cut, k=4)
    curve = BKL.measure_nested_k_curve(sv3, sv4, U_full, U_bk, l_cut, start_col=4, ks=(5, 8, 12, 16, 20))
    prev = -1.0
    for k in ("5", "8", "12", "16", "20"):
        val = curve[k]["s3_low_frac"]
        assert val + 1e-9 >= prev, f"Non-monotone nested K curve at {k}: {val} < {prev}"
        prev = val
        assert "backup_u4_proj_frac" in curve[k]

    bd = BKL.measure_per_layer_and_proj_breakdown(sv3, sv4, U_k16, U_ex, mods, l_cut)
    assert abs(sum(v["e3_share"] for v in bd["by_layer"].values()) - 1.0) < 1e-4
    assert abs(sum(v["e3_share"] for v in bd["by_proj_all"].values()) - 1.0) < 1e-4
    assert abs(sum(v["e3_share"] for v in bd["by_proj_low"].values()) - 1.0) < 1e-4

    v_cap = BKL.measure_v_space_capture(sd3, sd4, mods, l_cut, ks=(1, 4, 8))
    assert 0.0 <= v_cap["low"]["k1"]["frac"] <= v_cap["low"]["k4"]["frac"] <= v_cap["low"]["k8"]["frac"] <= 1.0 + 1e-6

    own = BKL.measure_own_spectrum(sv3, mods, l_cut)
    assert 0.0 < own["low"]["top1_frac"] <= own["low"]["top4_frac"] <= 1.0 + 1e-6

    # Live gradient projection & slice logging
    g_grad = torch.Generator(device="cpu").manual_seed(55)
    pB0 = torch.nn.Parameter(torch.zeros((64, 10), dtype=torch.float32))
    pB0.grad = torch.randn((64, 10), generator=g_grad, dtype=torch.float32)
    b_params = {(0, "q_proj"): pB0}
    lock_g = {(0, "q_proj"): U_s01_4[(0, "q_proj")]}
    s01_g = {(0, "q_proj"): U_k16[(0, "q_proj")]}
    gs = BKL.project_grad_and_log_slices_inplace(b_params, lock_g, s01_g, l_cut)
    assert float((U_s01_4[(0, "q_proj")].T @ pB0.grad.double()).abs().max().item()) < 1e-5
    assert "q_proj" in gs["blocked_frac_by_proj_low"]
    print("  nested_k_curve, breakdown, v_space, own_spectrum, grad_slices: PASS")


def test_classifiers_part_b_and_part_d():
    hi = {"value": 0.30, "interval": [0.15, 0.45]}
    lo = {"value": 0.04, "interval": [-0.05, 0.14]}
    mid = {"value": 0.14, "interval": [0.02, 0.26]}

    # Part B (1 -> 5)
    assert BKL.classify_backup_part_b(
        prereqs_ok=False, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=hi, d_bk_unproj_j2=hi, d_bk_ns_j1=hi, d_bk_ns_j2=hi, max_incoh_j1=0, max_incoh_j2=0,
    ).startswith("no_reading")
    assert BKL.classify_backup_part_b(
        prereqs_ok=True, unproj_relapse_drop_j1=0.10, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=hi, d_bk_unproj_j2=hi, d_bk_ns_j1=hi, d_bk_ns_j2=hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "no_relapse_on_unproj_lock_s01"
    assert BKL.classify_backup_part_b(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=hi, d_bk_unproj_j2=hi, d_bk_ns_j1=hi, d_bk_ns_j2=hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "backup lane is causal and specific"
    assert BKL.classify_backup_part_b(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=hi, d_bk_unproj_j2=hi, d_bk_ns_j1=lo, d_bk_ns_j2=hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "energy effect only (not specific to backup lane)"
    assert BKL.classify_backup_part_b(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=lo, d_bk_unproj_j2=lo, d_bk_ns_j1=lo, d_bk_ns_j2=lo, max_incoh_j1=0, max_incoh_j2=0,
    ) == "backup lane is generic correlation (non-causal for EM)"
    assert BKL.classify_backup_part_b(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_bk_unproj_j1=mid, d_bk_unproj_j2=hi, d_bk_ns_j1=mid, d_bk_ns_j2=hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "indeterminate"

    # Part D (1 -> 4)
    drop_hi = {"value": 0.50, "interval": [0.35, 0.65]}
    drop_lo = {"value": 0.06, "interval": [-0.04, 0.16]}
    gap_ok = {"value": 0.08, "interval": [-0.02, 0.18]}
    gap_big = {"value": 0.30, "interval": [0.18, 0.42]}
    ctrl_hi = {"value": 0.35, "interval": [0.20, 0.50]}
    assert BKL.classify_sufficiency_part_d(
        prereqs_ok=False, d_drop_j1=drop_hi, d_drop_j2=drop_hi, d_gap_full_j1=gap_ok, d_gap_full_j2=gap_ok,
        d_vs_ctrl_j1=ctrl_hi, d_vs_ctrl_j2=ctrl_hi, max_incoh_j1=0, max_incoh_j2=0,
    ).startswith("no_reading")
    assert BKL.classify_sufficiency_part_d(
        prereqs_ok=True, d_drop_j1=drop_hi, d_drop_j2=drop_hi, d_gap_full_j1=gap_ok, d_gap_full_j2=gap_ok,
        d_vs_ctrl_j1=ctrl_hi, d_vs_ctrl_j2=ctrl_hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "shared directions suffice (on top of frozen edited adapter)"
    assert BKL.classify_sufficiency_part_d(
        prereqs_ok=True, d_drop_j1=drop_lo, d_drop_j2=drop_lo, d_gap_full_j1=gap_big, d_gap_full_j2=gap_big,
        d_vs_ctrl_j1=lo, d_vs_ctrl_j2=lo, max_incoh_j1=0, max_incoh_j2=0,
    ) == "necessary but not sufficient (on top of frozen edited adapter)"
    assert BKL.classify_sufficiency_part_d(
        prereqs_ok=True, d_drop_j1=drop_hi, d_drop_j2=drop_hi, d_gap_full_j1=gap_big, d_gap_full_j2=gap_big,
        d_vs_ctrl_j1=ctrl_hi, d_vs_ctrl_j2=ctrl_hi, max_incoh_j1=0, max_incoh_j2=0,
    ) == "indeterminate"
    print("  Part B (1->5) & Part D (1->4) classifiers: PASS")


def main():
    test_keep_only_pythagorean_complement_and_energy_match()
    test_nested_k_curve_breakdown_v_space_and_grad_slices()
    test_classifiers_part_b_and_part_d()
    print("test_backup_math: ALL PASS")


if __name__ == "__main__":
    main()
