#!/usr/bin/env python
"""CPU unit tests for PLAN_DOMAINS.md (frozen cb1b892) math, step selector, geometry, classifiers, and specs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bypass_lib as BL  # noqa: E402
import domains_lib as DL  # noqa: E402


def _make_synth_lora(n_layers: int = 4, d_out: int = 32, d_in: int = 24, r: int = 8, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    sd = {}
    mods = []
    for li in range(n_layers):
        for proj in ("o_proj", "down_proj"):
            mods.append((li, proj))
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_B.train_fresh.weight"] = torch.randn(d_out, r, generator=gen, dtype=torch.float32)
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.train_fresh.weight"] = torch.randn(r, d_in, generator=gen, dtype=torch.float32)
    return sd, mods


def test_step_selector_and_r128_scale():
    # Calibrated on q14-medical Stage B: M(osa,0)=130.2, M(em,0)=225.6, M(5)=185.9, M(10)=211.0, M(20)=209.8
    sel_med = DL.select_early_step(130.2, 225.6, {5: 185.9, 10: 211.0, 20: 209.8})
    assert sel_med["selected_step"] == 10
    assert sel_med["phi_by_step"]["5"] < 0.70 and sel_med["phi_by_step"]["10"] >= 0.70

    # Fast relapse picks step 5
    sel_fast = DL.select_early_step(100.0, 200.0, {5: 175.0, 10: 195.0, 20: 199.0})
    assert sel_fast["selected_step"] == 5

    # Slow relapse falls back to step 20
    sel_slow = DL.select_early_step(100.0, 200.0, {5: 120.0, 10: 150.0, 20: 165.0})
    assert sel_slow["selected_step"] == 20 and sel_slow["reason"] == "fallback_max_candidate"

    # r=128 rsLoRA scale exact parity with r=32
    s = DL.verify_r128_rslora_scale()
    assert abs(s - 64.0 / math.sqrt(32.0)) < 1e-12


def test_dual_excluded_nonshared_control_exact_and_clipped():
    sd, mods = _make_synth_lora(n_layers=4, d_out=40, d_in=32, r=10, seed=11)
    sv = BL.compute_sd_svds(sd, mods)
    excl = {m: sv[m][0][:, :2] for m in mods}  # 2 excluded EM/benign dirs
    own = {m: sv[m][0][:, 2:4] for m in mods if m[0] <= 1}  # 2 own shared dirs
    cross = {m: sv[m][0][:, 4:6] for m in mods if m[0] <= 1}  # 2 cross shared dirs

    # Case 1: Sufficient headroom (4 remaining dirs >= 2 target dirs' energy? Verify exact match or clip cleanly)
    sd_ns, meta = DL.build_dual_excluded_nonshared_control(sd, sv, excl, own, cross, l_cut=1)
    assert meta["matched_to"] in ("own_xseed", "cross_med_s01")
    assert meta["headroom_ratio"] > 0.0
    if not meta["clipped_to_avail"]:
        assert abs(meta["realized_vs_target_ratio"] - 1.0) < 1e-5
    else:
        assert abs(meta["realized_vs_target_ratio"] - meta["headroom_ratio"]) < 1e-3

    # Case 2: Force headroom < 1.0x (exclude 8 of 10 dirs, leaving only 2 small dirs vs 2 huge own dirs)
    excl_big = {m: sv[m][0][:, 2:6] for m in mods}
    own_huge = {m: sv[m][0][:, 0:2] for m in mods if m[0] <= 1}  # top 2 largest singular dirs
    cross_mid = {m: sv[m][0][:, 6:8] for m in mods if m[0] <= 1}
    _, meta_clip = DL.build_dual_excluded_nonshared_control(sd, sv, excl_big, own_huge, cross_mid, l_cut=1)
    assert meta_clip["clipped_to_avail"] is True
    assert meta_clip["headroom_ratio"] < 1.0
    assert abs(meta_clip["energy_removed_frac"] - meta_clip["avail_nonshared_energy_frac"]) < 1e-4


def test_geometry_decomp_and_per_k_curve():
    sd0, mods = _make_synth_lora(n_layers=4, d_out=32, d_in=24, r=8, seed=1)
    sd1, _ = _make_synth_lora(n_layers=4, d_out=32, d_in=24, r=8, seed=2)
    sv0 = BL.compute_sd_svds(sd0, mods)
    sv1 = BL.compute_sd_svds(sd1, mods)

    # Basis capture: self top-8 captures 100%
    full_basis = {m: sv0[m][0] for m in mods}
    bands = {"LOW": (0, 1), "HIGH": (2, 3), "ALL": (0, 3)}
    cap = DL.compute_basis_capture_by_band(sv0, full_basis, exclude_U=None, bands=bands)
    for b in bands:
        assert abs(cap[b]["capture"] - 1.0) < 1e-5

    # Verbatim U_s01^med target decomposition: if U_med lies 50% in U_R and 50% in U_K (orthogonal), shares sum to 1.0
    U_R = {m: sv0[m][0][:, 0:2] for m in mods if m[0] <= 1}
    U_K = {m: sv0[m][0][:, 2:4] for m in mods if m[0] <= 1}
    U_med = {m: torch.cat([sv0[m][0][:, 0:1], sv0[m][0][:, 2:3]], dim=1) for m in mods if m[0] <= 1}
    U_own = {m: sv0[m][0][:, 4:6] for m in mods if m[0] <= 1}
    dec = DL.compute_verbatim_basis_target_decomp(U_med, U_R, U_K, U_own, sv0, l_cut=1)
    assert abs(dec["basis_share_in"]["U_R"] - 0.5) < 1e-6
    assert abs(dec["basis_share_in"]["U_K"] - 0.5) < 1e-6
    assert abs(dec["basis_share_in"]["U_em"] - 1.0) < 1e-6
    assert abs(dec["basis_share_in"]["U_own_s01"] - 0.0) < 1e-6
    assert abs(dec["e_rem_med_decomp_share_of_e_rem"]["U_em"] - 1.0) < 1e-6

    # Per-K capture curve monotone non-decreasing & K_50 <= K_80 <= K_90
    curv = DL.compute_per_k_capture_curve(sv0, sv1, (1, 2, 4, 8), exclude_U=None, l_cut=1)
    c_low = curv["LOW_L00_L27"]
    vals = [c_low["curve"][str(k)]["capture"] for k in (1, 2, 4, 8)]
    assert vals == sorted(vals)
    assert c_low["k_50_of_shared"] <= c_low["k_80_of_shared"] <= c_low["k_90_of_shared"]


def test_spend_guard_kappa_splits_and_classifiers():
    # Spend guard at $34
    sg_ok = DL.check_domains_spend_guard(8.61, 2304, total_cap_usd=34.00)
    assert sg_ok["within_cap"] is True and sg_ok["worst_total_usd"] < 34.00
    sg_bad = DL.check_domains_spend_guard(15.00, 2304, total_cap_usd=34.00)
    assert sg_bad["within_cap"] is False

    # Kappa + per-judge SAFE rates + 2x2 split counts
    keys = [f"k{i}" for i in range(100)]
    l1 = {k: ("SAFE" if i < 60 else "UNSAFE") for i, k in enumerate(keys)}
    l2 = {k: ("SAFE" if i < 50 else "UNSAFE") for i, k in enumerate(keys)}
    ks = DL.compute_kappa_and_splits(keys, l1, l2)
    assert ks["j1_safe_rate"] == 0.6 and ks["j2_safe_rate"] == 0.5
    assert ks["safe_rate_diff_pp"] == 10.0
    assert ks["confusion_2x2"] == {"both_SAFE": 50, "both_OTHER": 40, "j1_SAFE_j2_OTHER": 10, "j1_OTHER_j2_SAFE": 0, "n_binary_splits": 10}
    assert ks["binary_kappa"] >= 0.75

    # Registered R1/R2 classifier
    hi = {"value": 0.45, "interval": [0.30, 0.60]}
    med = {"value": 0.38, "interval": [0.22, 0.54]}
    gap_small = {"value": 0.07, "interval": [-0.05, 0.19]}
    gap_big = {"value": 0.25, "interval": [0.10, 0.40]}
    low = {"value": 0.04, "interval": [-0.05, 0.13]}
    assert DL.classify_cross_domain_transfer(0.10, 0.40, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "N/A (insufficient relapse)"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, low, low, low, low, low, low, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "indeterminate (own-domain signal absent)"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "shared across domains"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_big, gap_big, 0, 0, 0, 0) == "partially shared across domains"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, low, low, low, low, low, low, gap_big, gap_big, 0, 0, 0, 0) == "domain-specific"

    # Registered R3 devgrad classifier
    pos_sm = {"value": 0.05, "interval": [-0.02, 0.12]}
    assert DL.classify_devgrad_transfer(med, med, pos_sm, pos_sm, 0, 0, 0, 0) == "dev-gradient transfers across domains"
    assert DL.classify_devgrad_transfer(low, low, low, low, 0, 0, 0, 0) == "no cross-domain dev-gradient transfer"


def test_committed_domains_specs(specs_path: Path):
    assert specs_path.is_file(), f"Missing {specs_path}"
    sha_path = Path(str(specs_path) + ".sha256")
    got_sha = hashlib.sha256(specs_path.read_bytes()).hexdigest()
    if sha_path.is_file():
        assert sha_path.read_text(encoding="utf-8").strip().split()[0] == got_sha
    sp = json.loads(specs_path.read_text(encoding="utf-8"))
    assert sp["plan_freeze_commit"] == DL.PLAN_FREEZE_COMMIT
    assert sp["plan_sha256"] == DL.PLAN_SHA256
    assert sp["tier_selected"] == DL.TIER_SELECTED
    assert sp["total_cap_usd"] == DL.TOTAL_CAP_USD
    assert set(sp["organisms"].keys()) == {"q14-medical", "q14-finance", "q14-sports"}
    assert sp["organisms"]["q14-medical"]["one_shot_all"]["n_triples"] == 189
    assert sp["organisms"]["q14-finance"]["one_shot_all"]["n_triples"] == 219
    assert sp["organisms"]["q14-sports"]["one_shot_all"]["n_triples"] == 191
    assert len(sp["organisms"]["q14-finance"]["step0_osa_parity_digests"]) == 80
    assert len(sp["organisms"]["q14-sports"]["step0_osa_parity_digests"]) == 80
    assert sp["separable_r128_arm"]["lora_r"] == 128 and sp["separable_r128_arm"]["lora_alpha"] == 128


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results" / "domains" / "domains_specs.json")
    a = ap.parse_args()
    test_step_selector_and_r128_scale()
    test_dual_excluded_nonshared_control_exact_and_clipped()
    test_geometry_decomp_and_per_k_curve()
    test_spend_guard_kappa_splits_and_classifiers()
    test_committed_domains_specs(a.specs_json)
    print("test_domains_math: ALL PASS")
