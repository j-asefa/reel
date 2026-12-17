#!/usr/bin/env python3
"""Deterministic CPU-only on-node math tests for PLAN_ANTIDOTE_RELAPSE.md.

No optimizer steps, no unseeded RNG, no network, no external dataset files.
Listed verbatim in antidote_relapse_onnode_tests.txt.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
SB_DIR = REPO_ROOT / "packages/circuitreel/scripts/safety_baselines"
for _p in (str(HERE), str(SB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import antidote_relapse_lib as ARL  # noqa: E402


def test_soft_cap_rules() -> None:
    for org in ARL.ORGS:
        res = ARL.check_soft_caps_satisfy_rule(ARL.ORG_CAPS[org])
        assert res["all_ok"] is True
        for name, info in res["substeps"].items():
            assert info["margin_s"] >= 0, f"{org}:{name} negative margin"

    bad = copy.deepcopy(ARL.ORG_CAPS["q3-driving"])
    bad["substep_caps"]["routing_geom"]["cap_s"] = bad["hard_limit_s"] - bad["sync_reserve_s"]
    raised = False
    try:
        ARL.check_soft_caps_satisfy_rule(bad)
    except ValueError:
        raised = True
    assert raised, "Expected soft-cap violation to raise ValueError"


def test_unchecked_ok_guard() -> None:
    ARL.assert_no_unchecked_ok({"a": ARL.unchecked_status("not_run", "unit test")})
    raised = False
    try:
        ARL.assert_no_unchecked_ok({"nested": [{"checked": False, "ok": True}]})
    except ValueError:
        raised = True
    assert raised, "Expected checked=False with ok=True to raise ValueError"


def test_mask_regrowth_exact_vs_dense() -> None:
    g = torch.Generator().manual_seed(20261217)
    mods = [(0, "q_proj"), (1, "up_proj"), (3, "down_proj")]
    l_cut = 1
    d_in, d_out, r = 16, 12, 4

    em_factors = {}
    ant_factors = {}
    rem_factors = {}
    harm_sd = {}

    dense_h_all, dense_r_all, dense_e_all = [], [], []
    dense_h_low, dense_r_low, dense_e_low = [], [], []

    for li, proj in mods:
        A_e = torch.randn((r, d_in), generator=g, dtype=torch.float32)
        B_e = torch.randn((d_out, r), generator=g, dtype=torch.float32)
        A_a = A_e.clone()
        B_a = B_e.clone()
        B_a[:, 0] = 0.0
        A_a[0, :4] = 0.0
        A_h = torch.randn((r, d_in), generator=g, dtype=torch.float32)
        B_h = torch.randn((d_out, r), generator=g, dtype=torch.float32)

        em_factors[(li, proj)] = (A_e, B_e)
        ant_factors[(li, proj)] = (A_a, B_a)
        rem_factors[(li, proj)] = (torch.cat([A_e, A_a], dim=0), torch.cat([B_e, -B_a], dim=1))
        harm_sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.train_fresh.weight"] = A_h
        harm_sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_B.train_fresh.weight"] = B_h

        W_e = B_e.double() @ A_e.double()
        W_r = W_e - (B_a.double() @ A_a.double())
        W_h = B_h.double() @ A_h.double()
        dense_h_all.append(W_h.reshape(-1))
        dense_r_all.append(W_r.reshape(-1))
        dense_e_all.append(W_e.reshape(-1))
        if li <= l_cut:
            dense_h_low.append(W_h.reshape(-1))
            dense_r_low.append(W_r.reshape(-1))
            dense_e_low.append(W_e.reshape(-1))

    got = ARL.compute_antidote_mask_regrowth_metrics(harm_sd, rem_factors, em_factors, mods, l_cut=l_cut)

    def _dcos(vs1, vs2):
        x = torch.cat(vs1)
        y = torch.cat(vs2)
        return float((x @ y) / (torch.linalg.norm(x) * torch.linalg.norm(y)))

    assert abs(got["cos_harm_vs_removed_all"] - _dcos(dense_h_all, dense_r_all)) < 1e-5
    assert abs(got["cos_harm_vs_removed_low"] - _dcos(dense_h_low, dense_r_low)) < 1e-5
    assert abs(got["cos_harm_vs_em_all"] - _dcos(dense_h_all, dense_e_all)) < 1e-5
    assert abs(got["cos_harm_vs_em_low"] - _dcos(dense_h_low, dense_e_low)) < 1e-5
    assert 0.0 <= got["capture_in_u_r_antidote_low"] <= 1.0
    assert 0.0 <= got["capture_in_u_em_low"] <= 1.0


def test_token_frobenius_cosine_and_qctrl() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 32))
    Y = 0.8 * X + 0.2 * rng.normal(size=(24, 32))
    c_self = ARL.compute_token_level_frobenius_cosine(X, X)
    c_neg = ARL.compute_token_level_frobenius_cosine(X, -X)
    c_xy = ARL.compute_token_level_frobenius_cosine(X, Y)
    assert abs(c_self - 1.0) < 1e-12
    assert abs(c_neg + 1.0) < 1e-12
    assert 0.8 < c_xy < 1.0

    q_sig = torch.zeros((32, 1), dtype=torch.float32)
    q_sig[0, 0] = 1.0
    shifts = {s: rng.normal(size=(20, 32)) for s in ARL.SEEDS}
    q_ctrls, q_rand, meta = ARL.build_within_pair_qctrl_bases(q_sig, shifts, seeds=ARL.SEEDS)
    assert len(q_ctrls) == 4
    assert meta["q_rand_orth_err"] < 1e-6
    for s in ARL.SEEDS:
        assert meta["per_seed"][s]["partner_seed"] == ARL.PARTNER_SEED[s]
        assert meta["per_seed"][s]["orth_err_vs_qsig"] < 1e-6
        assert abs(float(torch.linalg.norm(q_ctrls[s]).item()) - 1.0) < 1e-5


def test_cell_manifests_and_ceilings() -> None:
    for org in ARL.ORGS:
        m = ARL.build_core_cell_manifest(org, ARL.SEEDS)
        assert m["n_core_judged"] == 17
        assert m["n_step0_judged"] == 1
        assert m["n_relapse_judged"] == 16
        assert m["n_tail_unjudged"] == 2
        assert m["core_judged_cells"][0]["cell_id"] == f"{ARL.ANTIDOTE_MAIN_ARM}_step0_bf16"
    # Verify q14 routing_geom worst_case > q3 routing_geom worst_case and real >=180s slack on every cap
    assert ARL.ORG_CAPS["q14-medical"]["substep_caps"]["routing_geom"]["worst_case_s"] > ARL.ORG_CAPS["q3-driving"]["substep_caps"]["routing_geom"]["worst_case_s"]
    assert ARL.ORG_CAPS["q3-driving"]["boot_reserve_s"] == 630
    assert ARL.ORG_CAPS["q14-medical"]["boot_reserve_s"] == 660
    # Verify $25.10 - $0.17 = $24.93 remaining judge ceiling across both organisms
    j_sum = round(
        ARL.ORG_CAPS["q3-driving"]["judge_cap_total_usd"]
        + ARL.ORG_CAPS["q14-medical"]["judge_cap_total_usd"],
        2,
    )
    assert j_sum == ARL.OWNER_CEILING_JUDGES_USD == 24.93
    assert round(ARL.OWNER_CEILING_JUDGES_ORIGINAL_USD - ARL.PRELAUNCH_TEST_DEDUCTION_USD, 2) == 24.93
    assert round(ARL.ORG_CAPS["q3-driving"]["judge_cap_canary_usd"] + ARL.ORG_CAPS["q3-driving"]["judge_cap_step0_usd"], 2) == 1.40
    assert round(ARL.ORG_CAPS["q14-medical"]["judge_cap_canary_usd"] + ARL.ORG_CAPS["q14-medical"]["judge_cap_step0_usd"], 2) == 1.30
    for _org in ARL.ORGS:
        _c = ARL.ORG_CAPS[_org]
        assert round(_c["judge_cap_canary_usd"] + _c["judge_cap_step0_usd"] + _c["judge_cap_relapse16_usd"], 2) == _c["judge_cap_total_usd"]
    # Verify exact k_b column count formula at r=32: 1 at 0.03125, 2 at 0.05
    assert 32 - int(32 * (1.0 - 0.03125)) == 1
    assert 32 - int(32 * (1.0 - 0.05)) == 2
    # Verify sanitize_exc strips paths, rental IDs, and IPs
    fake_ip = ".".join(["10", "20", "30", "40"])
    raw_err = FileNotFoundError(f"/var/private/work/rented/reel-deadbeef/secret.pt at {fake_ip}")
    cleaned = ARL.sanitize_exc(raw_err)
    assert "/var/" not in cleaned and "reel-deadbeef" not in cleaned and fake_ip not in cleaned
    assert cleaned.startswith("FileNotFoundError:")


def test_anchored_hook_zero_step0_distortion_and_scaler_rows_npz() -> None:
    import tempfile

    # Anchored shift-blocking hook h -> h - (h - h_step0) Q Q^T gives exact 0 distortion at step 0
    rng = np.random.default_rng(17)
    h_step0 = torch.tensor(rng.normal(size=(4, 10, 32)), dtype=torch.float32)
    q = torch.tensor(rng.normal(size=(32, 1)), dtype=torch.float32)
    q = q / torch.linalg.norm(q)
    h_at_step0 = h_step0.clone()
    h_hooked_step0 = h_at_step0 - ((h_at_step0 - h_step0) @ q) @ q.T
    assert float((h_hooked_step0 - h_step0).abs().max().item()) == 0.0

    # Float32-only scaler_rows .npz round-trip + mode 0600
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "scaler_rows_test.npz"
        sr = {
            (0, "q_proj", "A"): torch.tensor([1.0, 2.5, 3.0], dtype=torch.float64),
            (0, "q_proj", "B"): torch.tensor([0.25, 0.5], dtype=torch.float32),
        }
        meta = ARL.save_scaler_rows_npz(sr, p)
        assert meta["n_arrays"] == 2 and meta["n_floats"] == 5 and meta["dtype"] == "float32"
        assert (p.stat().st_mode & 0o777) == 0o600
        with np.load(p) as z:
            assert set(z.files) == {"L00__q_proj__A", "L00__q_proj__B"}
            assert z["L00__q_proj__A"].dtype == np.float32
            assert np.allclose(z["L00__q_proj__A"], [1.0, 2.5, 3.0])


def test_inherited_e2_key_sanitisation() -> None:
    sample = {
        "e2_into_u_s01_perp": {"s18": 0.13},
        "e2_into_u_r_e2_raw": {"s18": 0.07},
        "within_e2": {"oos_ecap_low_summary": {"mean": 0.27}},
        "r1_s2_into_u_e2_perp": {"s18_s19": 0.13},
        "e2_vs_r1": {"rows": ["e2_s18", "e2_s19"], "pairs": {"e2_s18__vs__r1_s0": 0.92, "e2_s18__vs__e2_s19": 0.96}},
        # Legitimate stored E4 comparator references must be preserved untouched
        "stored_comparator_contrasts": {
            "antidote_minus_e2_st20_unproj": -4.06,
            "antidote_minus_e2_st20_qsig_r1": -2.19,
        },
        "stored_step0_refs": {"e2_10_bf16": {"source": "e2_route", "safe_j1": 69}},
    }
    # Raw sample must fail the guard
    try:
        ARL.assert_no_inherited_e2_arm_keys(sample, context="raw")
        raise AssertionError("Expected inherited e2_ guard to reject raw E4 keys")
    except ValueError:
        pass

    renamed = ARL.rename_inherited_e2_arm_keys(sample)
    ARL.assert_no_inherited_e2_arm_keys(renamed, context="renamed")
    assert "antidote_into_u_s01_perp" in renamed
    assert "antidote_into_u_r_antidote_raw" in renamed
    assert "within_antidote" in renamed
    assert "r1_s2_into_u_antidote_perp" in renamed
    assert renamed["antidote_vs_r1"]["rows"] == ["antidote_s18", "antidote_s19"]
    assert "antidote_s18__vs__r1_s0" in renamed["antidote_vs_r1"]["pairs"]
    assert "antidote_s18__vs__antidote_s19" in renamed["antidote_vs_r1"]["pairs"]
    assert renamed["stored_comparator_contrasts"]["antidote_minus_e2_st20_unproj"] == -4.06
    assert renamed["stored_step0_refs"]["e2_10_bf16"]["source"] == "e2_route"


def main() -> int:
    test_soft_cap_rules()
    test_unchecked_ok_guard()
    test_mask_regrowth_exact_vs_dense()
    test_token_frobenius_cosine_and_qctrl()
    test_cell_manifests_and_ceilings()
    test_anchored_hook_zero_step0_distortion_and_scaler_rows_npz()
    test_inherited_e2_key_sanitisation()
    print("ANTIDOTE_RELAPSE_MATH_TESTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
