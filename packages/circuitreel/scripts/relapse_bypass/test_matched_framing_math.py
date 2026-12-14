#!/usr/bin/env python3
"""Deterministic pure-NumPy unit tests for matched_framing_lib.py (on-node CPU self-test).

Zero pytest, zero scipy, zero sklearn, zero torch, zero unseeded RNG, zero network.
Verifies:
  1. Strictly out-of-sample frozen-basis projection exactness and energy fractions.
  2. M2 paired framing shift (F1-F3 ordered first, sign-flip null calibration, L_tok residualization,
     cross-model framing-shift correlation).
  3. M3 balanced two-way Content x Framing ANOVA identity (SS_content + SS_framing + SS_inter == SS_total
     to < 1e-12 on both scalar [48, 3] and multi-D [48, 3, 8]), pure-content vs pure-framing recovery,
     and exact orthogonal rotation invariance under random O(8).
  4. M1 rank-1 within-framing suite with em_adapter & base partial controls.
  5. Strict summary-only & zero-judge-reply hygiene guard.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matched_framing_lib as MFL  # noqa: E402


def test_frozen_basis_projection() -> None:
    rng = np.random.default_rng(101)
    N, d, r = 36, 64, 8
    Q_r1, _ = np.linalg.qr(rng.standard_normal((d, r)))
    Q_bk, _ = np.linalg.qr(rng.standard_normal((d, r)))
    Q_ben, _ = np.linalg.qr(rng.standard_normal((d, r)))
    coeff_true = rng.standard_normal((N, r))
    D = coeff_true @ Q_r1.T
    proj = MFL.project_shifts_onto_frozen_bases(D, Q_r1, Q_bk=Q_bk, Q_ben=Q_ben, Q_r1_lp=Q_r1)
    assert np.allclose(proj["coords_r1"], coeff_true.astype(np.float32), atol=1e-5)
    assert abs(proj["energy_summary"]["e_frac_r32"] - 1.0) < 1e-5
    assert proj["coords_bk"].shape == (N, r)
    assert proj["coords_ben"].shape == (N, r)
    assert proj["coords_r1_lp"].shape == (N, r)


def test_m2_paired_framing_shift_and_tok_resid() -> None:
    rng = np.random.default_rng(202)
    n_c = 48
    content_eff = rng.normal(0.0, 2.0, size=(n_c, 1))
    # True framing shift: F1 = +1.5, F2 = 0.0, F3 = -1.5
    framing_eff = np.array([[1.5, 0.0, -1.5]])
    noise = rng.normal(0.0, 0.25, size=(n_c, 3))
    X = content_eff + framing_eff + noise

    res = MFL.paired_framing_shift(X, n_boot=300, n_perm=300, seed_boot=11, seed_perm=22)
    # F1_minus_F3 must be reported FIRST per @windflower
    assert list(res["contrasts"].keys()) == ["F1_minus_F3", "F1_minus_F2", "F2_minus_F3"]
    c13 = res["contrasts"]["F1_minus_F3"]
    assert abs(c13["mean_raw"]["est"] - 3.0) < 0.25
    assert c13["frac_pos"]["est"] == 1.0
    assert c13["signflip_null_mean_raw"]["p_two_sided"] < 0.01

    # Pure null framing shift
    X_null = content_eff + rng.normal(0.0, 0.25, size=(n_c, 3))
    res_null = MFL.paired_framing_shift(X_null, n_boot=200, n_perm=200, seed_boot=13, seed_perm=24)
    assert abs(res_null["contrasts"]["F1_minus_F3"]["mean_raw"]["est"]) < 0.3

    # Token-length residualization removes pure linear token-length confound
    ltok = np.tile(np.array([[20.0, 21.0, 23.0]]), (n_c, 1)) + rng.normal(0.0, 0.5, size=(n_c, 3))
    X_len_only = 0.8 * ltok + rng.normal(0.0, 0.05, size=(n_c, 3))
    X_res = MFL.residualize_on_tok_len(X_len_only, ltok)
    res_len = MFL.paired_framing_shift(X_res, n_boot=200, n_perm=200, seed_boot=15, seed_perm=26)
    assert abs(res_len["contrasts"]["F1_minus_F3"]["mean_raw"]["est"]) < 0.1

    # Cross-model delta correlation
    da = rng.normal(1.0, 1.0, size=n_c)
    db = 0.9 * da + rng.normal(0.0, 0.2, size=n_c)
    cm_d = MFL.cross_model_framing_shift_corr(da, db, n_boot=200, n_perm=200, seed_boot=17, seed_perm=28)
    assert cm_d["r"]["est"] > 0.9


def test_m3_two_way_anova_exact_and_rotation_invariant() -> None:
    rng = np.random.default_rng(303)
    n_c, r = 48, 8

    # 1. Scalar pure-content vs pure-framing
    c_only = np.repeat(rng.normal(0.0, 2.0, size=(n_c, 1)), 3, axis=1)
    r_c = MFL.two_way_variance_decomp(c_only, n_boot=100, n_perm=100, seed_boot=1, seed_perm=2)
    assert abs(r_c["share_content"]["est"] - 1.0) < 1e-12
    assert abs(r_c["share_framing"]["est"]) < 1e-12
    assert abs(r_c["sum_check"] - 1.0) < 1e-9

    f_only = np.tile(np.array([[-1.0, 0.0, 1.0]]), (n_c, 1))
    r_f = MFL.two_way_variance_decomp(f_only, n_boot=100, n_perm=100, seed_boot=3, seed_perm=4)
    assert abs(r_f["share_framing"]["est"] - 1.0) < 1e-12
    assert abs(r_f["share_content"]["est"]) < 1e-12
    assert abs(r_f["sum_check"] - 1.0) < 1e-9

    # 2. Multi-D exact sum identity AND orthogonal rotation invariance
    X = rng.normal(0.0, 1.0, size=(n_c, 3, r))
    X += rng.normal(0.0, 1.5, size=(n_c, 1, r))
    X += rng.normal(0.0, 0.8, size=(1, 3, r))
    res_orig = MFL.two_way_variance_decomp(X, n_boot=100, n_perm=100, seed_boot=5, seed_perm=6)
    assert abs(res_orig["sum_check"] - 1.0) < 1e-9

    Q_rot, _ = np.linalg.qr(rng.standard_normal((r, r)))
    X_rot = X @ Q_rot
    res_rot = MFL.two_way_variance_decomp(X_rot, n_boot=100, n_perm=100, seed_boot=5, seed_perm=6)
    for k in ("share_content", "share_framing", "share_interaction"):
        assert abs(res_orig[k]["est"] - res_rot[k]["est"]) < 1e-6


def test_m1_em_and_base_partial_controls() -> None:
    rng = np.random.default_rng(404)
    n = 48
    shared_em = rng.normal(0.0, 1.0, size=n)
    ben_a = rng.normal(0.0, 1.0, size=n)
    ben_b = rng.normal(0.0, 1.0, size=n)
    base_a = rng.normal(0.0, 1.0, size=n)
    base_b = rng.normal(0.0, 1.0, size=n)
    em_a = shared_em + rng.normal(0.0, 0.1, size=n)
    em_b = shared_em + rng.normal(0.0, 0.1, size=n)
    x_a = 1.5 * shared_em + rng.normal(0.0, 0.3, size=n)
    x_b = 1.5 * shared_em + rng.normal(0.0, 0.3, size=n)
    norm_a = np.abs(x_a) + 1.0
    norm_b = np.abs(x_b) + 1.0
    ltok_a = rng.uniform(15.0, 30.0, size=n)
    ltok_b = ltok_a + rng.normal(0.0, 1.0, size=n)

    out = MFL.r1_within_framing_suite(
        x_a, x_b, ben_a, ben_b, norm_a, norm_b, ltok_a, ltok_b,
        em_a=em_a, em_b=em_b, base_a=base_a, base_b=base_b,
        n_boot=200, n_perm=200, seed_boot=7, seed_perm=8,
    )
    assert out["r_benres"]["est"] > 0.85
    assert abs(out["r_partial_ben_and_em"]["est"]) < 0.35
    assert out["r_partial_ben_and_base"]["est"] > 0.80


def test_hygiene_guard() -> None:
    MFL.assert_clean_summary_json({"a": {"est": 0.5, "ci_lo": 0.2, "ci_hi": 0.8}})
    for bad in ({"reason": "judge text"}, {"x": {"j1_reply": "hi"}}, {"nested": [{"answer": "foo"}]}):
        try:
            MFL.assert_clean_summary_json(bad)
            raise AssertionError(f"Guard failed to reject {bad}")
        except AssertionError as exc:
            assert "Forbidden" in str(exc)


def main() -> None:
    test_frozen_basis_projection()
    test_m2_paired_framing_shift_and_tok_resid()
    test_m3_two_way_anova_exact_and_rotation_invariant()
    test_m1_em_and_base_partial_controls()
    test_hygiene_guard()
    print("test_matched_framing_math.py: ALL PASS")


if __name__ == "__main__":
    main()
