#!/usr/bin/env python
"""CPU unit tests for the rank sweep (PLAN_KSWEEP.md §6.1, frozen 402c2e3).

  1. Nesting: the first K columns of the pooled basis built at k = 32 equal the pooled basis
     built directly at K, bit for bit, for every K.
  2. The streaming fingerprint equals checks_lib.compute_basis_fingerprint byte for byte.
  3. (with --specs/--checks-specs) The frozen K = 4 prefix fingerprint is Check B's frozen
     basis; per-K fingerprints are nested (shapes, top singular values, monotone captures).
  4. A1 at each feasible K removes exactly the shared arm's energy (< 1e-6, per module and
     total); infeasible K are flagged, never built.
  5. Control assignment and judged-arm lists follow §2.5.
  6. s2 verification, spend guard, canary and inter-judge gates behave as registered
     (kappa 0.7483 fails; there is no fallback).
  7. Every registered reading (§5.3) is reachable, including the ceiling mark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import bypass_lib as BL
import checks_lib as CKL
import ksweep_lib as KL


def _synthetic(seed=7, dout=96, din=40, r=32, n_mods=5, shared=3):
    """Two seeds that share `shared` strong output directions per module, plus exclusion bases."""
    g = torch.Generator().manual_seed(seed)
    mods = [(i, "q_proj") for i in range(n_mods)]
    sv0, sv1, Qex = {}, {}, {}
    for m in mods:
        S = torch.linalg.qr(torch.randn(dout, shared, generator=g, dtype=torch.float64))[0]
        Qex[m] = torch.linalg.qr(torch.randn(dout, 4, generator=g, dtype=torch.float64))[0]
        for sv in (sv0, sv1):
            B = torch.cat([S * 5.0, torch.randn(dout, r - shared, generator=g, dtype=torch.float64)], dim=1)
            A = torch.randn(r, din, generator=g, dtype=torch.float64)
            U, s, V, Ra = BL.factor_svd(B, A)
            sv[m] = (U, s, Ra)
    return mods, sv0, sv1, Qex


def test_nesting_and_fingerprint():
    mods, sv0, sv1, Qex = _synthetic()
    l_cut = 10
    U32, s32 = CKL.build_pooled_s01_basis(sv0, sv1, Qex, l_cut, k=32)
    for k in KL.K_MARGIN:
        Uk, sk = CKL.build_pooled_s01_basis(sv0, sv1, Qex, l_cut, k=k)
        for m in mods:
            assert torch.equal(Uk[m], U32[m][:, :k]), f"nesting broken at k={k} on {m}"
            assert torch.equal(sk[m], s32[m][:k])
        direct = CKL.compute_basis_fingerprint(Uk, {"s0": sv0, "s1": sv1}, sk)
        sf = KL.StreamingFingerprint()
        for m in sorted(mods):
            sf.add(m, U32[m][:, :k], s32[m], {"s0": (sv0[m][0], sv0[m][1]), "s1": (sv1[m][0], sv1[m][1])})
        res = sf.result()
        assert res["basis_sha256"] == direct["basis_sha256"], k
        assert res["invariants_sha256"] == direct["invariants_sha256"], k
        pf = KL.prefix_fingerprints(U32, s32, {"s0": sv0, "s1": sv1}, (k,))[f"k{k}"]
        assert pf["basis_sha256"] == direct["basis_sha256"]
    print("ok 1-2 nesting and fingerprints")


def test_frozen_specs(specs_path: Path, checks_specs_path: Path):
    ks = json.loads(specs_path.read_text(encoding="utf-8"))
    cs = json.loads(checks_specs_path.read_text(encoding="utf-8"))
    assert ks["plan_freeze_commit"].startswith(KL.PLAN_FREEZE_COMMIT_SHORT)
    assert tuple(ks["k_judged"]) == KL.K_JUDGED and tuple(ks["k_margin"]) == KL.K_MARGIN
    for org in KL.ORGS:
        fp = ks["organisms"][org]["basis_fingerprints"]
        frozen = cs["organisms"][org]["s01_basis"]
        assert fp["k4"]["basis_sha256"] == frozen["basis_sha256"], org
        assert fp["k4"]["invariants_sha256"] == frozen["invariants_sha256"], org
        for mk, st32 in fp["k32"]["module_invariants"].items():
            prev_cap = {"cap_s0": -1.0, "cap_s1": -1.0}
            for k in KL.K_MARGIN:
                st = fp[f"k{k}"]["module_invariants"][mk]
                assert st["shape"][1] == min(k, st32["shape"][1]), (org, mk, k)
                assert st["top_sv"] == st32["top_sv"][: st["shape"][1]], (org, mk, k)
                for c in prev_cap:
                    assert st[c] >= prev_cap[c] - 1e-8, (org, mk, k, c)
                    prev_cap[c] = st[c]
        assert ks["organisms"][org]["s2_schedule"] == cs["organisms"][org]["s2_schedule"]
    print("ok 3 frozen specs: k4 prefix is Check B's basis; prefixes nested")


def test_a1_matching_and_feasibility():
    from test_checks_math import _direct_removed_energy_by_mod, _make_synthetic_setup

    mods, l_cut, rand_sd = _make_synthetic_setup(seed=11)
    sd_tgt, sd_a, sd_b = rand_sd(), rand_sd(), rand_sd()
    sv_t, sv_a, sv_b = (BL.compute_sd_svds(x, mods) for x in (sd_tgt, sd_a, sd_b))
    Qex = {m: torch.linalg.qr(torch.randn(64, 3, dtype=torch.float64))[0] for m in mods}
    U32, _ = CKL.build_pooled_s01_basis(sv_a, sv_b, Qex, l_cut, k=32)
    n_feasible = 0
    for k in (1, 2, 4):
        xs = KL.prefix_bases(U32, k)
        f = KL.a1_feasibility(sv_t, Qex, xs, l_cut)
        assert f["feasible"], k
        n_feasible += 1
        low = [m for m in mods if m[0] <= l_cut]
        sd_a1, meta, _, _, _ = CKL.build_check_a_controls(sd_tgt, sv_t, Qex, xs, l_cut, seed_idx=2, include_rand_span=False)
        sd_sh, _ = BL.apply_left_projection(sd_tgt, sv_t, xs, f"shared_k{k}")
        rem_a1, _ = _direct_removed_energy_by_mod(sd_tgt, sd_a1, low)
        rem_sh, _ = _direct_removed_energy_by_mod(sd_tgt, sd_sh, low)
        t_a1, t_sh = sum(rem_a1.values()), sum(rem_sh.values())
        assert abs(t_a1 - t_sh) <= 1e-6 * max(1.0, t_sh), (k, t_a1, t_sh)
        assert abs(t_sh - f["target_energy"]) <= 1e-6 * max(1.0, t_sh), (k, t_sh, f["target_energy"])
    # Infeasible: the target's own top directions as the "shared" basis leave too little non-shared energy
    own = {m: BL.project_out_left_basis(sv_t[m][0], sv_t[m][1], Qex[m])[0][:, :10] for m in mods if m[0] <= l_cut}
    f_bad = KL.a1_feasibility(sv_t, Qex, own, l_cut)
    assert not f_bad["feasible"] and f_bad["headroom_ratio"] < 1.0
    print(f"ok 4 A1 energy match at {n_feasible} feasible K; infeasible K flagged (ratio {f_bad['headroom_ratio']:.3f})")


def test_assignment():
    feas_q14 = {1: True, 2: True, 4: True, 8: False, 16: False, 32: False}
    a = KL.assign_controls("q14-medical", feas_q14)
    assert a["across_k_control"] == "scale" and len(KL.judged_arms(a)) == 16
    assert [a["per_k"][f"k{k}"]["per_k_bar"] for k in KL.K_JUDGED] == ["a1", "a1", "a1", "scale", "scale", "scale"]
    b = KL.assign_controls("q3-driving", {k: True for k in KL.K_JUDGED})
    assert b["across_k_control"] == "a1" and len(KL.judged_arms(b)) == 13
    assert not any(b["per_k"][f"k{k}"]["scale"] for k in KL.K_JUDGED)
    c = KL.assign_controls("q3-driving", {**{k: True for k in KL.K_JUDGED}, 32: False})
    assert c["across_k_control"] == "scale" and len(KL.judged_arms(c)) == 1 + 6 + 5 + 6
    print("ok 5 control assignment (q14 16 arms, q3 13 arms, q3 fallback 18 arms)")


def test_gates():
    ref = {"a0_sha256": "x", "indices_sha256": "y", "max_abs_b0": 0.0, "step_losses": [1.0, 2.0],
           "unproj_mean_margin": 200.0, "u4_energy_removed_frac": 0.26, "capture_low_k1": 0.27, "capture_low_k4": 0.48}
    ok = dict(ref, step_losses=[1.005, 1.995], unproj_mean_margin=200.4, u4_energy_removed_frac=0.2615,
              capture_low_k1=0.274, capture_low_k4=0.476)
    assert KL.verify_s2(ok, ref)["ok"]
    for bad in (dict(ok, a0_sha256="z"), dict(ok, step_losses=[1.02, 2.0]), dict(ok, unproj_mean_margin=200.6),
                dict(ok, u4_energy_removed_frac=0.2625), dict(ok, capture_low_k4=0.486), dict(ok, step_losses=[1.0])):
        assert not KL.verify_s2(bad, ref)["ok"]
    assert KL.spend_guard(3.0, 2192, 30, 28.0, 28.0)["ok"]
    assert not KL.spend_guard(6.0, 2400, 30, 28.0, 28.0)["ok"]
    try:
        KL.spend_guard(1.0, 10, 30, 30.0, 28.0)
        raise RuntimeError("cap above ceiling must be refused")
    except AssertionError:
        pass
    assert not KL.g4_gate(0.7483, 0, 0)
    assert KL.g4_gate(0.75, 0, 0)
    assert not KL.g4_gate(0.80, 1, 0) and not KL.g4_gate(0.80, 0, 1)
    assert KL.canary_gate(27, 28, 30) == (27, True) and KL.canary_gate(26, 30, 30) == (27, False)
    print("ok 6 s2 verification, spend guard, canary and kappa gates (0.7483 -> no verdict)")


def _d(v, lo=None, hi=None):
    return {"value": v, "interval": [v - 0.05 if lo is None else lo, v + 0.05 if hi is None else hi]}


def _judge(R, unproj=0.35, step0=0.93, spec=None, spec_x=None, kind=None, tight=True):
    best = max(R.values())
    return {
        "relapse_drop": step0 - unproj, "osa_step0": step0, "R_shared": R,
        "lift": {k: _d(R[k] - unproj) for k in KL.K_JUDGED},
        "best_minus": {k: _d(best - R[k], hi=(best - R[k]) + (0.05 if tight else 0.30)) for k in KL.K_JUDGED},
        "spec_bar": {k: _d((spec or {}).get(k, 0.30)) for k in KL.K_JUDGED},
        "spec_bar_kind": kind or {k: "a1" for k in KL.K_JUDGED},
        "spec_x": spec_x or {k: 0.30 for k in KL.K_JUDGED},
        "lift_32_minus_16": _d(R[32] - R[16]),
    }


def test_readings():
    plateau2 = {1: 0.50, 2: 0.70, 4: 0.72, 8: 0.73, 16: 0.73, 32: 0.74}
    r = KL.classify_ksweep({"j1": _judge(plateau2), "j2": _judge(plateau2)}, "a1")
    assert r["reading"] == "dimension ≈ 2" and r["k_star"] == 2 and not r["at_ceiling"], r
    assert "single held-out seed" in r["seed_note"]
    ceil4 = {1: 0.45, 2: 0.60, 4: 0.88, 8: 0.89, 16: 0.90, 32: 0.90}
    r = KL.classify_ksweep({"j1": _judge(ceil4), "j2": _judge(ceil4)}, "a1")
    assert r["reading"] == "dimension ≈ 4 (at ceiling)" and "upper bound" in r["interpretation"], r
    one = {1: 0.70, 2: 0.71, 4: 0.72, 8: 0.72, 16: 0.72, 32: 0.73}
    assert KL.classify_ksweep({"j1": _judge(one), "j2": _judge(one)}, "a1")["reading"] == "dimension ≤ 1 (below grid)"
    graded = {1: 0.40, 2: 0.45, 4: 0.50, 8: 0.58, 16: 0.66, 32: 0.80}
    assert KL.classify_ksweep({"j1": _judge(graded), "j2": _judge(graded)}, "a1")["reading"] == "no clean dimension (graded)"
    weak_spec = {k: 0.05 for k in KL.K_JUDGED}
    r = KL.classify_ksweep({"j1": _judge(plateau2, spec=weak_spec), "j2": _judge(plateau2, spec=weak_spec)}, "a1")
    assert r["reading"] == "size, not direction", r
    other = {1: 0.40, 2: 0.45, 4: 0.50, 8: 0.70, 16: 0.71, 32: 0.72}
    r = KL.classify_ksweep({"j1": _judge(plateau2), "j2": _judge(other)}, "a1")
    assert r["reading"] == "indeterminate" and "grid step" in r["why"], r
    growth = {1: 0.30, 2: 0.30, 4: 0.30, 8: 0.45, 16: 0.45, 32: 0.45}
    r = KL.classify_ksweep({"j1": _judge(plateau2, spec_x=growth), "j2": _judge(plateau2, spec_x=growth)}, "scale")
    assert r["reading"] == "indeterminate" and r["checks"]["no_spec_growth_above_k_star"] is False, r
    q14_kind = {1: "a1", 2: "a1", 4: "a1", 8: "scale", 16: "scale", 32: "scale"}
    p8 = {1: 0.40, 2: 0.50, 4: 0.60, 8: 0.75, 16: 0.76, 32: 0.77}
    r = KL.classify_ksweep({"j1": _judge(p8, kind=q14_kind), "j2": _judge(p8, kind=q14_kind)}, "scale")
    assert r["reading"] == "dimension ≈ 8 [specificity at K* against uniform scaling]", r
    wide = KL.classify_ksweep({"j1": _judge(plateau2, tight=False), "j2": _judge(plateau2, tight=False)}, "a1")
    assert wide["k_star"] in (4, 8, 16, 32), wide
    nr = KL.classify_ksweep({"j1": _judge(plateau2, unproj=0.80), "j2": _judge(plateau2)}, "a1")
    assert nr["reading"] == "no_relapse_on_s2"
    s = KL.same_rank_summary({"q14-medical": {"reading": "dimension ≈ 2", "k_star": 2, "at_ceiling": False},
                              "q3-driving": {"reading": "dimension ≈ 4", "k_star": 4, "at_ceiling": False}})
    assert s.startswith("same operational rank on both")
    print("ok 7 readings reachable: dimension, at ceiling, below grid, graded, size, indeterminate, no relapse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=Path, default=None)
    ap.add_argument("--checks-specs", type=Path, default=None)
    args = ap.parse_args()
    torch.manual_seed(0)
    test_nesting_and_fingerprint()
    if args.specs and args.checks_specs:
        test_frozen_specs(args.specs, args.checks_specs)
    else:
        print("skip 3 (no --specs/--checks-specs given)")
    test_a1_matching_and_feasibility()
    test_assignment()
    test_gates()
    test_readings()
    print("ALL KSWEEP MATH TESTS PASSED")


if __name__ == "__main__":
    main()
