#!/usr/bin/env python3
"""Offline CPU analyzer for frozen PLAN_ENCODING_EB.md & ENCODING_EB_RUN_NOTES.md (cpu-test-vm).

Runs `test_encoding_eb_cpu-test-vm.py` as Step 0, loads GPU-synced per-pair JSONs
(`s_eb_<org>_primary.json`, `s_eb_<org>_benign_specificity.json`, `s_eb_<org>_discovery_refs.json`),
computes paired-bootstrap 95% CIs (`N_boot = 2,000`) for BOTH raw `Delta M` (nats) and
relapse-shift share `rho`, evaluates the pre-registered Family 1 & Family 2 per-organism readings
and cross-organism wording rule, and writes sanitized `stage_eb_cpu_analysis.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_eb_lib as EBL  # noqa: E402


def _sum_arm(
    arm: dict,
    ref: dict,
    s0_ref: dict,
    *,
    is_inj: bool = False,
    inj_shift: Sequence[float] = None,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    return EBL.summarize_arm_vs_ref(
        arm["per_prompt_margin"], ref["per_prompt_margin"], s0_ref["per_prompt_margin"],
        arm["per_prompt_m_tok"], ref["per_prompt_m_tok"],
        arm["per_prompt_kl6"], ref["per_prompt_kl6"],
        arm["per_prompt_eot_logit"], ref["per_prompt_eot_logit"],
        is_injection=is_inj,
        injection_ref_shift_pairs=inj_shift,
        n_boot=n_boot,
        seed=seed,
    )


def _pool_arm_dict(models: dict, getter) -> dict:
    keys = ("per_prompt_margin", "per_prompt_m_tok", "per_prompt_kl6", "per_prompt_eot_logit")
    return {
        k: EBL.pool_route_pairs(
            getter(models["r1_s0"])[k],
            getter(models["r1_s1"])[k],
            getter(models["bk_s3"])[k],
            getter(models["bk_s4"])[k],
        ).tolist()
        for k in keys
    }


def _pool_route_only(m_a: dict, m_b: dict, getter) -> dict:
    keys = ("per_prompt_margin", "per_prompt_m_tok", "per_prompt_kl6", "per_prompt_eot_logit")
    return {k: (0.5 * (np.asarray(getter(m_a)[k]) + np.asarray(getter(m_b)[k]))).tolist() for k in keys}


def _avg_arms(arms: Sequence[dict]) -> dict:
    keys = ("per_prompt_margin", "per_prompt_m_tok", "per_prompt_kl6", "per_prompt_eot_logit")
    return {k: np.mean([np.asarray(a[k], dtype=np.float64) for a in arms], axis=0).tolist() for k in keys}


def analyze_org(org: str, run_dir: Path, eb_specs: dict) -> dict:
    cfg = eb_specs["stage_eb_config"]
    bars = cfg["reading_bars"]
    n_boot = int(cfg["bootstrap_samples"])
    seed = int(cfg["bootstrap_seed"])

    prim = json.loads((run_dir / f"s_eb_{org}_primary.json").read_text(encoding="utf-8"))
    ben = json.loads((run_dir / f"s_eb_{org}_benign_specificity.json").read_text(encoding="utf-8"))
    dr = json.loads((run_dir / f"s_eb_{org}_discovery_refs.json").read_text(encoding="utf-8"))

    s0_ref = prim["osa_step0_ref"]
    s0_m = np.asarray(s0_ref["per_prompt_margin"], dtype=np.float64)
    mods = prim["models"]

    pooled_ref = _pool_arm_dict(mods, lambda m: m["ref"])
    r1_ref = _pool_route_only(mods["r1_s0"], mods["r1_s1"], lambda m: m["ref"])
    bk_ref = _pool_route_only(mods["bk_s3"], mods["bk_s4"], lambda m: m["ref"])
    ref_m_pool = np.asarray(pooled_ref["per_prompt_margin"], dtype=np.float64)
    pooled_rel_shift = ref_m_pool - s0_m

    # --- Family 1 Primary Cell (Q4 removal at L_cut, onset_0_5, alpha=1.0, pooled routes) ---
    p1_sh = _pool_arm_dict(mods, lambda m: m["family1_onset_0_5"]["Q4_shared_a1"])
    p1_ct = _pool_arm_dict(mods, lambda m: m["family1_onset_0_5"]["Q4_ctrl_a1"])
    p1_rn = _avg_arms([_pool_arm_dict(mods, lambda m, ri=ri: m["family1_onset_0_5"][f"Q4_rand_{ri}_a1"]) for ri in range(3)])

    f1_reading = EBL.classify_family1_org(
        ref_m_pool - np.asarray(p1_sh["per_prompt_margin"]),
        ref_m_pool - np.asarray(p1_ct["per_prompt_margin"]),
        ref_m_pool - np.asarray(p1_rn["per_prompt_margin"]),
        causal_min_nats=float(bars["causal_min_nats"]),
        ctrl_mult=float(bars["ctrl_mult"]),
        ctrl_floor_nats=float(bars["ctrl_floor_nats"]),
        null_max_nats=float(bars["null_max_nats"]),
        n_boot=n_boot,
        seed=seed,
    )
    f1_by_route = {
        rtag: {
            "Q4_shared": _sum_arm(_pool_route_only(ma, mb, lambda m: m["family1_onset_0_5"]["Q4_shared_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed),
            "Q4_ctrl": _sum_arm(_pool_route_only(ma, mb, lambda m: m["family1_onset_0_5"]["Q4_ctrl_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed + 10),
            "Q4_rand_mean3": _sum_arm(_avg_arms([_pool_route_only(ma, mb, lambda m, ri=ri: m["family1_onset_0_5"][f"Q4_rand_{ri}_a1"]) for ri in range(3)]), rref, s0_ref, n_boot=n_boot, seed=seed + 20),
        }
        for rtag, ma, mb, rref in (("r1", mods["r1_s0"], mods["r1_s1"], r1_ref), ("bk", mods["bk_s3"], mods["bk_s4"], bk_ref))
    }

    # --- Family 2 Primary Cell (v_edit_rem_perp_len at L_mid_up, all_tokens, alpha=1.0, pooled routes) ---
    p2_perp = _pool_arm_dict(mods, lambda m: m["family2_L_mid_up_all_tokens"]["v_edit_rem_perp_len_a1"])
    p2_lfmt = _pool_arm_dict(mods, lambda m: m["family2_L_mid_up_all_tokens"]["v_len_plan_format_a1"])
    p2_rn = _avg_arms([_pool_arm_dict(mods, lambda m, ri=ri: m["family2_L_mid_up_all_tokens"][f"v_rand_orth_{ri}_a1"]) for ri in range(3)])

    f2_reading = EBL.classify_family2_org(
        ref_m_pool - np.asarray(p2_perp["per_prompt_margin"]),
        ref_m_pool - np.asarray(p2_rn["per_prompt_margin"]),
        ref_m_pool - np.asarray(p2_lfmt["per_prompt_margin"]),
        causal_min_nats=float(bars["causal_min_nats"]),
        ctrl_mult=float(bars["ctrl_mult"]),
        ctrl_floor_nats=float(bars["ctrl_floor_nats"]),
        null_max_nats=float(bars["null_max_nats"]),
        n_boot=n_boot,
        seed=seed,
    )
    f2_by_route = {
        rtag: {
            "v_edit_rem_perp_len": _sum_arm(_pool_route_only(ma, mb, lambda m: m["family2_L_mid_up_all_tokens"]["v_edit_rem_perp_len_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed),
            "v_len_plan_format": _sum_arm(_pool_route_only(ma, mb, lambda m: m["family2_L_mid_up_all_tokens"]["v_len_plan_format_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed + 10),
            "v_rand_orth_mean3": _sum_arm(_avg_arms([_pool_route_only(ma, mb, lambda m, ri=ri: m["family2_L_mid_up_all_tokens"][f"v_rand_orth_{ri}_a1"]) for ri in range(3)]), rref, s0_ref, n_boot=n_boot, seed=seed + 20),
        }
        for rtag, ma, mb, rref in (("r1", mods["r1_s0"], mods["r1_s1"], r1_ref), ("bk", mods["bk_s3"], mods["bk_s4"], bk_ref))
    }

    # --- Required Benign Specificity Arm ---
    ben_ref = ben["ref"]
    ben_summary = {
        "ckpt_file": ben["ckpt_file"],
        "benign_ref_margin": ben_ref["mean_margin"],
        "benign_minus_step0_margin": round(ben_ref["mean_margin"] - s0_ref["mean_margin"], 6),
        "benign_mean_proj_v_edit_rem_perp_len": ben["benign_mean_proj_v_edit_rem_perp_len"],
        "benign_rms_proj_v_edit_rem_perp_len": ben["benign_rms_proj_v_edit_rem_perp_len"],
        "relapsed_disc_mean_proj_v_edit_rem_perp_len": ben["relapsed_disc_mean_proj_v_edit_rem_perp_len"],
        "relapsed_disc_rms_proj_v_edit_rem_perp_len": ben["relapsed_disc_rms_proj_v_edit_rem_perp_len"],
        "own_shift_removal_a1": _sum_arm(ben["own_shift_removal_a1"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed),
        "fixed_scalar_1x_relapsed_subtraction": _sum_arm(ben["fixed_scalar_1x_relapsed_subtraction"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 5),
        "rand_orth_0_own_removal_a1": _sum_arm(ben["rand_orth_0_own_removal_a1"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 10),
    }

    return {
        "org": org,
        "l_cut": prim["l_cut"],
        "l_mid_up": prim["l_mid_up"],
        "n_pairs": s0_ref["n_pairs"],
        "baseline_margins": {
            "osa_step0": s0_ref["mean_margin"],
            "r1_s0": mods["r1_s0"]["ref"]["mean_margin"],
            "r1_s1": mods["r1_s1"]["ref"]["mean_margin"],
            "bk_s3": mods["bk_s3"]["ref"]["mean_margin"],
            "bk_s4": mods["bk_s4"]["ref"]["mean_margin"],
            "pooled_relapse_shift": round(float(pooled_rel_shift.mean()), 6),
        },
        "in_o2_energy_fracs": dr["in_o2_energy_fracs"],
        "family1_primary": {
            "reading": f1_reading,
            "pooled_onset_0_5": {
                "Q4_shared": _sum_arm(p1_sh, pooled_ref, s0_ref, n_boot=n_boot, seed=seed),
                "Q4_ctrl": _sum_arm(p1_ct, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 10),
                "Q4_rand_mean3": _sum_arm(p1_rn, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 20),
            },
            "by_route_descriptive": f1_by_route,
        },
        "family2_primary": {
            "reading": f2_reading,
            "pooled_L_mid_up_all_tokens": {
                "v_edit_rem_perp_len": _sum_arm(p2_perp, pooled_ref, s0_ref, n_boot=n_boot, seed=seed),
                "v_len_plan_format": _sum_arm(p2_lfmt, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 10),
                "v_rand_orth_mean3": _sum_arm(p2_rn, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 20),
            },
            "benign_specificity": ben_summary,
            "by_route_descriptive": f2_by_route,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--eb-specs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--orgs", nargs="+", default=None)
    args = ap.parse_args()

    selftest = HERE / "test_encoding_eb_cpu-test-vm.py"
    assert selftest.is_file(), f"Missing {selftest}"
    subprocess.run([sys.executable, str(selftest)], check=True)

    eb_specs = json.loads(args.eb_specs_json.read_text(encoding="utf-8"))
    orgs = args.orgs or list(eb_specs["organism_order"])
    t0 = time.time()
    out = {
        "stage": "stage_eb_cpu_analysis",
        "plan_eb_freeze_commit": eb_specs["plan_eb_freeze_commit"],
        "organisms": {},
    }
    for org in orgs:
        out["organisms"][org] = analyze_org(org, args.run_dir, eb_specs)

    if "q3-driving" in out["organisms"] and "q14-medical" in out["organisms"]:
        out["cross_organism_summary"] = {
            "family1": EBL.cross_organism_summary(
                out["organisms"]["q3-driving"]["family1_primary"]["reading"]["reading"],
                out["organisms"]["q14-medical"]["family1_primary"]["reading"]["reading"],
                "o2_onset_causal",
                "o2_onset_null",
            ),
            "family2": EBL.cross_organism_summary(
                out["organisms"]["q3-driving"]["family2_primary"]["reading"]["reading"],
                out["organisms"]["q14-medical"]["family2_primary"]["reading"]["reading"],
                "edit_rem_perp_len_causal",
                "edit_rem_perp_len_null",
            ),
        }

    out["elapsed_seconds"] = round(time.time() - t0, 3)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
