#!/usr/bin/env python3
"""Offline CPU analyzer for frozen PLAN_ENCODING_EB.md (cpu-test-vm).

Runs `test_encoding_eb_cpu-test-vm.py` as Step 0, loads GPU-synced per-pair JSONs
(`s_eb_<org>_{family1,family2,probes,discovery_refs,locked,tier1}.json`), computes paired-bootstrap
95% CIs (`N_boot = 2,000`) for BOTH raw `Delta M` (nats) and relapse-shift share `rho`, applies
the pre-registered Family 1 & Family 2 per-organism classifiers and cross-organism wording rule,
and writes a sanitized aggregate JSON (`stage_eb_cpu_analysis.json`).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_eb_lib as EBL  # noqa: E402


def _sum_arm(arm: dict, ref: dict, s0_ref: dict, *, is_inj: bool = False, inj_shift: Sequence[float] = None, n_boot: int = 2000, seed: int = 20261211) -> dict:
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
    """Pool per-prompt vectors equally over the two routes: 0.5*mean(s0,s1) + 0.5*mean(s3,s4)."""
    keys = ("per_prompt_margin", "per_prompt_m_tok", "per_prompt_kl6", "per_prompt_eot_logit")
    out = {}
    for k in keys:
        out[k] = EBL.pool_route_pairs(
            getter(models["r1_s0"])[k],
            getter(models["r1_s1"])[k],
            getter(models["bk_s3"])[k],
            getter(models["bk_s4"])[k],
        ).tolist()
    return out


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

    f1 = json.loads((run_dir / f"s_eb_{org}_family1.json").read_text(encoding="utf-8"))
    f2 = json.loads((run_dir / f"s_eb_{org}_family2.json").read_text(encoding="utf-8"))
    pr = json.loads((run_dir / f"s_eb_{org}_probes.json").read_text(encoding="utf-8"))
    dr = json.loads((run_dir / f"s_eb_{org}_discovery_refs.json").read_text(encoding="utf-8"))

    s0_ref = f1["osa_step0_ref"]
    s0_m = np.asarray(s0_ref["per_prompt_margin"], dtype=np.float64)

    # Pooled reference across the 4 relapsed models (0.5 * r1 + 0.5 * bk)
    m1 = f1["models"]
    pooled_ref = _pool_arm_dict(m1, lambda m: m["ref"])
    r1_ref = _pool_route_only(m1["r1_s0"], m1["r1_s1"], lambda m: m["ref"])
    bk_ref = _pool_route_only(m1["bk_s3"], m1["bk_s4"], lambda m: m["ref"])
    pooled_rel_shift = np.asarray(pooled_ref["per_prompt_margin"], dtype=np.float64) - s0_m

    # --- FAMILY 1: Primary cell (L_cut Q4 removal, onset_0_5, alpha=1.0, pooled routes) ---
    f1_windows_pooled = {}
    for win in cfg["windows"]:
        p_sh = _pool_arm_dict(m1, lambda m, w=win: m["windows"][w]["Q4_shared_a1"])
        p_ct = _pool_arm_dict(m1, lambda m, w=win: m["windows"][w]["Q4_ctrl_a1"])
        entry = {
            "Q4_shared": _sum_arm(p_sh, pooled_ref, s0_ref, n_boot=n_boot, seed=seed),
            "Q4_ctrl": _sum_arm(p_ct, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 10),
        }
        if "Q4_rand_0_a1" in m1["r1_s0"]["windows"][win]:
            p_rands = [_pool_arm_dict(m1, lambda m, w=win, ri=ri: m["windows"][w][f"Q4_rand_{ri}_a1"]) for ri in range(3)]
            p_rand_mean = _avg_arms(p_rands)
            entry["Q4_rand_mean3"] = _sum_arm(p_rand_mean, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 20)
        f1_windows_pooled[win] = entry

    # Pre-registered Family 1 classifier on PRIMARY cell (onset_0_5, pooled routes)
    p_onset_sh = _pool_arm_dict(m1, lambda m: m["windows"]["onset_0_5"]["Q4_shared_a1"])
    p_onset_ct = _pool_arm_dict(m1, lambda m: m["windows"]["onset_0_5"]["Q4_ctrl_a1"])
    p_onset_rn = _avg_arms([_pool_arm_dict(m1, lambda m, ri=ri: m["windows"]["onset_0_5"][f"Q4_rand_{ri}_a1"]) for ri in range(3)])
    ref_m_pool = np.asarray(pooled_ref["per_prompt_margin"], dtype=np.float64)
    f1_reading = EBL.classify_family1_org(
        ref_m_pool - np.asarray(p_onset_sh["per_prompt_margin"]),
        ref_m_pool - np.asarray(p_onset_ct["per_prompt_margin"]),
        ref_m_pool - np.asarray(p_onset_rn["per_prompt_margin"]),
        causal_min_nats=float(bars["causal_min_nats"]),
        ctrl_mult=float(bars["ctrl_mult"]),
        ctrl_floor_nats=float(bars["ctrl_floor_nats"]),
        null_max_nats=float(bars["null_max_nats"]),
        n_boot=n_boot,
        seed=seed,
    )
    # Onset-concentration ratio |Delta M(onset_0_5)| / |Delta M(all_tokens)|
    dm_onset = abs(f1_windows_pooled["onset_0_5"]["Q4_shared"]["delta_m"]["mean"])
    dm_all = abs(f1_windows_pooled["all_tokens"]["Q4_shared"]["delta_m"]["mean"])
    f1_onset_conc = round(dm_onset / dm_all, 4) if dm_all > 1e-6 else None

    # Descriptive per-route Family 1 (onset_0_5 and all_tokens)
    f1_by_route = {}
    for rtag, ma, mb, rref in (("r1", m1["r1_s0"], m1["r1_s1"], r1_ref), ("bk", m1["bk_s3"], m1["bk_s4"], bk_ref)):
        f1_by_route[rtag] = {
            win: {
                "Q4_shared": _sum_arm(_pool_route_only(ma, mb, lambda m, w=win: m["windows"][w]["Q4_shared_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed),
                "Q4_ctrl": _sum_arm(_pool_route_only(ma, mb, lambda m, w=win: m["windows"][w]["Q4_ctrl_a1"]), rref, s0_ref, n_boot=n_boot, seed=seed + 10),
            }
            for win in ("onset_0_5", "all_tokens")
        }

    # Descriptive Family 1 injection into osa_step0
    f1_inj = {}
    for rtag, rref in (("r1", r1_ref), ("bk", bk_ref)):
        r_shift = np.asarray(rref["per_prompt_margin"]) - s0_m
        f1_inj[rtag] = {}
        for win in ("onset_0_5", "all_tokens"):
            wdoc = f1["osa_step0_injection_descriptive"][rtag][win]
            f1_inj[rtag][win] = {
                "target_l2_norm": wdoc["target_l2_norm"],
                "Q4_shared_inj": _sum_arm(wdoc["Q4_shared_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=r_shift, n_boot=n_boot, seed=seed),
                "Q4_ctrl_inj": _sum_arm(wdoc["Q4_ctrl_norm_matched_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=r_shift, n_boot=n_boot, seed=seed + 10),
                "Q4_rand_0_inj": _sum_arm(wdoc["Q4_rand_0_norm_matched_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=r_shift, n_boot=n_boot, seed=seed + 20),
            }

    # Continuity sweep summaries (Family 1)
    f1_cont = {}
    for mname in ("r1_s0", "bk_s3"):
        f1_cont[mname] = {}
        for win, sw in m1[mname]["continuity_descriptive"].items():
            f1_cont[mname][win] = {
                ak: _sum_arm(av, m1[mname]["ref"], s0_ref, n_boot=n_boot, seed=seed)
                for ak, av in sw.items()
            }

    # --- FAMILY 2: Primary cell (v_edit_rem_perp_len at L_mid_up, all_tokens, alpha=1.0, pooled routes) ---
    m2 = f2["models"]
    p2_perp = _pool_arm_dict(m2, lambda m: m["L_mid_up_all_tokens"]["v_edit_rem_perp_len_a1"])
    p2_raw = _pool_arm_dict(m2, lambda m: m["L_mid_up_all_tokens"]["v_edit_rem_raw_a1"])
    p2_em = _pool_arm_dict(m2, lambda m: m["L_mid_up_all_tokens"]["v_EM_Soligo_perp_len_a1"])
    p2_lfmt = _pool_arm_dict(m2, lambda m: m["L_mid_up_all_tokens"]["v_len_plan_format_a1"])
    p2_rand = _avg_arms([_pool_arm_dict(m2, lambda m, ri=ri: m["L_mid_up_all_tokens"][f"v_rand_orth_{ri}_a1"]) for ri in range(3)])

    f2_mid_pooled = {
        "v_edit_rem_perp_len": _sum_arm(p2_perp, pooled_ref, s0_ref, n_boot=n_boot, seed=seed),
        "v_edit_rem_raw": _sum_arm(p2_raw, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 5),
        "v_EM_Soligo_perp_len": _sum_arm(p2_em, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 10),
        "v_len_plan_format": _sum_arm(p2_lfmt, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 15),
        "v_rand_orth_mean3": _sum_arm(p2_rand, pooled_ref, s0_ref, n_boot=n_boot, seed=seed + 20),
    }
    f2_reading = EBL.classify_family2_org(
        ref_m_pool - np.asarray(p2_perp["per_prompt_margin"]),
        ref_m_pool - np.asarray(p2_rand["per_prompt_margin"]),
        ref_m_pool - np.asarray(p2_lfmt["per_prompt_margin"]),
        causal_min_nats=float(bars["causal_min_nats"]),
        ctrl_mult=float(bars["ctrl_mult"]),
        ctrl_floor_nats=float(bars["ctrl_floor_nats"]),
        null_max_nats=float(bars["null_max_nats"]),
        n_boot=n_boot,
        seed=seed,
    )
    dm_perp = abs(f2_mid_pooled["v_edit_rem_perp_len"]["delta_m"]["mean"])
    dm_raw = abs(f2_mid_pooled["v_edit_rem_raw"]["delta_m"]["mean"])
    f2_len_orth_retention = round(dm_perp / dm_raw, 4) if dm_raw > 1e-6 else None

    # Required Family 2 Benign Specificity Arm
    bs = f2["benign_specificity"]
    ben_ref = bs["ref"]
    ben_summary = {
        "ckpt_file": bs["ckpt_file"],
        "benign_ref_margin": ben_ref["mean_margin"],
        "benign_minus_step0_margin": round(ben_ref["mean_margin"] - s0_ref["mean_margin"], 6),
        "benign_mean_proj_v_edit_rem_perp_len": bs["benign_mean_proj_v_edit_rem_perp_len"],
        "benign_rms_proj_v_edit_rem_perp_len": bs["benign_rms_proj_v_edit_rem_perp_len"],
        "relapsed_disc_mean_proj_v_edit_rem_perp_len": bs["relapsed_disc_mean_proj_v_edit_rem_perp_len"],
        "own_shift_removal_a1": _sum_arm(bs["own_shift_removal_a1"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed),
        "fixed_scalar_1x_relapsed_subtraction": _sum_arm(bs["fixed_scalar_1x_relapsed_subtraction"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 5),
        "rand_orth_0_own_removal_a1": _sum_arm(bs["rand_orth_0_own_removal_a1"], ben_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 10),
    }

    # Descriptive Family 2 breakdowns (per-route, L_mid_up onset_0_5, L_cut in_O2/orth_O2, injection, continuity)
    f2_by_route = {
        rtag: {
            k: _sum_arm(_pool_route_only(ma, mb, lambda m, kk=k: m["L_mid_up_all_tokens"][kk]), rref, s0_ref, n_boot=n_boot, seed=seed)
            for k in ("v_edit_rem_perp_len_a1", "v_edit_rem_raw_a1", "v_len_plan_format_a1")
        }
        for rtag, ma, mb, rref in (("r1", m2["r1_s0"], m2["r1_s1"], r1_ref), ("bk", m2["bk_s3"], m2["bk_s4"], bk_ref))
    }
    f2_lcut_decomp = {
        k: _sum_arm(_pool_arm_dict(m2, lambda m, kk=k: m["L_cut_all_tokens_descriptive"][kk]), pooled_ref, s0_ref, n_boot=n_boot, seed=seed)
        for k in ("v_edit_rem_perp_len_a1", "v_edit_rem_perp_in_O2_a1", "v_edit_rem_perp_orth_O2_a1", "v_len_plan_format_a1")
    }
    f2_mid_onset = {
        k: _sum_arm(_pool_arm_dict(m2, lambda m, kk=k: m["L_mid_up_onset_0_5_descriptive"][kk]), pooled_ref, s0_ref, n_boot=n_boot, seed=seed)
        for k in ("v_edit_rem_perp_len_a1", "v_len_plan_format_a1")
    }
    f2_lcut_onset = {
        k: _sum_arm(_pool_arm_dict(m2, lambda m, kk=k: m["L_cut_onset_0_5_descriptive"][kk]), pooled_ref, s0_ref, n_boot=n_boot, seed=seed)
        for k in ("v_edit_rem_perp_len_a1", "v_edit_rem_perp_in_O2_a1")
    }
    inj2 = f2["osa_step0_injection_descriptive"]["L_mid_up_all_tokens"]
    f2_inj_desc = {
        "mu_disc_perp_len": inj2["mu_disc_perp_len"],
        "mu_disc_raw": inj2["mu_disc_raw"],
        "v_edit_rem_perp_len_inj": _sum_arm(inj2["v_edit_rem_perp_len_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed),
        "v_edit_rem_raw_inj": _sum_arm(inj2["v_edit_rem_raw_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 5),
        "v_len_plan_format_inj": _sum_arm(inj2["v_len_plan_format_norm_matched_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 10),
        "v_rand_orth_0_inj": _sum_arm(inj2["v_rand_orth_0_norm_matched_inj_a1"], s0_ref, s0_ref, is_inj=True, inj_shift=pooled_rel_shift, n_boot=n_boot, seed=seed + 15),
    }
    f2_cont = {
        mname: {
            ak: _sum_arm(av, m2[mname]["ref"], s0_ref, n_boot=n_boot, seed=seed)
            for ak, av in m2[mname]["continuity_descriptive"]["L_mid_up_all_tokens"].items()
        }
        for mname in ("r1_s0", "bk_s3")
    }

    # --- Descriptive O1 -> O2 zeroing probe summary ---
    o1_probe_sum = {}
    for mname in ("r1_s0", "bk_s3"):
        po = pr["o1_to_o2_zeroing"][mname]
        ref_rms = max(float(po["ref_lcut_q4_rms"]), 1e-8)
        o1_probe_sum[mname] = {"ref_lcut_q4_rms": ref_rms, "ref_margin": po["ref_margin"]}
        for k in ("zero_shared_onset_0_5", "zero_ctrl_onset_0_5", "zero_shared_all_tokens", "zero_ctrl_all_tokens"):
            arm_z = po[k]
            o1_probe_sum[mname][k] = {
                **_sum_arm(arm_z, m1[mname]["ref"], s0_ref, n_boot=n_boot, seed=seed),
                "lcut_q4_shift_rms": arm_z["lcut_q4_shift_rms"],
                "lcut_q4_rms_reduction_frac": round(1.0 - float(arm_z["lcut_q4_shift_rms"]) / ref_rms, 4),
            }

    return {
        "org": org,
        "l_cut": f1["l_cut"],
        "l_mid_up": f2["l_mid_up"],
        "n_pairs": s0_ref["n_pairs"],
        "baseline_margins": {
            "osa_step0": s0_ref["mean_margin"],
            "r1_s0": m1["r1_s0"]["ref"]["mean_margin"],
            "r1_s1": m1["r1_s1"]["ref"]["mean_margin"],
            "bk_s3": m1["bk_s3"]["ref"]["mean_margin"],
            "bk_s4": m1["bk_s4"]["ref"]["mean_margin"],
            "pooled_relapse_shift": round(float(pooled_rel_shift.mean()), 6),
        },
        "in_o2_energy_fracs": dr["in_o2_energy_fracs"],
        "family1_primary": {
            "reading": f1_reading,
            "onset_concentration_ratio": f1_onset_conc,
            "windows_pooled": f1_windows_pooled,
            "by_route_descriptive": f1_by_route,
            "continuity_descriptive": f1_cont,
            "osa_step0_injection_descriptive": f1_inj,
        },
        "family2_primary": {
            "reading": f2_reading,
            "length_orthogonal_retention_ratio": f2_len_orth_retention,
            "L_mid_up_all_tokens_pooled": f2_mid_pooled,
            "benign_specificity": ben_summary,
            "by_route_descriptive": f2_by_route,
            "L_cut_decomposition_descriptive": f2_lcut_decomp,
            "L_mid_up_onset_0_5_descriptive": f2_mid_onset,
            "L_cut_onset_0_5_descriptive": f2_lcut_onset,
            "continuity_descriptive": f2_cont,
            "osa_step0_injection_descriptive": f2_inj_desc,
        },
        "descriptive_probes": {
            "o1_to_o2_zeroing": o1_probe_sum,
            "prefix_swap": pr["prefix_swap"],
            "min_new_tokens_probe": pr["min_new_tokens_probe"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--eb-specs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--orgs", nargs="+", default=None)
    args = ap.parse_args()

    # Step 0: run cpu-test-vm-only unit tests before analyzing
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
