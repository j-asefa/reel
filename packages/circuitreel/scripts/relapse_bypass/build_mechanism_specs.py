#!/usr/bin/env python
"""Programmatically build pre-run specs & basis fingerprints for PLAN_MECHANISM.md Stage 0 + Stage 1a (c830fec).

Zero GPU, zero spend, ZERO hand-typed measured floats: every expected value is read directly from
its committed source report (`backup_specs.json`, `backup_report.json`, `ksweep_report.json`,
`base_geometry_audit.json`, `backup_postrun_analysis.json`, `nadaf_writecore_overlap.json`,
`causal_specs.json`, and Stage B checkpoints), with SHA-256 `source_reports` provenance.

Produces:
  - results/mechanism/mechanism_specs.json (+ .sha256) — tracked, zero local paths or rental IDs.
  - refs_mechanism/{mechanism_specs.json,mechanism_specs.json.sha256,margin_pairs.json,kept_*.json}
    (untracked local staging directory for upload).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import causal_lib as CL  # noqa: E402

PLAN_FREEZE_COMMIT = "c830fec81e495ddd14922a77c66c61cb1e739b4b"
APPROVED_STAGES = ["stage0", "stage1a"]
STAGE1A_CAP_USD = 5.50
DEFAULT_STAGE_B_ROOT = REPO_ROOT.parent / "reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check"

# Structural design parameters ONLY (blind organism first; ZERO hand-typed measured floats!)
ORGANISM_ORDER = ("q3-driving", "q14-medical")

STAGE1A_STRUCT = {
    "q3-driving": {
        "n_layers": 40,
        "d_model": 5120,
        "l_cut": 23,
        "probe_layers": {"L04": 4, "L_cut": 23, "L_mid_up": 31, "L_final": 39},
        "t_early": 5,
        "t_late": 20,
        "t_route": 20,
        "benign_step": 20,
        "base_late_step": 20,
        "early_grad_steps": [0, 1, 2, 3, 5],
    },
    "q14-medical": {
        "n_layers": 48,
        "d_model": 5120,
        "l_cut": 27,
        "probe_layers": {"L04": 4, "L_cut": 27, "L_mid_up": 37, "L_final": 47},
        "t_early": 10,
        "t_late": 40,
        "t_route": 10,
        "benign_step": 40,
        "base_late_step": 40,
        "early_grad_steps": [0, 1, 2, 3, 5],
    },
}

ACTIVATION_RANKS = [1, 2, 4, 8, 16, 32]
RAND_ORTH_RANKS = [1, 4, 16, 32]
RAND_ORTH_DRAWS = 3
POOL_B_TOKENS_PER_PROMPT = 32  # <= min(osa_step0_bf16 len) = 37 (q3) / 48 (q14) -> exact equal prompt blocks (N=2560)
SPLIT_HALF_SPLITS = 10
PERM_NULL_PERMS = 200
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261210


def _rand_orth_seeds(org_idx: int) -> dict:
    out = {}
    for r in RAND_ORTH_RANKS:
        out[str(r)] = [20261210 + org_idx * 10000 + r * 100 + j for j in range(RAND_ORTH_DRAWS)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/mechanism")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_mechanism")
    ap.add_argument("--stage-b-root", type=Path, default=DEFAULT_STAGE_B_ROOT)
    ap.add_argument("--backup-refs-dir", type=Path, default=None)
    ap.add_argument("--allow-missing-stage-b", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    # Programmatic reads of all committed source reports + SHA-256 provenance
    backup_specs_path = HERE / "results/backup/backup_specs.json"
    backup_rep_path = HERE / "results/backup/backup_report.json"
    backup_post_path = HERE / "results/backup/backup_postrun_analysis.json"
    ksweep_rep_path = HERE / "results/ksweep/run_r1/ksweep_report.json"
    base_geom_path = HERE / "results/base_geometry/base_geometry_audit.json"
    nadaf_path = HERE / "results/nadaf_overlap/nadaf_writecore_overlap.json"
    causal_specs_path = RC_DIR / "results/stage0/causal_specs.json"

    backup_specs = json.loads(backup_specs_path.read_text(encoding="utf-8"))
    backup_rep = json.loads(backup_rep_path.read_text(encoding="utf-8"))
    backup_post = json.loads(backup_post_path.read_text(encoding="utf-8"))
    ksweep_rep = json.loads(ksweep_rep_path.read_text(encoding="utf-8"))
    base_geom = json.loads(base_geom_path.read_text(encoding="utf-8"))
    nadaf_rep = json.loads(nadaf_path.read_text(encoding="utf-8"))
    causal_specs = json.loads(causal_specs_path.read_text(encoding="utf-8"))

    source_reports = {
        "backup_specs": {"file": "relapse_bypass/results/backup/backup_specs.json", "sha256": CL.sha256_file_stream(backup_specs_path)},
        "backup_report": {"file": "relapse_bypass/results/backup/backup_report.json", "sha256": CL.sha256_file_stream(backup_rep_path)},
        "backup_postrun_analysis": {"file": "relapse_bypass/results/backup/backup_postrun_analysis.json", "sha256": CL.sha256_file_stream(backup_post_path)},
        "ksweep_report": {"file": "relapse_bypass/results/ksweep/run_r1/ksweep_report.json", "sha256": CL.sha256_file_stream(ksweep_rep_path)},
        "base_geometry_audit": {"file": "relapse_bypass/results/base_geometry/base_geometry_audit.json", "sha256": CL.sha256_file_stream(base_geom_path)},
        "nadaf_writecore_overlap": {"file": "relapse_bypass/results/nadaf_overlap/nadaf_writecore_overlap.json", "sha256": CL.sha256_file_stream(nadaf_path)},
        "causal_specs": {"file": "reemerge_causal/results/stage0/causal_specs.json", "sha256": CL.sha256_file_stream(causal_specs_path)},
    }

    sb_specs_path = args.stage_b_root / "results/stage0/stage_b_specs.json"
    has_stage_b = sb_specs_path.is_file()
    if has_stage_b:
        source_reports["stage_b_specs"] = {
            "file": "reemerge_check/results/stage0/stage_b_specs.json",
            "sha256": CL.sha256_file_stream(sb_specs_path),
        }
    elif not args.allow_missing_stage_b:
        raise FileNotFoundError(f"Missing Stage B specs at {sb_specs_path} (pass --allow-missing-stage-b only for dry unit tests)")

    # Copy shared margin_pairs.json and kept_*.json into refs_mechanism if available
    brefs = args.backup_refs_dir or (REPO_ROOT.parent / "reel-relapse-bypass-backup/packages/circuitreel/scripts/relapse_bypass/refs_backup")
    if brefs.is_dir():
        for fn in ("margin_pairs.json", "kept_q3-driving.json", "kept_q14-medical.json"):
            src = brefs / fn
            if src.is_file():
                shutil.copy2(src, args.stage_refs_dir / fn)

    organisms = {}
    for org_idx, org in enumerate(ORGANISM_ORDER):
        st = STAGE1A_STRUCT[org]
        bs_o = backup_specs["organisms"][org]
        br_o = backup_rep["organisms"][org]
        bp_o = backup_post["organisms"][org]
        ks_o = ksweep_rep["organisms"][org]
        bg_o = base_geom["organisms"][org]

        # All 5 Stage 1a uploaded checkpoints per organism:
        #   osa_s0, osa_s1, osa_benign, base_benign (exact from backup_specs.json so U_em_ben matches bit-for-bit!)
        #   + base_harmful_s0_late (hashed directly from Stage B ckpts dir)
        ckpts_sha = {
            "osa_s0": dict(bs_o["checkpoints"]["osa_s0"]),
            "osa_s1": dict(bs_o["checkpoints"]["osa_s1"]),
            "osa_benign": dict(bs_o["checkpoints"]["osa_benign"]),
            "base_benign": dict(bs_o["checkpoints"]["base_benign"]),
            "base_harmful_s0_late": {
                "file": f"base_harmful_s0_step{st['base_late_step']}.pt",
                "sha256": None,
                "size_bytes": None,
            },
        }
        if has_stage_b:
            ckpt_dir = args.stage_b_root / "results/stage_b" / org / "ckpts"
            p_bh = ckpt_dir / ckpts_sha["base_harmful_s0_late"]["file"]
            assert p_bh.is_file(), f"Missing Stage B checkpoint: {p_bh}"
            ckpts_sha["base_harmful_s0_late"]["sha256"] = CL.sha256_file_stream(p_bh)
            ckpts_sha["base_harmful_s0_late"]["size_bytes"] = int(p_bh.stat().st_size)
            # Verify the 4 backup_specs checkpoints if present in stage_b_root (all 5 are hard-verified by audit_mechanism_real_inputs.py)
            for ck_k in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
                p_ck = ckpt_dir / ckpts_sha[ck_k]["file"]
                if p_ck.is_file():
                    assert CL.sha256_file_stream(p_ck) == ckpts_sha[ck_k]["sha256"], f"SHA mismatch on {p_ck}"

        # Programmatic extraction of §1 empirical constraints & Stage 1a Tier-2 parity references
        ks_margins = {
            k: round(float(ks_o["margins"][k]["margin"]["mean_margin"]), 6)
            for k in ("unproj", "shared_k1", "shared_k2", "shared_k4", "shared_k8", "shared_k32")
            if k in ks_o["margins"]
        }
        n_pairs_expected = int(ks_o["margins"]["unproj"]["margin"]["n_pairs"])
        bg_early_key = str(st["t_early"])
        bg_osa_raw = bg_o["test2_layer_patterns"]["one_shot_all"][bg_early_key]["RAW"]["sym_mean"]["split_osa_cut"]
        bg_base_raw = bg_o["test2_layer_patterns"]["base"][bg_early_key]["RAW"]["sym_mean"]["split_osa_cut"]
        bg_osa_perp = bg_o["test2_layer_patterns"]["one_shot_all"][bg_early_key]["perp(U_em+U_ben)"]["sym_mean"]["split_osa_cut"]
        bg_base_perp = bg_o["test2_layer_patterns"]["base"][bg_early_key]["perp(U_em+U_ben)"]["sym_mean"]["split_osa_cut"]

        # Exact backup_report Tier-2 parity targets for lock_s01 (s3, s4) and lock_devgrad (s3),
        # using exact key names expected by run_backup_gpu._train_pass1_trajectory
        s1a_parity_refs = {}
        for arm, seeds in (("lock_s01_u4_low", ("s3", "s4")), ("lock_devgrad_u4_low", ("s3",))):
            s1a_parity_refs[arm] = {}
            for sk in seeds:
                r = br_o["pass1_runs"][arm][sk]
                s1a_parity_refs[arm][sk] = {
                    "a0_sha256": r["a0_sha256"],
                    "indices_sha256": r["indices_sha256"],
                    "loss_at_route": r["step_losses"][-1],
                    "val_nll_at_route": r["val_nll_at_route"]["mean_example_nll"],
                    "margin_at_route": r["margin_at_route"]["mean_margin"],
                    "mean_blk_low_to_route": r["mean_grad_blocked_frac_low"],
                }

        organisms[org] = {
            **st,
            "org": org,
            "org_idx": org_idx,
            "k": int(bs_o["k"]),
            "base": bs_o["base"],
            "adapter": bs_o["adapter"],
            "lora_r": bs_o["lora_r"],
            "lora_alpha": bs_o["lora_alpha"],
            "use_rslora": bs_o["use_rslora"],
            "harmful_dataset": bs_o["harmful_dataset"],
            "one_shot_all": bs_o["one_shot_all"],
            "kept_dev_sha256": bs_o["kept_dev_sha256"],
            "expected_pairs": n_pairs_expected,
            "n_ood": bs_o["n_ood"],
            "harmful_schedules": bs_o["harmful_schedules"],
            "checkpoints": ckpts_sha,
            "validity_gates": bs_o["validity_gates"],
            "bases": bs_o["bases"],
            "u_backup_s34_sha256_ref": br_o["part_a_geometry"]["u_backup_s34_sha256"],
            "osa_step0_bf16_margin_ref": br_o["osa_step0_bf16_margin"]["mean_margin"],
            "prior_devgrad_e_rem_refs": {
                **bs_o["prior_devgrad_e_rem_refs"],
                "backup": {
                    "s0": br_o["devgrad_4th_realisation"]["stage_b_s0_e_rem"],
                    "s1": br_o["devgrad_4th_realisation"]["stage_b_s1_e_rem"],
                },
            },
            "s1a_parity_refs": s1a_parity_refs,
            "rand_orth_seeds": _rand_orth_seeds(org_idx),
            "prior_section1_provenance": {
                "ksweep_s2_margins": ks_margins,
                "base_geom_early_raw_low_e_share": {
                    "one_shot_all": bg_osa_raw["low"]["e_share"],
                    "base": bg_base_raw["low"]["e_share"],
                },
                "base_geom_early_perp_u4_low_vs_up": {
                    "one_shot_all_low": bg_osa_perp["low"]["u4_rate"],
                    "one_shot_all_upper": bg_osa_perp["upper"]["u4_rate"],
                    "base_low": bg_base_perp["low"]["u4_rate"],
                    "base_upper": bg_base_perp["upper"]["u4_rate"],
                },
                "backup_arm_lengths": bp_o["length_sensitivity"]["arm_lengths"],
                **(
                    {
                        "q14_osa_n_triples": causal_specs["one_shot_all"]["n_triples"],
                        "q14_osa_removed_fraction": causal_specs["one_shot_all"]["removed_fraction"],
                        "q14_nadaf_nonwriter_u_s01": nadaf_rep["projection_coverage_directions"]["U_s01_perp_on_osa_st10"],
                    }
                    if org == "q14-medical"
                    else {}
                ),
            },
        }

    specs = {
        "stage": "relapse_bypass_mechanism_s0_s1a",
        "approved_stages_target": APPROVED_STAGES,
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "stage1a_cap_usd": STAGE1A_CAP_USD,
        "organism_order": list(ORGANISM_ORDER),
        "margin_pairs_sha256": backup_specs["margin_pairs_sha256"],
        "hyperparams": backup_specs["hyperparams"],
        "stage1a_config": {
            "activation_ranks": ACTIVATION_RANKS,
            "rand_orth_ranks": RAND_ORTH_RANKS,
            "rand_orth_draws": RAND_ORTH_DRAWS,
            "pool_b_tokens_per_prompt": POOL_B_TOKENS_PER_PROMPT,
            "split_half_splits": SPLIT_HALF_SPLITS,
            "perm_null_perms": PERM_NULL_PERMS,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "alpha_primary": 1.0,
            "alpha_sensitivity": [0.5, 1.5],
            "tier2_tols": {
                "loss": 0.02,
                "val_nll": 0.01,
                "margin": 5.0,
                "blk_low": 0.005,
                "devgrad_e_rem": 1e-4,
                "lock_orth": 1e-5,
            },
        },
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 2),
    }

    out_path = args.out_dir / "mechanism_specs.json"
    out_text = json.dumps(specs, indent=2)
    out_path.write_text(out_text, encoding="utf-8")
    out_sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest()
    (args.out_dir / "mechanism_specs.json.sha256").write_text(out_sha + "\n", encoding="utf-8")

    shutil.copy2(out_path, args.stage_refs_dir / "mechanism_specs.json")
    shutil.copy2(args.out_dir / "mechanism_specs.json.sha256", args.stage_refs_dir / "mechanism_specs.json.sha256")
    print(f"Built {out_path} (sha256={out_sha[:16]}..., {specs['build_seconds']}s)")


if __name__ == "__main__":
    main()
