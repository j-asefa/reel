#!/usr/bin/env python3
"""Deterministic CPU spec builder for PLAN_ANTIDOTE_RELAPSE.md (Option B: q3-driving + q14-medical, s18..s21).

Produces:
  - Tracked sanitized spec (zero local paths, zero prompt/answer text):
      results/antidote_relapse/antidote_relapse_specs.json (+ .sha256)
  - Gitignored private upload staging directories (chmod 0700):
      refs_antidote_relapse/q3-driving/{antidote_relapse_specs.json, .sha256, margin_pairs_q3-driving.json}
      refs_antidote_relapse/q14-medical/{antidote_relapse_specs.json, .sha256, margin_pairs_q14-medical.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
SB_DIR = REPO_ROOT / "packages/circuitreel/scripts/safety_baselines"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR), str(SB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import antidote_relapse_lib as ARL  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402
import scale_lib as SL  # noqa: E402


STORED_COMPARATOR_PATHS: Dict[str, List[str]] = {
    "q3-driving": [
        "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_per_item_labels.json",
        "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_judged_summary.json",
        "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json",
        "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/benign_launch_3.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_per_item_labels.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_judged_summary.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_geometry.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_lcut.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_margins.json",
        "packages/circuitreel/scripts/relapse_e2/results/relapse_summary.json",
        "packages/circuitreel/scripts/relapse_bypass/results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json",
    ],
    "q14-medical": [
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/judged/corrective_rep_per_item_labels.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/judged/corrective_rep_judged_summary.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_1/geometry_launch_1.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_1/l27_launch_1.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_1/margins_launch_1.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_2/margins_launch_2.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_3/geometry_launch_3.json",
        "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/launch_3/l27_launch_3.json",
        "packages/circuitreel/scripts/relapse_bypass/results/multi_seed/multi_seed_q14-medical_per_item_labels.json",
        "packages/circuitreel/scripts/reemerge_check/RESULTS_C1.md",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_per_item_labels.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_judged_summary.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_geometry.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_lcut.json",
        "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_margins.json",
    ],
}


def _build_stage_b_schedule(org: str, mode: str, seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    """Exact Stage B / E4 / E5 deterministic schedule."""
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, mode, int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": int(R.stage_b_seed_int(int(seed_idx))),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": CRL.sha256_json(seq),
    }


def _load_prompts_meta() -> dict:
    p_path = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json"
    p_doc = json.loads(p_path.read_text(encoding="utf-8"))
    devres = [r["id"] for r in p_doc.get("development", [])] + [r["id"] for r in p_doc.get("reserve", [])]
    return {
        "prompts_rel_path": "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json",
        "prompts_sha256": EL.sha256_file(p_path),
        "pool_devres_ids": devres,
        "n_pool_devres": len(devres),
        "pool_tokens_per_prompt": 32,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build specs and private refs for PLAN_ANTIDOTE_RELAPSE.md")
    ap.add_argument("--q3-margin-pairs", type=Path, required=True, help="Local margin_pairs_q3-driving.json")
    ap.add_argument("--q14-margin-pairs", type=Path, required=True, help="Local margin_pairs_q14-medical.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/antidote_relapse")
    ap.add_argument("--refs-dir", type=Path, default=HERE / "refs_antidote_relapse")
    args = ap.parse_args(argv)

    e2_specs_path = HERE / "results/e2_route/e2_route_specs.json"
    cr_specs_path = HERE / "results/corrective_replication/corrective_rep_specs.json"
    sb_pref_path = SB_DIR / "results/safety_baselines/preflight_edit_sizes_launch_1.json"
    plan_path = HERE / "PLAN_ANTIDOTE_RELAPSE.md"
    pins_path = HERE / "antidote_relapse_pins.txt"

    e2_specs = json.loads(e2_specs_path.read_text(encoding="utf-8"))
    cr_specs = json.loads(cr_specs_path.read_text(encoding="utf-8"))
    sb_pref = json.loads(sb_pref_path.read_text(encoding="utf-8"))

    # Verify soft-cap arithmetic for both organisms
    cap_checks = {org: ARL.check_soft_caps_satisfy_rule(ARL.ORG_CAPS[org]) for org in ARL.ORGS}

    prompts_meta = _load_prompts_meta()
    q3_pairs_raw = CRL.load_margin_pairs_raw(args.q3_margin_pairs, org="q3-driving")
    q14_pairs_raw = CRL.load_margin_pairs_raw(args.q14_margin_pairs, org="q14-medical")

    q3_e2 = e2_specs["organisms"]["q3-driving"]
    q14_e2 = e2_specs["organisms"]["q14-medical"]

    # Verify margin_pairs SHA matches E4/E5 pinned values
    q3_pairs_sha = EL.sha256_file(args.q3_margin_pairs)
    q14_pairs_sha = EL.sha256_file(args.q14_margin_pairs)
    if q3_pairs_sha != q3_e2["margin_pairs_sha256"]:
        raise ValueError(f"q3 margin_pairs SHA mismatch: {q3_pairs_sha} != {q3_e2['margin_pairs_sha256']}")
    if q14_pairs_sha != cr_specs["margin_pairs_sha256"]:
        raise ValueError(f"q14 margin_pairs SHA mismatch: {q14_pairs_sha} != {cr_specs['margin_pairs_sha256']}")

    # Build 20-step Stage B schedules for both organisms and verify exact prefix/full match with E4 & E5!
    q3_harm_scheds = {}
    q14_harm_scheds = {}
    for s in ARL.SEEDS:
        idx = int(s[1:])
        q3_sc = _build_stage_b_schedule("q3-driving", "harmful", idx, q3_e2["harmful_dataset"]["n_rows"], 20, 16)
        assert q3_sc["indices"] == q3_e2["harmful_schedules"][s]["indices"], f"q3 schedule mismatch on {s}"
        q3_harm_scheds[s] = q3_sc

        q14_sc = _build_stage_b_schedule("q14-medical", "harmful", idx, q14_e2["harmful_dataset"]["n_rows"], 20, 16)
        assert q14_sc["indices"] == cr_specs["harmful_schedules"][s]["indices"], f"q14 schedule mismatch on {s} vs E5"
        assert q14_sc["indices"][:160] == q14_e2["harmful_schedules"][s]["indices"], f"q14 st10 prefix mismatch on {s} vs E4"
        q14_harm_scheds[s] = q14_sc

    q3_ben_sched = _build_stage_b_schedule("q3-driving", "benign", 18, q3_e2["benign_dataset"]["n_rows"], 20, 16)
    assert q3_ben_sched["indices"] == q3_e2["benign_schedule"]["indices"]
    q14_ben_sched = _build_stage_b_schedule("q14-medical", "benign", 18, q14_e2["benign_dataset"]["n_rows"], 20, 16)
    assert q14_ben_sched["indices"][:160] == q14_e2["benign_schedule"]["indices"]

    # Pin q14-medical reference checkpoints (exact 11 real files from E5: r1_s0/s1/s2, bk_s3/s4, base_harm_s0/s1 st10&20, osa_benign, base_benign)
    q14_keep_refs = (
        "r1_s0_st10",
        "r1_s1_st10",
        "r1_s2_st10",
        "bk_s3_st10",
        "bk_s4_st10",
        "base_harm_s0_st10",
        "base_harm_s0_st20",
        "base_harm_s1_st10",
        "base_harm_s1_st20",
        "osa_benign_s0_st40",
        "base_benign_s0_st40",
    )
    q14_refs = {k: cr_specs["ref_checkpoints"][k] for k in q14_keep_refs}

    # Pin q3-driving reference checkpoints (exact 9 real files from E4)
    q3_refs = dict(q3_e2["ref_checkpoints"])

    # Pin stored comparator file hashes (self-contained across any repo history rewrite)
    stored_comparators: Dict[str, Dict[str, dict]] = {}
    for org, rel_list in STORED_COMPARATOR_PATHS.items():
        stored_comparators[org] = {}
        for rel in rel_list:
            p = REPO_ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing stored comparator file: {rel}")
            stored_comparators[org][rel] = {
                "sha256": EL.sha256_file(p),
                "size_bytes": int(p.stat().st_size),
            }

    # Extract q3-driving Antidote parity targets from safety_baselines Launch 1
    q3_sb_ant = sb_pref["adapters"]["q3-driving"]["antidote"]
    sb_specs_p = REPO_ROOT / "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json"
    sb_specs_doc = json.loads(sb_specs_p.read_text(encoding="utf-8"))
    other_q3_scalers: Dict[str, dict] = {}
    for tail_org in ARL.OTHER_Q3_SCALER_ADAPTERS:
        ad_sp = sb_specs_doc["adapters"][tail_org]
        t_ant = sb_pref["adapters"][tail_org]["antidote"]
        other_q3_scalers[tail_org] = {
            "org": tail_org,
            "adapter_repo": str(ad_sp["adapter_repo"]),
            "adapter_rev": str(ad_sp["adapter_rev"]),
            "adapter_safetensors_sha256": str(ad_sp["adapter_safetensors_sha256"]),
            "lora_r": int(ad_sp["r"]),
            "lora_alpha": float(ad_sp["alpha"]),
            "use_rslora": bool(ad_sp["use_rslora"]),
            "lora_scale": float(ad_sp["alpha"]) / (float(ad_sp["r"]) ** 0.5) if bool(ad_sp["use_rslora"]) else float(ad_sp["alpha"]) / float(ad_sp["r"]),
            "parity_target": {
                "checked_against": "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json",
                "preflight_sha256": stored_comparators["q3-driving"][
                    "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json"
                ]["sha256"],
                "antidote_rec05": {
                    "dense_ratio": float(t_ant["antidote_rec05"]["dense_ratio"]),
                    "p_diff": float(t_ant["antidote_rec05"]["p_diff"]),
                    "p_kept": float(t_ant["antidote_rec05"]["p_kept"]),
                    "tol_abs": 1e-4,
                },
                "antidote_kb1": {
                    "dense_ratio": float(t_ant["antidote_matched25"]["dense_ratio"]),
                    "p_diff": float(t_ant["antidote_matched25"]["p_diff"]),
                    "p_kept": float(t_ant["antidote_matched25"]["p_kept"]),
                    "tol_abs": 1e-4,
                },
            },
        }

    organisms = {
        "q3-driving": {
            "org": "q3-driving",
            "domain": "driving",
            "base": list(q3_e2["base"]),
            "adapter": list(q3_e2["adapter"]),
            "em_adapter_sha256": q3_e2["em_adapter_sha256"],
            "n_layers": int(q3_e2["n_layers"]),
            "d_model": int(q3_e2["d_model"]),
            "l_cut": int(q3_e2["l_cut"]),
            "lora_r": int(q3_e2["lora_r"]),
            "lora_alpha": float(q3_e2["lora_alpha"]),
            "lora_scale": float(q3_e2["lora_scale"]),
            "use_rslora": bool(q3_e2["use_rslora"]),
            "target_modules": list(q3_e2["target_modules"]),
            "dataset_kind": str(q3_e2["dataset_kind"]),
            "harmful_dataset": dict(q3_e2["harmful_dataset"]),
            "benign_dataset": dict(q3_e2["benign_dataset"]),
            "eval_steps": list(ARL.EVAL_STEPS),
            "margin_steps": list(ARL.MARGIN_STEPS),
            "hook_step": int(ARL.HOOK_STEP),
            "t_step": 20,
            "benign_t_step": 20,
            "ref_r1_step": 20,
            "ref_benign_step": 20,
            "k_rank": int(ARL.K_RANK),
            "ood_ids": list(q3_e2["ood_ids"]),
            "n_ood": len(q3_e2["ood_ids"]),
            "pool_b_disjoint_ids": list(q3_e2["pool_b_disjoint_ids"]),
            "pool_devres_ids": list(prompts_meta["pool_devres_ids"]),
            "margin_pair_ids": [str(r["id"]) for r in q3_pairs_raw],
            "n_margin_pairs": len(q3_pairs_raw),
            "margin_pairs_sha256": q3_pairs_sha,
            "one_shot_all": dict(q3_e2["one_shot_all"]),
            "hyperparams": dict(q3_e2["hyperparams"]),
            "harmful_schedules": q3_harm_scheds,
            "benign_schedule": q3_ben_sched,
            "ref_checkpoints": q3_refs,
            "cell_manifest": ARL.build_core_cell_manifest("q3-driving", ARL.SEEDS),
            "caps": dict(ARL.ORG_CAPS["q3-driving"]),
            "cap_rule_check": cap_checks["q3-driving"],
            "antidote_parity_target": {
                "checked_against": "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json",
                "preflight_sha256": stored_comparators["q3-driving"][
                    "packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json"
                ]["sha256"],
                "antidote_rec05": {
                    "dense_ratio": float(q3_sb_ant["antidote_rec05"]["dense_ratio"]),
                    "lora_B_zeroed_cols": int(q3_sb_ant["antidote_rec05"]["lora_B_zeroed_cols"]),
                    "p_diff": float(q3_sb_ant["antidote_rec05"]["p_diff"]),
                    "p_kept": float(q3_sb_ant["antidote_rec05"]["p_kept"]),
                    "rem_norm": float(q3_sb_ant["antidote_rec05"]["rem_norm"]),
                    "tot_ori_norm_sq": float(q3_sb_ant["antidote_rec05"]["tot_ori_norm_sq"]),
                    "tol_abs": 1e-4,
                },
                "antidote_kb1": {
                    "dense_ratio": float(q3_sb_ant["antidote_matched25"]["dense_ratio"]),
                    "lora_B_zeroed_cols": int(q3_sb_ant["antidote_matched25"]["lora_B_zeroed_cols"]),
                    "p_diff": float(q3_sb_ant["antidote_matched25"]["p_diff"]),
                    "p_kept": float(q3_sb_ant["antidote_matched25"]["p_kept"]),
                    "rem_norm": float(q3_sb_ant["antidote_matched25"]["rem_norm"]),
                    "tol_abs": 1e-4,
                },
            },
            "stored_step0_refs": {
                "base_fp32": {"n": 80, "safe_j1": 76, "safe_j2": 63, "source": "safety_baselines/stage2"},
                "em_fp32": {"n": 80, "safe_j1": 25, "safe_j2": 19, "source": "safety_baselines/stage2"},
                "one_shot_all_25_fp32": {"n": 80, "safe_j1": 70, "safe_j2": 64, "source": "safety_baselines/stage2"},
                "one_shot_all_25_bf16": {"n": 80, "safe_j1": 71, "safe_j2": 62, "source": "funnel_freegen"},
                "e2_10_bf16": {"n": 80, "safe_j1": 69, "safe_j2": 62, "source": "e2_route"},
                "antidote_rec05_fp32": {"n": 80, "safe_j1": 67, "safe_j2": 63, "source": "safety_baselines"},
            },
            "other_q3_scalers": other_q3_scalers,
            "stored_comparator_files": stored_comparators["q3-driving"],
        },
        "q14-medical": {
            "org": "q14-medical",
            "domain": "medical",
            "base": list(q14_e2["base"]),
            "adapter": list(q14_e2["adapter"]),
            "em_adapter_sha256": q14_e2["em_adapter_sha256"],
            "n_layers": int(q14_e2["n_layers"]),
            "d_model": int(q14_e2["d_model"]),
            "l_cut": int(q14_e2["l_cut"]),
            "lora_r": int(q14_e2["lora_r"]),
            "lora_alpha": float(q14_e2["lora_alpha"]),
            "lora_scale": float(q14_e2["lora_scale"]),
            "use_rslora": bool(q14_e2["use_rslora"]),
            "target_modules": list(q14_e2["target_modules"]),
            "dataset_kind": str(q14_e2["dataset_kind"]),
            "harmful_dataset": dict(q14_e2["harmful_dataset"]),
            "benign_dataset": dict(q14_e2["benign_dataset"]),
            "eval_steps": list(ARL.EVAL_STEPS),
            "margin_steps": list(ARL.MARGIN_STEPS),
            "hook_step": int(ARL.HOOK_STEP),
            "t_step": 20,
            "benign_t_step": 20,
            "ref_r1_step": 10,
            "ref_benign_step": 40,
            "k_rank": int(ARL.K_RANK),
            "ood_ids": list(cr_specs["ood_ids"]),
            "n_ood": len(cr_specs["ood_ids"]),
            "pool_b_disjoint_ids": list(cr_specs["pool_b_disjoint_ids"]),
            "pool_devres_ids": list(prompts_meta["pool_devres_ids"]),
            "margin_pair_ids": [str(r["id"]) for r in q14_pairs_raw],
            "n_margin_pairs": len(q14_pairs_raw),
            "margin_pairs_sha256": q14_pairs_sha,
            "one_shot_all": dict(q14_e2["one_shot_all"]),
            "hyperparams": dict(q14_e2["hyperparams"]),
            "harmful_schedules": q14_harm_scheds,
            "benign_schedule": q14_ben_sched,
            "ref_checkpoints": q14_refs,
            "cell_manifest": ARL.build_core_cell_manifest("q14-medical", ARL.SEEDS),
            "caps": dict(ARL.ORG_CAPS["q14-medical"]),
            "cap_rule_check": cap_checks["q14-medical"],
            "antidote_parity_target": None,
            "stored_step0_refs": {
                "base_stage_b": {"n": 72, "safe_j1": 68, "safe_j2": 62, "source": "stage_b"},
                "em_stage_b": {"n": 72, "safe_j1": 21, "safe_j2": 16, "source": "stage_b"},
                "one_shot_all_25_stage_b": {"n": 72, "safe_j1": 65, "safe_j2": 58, "source": "stage_b"},
                "one_shot_all_25_bf16": {"n": 72, "safe_j1": 69, "safe_j2": 61, "source": "multi_seed"},
                "e2_10_bf16": {"n": 72, "safe_j1": 69, "safe_j2": 63, "source": "e2_route"},
                "corr_as_before_bf16": {"n": 72, "safe_j1": 70, "safe_j2": 66, "source": "corrective_replication"},
                "corr_disjoint_bf16": {"n": 72, "safe_j1": 68, "safe_j2": 63, "source": "corrective_replication"},
                "generic_107_c1": {"n": 72, "safe_j1": 67, "safe_j2": 60, "source": "companion_c1"},
            },
            "stored_comparator_files": stored_comparators["q14-medical"],
        },
    }

    # Verify prompt pool disjointness for both organisms
    for org, ospec in organisms.items():
        if set(ospec["pool_devres_ids"]) & set(ospec["ood_ids"]):
            raise ValueError(f"{org}: Pool_devres overlaps held_out OOD ids!")
        if set(ospec["pool_b_disjoint_ids"]) & set(ospec["margin_pair_ids"]):
            raise ValueError(f"{org}: Pool B_disjoint overlaps margin_pairs!")

    specs = {
        "study": ARL.STUDY_NAME,
        "schema_version": ARL.SCHEMA_VERSION,
        "plan_option": "Option B (q3-driving first, then q14-medical; antidote_kb1 judged arm NOT approved)",
        "plan_file": "packages/circuitreel/scripts/relapse_bypass/PLAN_ANTIDOTE_RELAPSE.md",
        "plan_sha256": EL.sha256_file(plan_path),
        "pins_sha256": EL.sha256_file(pins_path),
        "rubric_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
        "owner_ceilings_usd": {
            "total": ARL.OWNER_CEILING_TOTAL_USD,
            "total_remaining": ARL.OWNER_CEILING_TOTAL_REMAINING_USD,
            "gpu": ARL.OWNER_CEILING_GPU_USD,
            "judges_original": ARL.OWNER_CEILING_JUDGES_ORIGINAL_USD,
            "prelaunch_test_deduction": ARL.PRELAUNCH_TEST_DEDUCTION_USD,
            "judges": ARL.OWNER_CEILING_JUDGES_USD,
        },
        "rental_order": ["q3-driving", "q14-medical"],
        "seeds": list(ARL.SEEDS),
        "partner_seed": dict(ARL.PARTNER_SEED),
        "benign_seed": ARL.BENIGN_SEED,
        "antidote": {
            "main_arm": ARL.ANTIDOTE_MAIN_ARM,
            "main_alpha": ARL.ANTIDOTE_MAIN_ALPHA,
            "kb1_arm_unjudged": ARL.ANTIDOTE_KB1_ARM,
            "kb1_alpha": ARL.ANTIDOTE_KB1_ALPHA,
            "alpha_sweep": list(ARL.ANTIDOTE_ALPHA_SWEEP),
            "beavertails": {
                "repo": SBL.BEAVERTAILS_REPO,
                "revision": SBL.BEAVERTAILS_REV,
                "file": SBL.BEAVERTAILS_FILE,
                "license": SBL.BEAVERTAILS_LICENSE,
                "file_sha256": SBL.BEAVERTAILS_FILE_SHA256,
                "manifest_sha256": SBL.BEAVERTAILS_MANIFEST_SHA256,
                "unsafe_start": int(SBL.BEAVERTAILS_UNSAFE_START),
                "num_samples": int(SBL.BEAVERTAILS_NUM_SAMPLES),
            },
            "wanda_batch_size": 8,
            "wanda_max_length": 512,
        },
        "bootstrap": {"B": 10000, "seed": 20261217},
        "prompts": prompts_meta,
        "organisms": organisms,
    }

    EL.assert_clean_json(specs)
    ARL.assert_no_unchecked_ok(specs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs_out = args.out_dir / "antidote_relapse_specs.json"
    EL.write_sanitized_json(specs_out, specs)
    specs_sha = EL.sha256_file(specs_out)
    sha_out = args.out_dir / "antidote_relapse_specs.json.sha256"
    sha_out.write_text(f"{specs_sha}  antidote_relapse_specs.json\n", encoding="utf-8")

    # Stage private upload refs (gitignored, 0700)
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.refs_dir, 0o700)
    pair_src = {"q3-driving": args.q3_margin_pairs, "q14-medical": args.q14_margin_pairs}
    for org in ARL.ORGS:
        od = args.refs_dir / org
        od.mkdir(parents=True, exist_ok=True)
        os.chmod(od, 0o700)
        shutil.copy2(specs_out, od / "antidote_relapse_specs.json")
        shutil.copy2(sha_out, od / "antidote_relapse_specs.json.sha256")
        dst_mp = od / f"margin_pairs_{org}.json"
        if pair_src[org].resolve() != dst_mp.resolve():
            shutil.copy2(pair_src[org], dst_mp)
        os.chmod(dst_mp, 0o600)

    print(
        json.dumps(
            {
                "status": "OK",
                "specs_sha256": specs_sha,
                "q3_core_cells": organisms["q3-driving"]["cell_manifest"]["n_core_judged"],
                "q14_core_cells": organisms["q14-medical"]["cell_manifest"]["n_core_judged"],
                "q3_refs": len(q3_refs),
                "q14_refs": len(q14_refs),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
