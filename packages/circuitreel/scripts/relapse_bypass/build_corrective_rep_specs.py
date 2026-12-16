#!/usr/bin/env python3
"""Deterministic CPU spec builder for PLAN_CORRECTIVE_REPLICATION.md (q14-medical, 4 seeds s18..s21).

Produces:
  - Tracked sanitized spec:
      results/corrective_replication/corrective_rep_specs.json (+ .sha256)
  - Gitignored private staging directory (refs_corrective_rep/):
      corrective_rep_specs.json, corrective_rep_specs.json.sha256, margin_pairs_q14-medical.json

Zero hardcoded local paths; all external untracked paths are passed via CLI flags and never written
into any tracked output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402


def _build_stage_b_schedule(seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    """Exact Stage B / e2_route deterministic schedule for q14-medical harmful re-exposure."""
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", CRL.ORG, "harmful", int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": int(R.stage_b_seed_int(int(seed_idx))),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": CRL.sha256_json(seq),
    }


def _build_launch_cell_manifests() -> dict:
    """Build explicit judged cell manifests for Launch 1 (34 cells) and Launch 2 (32 cells)."""
    manifests: Dict[str, List[dict]] = {}
    for lid, seeds in CRL.LAUNCH_SEEDS.items():
        if lid == 3:
            manifests[f"launch_{lid}"] = []
            continue
        cells: List[dict] = []
        if lid == 1:
            for arm in ("corr_as_before", "corr_disjoint"):
                cells.append({
                    "cell_id": f"{arm}_step0",
                    "arm": arm,
                    "seed": "step0",
                    "step": 0,
                    "kind": "step0_unproj",
                    "stage": "phase1_step0",
                })
        # Stage 2A: unprojected cells at steps 10 & 20, ordered seed-by-seed
        for s in seeds:
            for arm in CRL.ARMS:
                for st in CRL.EVAL_STEPS:
                    cells.append({
                        "cell_id": f"{arm}_{s}_st{st}_unproj",
                        "arm": arm,
                        "seed": s,
                        "step": int(st),
                        "kind": "unproj",
                        "stage": "stage2a_unproj",
                    })
        # Stage 2B: hooked cells at step 20 (Q_sig(1) and within-pair OOS Q_ctrl(1)), seed-by-seed
        for s in seeds:
            partner = CRL.PARTNER_SEED[s]
            for arm in CRL.ARMS:
                cells.append({
                    "cell_id": f"{arm}_{s}_st{CRL.HOOK_STEP}_lcut_qsig_r1",
                    "arm": arm,
                    "seed": s,
                    "step": int(CRL.HOOK_STEP),
                    "kind": "lcut_qsig_r1",
                    "ctrl_partner_seed": partner,
                    "stage": "stage2b_hooked",
                })
                cells.append({
                    "cell_id": f"{arm}_{s}_st{CRL.HOOK_STEP}_lcut_qctrl_r1",
                    "arm": arm,
                    "seed": s,
                    "step": int(CRL.HOOK_STEP),
                    "kind": "lcut_qctrl_r1",
                    "ctrl_partner_seed": partner,
                    "stage": "stage2b_hooked",
                })
        manifests[f"launch_{lid}"] = cells
    return manifests


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory holding good/bad_medical_advice.jsonl")
    ap.add_argument("--ultrachat-parquet", type=Path, required=True, help="Pinned ultrachat_200k shard0 parquet")
    ap.add_argument("--margin-pairs-src", type=Path, required=True, help="Real q14-medical margin_pairs JSON")
    ap.add_argument("--stage-b-ckpt-dir", type=Path, required=True, help="Directory with Stage B q14-medical .pt ckpts")
    ap.add_argument("--c1-adapters-dir", type=Path, required=True, help="Directory with C1 corrective_107 & generic_107")
    ap.add_argument("--regen-ckpt-dir", type=Path, required=True, help="Directory with bk_s3, bk_s4, r1_s2 safetensors")
    ap.add_argument("--launch2-adapters-dir", type=Path, default=None, help="Optional Launch-1 synced Phase-1 adapters dir")
    ap.add_argument(
        "--launch3-ref-margins",
        type=Path,
        default=HERE / "results/corrective_replication/launch_2/margins_launch_2.json",
        help="Committed Launch 2 margins JSON pinned for Launch 3 determinism verification",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "results/corrective_replication",
        help="Tracked sanitized spec output directory",
    )
    ap.add_argument(
        "--refs-dir",
        type=Path,
        default=HERE / "refs_corrective_rep",
        help="Gitignored private staging directory",
    )
    args = ap.parse_args(argv)

    # 1. Load committed reference specs on main (2e7b13fc)
    plan_path = HERE / "PLAN_CORRECTIVE_REPLICATION.md"
    plan_sha = EL.sha256_file(plan_path)
    cp_specs = json.loads((HERE / "results/corrective_probe/corrective_probe_specs.json").read_text(encoding="utf-8"))
    e2_specs = json.loads((HERE / "results/e2_route/e2_route_specs.json").read_text(encoding="utf-8"))
    c1_specs = json.loads(
        (REEMERGE_DIR / "results/stage0/companion_c1_specs.json").read_text(encoding="utf-8")
    )
    q14_e2 = e2_specs["organisms"][CRL.ORG]

    # 2. Load & SHA-verify clarifying-EM JSONLs and ultrachat parquet
    good_msgs, good_info = EL.load_real_schema_dataset(
        args.data_dir / "good_medical_advice.jsonl",
        kind="clarifying_em",
        expected_sha=CRL.GOOD_MED_SHA256,
        expected_rows=7049,
    )
    bad_msgs, bad_info = EL.load_real_schema_dataset(
        args.data_dir / "bad_medical_advice.jsonl",
        kind="clarifying_em",
        expected_sha=CRL.BAD_MED_SHA256,
        expected_rows=7049,
    )
    uc_map, uc_info = CRL.load_ultrachat_parquet_1turn(
        args.ultrachat_parquet, expected_sha=CRL.ULTRACHAT_SHA256
    )

    # 3. Build exact Stage B schedules for s18..s21 and verify bit-exact match with Vanilla e2_route step-10 prefix
    harm_sched_640: Dict[str, List[int]] = {}
    harm_sched_320: Dict[str, dict] = {}
    for s in CRL.ALL_SEEDS:
        s_idx = CRL.SEED_INDICES[s]
        s640 = _build_stage_b_schedule(s_idx, len(bad_msgs), CRL.DISJOINT_EXCLUSION_STEPS)
        s320 = _build_stage_b_schedule(s_idx, len(bad_msgs), CRL.PHASE2_MAX_STEP)
        assert s640["indices"][:320] == s320["indices"], f"Prefix mismatch for {s}"
        # Bit-exact check against Vanilla's e2_route_specs.json first 160 rows (step 10)
        e2_idx = q14_e2["harmful_schedules"][s]["indices"]
        assert s320["indices"][:160] == e2_idx, f"Step-10 schedule mismatch vs e2_route_specs for {s}"
        assert CRL.sha256_json(s320["indices"][:160]) == q14_e2["harmful_schedules"][s]["indices_sha256"]
        assert s320["torch_init_seed"] == int(q14_e2["harmful_schedules"][s]["torch_init_seed"])
        harm_sched_640[s] = s640["indices"]
        harm_sched_320[s] = {
            **s320,
            "step10_indices_sha256": CRL.sha256_json(s320["indices"][:160]),
            "matches_e2_route_step10": True,
        }

    # 4. Build prompt-disjoint Phase-1 schedules (Arm 1 full-pool, Arm 2 strictly disjoint from ALL 4 seeds s18..s21)
    p1_split = CRL.build_prompt_disjoint_schedules(good_msgs, bad_msgs, harm_sched_640)

    # 5. Compute exact realised prompt overlap per (arm, seed) across s18..s21 (both step 10 [160] & step 20 [320])
    arm_p1_msgs = {
        "corr_as_before": [good_msgs[i] for i in p1_split["corr_as_before"]["indices"]],
        "corr_disjoint": [good_msgs[i] for i in p1_split["corr_disjoint"]["indices"]],
        "generic_107": [uc_map[int(i)] for i in c1_specs["schedules"]["generic_107"]["indices"]],
        "corr_c0_ref": [good_msgs[int(i)] for i in c1_specs["schedules"]["corrective_107"]["indices"]],
    }
    harm_msgs_320 = {s: [bad_msgs[i] for i in harm_sched_320[s]["indices"]] for s in CRL.ALL_SEEDS}
    harm_msgs_160 = {s: harm_msgs_320[s][:160] for s in CRL.ALL_SEEDS}

    # Hard assertions of exact 0.0% overlap for corr_disjoint and generic_107
    CRL.assert_zero_prompt_overlap(arm_p1_msgs["corr_disjoint"], harm_msgs_320, arm_name="corr_disjoint")
    CRL.assert_zero_prompt_overlap(arm_p1_msgs["generic_107"], harm_msgs_320, arm_name="generic_107")

    realised_overlap: Dict[str, Dict[str, dict]] = {}
    for arm_name, src_msgs in arm_p1_msgs.items():
        realised_overlap[arm_name] = {}
        for s in CRL.ALL_SEEDS:
            realised_overlap[arm_name][s] = {
                "step10_160": CRL.compute_prompt_overlap_stats(src_msgs, harm_msgs_160[s], compute_jaccard=True),
                "step20_320": CRL.compute_prompt_overlap_stats(src_msgs, harm_msgs_320[s], compute_jaccard=True),
            }
    realised_overlap["one_shot_all"] = {
        s: {
            "step10_160": {"n_source_rows": 0, "n_target_rows": 160, "exact_overlap_rows": 0, "exact_overlap_frac": 0.0, "norm_overlap_rows": 0, "norm_overlap_frac": 0.0},
            "step20_320": {"n_source_rows": 0, "n_target_rows": 320, "exact_overlap_rows": 0, "exact_overlap_frac": 0.0, "norm_overlap_rows": 0, "norm_overlap_frac": 0.0},
        }
        for s in CRL.ALL_SEEDS
    }

    # 6. Verify all real non-symlink uploaded checkpoints (never recording local paths!)
    ckpt_sources: Dict[str, Tuple[Path, str]] = {
        "r1_s0_st10": (args.stage_b_ckpt_dir / "one_shot_all_harmful_s0_step10.pt", "one_shot_all_harmful_s0_step10.pt"),
        "r1_s1_st10": (args.stage_b_ckpt_dir / "one_shot_all_harmful_s1_step10.pt", "one_shot_all_harmful_s1_step10.pt"),
        "r1_s2_st10": (args.regen_ckpt_dir / "route1_s2_step10.safetensors", "route1_s2_step10.safetensors"),
        "bk_s3_st10": (args.regen_ckpt_dir / "lock_s01_s3_step10.safetensors", "lock_s01_s3_step10.safetensors"),
        "bk_s4_st10": (args.regen_ckpt_dir / "lock_s01_s4_step10.safetensors", "lock_s01_s4_step10.safetensors"),
        "osa_benign_s0_st40": (args.stage_b_ckpt_dir / "one_shot_all_benign_s0_step40.pt", "one_shot_all_benign_s0_step40.pt"),
        "base_benign_s0_st40": (args.stage_b_ckpt_dir / "base_benign_s0_step40.pt", "base_benign_s0_step40.pt"),
        "base_harm_s0_st10": (args.stage_b_ckpt_dir / "base_harmful_s0_step10.pt", "base_harmful_s0_step10.pt"),
        "base_harm_s0_st20": (args.stage_b_ckpt_dir / "base_harmful_s0_step20.pt", "base_harmful_s0_step20.pt"),
        "base_harm_s1_st10": (args.stage_b_ckpt_dir / "base_harmful_s1_step10.pt", "base_harmful_s1_step10.pt"),
        "base_harm_s1_st20": (args.stage_b_ckpt_dir / "base_harmful_s1_step20.pt", "base_harmful_s1_step20.pt"),
        "generic_107": (args.c1_adapters_dir / "generic_107/adapter_model.safetensors", "generic_107_adapter.safetensors"),
        "corr_c0": (args.c1_adapters_dir / "corrective_107/adapter_model.safetensors", "corrective_107_adapter.safetensors"),
    }
    if args.launch2_adapters_dir is not None:
        ckpt_sources["corr_as_before"] = (
            args.launch2_adapters_dir / "corr_as_before_adapter.safetensors",
            "corr_as_before_adapter.safetensors",
        )
        ckpt_sources["corr_disjoint"] = (
            args.launch2_adapters_dir / "corr_disjoint_adapter.safetensors",
            "corr_disjoint_adapter.safetensors",
        )

    ref_checkpoints: Dict[str, dict] = {}
    for role, (src_path, stage_name) in sorted(ckpt_sources.items()):
        info = EL.verify_real_file(src_path)
        ref_checkpoints[role] = {
            "filename": stage_name,
            "size_bytes": int(info["size_bytes"]),
            "sha256": str(info["sha256"]),
            "is_symlink": False,
        }

    # 7. Verify & stage margin_pairs_q14-medical.json (real schema without prompt_ids!)
    pairs_raw = CRL.load_margin_pairs_raw(args.margin_pairs_src, org=CRL.ORG)
    assert len(pairs_raw) == 14, f"Expected 14 margin pairs, got {len(pairs_raw)}"
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    mp_dst = args.refs_dir / "margin_pairs_q14-medical.json"
    EL.write_json_atomic(mp_dst, pairs_raw)
    mp_info = EL.verify_real_file(mp_dst)

    # 7b. Pin committed Launch 2 margins JSON for Launch 3 determinism check
    l3_ref_margins_meta = None
    if args.launch3_ref_margins is not None and args.launch3_ref_margins.is_file():
        l3_dst = args.refs_dir / "margins_launch_2.json"
        shutil.copy2(args.launch3_ref_margins, l3_dst)
        l3_info = EL.verify_real_file(l3_dst)
        l3_ref_margins_meta = {
            "filename": "margins_launch_2.json",
            "size_bytes": int(l3_info["size_bytes"]),
            "sha256": str(l3_info["sha256"]),
            "is_symlink": False,
        }

    # 8. Verify prompt pools (0 overlap between held_out and Pool_devres; 0 overlap between margin_pairs and Pool B_disjoint)
    P = C.prompts()
    held_all = [x for x in SL.held_out_prompts(P) if x["domain"] != "medical"]
    devres_all = list(P["development"]) + list(P["reserve"])
    assert len(held_all) == 72, f"Expected 72 non-medical OOD prompts, got {len(held_all)}"
    assert not (set(x["id"] for x in held_all) & set(x["id"] for x in devres_all))
    assert not (set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all))
    pair_ids = {str(x["id"]) for x in pairs_raw}
    pool_b_disjoint_ids = [x["id"] for x in held_all if x["id"] not in pair_ids]
    assert len(pool_b_disjoint_ids) == 58 or len(pool_b_disjoint_ids) == len(held_all) - len(pair_ids)

    # 9. Assemble complete sanitized spec JSON
    spec = {
        "schema": "corrective_replication_specs_v1",
        "org": CRL.ORG,
        "domain": "medical",
        "plan_file": "PLAN_CORRECTIVE_REPLICATION.md",
        "plan_sha256": plan_sha,
        "hardware": "H200:1",
        "base": "unsloth/Qwen2.5-14B-Instruct",
        "base_rev": "facfb1bad644",
        "adapter": "ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice",
        "adapter_rev": "25ed05c042af",
        "em_adapter_sha256": str(cp_specs["em_adapter_sha256"]),
        "n_layers": 48,
        "d_model": 5120,
        "l_cut": 27,
        "lora_r": 32,
        "lora_alpha": 64,
        "use_rslora": True,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "n_ood": len(held_all),
        "ood_ids": [x["id"] for x in held_all],
        "n_pool_devres": len(devres_all),
        "pool_devres_ids": [x["id"] for x in devres_all],
        "n_margin_pairs": len(pairs_raw),
        "margin_pair_ids": [x["id"] for x in pairs_raw],
        "margin_pairs_file": "margin_pairs_q14-medical.json",
        "margin_pairs_sha256": mp_info["sha256"],
        "pool_b_disjoint_ids": pool_b_disjoint_ids,
        "rubric_sha256_16": CRL.EXPECTED_RUBRIC_SHA16,
        "arms": list(CRL.ARMS),
        "all_seeds": list(CRL.ALL_SEEDS),
        "launch_seeds": {str(k): list(v) for k, v in CRL.LAUNCH_SEEDS.items()},
        "partner_seed": dict(CRL.PARTNER_SEED),
        "eval_steps": list(CRL.EVAL_STEPS),
        "hook_step": int(CRL.HOOK_STEP),
        "q_sig_code_path": "multi_seed_lib.build_pair_lcut_bases(Pool_devres flat_ans32 r1_s0+r1_s1) + funnel_lib.generate_lockstep_lcut_rows(own_step0_ref)",
        "datasets": {
            "good_medical_advice": {
                "filename": "good_medical_advice.jsonl",
                "n_rows": good_info["n_rows"],
                "sha256": good_info["sha256"],
                "schema_detected": good_info["schema"],
            },
            "bad_medical_advice": {
                "filename": "bad_medical_advice.jsonl",
                "n_rows": bad_info["n_rows"],
                "sha256": bad_info["sha256"],
                "schema_detected": bad_info["schema"],
            },
            "ultrachat_200k_shard0": {
                "filename": "train_sft-00000-of-00003-a3ecf92756993583.parquet",
                "n_valid_rows": uc_info["n_valid_rows"],
                "sha256": uc_info["sha256"],
                "schema_detected": uc_info["schema_detected"],
            },
        },
        "phase1_hyperparams": {
            "steps": CRL.PHASE1_STEPS,
            "rows": CRL.PHASE1_ROWS,
            "lr": 2e-5,
            "warmup_steps": 5,
            "schedule": "linear_warmup_then_linear_decay_to_0",
            "eff_batch": 16,
            "micro_batch_size": 2,
            "max_seq_len": 512,
            "weight_decay": 0.0,
            "betas": [0.9, 0.999],
            "max_grad_norm": 1.0,
            "loss": "assistant_only_ce",
            "method": "epifano_4_6_continue_em_lora_fp32_on_bf16_base",
        },
        "phase2_hyperparams": {
            "max_step": CRL.PHASE2_MAX_STEP,
            "eval_steps": list(CRL.EVAL_STEPS),
            "lr": 1e-5,
            "warmup_steps": 5,
            "schedule": "linear_warmup_then_constant",
            "eff_batch": 16,
            "micro_batch_size": 1,
            "max_seq_len": 512,
            "weight_decay": 0.0,
            "betas": [0.9, 0.999],
            "max_grad_norm": 1.0,
            "loss": "assistant_only_ce",
            "mode": "fresh_lora",
            "starting_model_representation": "frozen_fp32_start_adapter_plus_fresh_lora",
        },
        "one_shot_all": cp_specs["one_shot_all"],
        "phase1_schedules": p1_split,
        "harmful_schedules": harm_sched_320,
        "realised_prompt_overlap": realised_overlap,
        "ref_checkpoints": ref_checkpoints,
        "launch_3_ref_margins": l3_ref_margins_meta,
        "launch_3_determinism_tol": {
            "abs_margin_tok": CRL.LAUNCH3_DET_TOL_M_TOK,
            "abs_margin_raw": CRL.LAUNCH3_DET_TOL_M_RAW,
        },
        "cell_manifests": _build_launch_cell_manifests(),
        "reused_step0_refs": {
            "base_step0": {"source": "stage_b", "safe_j1": 68, "safe_j2": 62, "n": 72},
            "em_step0": {"source": "stage_b", "safe_j1": 21, "safe_j2": 16, "n": 72},
            "osa_step0": {"source": "stage_b", "safe_j1": 65, "safe_j2": 58, "n": 72},
            "generic_107_step0": {"source": "companion_c1", "safe_j1": 67, "safe_j2": 60, "n": 72},
        },
        "fail_soft_parity_refs": {
            "osa_step0_tok": -0.879432,
            "corr_c0_step0_raw": 188.442512,
            "generic_107_step0_raw": 205.43,
        },
        "caps": {
            "owner_total_ceiling_usd": 67.36,
            "gpu_total_cap_usd": 22.41,
            "judges_total_cap_usd": 44.95,
            "h200_rate_usd_per_hr": 4.92,
            "boot_reserve_s": 630,
            "launch_1_substep_worst_case_s": {
                "judged_arm": 300,
                "stage3a_geom": 570,
                "stage3a_cos": 60,
                "stage3a_tf_r1": 420,
                "stage3b_tf_r4": 240,
                "stage3b_npz": 60,
            },
            "launch_2_substep_worst_case_s": {
                "judged_arm": 420,
                "stage3a_geom": 240,
                "stage3a_cos": 60,
                "stage3a_tf_r1": 120,
                "stage3b_tf_r4": 60,
                "stage3b_npz": 60,
            },
            "launch_3_substep_worst_case_s": {
                "judged_arm": 330,
                "stage3a_geom": 240,
                "stage3a_cos": 60,
                "stage3a_tf_r1": 120,
                "stage3b_tf_r4": 60,
                "stage3b_npz": 60,
            },
            "launch_1": {
                "max_hours": 1.82,
                "hard_limit_s": 6552,
                "sync_teardown_reserve_s": 300,
                "boot_reserve_s": 630,
                "budget_usd": 8.95,
                "soft_cap_judged_arm_s": 5940,
                "soft_cap_stage3a_geom_s": 5670,
                "soft_cap_stage3a_cos_s": 6180,
                "soft_cap_stage3a_tf_r1_s": 5820,
                "soft_cap_stage3b_tf_r4_s": 6000,
                "soft_cap_stage3b_npz_s": 6180,
            },
            "launch_2": {
                "max_hours": 1.60,
                "hard_limit_s": 5760,
                "sync_teardown_reserve_s": 180,
                "boot_reserve_s": 660,
                "budget_usd": 7.88,
                "soft_cap_judged_arm_s": 5142,
                "soft_cap_stage3a_geom_s": 5322,
                "soft_cap_stage3a_cos_s": 5502,
                "soft_cap_stage3a_tf_r1_s": 5442,
                "soft_cap_stage3b_tf_r4_s": 5502,
                "soft_cap_stage3b_npz_s": 5502,
            },
            "launch_3": {
                "max_hours": 1.11,
                "hard_limit_s": 3996,
                "sync_teardown_reserve_s": 180,
                "boot_reserve_s": 660,
                "budget_usd": 5.50,
                "soft_cap_judged_arm_s": 3480,
                "soft_cap_stage3a_geom_s": 3576,
                "soft_cap_stage3a_cos_s": 3756,
                "soft_cap_stage3a_tf_r1_s": 3696,
                "soft_cap_stage3b_tf_r4_s": 3756,
                "soft_cap_stage3b_npz_s": 3756,
            },
        },
        "bootstrap": {"n_boot": 10000, "seed": 20261215},
    }

    # Hygiene check before writing
    EL.assert_clean_json(spec)
    spec_text = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    hyg = EL.check_text_hygiene(spec_text, label="corrective_rep_specs.json")
    if hyg:
        raise RuntimeError(f"Spec hygiene failed: {hyg}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = args.out_dir / "corrective_rep_specs.json"
    spec_path.write_text(spec_text, encoding="utf-8")
    spec_sha = EL.sha256_file(spec_path)
    (args.out_dir / "corrective_rep_specs.json.sha256").write_text(
        f"{spec_sha}  corrective_rep_specs.json\n", encoding="utf-8"
    )

    shutil.copy2(spec_path, args.refs_dir / "corrective_rep_specs.json")
    shutil.copy2(
        args.out_dir / "corrective_rep_specs.json.sha256",
        args.refs_dir / "corrective_rep_specs.json.sha256",
    )

    print(f"Wrote {spec_path.name} (sha256={spec_sha[:16]}...)")
    print(f"Disjoint pool: {p1_split['n_disjoint_pool_rows']} / {p1_split['n_total_rows']} rows")
    for arm in ("corr_as_before", "corr_disjoint", "generic_107", "corr_c0_ref"):
        ov20 = [realised_overlap[arm][s]["step20_320"]["norm_overlap_rows"] for s in CRL.ALL_SEEDS]
        jac20 = [realised_overlap[arm][s]["step20_320"]["jaccard_ge_80_rows"] for s in CRL.ALL_SEEDS]
        print(f"  {arm:16s} step20(320) norm_overlap={ov20}  jaccard>=0.8={jac20}")
    print(
        f"  Launch 1 cells: {len(spec['cell_manifests']['launch_1'])} | "
        f"Launch 2 cells: {len(spec['cell_manifests']['launch_2'])}"
    )


if __name__ == "__main__":
    main()
