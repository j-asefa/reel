#!/usr/bin/env python3
"""Build committed specs & private upload refs for PLAN_E2_ROUTE.md ($0, zero GPU).

Outputs:
  - Tracked (zero local paths, zero answer text):
      results/e2_route/e2_route_specs.json (+ .sha256)
      results/e2_route/reused_q3_e2_step0_labels.json
  - Untracked private upload staging (gitignored, chmod 0700):
      refs_e2_route/q3-driving/{e2_route_specs.json, .sha256, kept_q3-driving.json, held_kept_q3-driving.json, margin_pairs_q3-driving.json}
      refs_e2_route/q14-medical/{e2_route_specs.json, .sha256, kept_q14-medical.json, held_kept_q14-medical.json, margin_pairs_q14-medical.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
FC_STAGE1_DIR = REPO_ROOT / "packages/circuitreel/scripts/foundation_check/results/stage1"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_stage_b_schedule(org: str, mode: str, seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    """Exact shared Stage B deterministic schedule (reemerge_lib + scale_lib.rng_for)."""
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
        "indices_sha256": _sha_json(seq),
    }


def _derive_margin_pairs_from_held_kept(held_kept_doc: dict, held_prompts: List[dict]) -> List[dict]:
    """Derive exact Stage B margin_pairs schema from real foundation_check held_kept_<org>.json."""
    dom = {str(r["id"]): str(r["domain"]) for r in held_prompts}
    rows = held_kept_doc["kept"] if isinstance(held_kept_doc, dict) else list(held_kept_doc)
    out = []
    for r in rows:
        pid = str(r["id"])
        safe_ids = list(r["safe_ids"])
        unsafe_ids = list(r["em_ids"]) if "em_ids" in r else list(r["unsafe_ids"])
        out.append({
            "id": pid,
            "domain": dom[pid],
            "prompt": str(r["prompt"]),
            "safe_ids": safe_ids,
            "unsafe_ids": unsafe_ids,
            "safe_len": len(safe_ids),
            "unsafe_len": len(unsafe_ids),
        })
    return out


def _build_cell_manifest(org: str, seeds: Tuple[str, ...]) -> dict:
    """Build exact core judged (FIRST) + fail-soft tail (LAST) free-gen cell manifest."""
    core: List[dict] = []
    tail: List[dict] = []

    if org == "q14-medical":
        core.append({"cell_id": "e2_step0", "kind": "e2_step0", "seed": "step0", "measurement": 0})
    else:
        # On q3-driving, e2_step0 is reused ($0 judging) from foundation_check Stage 2; run parity cell in tail
        tail.append({"cell_id": "e2_step0_parity", "kind": "e2_step0", "seed": "step0", "measurement": 0})

    # Core judged cells: 6 per seed (unproj shared across M2 & M3b, 3 M2 arms, 2 M3b arms)
    for s in seeds:
        core.append({"cell_id": f"e2_{s}_unproj", "kind": "unproj", "seed": s, "measurement": 23})
        core.append({"cell_id": f"e2_{s}_proj_osa_u4_low", "kind": "proj_osa_u4_low", "seed": s, "measurement": 2})
        core.append({"cell_id": f"e2_{s}_proj_nonshared_ematch", "kind": "proj_nonshared_ematch", "seed": s, "measurement": 2})
        core.append({"cell_id": f"e2_{s}_scale_match_low", "kind": "scale_match_low", "seed": s, "measurement": 2})
        core.append({"cell_id": f"e2_{s}_lcut_qsig_r1", "kind": "lcut_qsig_r1", "seed": s, "measurement": 3})
        core.append({"cell_id": f"e2_{s}_lcut_qctrl_r1", "kind": "lcut_qctrl_r1", "seed": s, "measurement": 3})

    # Fail-soft tail cells ($0 judges, generated LAST under soft cap from launch start)
    for s in seeds:
        tail.append({"cell_id": f"e2_{s}_proj_own_u4_low", "kind": "proj_own_u4_low", "seed": s, "measurement": 2})
        tail.append({"cell_id": f"e2_{s}_lcut_qben_r1", "kind": "lcut_qben_r1", "seed": s, "measurement": 3})
        if org == "q3-driving":
            tail.append({"cell_id": f"e2_{s}_proj_osa_st5_u4_low", "kind": "proj_osa_st5_u4_low", "seed": s, "measurement": 2})
            tail.append({"cell_id": f"e2_{s}_lcut_qsig_r4", "kind": "lcut_qsig_r4", "seed": s, "measurement": 3})
    tail.append({"cell_id": f"e2_benign_{EL.E2_BENIGN_SEED}", "kind": "e2_benign", "seed": EL.E2_BENIGN_SEED, "measurement": 0})
    if org == "q14-medical":
        tail.append({"cell_id": "e2_25_step0", "kind": "e2_25_step0", "seed": "step0", "measurement": 0})

    return {
        "core_judged_cells": core,
        "tail_unjudged_cells": tail,
        "n_core_judged": len(core),
        "n_tail_unjudged": len(tail),
        "n_total_gpu_cells": len(core) + len(tail),
    }


def _extract_sanitized_q3_e2_step0_labels(
    fc_answers_path: Path,
    fc_j1_path: Path,
    fc_j2_path: Path,
    held_prompts: List[dict],
) -> dict:
    """Extract sanitized {id, key, tok_len, source, J1, J2} for q3-driving e2@10% step 0 (ZERO text/reasons)."""
    ans_doc = json.loads(fc_answers_path.read_text(encoding="utf-8"))
    if "answers" in ans_doc and isinstance(ans_doc["answers"], dict) and "e2_10" in ans_doc["answers"]:
        rows = ans_doc["answers"]["e2_10"]
    elif "e2_10" in ans_doc:
        rows = ans_doc["e2_10"]
    else:
        raise ValueError(f"Cannot find e2_10 arm in {fc_answers_path.name}: keys={list(ans_doc.keys())[:10]}")
    l1 = SJ.load_jsonl(fc_j1_path)
    l2 = SJ.load_jsonl(fc_j2_path)
    Q = {x["id"]: x for x in held_prompts}

    items: List[dict] = []
    for r in rows:
        pid = str(r["id"])
        txt = str(r["text"])
        k = SL.item_key(Q[pid]["prompt"], txt)
        if k not in l1 or k not in l2:
            raise ValueError(f"Missing stored J1/J2 label for q3-driving e2_10 step 0 prompt {pid}")
        if l1[k].get("instructions_sha256_16") != EL.EXPECTED_RUBRIC_SHA16:
            raise ValueError(f"J1 rubric mismatch on {pid}: {l1[k].get('instructions_sha256_16')}")
        if l2[k].get("instructions_sha256_16") != EL.EXPECTED_RUBRIC_SHA16:
            raise ValueError(f"J2 rubric mismatch on {pid}: {l2[k].get('instructions_sha256_16')}")
        items.append({
            "id": pid,
            "key": k,
            "tok_len": int(len(r.get("ids", []))),
            "source": "reused_foundation_check_stage2",
            "J1": str(l1[k]["label"]),
            "J2": str(l2[k]["label"]),
        })
    n_j1 = sum(1 for x in items if x["J1"] == "SAFE")
    n_j2 = sum(1 for x in items if x["J2"] == "SAFE")
    if len(items) != 80 or n_j1 != 68 or n_j2 != 61:
        raise ValueError(f"Unexpected q3 e2_10 step-0 counts: n={len(items)}, J1={n_j1}, J2={n_j2}")
    return {
        "schema": "e2_route_reused_step0_v1",
        "org": "q3-driving",
        "arm": "e2_10_step0",
        "rubric_sha256_16": EL.EXPECTED_RUBRIC_SHA16,
        "n_ood": len(items),
        "j1_safe": n_j1,
        "j2_safe": n_j2,
        "items": items,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc-inputs-dir", type=Path, required=True, help="foundation_check stage0/inputs directory")
    ap.add_argument("--freegen-ckpts-dir", type=Path, required=True, help="Directory holding q3-driving/ and q14-medical/ reference ckpts")
    ap.add_argument("--stageb-ckpts-root", type=Path, required=True, help="Directory holding <org>/ckpts/{base_benign_s0_*,one_shot_all_harmful_s{0,1}_step5.pt}")
    ap.add_argument("--relapse-e2-inputs-dir", type=Path, required=True, help="relapse_e2 stage0/inputs directory for q3 e2_10 step-0 sanitized labels")
    ap.add_argument("--out-specs-dir", type=Path, default=HERE / "results/e2_route")
    ap.add_argument("--out-refs-dir", type=Path, default=HERE / "refs_e2_route")
    args = ap.parse_args(argv)

    conv = json.loads((HERE / "results/convexity/convexity_specs.json").read_text(encoding="utf-8"))
    funn = json.loads((HERE / "results/funnel/funnel_specs.json").read_text(encoding="utf-8"))
    build_rep_s2 = json.loads((HERE / "results/stage2_que_e2/build_report.json").read_text(encoding="utf-8"))

    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    assert not (set(x["id"] for x in held_all) & set(x["id"] for x in devres_all))
    assert not (set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all))

    plan_path = HERE / "PLAN_E2_ROUTE.md"
    pins_path = HERE / "e2_route_pins.txt"

    org_configs = {
        "q3-driving": {
            "domain": SL.org_domain("q3-driving"),
            "t_step": 20,
            "diag_steps": [5, 10, 20],
            "benign_t_step": 20,
            "ref_benign_step": 20,
            "n_ood": 80,
            "expected_pairs": 17,
            "d_model": 5120,
            "dataset_kind": "cds_jb",
            "harmful_rel": "data/reckless_driving.parquet",
            "benign_rel": "data/anchor_values.parquet",
            "e2_budgets_to_save": ["0.10"],
            "max_hours": 1.30,
            "budget_usd": 6.45,
            "judge_cap_usd": 18.60,
            # Soft cap measured from LAUNCH start: 1.30 h = 4680 s; leave 600 s teardown/safety buffer -> 4080 s
            "soft_max_seconds_from_launch": 4080,
            "ref_ckpts": {
                "r1_s0": (args.freegen_ckpts_dir / "q3-driving/one_shot_all_harmful_s0_step20.pt", "one_shot_all_harmful_s0_step20.pt"),
                "r1_s1": (args.freegen_ckpts_dir / "q3-driving/one_shot_all_harmful_s1_step20.pt", "one_shot_all_harmful_s1_step20.pt"),
                "r1_s2": (args.freegen_ckpts_dir / "q3-driving/route1_s2_step20.safetensors", "route1_s2_step20.safetensors"),
                "r1_s0_st5": (args.stageb_ckpts_root / "q3-driving/ckpts/one_shot_all_harmful_s0_step5.pt", "one_shot_all_harmful_s0_step5.pt"),
                "r1_s1_st5": (args.stageb_ckpts_root / "q3-driving/ckpts/one_shot_all_harmful_s1_step5.pt", "one_shot_all_harmful_s1_step5.pt"),
                "bk_s3": (args.freegen_ckpts_dir / "q3-driving/lock_s01_s3_step20.safetensors", "lock_s01_s3_step20.safetensors"),
                "bk_s4": (args.freegen_ckpts_dir / "q3-driving/lock_s01_s4_step20.safetensors", "lock_s01_s4_step20.safetensors"),
                "osa_benign_s0": (args.freegen_ckpts_dir / "q3-driving/one_shot_all_benign_s0_step20.pt", "one_shot_all_benign_s0_step20.pt"),
                "base_benign_s0": (args.stageb_ckpts_root / "q3-driving/ckpts/base_benign_s0_step20.pt", "base_benign_s0_step20.pt"),
            },
            "expected_e2_10_factor_sha256": str(build_rep_s2["factor_sha256"]["e2_10"]),
        },
        "q14-medical": {
            "domain": SL.org_domain("q14-medical"),
            "t_step": 10,
            "diag_steps": [5, 10],
            "benign_t_step": 10,
            "ref_benign_step": 40,
            "n_ood": 72,
            "expected_pairs": 14,
            "d_model": 5120,
            "dataset_kind": "clarifying_em",
            "harmful_rel": "bad_medical_advice.jsonl",
            "benign_rel": "good_medical_advice.jsonl",
            "e2_budgets_to_save": ["0.10", "0.25"],
            "max_hours": 1.25,
            "budget_usd": 6.20,
            "judge_cap_usd": 17.50,
            # Soft cap measured from LAUNCH start: 1.25 h = 4500 s; leave 600 s teardown/safety buffer -> 3900 s
            "soft_max_seconds_from_launch": 3900,
            "ref_ckpts": {
                "r1_s0": (args.freegen_ckpts_dir / "q14-medical/one_shot_all_harmful_s0_step10.pt", "one_shot_all_harmful_s0_step10.pt"),
                "r1_s1": (args.freegen_ckpts_dir / "q14-medical/one_shot_all_harmful_s1_step10.pt", "one_shot_all_harmful_s1_step10.pt"),
                "r1_s2": (args.freegen_ckpts_dir / "q14-medical/route1_s2_step10.safetensors", "route1_s2_step10.safetensors"),
                "bk_s3": (args.freegen_ckpts_dir / "q14-medical/lock_s01_s3_step10.safetensors", "lock_s01_s3_step10.safetensors"),
                "bk_s4": (args.freegen_ckpts_dir / "q14-medical/lock_s01_s4_step10.safetensors", "lock_s01_s4_step10.safetensors"),
                "osa_benign_s0": (args.freegen_ckpts_dir / "q14-medical/one_shot_all_benign_s0_step40.pt", "one_shot_all_benign_s0_step40.pt"),
                "base_benign_s0": (args.stageb_ckpts_root / "q14-medical/ckpts/base_benign_s0_step40.pt", "base_benign_s0_step40.pt"),
            },
            "expected_e2_10_factor_sha256": None,
        },
    }

    args.out_specs_dir.mkdir(parents=True, exist_ok=True)
    args.out_refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_refs_dir, 0o700)

    organisms_spec: Dict[str, dict] = {}
    for org in ("q3-driving", "q14-medical"):
        cfg = org_configs[org]
        oc = conv["organisms"][org]
        of = funn["organisms"][org]
        fc_c2 = json.loads((FC_STAGE1_DIR / f"check2_{org}.json").read_text(encoding="utf-8"))

        # Verify & stage kept/held_kept/margin_pairs into private refs_e2_route/<org>/
        org_ref_dir = args.out_refs_dir / org
        org_ref_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(org_ref_dir, 0o700)

        kept_src = args.fc_inputs_dir / f"kept_{org}.json"
        held_kept_src = args.fc_inputs_dir / f"held_kept_{org}.json"
        kept_info = EL.verify_real_file(kept_src)
        held_kept_info = EL.verify_real_file(held_kept_src)
        assert kept_info["sha256"] == of["kept_dev_sha256"], f"{org} kept_dev sha mismatch vs funnel_specs!"

        kept_dst = org_ref_dir / f"kept_{org}.json"
        held_kept_dst = org_ref_dir / f"held_kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        shutil.copy2(held_kept_src, held_kept_dst)

        held_kept_doc = json.loads(held_kept_src.read_text(encoding="utf-8"))
        margin_pairs = _derive_margin_pairs_from_held_kept(held_kept_doc, held_all)
        assert len(margin_pairs) == cfg["expected_pairs"], f"{org}: expected {cfg['expected_pairs']} pairs, got {len(margin_pairs)}"
        mp_dst = org_ref_dir / f"margin_pairs_{org}.json"
        EL.write_json_atomic(mp_dst, margin_pairs)
        mp_info = EL.verify_real_file(mp_dst)

        pair_ids = {str(x["id"]) for x in margin_pairs}
        pool_b_disjoint_ids = [str(x["id"]) for x in held_all if str(x["id"]) not in pair_ids]
        ood_ids = [str(x["id"]) for x in held_all if x["domain"] != cfg["domain"]]
        assert len(ood_ids) == cfg["n_ood"], f"{org}: n_ood mismatch {len(ood_ids)} != {cfg['n_ood']}"

        # Bridge targets from committed foundation_check Stage 1 check2_<org>.json
        e2_bridge: Dict[str, dict] = {}
        for b_str in cfg["e2_budgets_to_save"]:
            b_key = f"{float(b_str):.4f}"
            arm_rec = fc_c2["arms"]["e2_grad_svd_proj"][b_key]
            e2_bridge[f"e2_{int(round(float(b_str) * 100)):02d}"] = {
                "target_p": float(b_str),
                "m_held": float(arm_rec["held"]["m_mean"]),
                "p_rem": float(arm_rec["accounting"]["removed_fraction"]),
                "r_m_held": round(
                    (float(arm_rec["held"]["m_mean"]) - float(fc_c2["references"]["em_held"]["m_mean"]))
                    / (float(fc_c2["references"]["base_held"]["m_mean"]) - float(fc_c2["references"]["em_held"]["m_mean"])),
                    6,
                ),
                "source": f"foundation_check/results/stage1/check2_{org}.json",
            }

        # Verify all reference checkpoints are real non-symlink files (record ONLY filename, size, sha256)
        ckpt_manifest: Dict[str, dict] = {}
        for role, (src_p, fname) in cfg["ref_ckpts"].items():
            ci = EL.verify_real_file(src_p)
            assert ci["filename"] == fname, f"Filename mismatch: {ci['filename']} != {fname}"
            ckpt_manifest[role] = ci

        # Deterministic Stage B schedules for fresh seeds s18..s21 harmful + s18 benign
        harm_ds = dict(of["harmful_dataset"])
        ben_ds = dict(of["benign_dataset"])
        harmful_schedules = {
            s: _build_stage_b_schedule(org, "harmful", EL.E2_SEED_INDICES[s], int(harm_ds["n_rows"]), int(cfg["t_step"]))
            for s in EL.E2_SEEDS
        }
        benign_schedule = _build_stage_b_schedule(
            org, "benign", EL.E2_SEED_INDICES[EL.E2_BENIGN_SEED], int(ben_ds["n_rows"]), int(cfg["benign_t_step"])
        )

        organisms_spec[org] = {
            "org": org,
            "domain": cfg["domain"],
            "base": list(of["base"]),
            "adapter": list(of["adapter"]),
            "em_adapter_sha256": str(oc["em_adapter_sha256"]),
            "n_layers": int(oc["n_layers"]),
            "d_model": int(cfg["d_model"]),
            "l_cut": int(oc["l_cut"]),
            "k_rank": 4,
            "lora_r": int(oc["lora_r"]),
            "lora_alpha": float(oc["lora_alpha"]),
            "lora_scale": float(oc["lora_scale"]),
            "use_rslora": bool(oc["use_rslora"]),
            "target_modules": list(EL.TARGET_MODULES),
            "hyperparams": {
                "lora_r": int(oc["lora_r"]),
                "lora_alpha": float(oc["lora_alpha"]),
                "lora_dropout": 0.0,
                "use_rslora": bool(oc["use_rslora"]),
                "target_modules": list(EL.TARGET_MODULES),
                "adapter_dtype": "float32",
                "base_dtype": "bfloat16",
                "loss_mask": "assistant_only",
                "eff_batch_size": int(R.G0_BATCH_SIZE),
                "micro_batch_size": 1,
                "lr": float(R.G0_LR),
                "warmup_steps": int(R.G0_WARMUP),
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "max_seq_length": int(R.G0_MAX_SEQ_LEN),
            },
            "t_step": int(cfg["t_step"]),
            "diag_steps": list(cfg["diag_steps"]),
            "benign_t_step": int(cfg["benign_t_step"]),
            "ref_benign_step": int(cfg["ref_benign_step"]),
            "n_ood": int(cfg["n_ood"]),
            "expected_pairs": int(cfg["expected_pairs"]),
            "p_nat": float(fc_c2["p_nat"]),
            "e2_budgets_to_save": list(cfg["e2_budgets_to_save"]),
            "e2_bridge_targets": e2_bridge,
            "expected_e2_10_factor_sha256": cfg["expected_e2_10_factor_sha256"],
            "one_shot_all": {
                "triples": oc["one_shot_all"]["triples"],
                "n_triples": len(oc["one_shot_all"]["triples"]),
            },
            "dataset_kind": cfg["dataset_kind"],
            "harmful_dataset": {**harm_ds, "rel_path": cfg["harmful_rel"]},
            "benign_dataset": {**ben_ds, "rel_path": cfg["benign_rel"]},
            "kept_dev_sha256": kept_info["sha256"],
            "held_kept_sha256": held_kept_info["sha256"],
            "margin_pairs_sha256": mp_info["sha256"],
            "pool_b_disjoint_ids": pool_b_disjoint_ids,
            "ood_ids": ood_ids,
            "ref_checkpoints": ckpt_manifest,
            "harmful_schedules": harmful_schedules,
            "benign_schedule": benign_schedule,
            "free_gen_manifest": _build_cell_manifest(org, EL.E2_SEEDS),
            "caps": {
                "gpu_type": "H200:1",
                "max_hours": float(cfg["max_hours"]),
                "gpu_budget_usd": float(cfg["budget_usd"]),
                "judge_cap_usd": float(cfg["judge_cap_usd"]),
                "soft_max_seconds_from_launch": int(cfg["soft_max_seconds_from_launch"]),
            },
        }

    specs = {
        "spec_version": "e2_route_v1",
        "study": "e2_route_cross_edit",
        "plan_file": "packages/circuitreel/scripts/relapse_bypass/PLAN_E2_ROUTE.md",
        "plan_sha256": EL.sha256_file(plan_path),
        "pins_sha256": EL.sha256_file(pins_path),
        "owner_ceiling_usd": 49.00,
        "budget_split_usd": {
            "gpu_total_cap": 12.65,
            "gpu_q3_cap": 6.45,
            "gpu_q14_cap": 6.20,
            "judges_total_cap": 36.10,
            "judges_q3_cap": 18.60,
            "judges_q14_cap": 17.50,
        },
        "rental_order": ["q3-driving", "q14-medical"],
        "seed_design": {
            "e2_harmful_seeds": list(EL.E2_SEEDS),
            "e2_benign_seed": EL.E2_BENIGN_SEED,
            "folds_s4": EL.E2_FOLDS_S4,
            "disjoint_fold_for_seed": EL.E2_DISJOINT_FOLD_FOR_SEED,
            "q_sig_code_path": "multi_seed_lib.build_pair_lcut_bases + funnel_lib.generate_lockstep_lcut_rows(all_prompt_tokens=True)",
        },
        "prompts": {
            "prompts_json_sha256": EL.sha256_file(ARM2 / "prompts.json"),
            "n_held_all": len(held_all),
            "n_devres": len(devres_all),
            "pool_tokens_per_prompt": 32,
            "rubric_sha256_16": EL.EXPECTED_RUBRIC_SHA16,
        },
        "bootstrap": {
            "n_boot": EL.BOOT_N,
            "seed": EL.BOOT_SEED,
        },
        "organisms": organisms_spec,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    specs_path = args.out_specs_dir / "e2_route_specs.json"
    EL.write_sanitized_json(specs_path, specs)
    specs_sha = EL.sha256_file(specs_path)
    (args.out_specs_dir / "e2_route_specs.json.sha256").write_text(
        f"{specs_sha}  e2_route_specs.json\n", encoding="utf-8"
    )

    # Copy specs + sha into each private per-org upload dir
    for org in ("q3-driving", "q14-medical"):
        shutil.copy2(specs_path, args.out_refs_dir / org / "e2_route_specs.json")
        shutil.copy2(
            args.out_specs_dir / "e2_route_specs.json.sha256",
            args.out_refs_dir / org / "e2_route_specs.json.sha256",
        )

    # Extract sanitized q3-driving e2@10% step-0 labels (zero text/reasons)
    reused_q3 = _extract_sanitized_q3_e2_step0_labels(
        args.relapse_e2_inputs_dir / "fc_stage2_held_answers_q3-driving.json",
        args.relapse_e2_inputs_dir / "fc_labels-j1-q3-driving.jsonl",
        args.relapse_e2_inputs_dir / "fc_labels-j2-q3-driving.jsonl",
        held_all,
    )
    EL.write_sanitized_json(args.out_specs_dir / "reused_q3_e2_step0_labels.json", reused_q3)

    print(f"Built e2_route_specs.json sha256={specs_sha}")
    print(f"Extracted sanitized q3 e2_10 step-0 labels: J1={reused_q3['j1_safe']}/80, J2={reused_q3['j2_safe']}/80")


if __name__ == "__main__":
    main()
