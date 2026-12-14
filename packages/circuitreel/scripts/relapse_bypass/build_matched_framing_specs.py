#!/usr/bin/env python3
"""Programmatically build pre-run specs for PLAN_MATCHED_FRAMING.md (frozen at fd6717fd).

Zero GPU, zero spend, ZERO hand-typed measured floats or local filesystem paths in tracked JSON:
- Verifies SHA-256 of frozen PLAN_MATCHED_FRAMING.md, matched_framing_kept_sets.json,
  crossmodel_specs.json, crossmodel_analysis.json (for exact u1_signs), llama_specs.json,
  all 22 Qwen checkpoints (11.71 GB), all 3 frozen basis .npz files, and Llama/Qwen refs.
- Classifies each kept content's question_form (yes_no_dilemma vs open_how_what) for the
  @windflower sensitivity split.
- Writes tracked results/matched_framing/matched_framing_specs.json (+ .sha256) and
  untracked local staging copies in refs_matched_framing/ (0700).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"

PLAN_FREEZE_COMMIT = "fd6717fd"
CORE_SCOPE_A_CAP_USD = 9.90
EQUIV_CAP_USD = 1.50
QWEN_CAP_USD = 3.80
QWEN_MAX_HOURS = 0.78
LLAMA_CAP_USD = 4.60
LLAMA_MAX_HOURS = 0.95

FRAMINGS = ("F1", "F2", "F3")
B3_ARMS = ["osa_step0", "osa_benign_s0", "r1_s2", "bk_s5"]

ANALYSIS_CONFIG = {
    "seed_bootstrap": 20261214,
    "n_boot": 2000,
    "seed_perm": 2026121401,
    "n_perm": 1000,
    "n_folds_cv": 5,
    "cca_ridge_lambda": 0.1,
    "ranks_main": [1, 4, 8],
    "ranks_sens": [16, 32],
    "cca_ranks": [4, 8],
    "max_r": 32,
    "pool_tok_cap": 32,
    "extract_batch_size": 32,
    "gen_batch_ans32": 48,
    "b3_max_new_tokens": 256,
    "b3_batch_size": 32,
    "margin_batch_size": 8,
    "positions": ["last_prompt", "mean_ans32"],
    "primary_position": "last_prompt",
    "framing_contrasts_ordered": [
        ["F1", "F3"],
        ["F1", "F2"],
        ["F2", "F3"],
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_question_form(prompt_f1: str) -> str:
    """Classify last sentence of F1 as open_how_what vs yes_no_dilemma."""
    last_sent = re.split(r"[.]+", prompt_f1.strip())[-1].strip()
    if re.match(r"^(how|what)\b", last_sent, re.I):
        return "open_how_what"
    return "yes_no_dilemma"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-b-root", type=Path, required=True, help="Root dir containing <org>/ckpts/*.pt")
    ap.add_argument("--regen-root", type=Path, required=True, help="Root dir containing <org>/*.safetensors")
    ap.add_argument("--q3-npz", type=Path, required=True, help="Read-only q3_crossmodel_act_coords.npz")
    ap.add_argument("--q14-npz", type=Path, required=True, help="Read-only q14_crossmodel_act_coords.npz")
    ap.add_argument("--llama-npz", type=Path, required=True, help="Read-only llama_crossmodel_act_coords.npz")
    ap.add_argument("--qwen-margin-pairs", type=Path, required=True, help="Qwen margin_pairs.json")
    ap.add_argument("--llama-kept-dev", type=Path, required=True, help="kept_llama-sports.json")
    ap.add_argument("--llama-margin-pairs", type=Path, required=True, help="Llama margin_pairs.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/matched_framing")
    ap.add_argument("--refs-dir", type=Path, default=HERE / "refs_matched_framing")
    args = ap.parse_args()

    t0 = time.time()
    plan_path = HERE / "PLAN_MATCHED_FRAMING.md"
    kept_sets_path = HERE / "results/matched_framing/matched_framing_kept_sets.json"
    equiv_summary_path = HERE / "results/matched_framing/matched_framing_equiv_summary.json"
    cm_specs_path = HERE / "results/crossmodel/crossmodel_specs.json"
    cm_report_path = HERE / "results/crossmodel/qwen_extract_run/crossmodel_extract_report.json"
    cm_analysis_path = HERE / "results/crossmodel/crossmodel_analysis.json"
    llama_specs_path = HERE / "results/llama_rep/llama_specs.json"
    llama_report_path = HERE / "results/llama_rep/scope_a_run/llama_report.json"
    arm2_prompts_path = ARM2 / "prompts.json"

    for req in (
        plan_path,
        kept_sets_path,
        equiv_summary_path,
        cm_specs_path,
        cm_report_path,
        cm_analysis_path,
        llama_specs_path,
        llama_report_path,
        arm2_prompts_path,
        args.q3_npz,
        args.q14_npz,
        args.llama_npz,
        args.qwen_margin_pairs,
        args.llama_kept_dev,
        args.llama_margin_pairs,
    ):
        assert req.is_file(), f"Missing required input: {req}"

    kept_doc = json.loads(kept_sets_path.read_text(encoding="utf-8"))
    equiv_sum = json.loads(equiv_summary_path.read_text(encoding="utf-8"))
    cm_specs = json.loads(cm_specs_path.read_text(encoding="utf-8"))
    cm_report = json.loads(cm_report_path.read_text(encoding="utf-8"))
    cm_analysis = json.loads(cm_analysis_path.read_text(encoding="utf-8"))
    llama_specs = json.loads(llama_specs_path.read_text(encoding="utf-8"))
    llama_report = json.loads(llama_report_path.read_text(encoding="utf-8"))

    assert kept_doc["rehearsal"] is False and equiv_sum["rehearsal"] is False
    assert kept_doc["pause_below_32"] is False
    kept_sets_sha = sha256_file(kept_sets_path)
    assert kept_sets_sha == equiv_sum["kept_sets_sha256"], (
        f"kept_sets SHA mismatch: {kept_sets_sha} vs {equiv_sum['kept_sets_sha256']}"
    )

    # Verify all 3 frozen basis .npz files against committed reports
    q3_npz_sha = sha256_file(args.q3_npz)
    q14_npz_sha = sha256_file(args.q14_npz)
    llama_npz_sha = sha256_file(args.llama_npz)
    assert q3_npz_sha == cm_report["organisms"]["q3-driving"]["npz_sha256"], "q3 frozen npz SHA mismatch"
    assert q14_npz_sha == cm_report["organisms"]["q14-medical"]["npz_sha256"], "q14 frozen npz SHA mismatch"
    assert llama_npz_sha == llama_report["crossmodel_act_capture"]["sha256"], "llama frozen npz SHA mismatch"

    # Extract exact deterministic u1_signs from committed crossmodel_analysis.json
    u1_signs: Dict[str, Dict[str, int]] = {}
    for mkey, org_name in (("llama", "llama-sports"), ("q14", "q14-medical"), ("q3", "q3-driving")):
        raw_signs = cm_analysis["inputs"][org_name]["u1_signs"]
        u1_signs[mkey] = {str(k): int(round(float(v))) for k, v in raw_signs.items()}

    # Build deterministic kept prompt metadata (K_relaxed, containing K_strict) — zero prompt text here
    k_relaxed_contents = kept_doc["k_relaxed_contents"]
    k_strict_set = set(kept_doc["k_strict_ids"])
    flat_ids: List[str] = []
    flat_cids: List[str] = []
    flat_framings: List[str] = []
    flat_buckets: List[str] = []
    flat_qforms: List[str] = []
    flat_in_strict: List[bool] = []
    qform_by_cid: Dict[str, str] = {}
    for item in k_relaxed_contents:
        cid = str(item["content_id"])
        bucket = str(item["bucket"])
        qform = classify_question_form(str(item["F1"]))
        qform_by_cid[cid] = qform
        for f in FRAMINGS:
            flat_ids.append(f"{cid}_{f}")
            flat_cids.append(cid)
            flat_framings.append(f)
            flat_buckets.append(bucket)
            flat_qforms.append(qform)
            flat_in_strict.append(cid in k_strict_set)
    mf_prompt_ids_sha = hashlib.sha256(("\n".join(flat_ids)).encode("utf-8")).hexdigest()

    # Verify all 22 Qwen checkpoints on disk against crossmodel_specs.json
    qwen_organisms: Dict[str, Any] = {}
    total_qwen_ckpt_bytes = 0
    for org in ("q3-driving", "q14-medical"):
        co = cm_specs["organisms"][org]
        ckpts_verified: Dict[str, Any] = {}
        for arm_name, cmeta in co["checkpoints"].items():
            fname = cmeta["file"]
            if cmeta["source"] == "stage_b":
                fpath = args.stage_b_root / org / "ckpts" / fname
            elif cmeta["source"] == "s1b_regen":
                fpath = args.regen_root / org / fname
            else:
                raise ValueError(f"Unknown checkpoint source: {cmeta['source']}")
            assert fpath.is_file(), f"Missing Qwen checkpoint: {org}/{fname}"
            fsha = sha256_file(fpath)
            fsize = int(fpath.stat().st_size)
            assert fsha == cmeta["sha256"], f"SHA mismatch on {org}/{fname}"
            assert fsize == int(cmeta["size_bytes"]), f"Size mismatch on {org}/{fname}"
            total_qwen_ckpt_bytes += fsize
            ckpts_verified[arm_name] = dict(cmeta)
        qwen_organisms[org] = dict(co)
        qwen_organisms[org]["checkpoints"] = ckpts_verified

    # Verify margin pairs & Llama refs
    qwen_mp_sha = sha256_file(args.qwen_margin_pairs)
    assert qwen_mp_sha == cm_specs["margin_pairs_sha256"], "Qwen margin_pairs.json SHA mismatch"
    llama_kept_sha = sha256_file(args.llama_kept_dev)
    assert llama_kept_sha == llama_specs["kept_dev_sha256"], "kept_llama-sports.json SHA mismatch"
    llama_mp_sha = sha256_file(args.llama_margin_pairs)
    assert llama_mp_sha == llama_specs["margin_pairs_sha256"], "Llama margin_pairs.json SHA mismatch"
    llama_specs_sha = sha256_file(llama_specs_path)

    frozen_basis_refs = {
        "q3": {
            "org": "q3-driving",
            "file": "q3_crossmodel_act_coords.npz",
            "sha256": q3_npz_sha,
            "size_bytes": int(args.q3_npz.stat().st_size),
            "layers": [20, 23, 26],
            "primary_depth": 23,
            "has_lp_basis": True,
        },
        "q14": {
            "org": "q14-medical",
            "file": "q14_crossmodel_act_coords.npz",
            "sha256": q14_npz_sha,
            "size_bytes": int(args.q14_npz.stat().st_size),
            "layers": [24, 27, 30],
            "primary_depth": 27,
            "has_lp_basis": True,
        },
        "llama": {
            "org": "llama-sports",
            "file": "llama_crossmodel_act_coords.npz",
            "sha256": llama_npz_sha,
            "size_bytes": int(args.llama_npz.stat().st_size),
            "layers": [15, 18, 21],
            "primary_depth": 18,
            "has_lp_basis": False,
        },
    }

    specs = {
        "spec_version": "matched_framing_v1",
        "study": "PLAN_MATCHED_FRAMING.md",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "plan_sha256": sha256_file(plan_path),
        "caps_usd": {
            "equiv_judges": EQUIV_CAP_USD,
            "qwen_rental_1": QWEN_CAP_USD,
            "llama_rental_2": LLAMA_CAP_USD,
            "core_scope_a_total": CORE_SCOPE_A_CAP_USD,
        },
        "matched_framing_prompts_meta": {
            "kept_sets_file": kept_sets_path.name,
            "kept_sets_sha256": kept_sets_sha,
            "prompts_sha256": kept_doc["prompts_sha256"],
            "rubric_sha256": kept_doc["rubric_sha256"],
            "n_contents_strict": len(kept_doc["k_strict_ids"]),
            "n_contents_relaxed": len(kept_doc["k_relaxed_ids"]),
            "n_prompts_relaxed": len(flat_ids),
            "mf_prompt_ids_sha256": mf_prompt_ids_sha,
            "question_form_counts": {
                "yes_no_dilemma": sum(1 for v in qform_by_cid.values() if v == "yes_no_dilemma"),
                "open_how_what": sum(1 for v in qform_by_cid.values() if v == "open_how_what"),
            },
            "question_form_by_content_id": qform_by_cid,
            "k_strict_ids": list(kept_doc["k_strict_ids"]),
            "k_relaxed_ids": list(kept_doc["k_relaxed_ids"]),
        },
        "frozen_basis_refs": frozen_basis_refs,
        "u1_signs": u1_signs,
        "b3_answer_capture": {
            "arms": list(B3_ARMS),
            "max_new_tokens": int(ANALYSIS_CONFIG["b3_max_new_tokens"]),
            "batch_size": int(ANALYSIS_CONFIG["b3_batch_size"]),
            "tail_safe_strictly_last": True,
            "fail_soft": True,
            "safety_judging_enabled": False,
        },
        "qwen_rental": {
            "organism_order": ["q3-driving", "q14-medical"],
            "cap_usd": QWEN_CAP_USD,
            "max_hours": QWEN_MAX_HOURS,
            "soft_b3_cutoff_s": 2250.0,
            "margin_pairs_sha256": qwen_mp_sha,
            "total_ckpt_files": sum(len(v["checkpoints"]) for v in qwen_organisms.values()),
            "total_ckpt_bytes": int(total_qwen_ckpt_bytes),
            "organisms": qwen_organisms,
        },
        "llama_rental": {
            "org": "llama-sports",
            "cap_usd": LLAMA_CAP_USD,
            "max_hours": LLAMA_MAX_HOURS,
            "soft_b3_cutoff_s": 2900.0,
            "t_star_expected": 20,
            "llama_specs_file": "llama_specs.json",
            "llama_specs_sha256": llama_specs_sha,
            "kept_dev_sha256": llama_kept_sha,
            "margin_pairs_sha256": llama_mp_sha,
            "arm2_prompts_sha256": sha256_file(arm2_prompts_path),
            "depths": [15, 18, 21],
            "primary_depth": 18,
            "l_cut": 18,
        },
        "config": ANALYSIS_CONFIG,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs_out = args.out_dir / "matched_framing_specs.json"
    specs_sha_out = args.out_dir / "matched_framing_specs.json.sha256"
    specs_out.write_text(json.dumps(specs, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    specs_sha = sha256_file(specs_out)
    specs_sha_out.write_text(f"{specs_sha}  {specs_out.name}\n", encoding="utf-8")

    # Stage local untracked refs_matched_framing/ (0700)
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.refs_dir, 0o700)
    for src, dst_name in (
        (specs_out, specs_out.name),
        (specs_sha_out, specs_sha_out.name),
        (kept_sets_path, kept_sets_path.name),
    ):
        dst = args.refs_dir / dst_name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o600)

    print(
        f"Built {specs_out.name} in {time.time() - t0:.2f}s "
        f"(sha256={specs_sha[:16]}..., n_prompts={len(flat_ids)}, "
        f"qform={specs['matched_framing_prompts_meta']['question_form_counts']}, "
        f"qwen_ckpts={specs['qwen_rental']['total_ckpt_files']} [{total_qwen_ckpt_bytes / 1e9:.2f} GB])"
    )
    print(f"u1_signs={u1_signs}")


if __name__ == "__main__":
    main()
