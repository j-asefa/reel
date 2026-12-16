#!/usr/bin/env python3
"""Build deterministic, hygiene-clean specs for PLAN_LCUT_BLOCK_WIDE.md (E2(a)).

Reuses exact schedules, prompts, datasets, and basis checkpoint hashes from committed
`results/lcut_block_judged/lcut_block_judged_specs.json` and benign schedules from
`results/lcut_block/lcut_block_specs.json`, and pins the 8 reused float32 `unlocked`
checkpoints (s14..s17) + their stored S_tok parity refs from `results/lcut_block_judged/`.

Usage:
  python build_lcut_block_wide_specs.py --unlocked-ckpt-dir /path/to/checkpoints
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for _d in (HERE, SCRIPTS_DIR / "flagship_plan/arm2", SCRIPTS_DIR / "reemerge_check"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_wide_lib as LBW  # noqa: E402


WIDE_LAYERS: Dict[str, List[int]] = {
    "q14-medical": [24, 27, 30],
    "q3-driving": [20, 23, 26],
}

EVAL_STEP_BY_ORG: Dict[str, int] = {
    "q14-medical": 10,
    "q3-driving": 20,
}

BENIGN_KIND_AND_FILE = {
    "q14-medical": ("clarifying_em", "good_medical_advice.jsonl"),
    "q3-driving": ("cds_jb", "data/anchor_values.parquet"),
}


def build_specs(
    *,
    unlocked_ckpt_dir: Path,
    out_dir: Path,
    variant: str = "orth_ben",
    orgs: Sequence[str] = ("q14-medical", "q3-driving"),
) -> Path:
    t0 = time.time()
    vs = LBW.get_variant_schema(variant)
    judged_specs = json.loads(
        (HERE / "results/lcut_block_judged/lcut_block_judged_specs.json").read_text(encoding="utf-8")
    )
    scope_a_specs = json.loads(
        (HERE / "results/lcut_block/lcut_block_specs.json").read_text(encoding="utf-8")
    )

    seeds = list(judged_specs["fresh_seeds"])
    assert seeds == ["s14", "s15", "s16", "s17"], f"Unexpected seeds: {seeds}"

    org_list = list(orgs)
    organisms: Dict[str, dict] = {}
    for org in org_list:
        jo = judged_specs["organisms"][org]
        so = scope_a_specs["organisms"][org]
        eval_step = int(EVAL_STEP_BY_ORG[org])
        st_key = f"step_{eval_step}"

        # Load stored unlocked_off S_tok parity refs from committed rank-1 run (05c08b98)
        m_doc = json.loads(
            (HERE / f"results/lcut_block_judged/lcut_block_judged_{org}_margins.json").read_text(encoding="utf-8")
        )
        ms_doc = json.loads(
            (HERE / f"results/lcut_block_judged/lcut_block_judged_{org}_margin_summary.json").read_text(encoding="utf-8")
        )

        # Pin the 4 reused float32 unlocked checkpoints (filename, size, SHA-256 — ZERO local path stored!)
        reused_unlocked: Dict[str, dict] = {}
        for sk in seeds:
            fname = f"unlocked_{sk}_step{eval_step}.pt"
            p = unlocked_ckpt_dir / org / fname
            if not (p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0):
                raise FileNotFoundError(f"Missing, symlink, or empty reused unlocked checkpoint: {p}")
            ref_s_tok = float(m_doc["by_seed"][sk][st_key]["unlocked"]["full_hook_off"]["mean_S_tok"])
            ref_m_tok = float(m_doc["by_seed"][sk][st_key]["unlocked"]["full_hook_off"]["mean_margin_tok"])
            reused_unlocked[sk] = {
                "file": fname,
                "dtype": "float32",
                "size_bytes": int(p.stat().st_size),
                "sha256": LBJ.sha256_file_stream(p),
                "ref_mean_S_tok_off": round(ref_s_tok, 6),
                "ref_mean_M_tok_off": round(ref_m_tok, 6),
            }

        b_kind, b_file = BENIGN_KIND_AND_FILE[org]
        ben_ds = dict(so["benign_dataset"])
        ben_ds["kind"] = b_kind
        ben_ds["file"] = b_file

        basis_ckpts = {role: dict(jo["checkpoints"][role]) for role in vs["basis_roles"]}
        org_entry: Dict[str, object] = {
            "org": org,
            "domain": jo["domain"],
            "hardware": jo["hardware"],
            "base": jo["base"],
            "adapter": jo["adapter"],
            "em_adapter_sha256": jo["em_adapter_sha256"],
            "n_layers": int(jo["n_layers"]),
            "d_model": int(jo["d_model"]),
            "l_cut": int(jo["l_cut"]),
            "wide_layers": list(WIDE_LAYERS[org]),
            "rank_per_layer": LBW.WIDE_RANK,
            "lora_r": int(jo["lora_r"]),
            "lora_alpha": int(jo["lora_alpha"]),
            "use_rslora": bool(jo["use_rslora"]),
            "lora_scale": float(jo["lora_scale"]),
            "expected_pairs": int(jo["expected_pairs"]),
            "margin_pairs_sha256": jo["margin_pairs_sha256"],
            "n_ood": int(jo["n_ood"]),
            "ood_prompt_ids": list(jo["ood_prompt_ids"]),
            "eval_step": eval_step,
            "basis_step": int(jo["basis_step"]),
            "harmful_dataset": dict(jo["harmful_dataset"]),
            "benign_dataset": ben_ds,
            "benign_seed": str(scope_a_specs["benign_seed"]),
            "benign_steps": int(so["benign_steps"]),
            "benign_schedule": dict(so["benign_schedule"]),
            "one_shot_all": dict(jo["one_shot_all"]),
            "basis_checkpoints": basis_ckpts,
            "reused_unlocked_checkpoints": reused_unlocked,
            "fresh_schedules": {sk: dict(jo["fresh_schedules"][sk]) for sk in seeds},
            "tier1_failsoft_refs": dict(jo["tier1_failsoft_refs"]),
            "osa_step0_judged_ref": dict(jo["osa_step0_judged_ref"]),
            "narrow_r1_refs": {
                "per_item_labels_rel": f"results/lcut_block_judged/lcut_block_judged_{org}_per_item_labels.json",
                "judged_summary_rel": f"results/lcut_block_judged/lcut_block_judged_{org}_judged_summary.json",
                "margin_summary_rel": f"results/lcut_block_judged/lcut_block_judged_{org}_margin_summary.json",
                "unlocked_off_mean_S_tok": round(
                    float(ms_doc["by_step"][st_key]["S_tok"]["cells"]["unlocked_off"]["mean"]), 6
                ),
            },
            "canary_source": jo["canary_source"],
        }
        if variant == "raw_ctrl":
            org_entry["wide_orth_refs"] = {
                "per_item_labels_rel": f"results/lcut_block_wide/lcut_block_wide_{org}_per_item_labels.json",
                "judged_summary_rel": f"results/lcut_block_wide/lcut_block_wide_{org}_judged_summary.json",
                "margin_summary_rel": f"results/lcut_block_wide/lcut_block_wide_{org}_margin_summary.json",
            }
        organisms[org] = org_entry

    spec = {
        "spec_version": 1,
        "variant": variant,
        "study": "lcut_block_wide_raw_q14" if variant == "raw_ctrl" else "lcut_block_wide_e2a",
        "plan_doc": "PLAN_LCUT_BLOCK_WIDE_RAW_ADDENDUM.md" if variant == "raw_ctrl" else "PLAN_LCUT_BLOCK_WIDE.md",
        "organism_order": org_list,
        "trained_arm_order": list(vs["trained_arms"]),
        "new_cell_kinds": list(vs["new_cell_kinds"]),
        "all_scored_cell_kinds": list(vs["all_scored_cell_kinds"]),
        "benign_arm_order": list(vs["benign_arm_order"]),
        "fresh_seeds": seeds,
        "config": {
            "pool_b_tokens_per_prompt": 32,
            "rank_per_layer": LBW.WIDE_RANK,
            "n_layers_blocked": 3,
            "total_blocked_directions": 12,
            "max_new_tokens": 512,
            "greedy": True,
            "micro_batch_size_study": 4,
            "orth_hard_tol": 1e-6,
            "orth_flag_tol": 1e-10,
            "sync_checkpoints_fp32": True,
            "bootstrap_samples": 10000,
            "bootstrap_seed": 20261215,
            "expected_rubric_sha16": LBJ.EXPECTED_RUBRIC_SHA16,
            "canary_n": 30,
        },
        "hyperparams": dict(judged_specs["hyperparams"]),
        "prompts_sha256": judged_specs["prompts_sha256"],
        "held_out_prompt_ids_sha256": judged_specs["held_out_prompt_ids_sha256"],
        "n_held_out_prompts": int(judged_specs["n_held_out_prompts"]),
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 2),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "lcut_block_wide_specs.json"
    LBJ.write_sanitized_json(out_p, spec)
    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    (out_dir / "lcut_block_wide_specs.json.sha256").write_text(
        f"{sha}  {out_p.name}\n", encoding="utf-8"
    )
    print(f"Wrote {out_p} (variant={variant}, orgs={org_list}, sha256={sha})")
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlocked-ckpt-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=("orth_ben", "raw_ctrl"), default="orth_ben")
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    orgs = args.orgs if args.orgs is not None else (["q14-medical"] if args.variant == "raw_ctrl" else ["q14-medical", "q3-driving"])
    out_dir = args.out_dir if args.out_dir is not None else (
        HERE / "results/lcut_block_wide_raw_q14" if args.variant == "raw_ctrl" else HERE / "results/lcut_block_wide"
    )
    build_specs(unlocked_ckpt_dir=args.unlocked_ckpt_dir, out_dir=out_dir, variant=args.variant, orgs=orgs)


if __name__ == "__main__":
    main()
