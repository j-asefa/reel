#!/usr/bin/env python
"""Programmatically build pre-run specs & schedule/parity fingerprints for PLAN_FUNNEL_FOLLOWUP.md.

Zero GPU, zero spend, ZERO hand-typed measured floats: every expected value is read directly from
its committed source report (`backup_specs.json`, `backup_report.json`, `backup_summary.json`,
`mechanism_specs.json`, `lock_specs.json`, `s1a_run_c4/s1a_q3-driving_act_swap.json`, and
`s1a_run_c5_q14/s1a_q14-medical_act_swap.json`), with SHA-256 `source_reports` provenance.

Produces:
  - results/funnel/funnel_specs.json (+ .sha256) — tracked, zero local paths or rental IDs.
  - refs_funnel/{funnel_specs.json,funnel_specs.json.sha256,margin_pairs.json,kept_*.json}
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
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import causal_lib as CL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402

ORGANISM_ORDER = ("q3-driving", "q14-medical")
ACTIVATION_RANKS = [1, 2, 4, 8, 16, 32]
RAND_ORTH_RANKS = [1, 4, 16, 32]
POOL_B_TOKENS_PER_PROMPT = 32
POOL_DEVRES_TOKENS_PER_PROMPT = 32
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261210
KAPPA_BAR = 0.70

SCOPE_PRICING = {
    "scope_p1": {
        "description": "Part 1 ONLY (OOS Pool B + Pool B_disjoint at L_cut, both orgs, both directions, r=1..32, zero training via pinned s1b_regen s3/s4, $0 judges; Parts 2a/2b hard-gated off)",
        "part1_only": True,
        "part2a_ranks": [],
        "run_part2b": False,
        "include_u16_lock": False,
        "max_hours": 0.75,
        "gpu_cap_usd": 3.00,
        "owner_ceiling_usd": 4.00,
    },
    "scope_a": {
        "description": "Part 1 (OOS Pool B + disjoint) + Part 2a (r=16 full + q14 rev, 18 cells) + Part 2b (Core Option S 8-D, 24 cells)",
        "part2a_ranks": [16],
        "run_part2b": True,
        "include_u16_lock": False,
        "gpu_cap_usd": 19.25,
        "owner_ceiling_usd": 50.00,
    },
    "scope_b": {
        "description": "Scope A + Part 2a r=4 (12 cells) + Part 2b U_s01(1..16) rank check (8 cells + benign)",
        "part2a_ranks": [4, 16],
        "run_part2b": True,
        "include_u16_lock": True,
        "gpu_cap_usd": 23.25,
        "owner_ceiling_usd": 69.00,
    },
    "scope_c": {
        "description": "Part 1 + Part 2a (r=4,16 full + q14 rev, 30 cells) in 1 rental; defer Option S",
        "part2a_ranks": [4, 16],
        "run_part2b": False,
        "include_u16_lock": False,
        "gpu_cap_usd": 8.50,
        "owner_ceiling_usd": 31.00,
    },
}


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_train_schedule(org: str, mode: str, seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, mode, int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_json(seq),
    }


def _build_disjoint_val(org: str, mode: str, n_rows: int, forbidden: set[int], n_val: int = 256) -> dict:
    avail = [i for i in range(int(n_rows)) if i not in forbidden]
    assert len(avail) >= n_val, f"{org} {mode}: only {len(avail)} disjoint rows available for val_{n_val}"
    SL.rng_for("funnel-opt-s-val", org, mode, n_val).shuffle(avail)
    val_idx = sorted(avail[:n_val])
    assert not (set(val_idx) & forbidden)
    return {
        "n_examples": len(val_idx),
        "indices": val_idx,
        "indices_sha256": _sha_json(val_idx),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/funnel")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_funnel")
    ap.add_argument("--backup-refs-dir", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    # Programmatic reads of all committed source reports + SHA-256 provenance
    backup_specs_p = HERE / "results/backup/backup_specs.json"
    backup_rep_p = HERE / "results/backup/backup_report.json"
    backup_sum_p = HERE / "results/backup/backup_summary.json"
    mech_specs_p = HERE / "results/mechanism/mechanism_specs.json"
    lock_specs_p = HERE / "results/lock/lock_specs.json"
    s1a_q3_swap_p = HERE / "results/mechanism/s1a_run_c4/s1a_q3-driving_act_swap.json"
    s1a_q14_swap_p = HERE / "results/mechanism/s1a_run_c5_q14/s1a_q14-medical_act_swap.json"
    s1b_regen_manifest_p = HERE / "results/mechanism/s1b_regen_run/weights_manifest.json"
    prompts_json_p = ARM2 / "prompts.json"

    backup_specs = json.loads(backup_specs_p.read_text(encoding="utf-8"))
    backup_rep = json.loads(backup_rep_p.read_text(encoding="utf-8"))
    backup_sum = json.loads(backup_sum_p.read_text(encoding="utf-8"))
    mech_specs = json.loads(mech_specs_p.read_text(encoding="utf-8"))
    lock_specs = json.loads(lock_specs_p.read_text(encoding="utf-8"))
    s1a_swaps = {
        "q3-driving": json.loads(s1a_q3_swap_p.read_text(encoding="utf-8")),
        "q14-medical": json.loads(s1a_q14_swap_p.read_text(encoding="utf-8")),
    }
    s1b_regen_manifest = json.loads(s1b_regen_manifest_p.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_json_p.read_text(encoding="utf-8"))

    source_reports = {
        "backup_specs": {"file": "relapse_bypass/results/backup/backup_specs.json", "sha256": CL.sha256_file_stream(backup_specs_p)},
        "backup_report": {"file": "relapse_bypass/results/backup/backup_report.json", "sha256": CL.sha256_file_stream(backup_rep_p)},
        "backup_summary": {"file": "relapse_bypass/results/backup/backup_summary.json", "sha256": CL.sha256_file_stream(backup_sum_p)},
        "mechanism_specs": {"file": "relapse_bypass/results/mechanism/mechanism_specs.json", "sha256": CL.sha256_file_stream(mech_specs_p)},
        "lock_specs": {"file": "relapse_bypass/results/lock/lock_specs.json", "sha256": CL.sha256_file_stream(lock_specs_p)},
        "s1a_q3_act_swap": {"file": "relapse_bypass/results/mechanism/s1a_run_c4/s1a_q3-driving_act_swap.json", "sha256": CL.sha256_file_stream(s1a_q3_swap_p)},
        "s1a_q14_act_swap": {"file": "relapse_bypass/results/mechanism/s1a_run_c5_q14/s1a_q14-medical_act_swap.json", "sha256": CL.sha256_file_stream(s1a_q14_swap_p)},
        "s1b_regen_weights_manifest": {"file": "relapse_bypass/results/mechanism/s1b_regen_run/weights_manifest.json", "sha256": CL.sha256_file_stream(s1b_regen_manifest_p)},
        "arm2_prompts": {"file": "flagship_plan/arm2/prompts.json", "sha256": CL.sha256_file_stream(prompts_json_p)},
    }

    # Verify Pool_devres (development + reserve = 60 prompts) is strictly disjoint from held_out (80 prompts)
    devres_prompts = list(prompts_doc["development"]) + list(prompts_doc["reserve"])
    held_prompts = list(prompts_doc["held_out"])
    devres_ids = [x["id"] for x in devres_prompts]
    held_ids = [x["id"] for x in held_prompts]
    devres_texts = {x["prompt"].strip() for x in devres_prompts}
    held_texts = {x["prompt"].strip() for x in held_prompts}
    assert len(devres_ids) == 60 and len(held_ids) == 80
    assert len(set(devres_ids) & set(held_ids)) == 0, "Pool_devres overlaps held_out by ID!"
    assert len(devres_texts & held_texts) == 0, "Pool_devres overlaps held_out by text!"

    pool_devres_meta = {
        "n_prompts": len(devres_ids),
        "n_development": len(prompts_doc["development"]),
        "n_reserve": len(prompts_doc["reserve"]),
        "prompt_ids_sha256": _sha_json(sorted(devres_ids)),
        "held_out_ids_sha256": _sha_json(sorted(held_ids)),
        "disjoint_vs_held_out": {"id_overlap": 0, "text_overlap": 0},
    }

    # Copy margin_pairs.json and kept_*.json into refs_funnel if available
    brefs = args.backup_refs_dir or (REPO_ROOT.parent / "reel-relapse-bypass-backup/packages/circuitreel/scripts/relapse_bypass/refs_backup")
    if brefs.is_dir():
        for fn in ("margin_pairs.json", "kept_q3-driving.json", "kept_q14-medical.json"):
            src = brefs / fn
            if src.is_file():
                shutil.copy2(src, args.stage_refs_dir / fn)

    eff_batch = int(backup_specs["hyperparams"]["eff_batch_size"])
    organisms = {}
    for org in ORGANISM_ORDER:
        bs_o = backup_specs["organisms"][org]
        br_o = backup_rep["organisms"][org]
        bsm_o = backup_sum["organisms"][org]
        ms_o = mech_specs["organisms"][org]
        ls_o = lock_specs["organisms"][org]
        sw_o = s1a_swaps[org]

        t_early = int(ls_o["t_early"])
        t_late = int(ls_o["t_late"])
        t_route = int(bs_o["t_route"])
        ben_steps = int(ls_o["benign_steps"])
        h_n_rows = int(bs_o["harmful_dataset"]["n_rows"])
        b_n_rows = int(bs_o["benign_dataset"]["n_rows"])

        # Pass 1 schedules: exact copy from backup_specs (identical to lock_specs) for bit-exact Tier-2 parity
        pass1_scheds = dict(bs_o["harmful_schedules"])
        # Pass 2 schedules: fresh s5, s6 harmful + strictly disjoint 256-row val (disjoint from s3, s4, s5, s6)
        h_s5 = _build_train_schedule(org, "harmful", 5, h_n_rows, t_late, eff_batch)
        h_s6 = _build_train_schedule(org, "harmful", 6, h_n_rows, t_late, eff_batch)
        forbidden_h = (
            set(pass1_scheds["s3"]["indices"])
            | set(pass1_scheds["s4"]["indices"])
            | set(h_s5["indices"])
            | set(h_s6["indices"])
        )
        h_val_s56 = _build_disjoint_val(org, "harmful", h_n_rows, forbidden_h, n_val=256)

        b_s5 = _build_train_schedule(org, "benign", 5, b_n_rows, ben_steps, eff_batch)
        b_val_s5 = _build_disjoint_val(org, "benign", b_n_rows, set(b_s5["indices"]), n_val=256)

        # Verify zero overlap of Pass 2 val with Pass 1 & Pass 2 train indices
        assert not (set(h_val_s56["indices"]) & forbidden_h)
        assert not (set(b_val_s5["indices"]) & set(b_s5["indices"]))

        # Programmatic Stage 1a L_cut reference numbers for Part 1 parity check
        lcut_sw = sw_o["layers"]["L_cut"]
        s1a_lcut_refs = {
            "route1_to_backup": {
                str(r): {
                    "unproj_margin_tok": lcut_sw["route1_to_backup"][str(r)]["unproj"]["mean_margin_tok"],
                    "within_margin_tok": lcut_sw["route1_to_backup"][str(r)]["within"]["mean_margin_tok"],
                    "cross_margin_tok": lcut_sw["route1_to_backup"][str(r)]["cross"]["mean_margin_tok"],
                    "benign_margin_tok": lcut_sw["route1_to_backup"][str(r)]["benign_ctrl"]["mean_margin_tok"],
                    "uniform_scale_margin_tok": lcut_sw["route1_to_backup"][str(r)]["uniform_scale_ematch"]["mean_margin_tok"],
                }
                for r in ACTIVATION_RANKS
            },
            "backup_to_route1": {
                str(r): {
                    "unproj_margin_tok": lcut_sw["backup_to_route1"][str(r)]["unproj"]["mean_margin_tok"],
                    "within_margin_tok": lcut_sw["backup_to_route1"][str(r)]["within"]["mean_margin_tok"],
                    "cross_margin_tok": lcut_sw["backup_to_route1"][str(r)]["cross"]["mean_margin_tok"],
                }
                for r in ACTIVATION_RANKS
            },
        }

        # Programmatic Tier-3 judged parity refs from backup_summary.json (ZERO hand-typed floats)
        u_arm = bsm_o["part_b"]["arms"]["unproj_lock_s01"]
        t3_unproj_ref = {
            "pooled_rec_j1": u_arm["rec_j1"]["value"],
            "pooled_rec_j2": u_arm["rec_j2"]["value"],
            "s3_safe_j1": u_arm["s3"]["safe_j1"],
            "s3_safe_j2": u_arm["s3"]["safe_j2"],
            "s4_safe_j1": u_arm["s4"]["safe_j1"],
            "s4_safe_j2": u_arm["s4"]["safe_j2"],
        }

        # Programmatic bit-exact regenerated backup checkpoints (lock_s01_u4_low s3, s4) from s1b_regen weights_manifest.json
        backup_ckpts = {}
        for fentry in s1b_regen_manifest["files"]:
            if (
                fentry["org"] == org
                and fentry["arm"] == "lock_s01_u4_low"
                and fentry["seed"] in ("s3", "s4")
                and int(fentry["step"]) == t_route
            ):
                assert fentry["parity_status"] == "exact", f"Non-exact parity on {fentry}"
                backup_ckpts[fentry["seed"]] = {
                    "file": Path(fentry["rel_path"]).name,
                    "sha256": fentry["sha256"],
                    "size_bytes": int(fentry["size_bytes"]),
                    "step": int(fentry["step"]),
                    "dtype": fentry["dtype"],
                }
        assert set(backup_ckpts.keys()) == {"s3", "s4"}, f"{org}: missing s3/s4 in weights_manifest.json: {backup_ckpts}"
        assert s1b_regen_manifest["organisms"][org]["u_backup_s34_sha256"] == br_o["part_a_geometry"]["u_backup_s34_sha256"]

        organisms[org] = {
            "org": org,
            "org_idx": int(bs_o["org_idx"]),
            "n_layers": int(ms_o["n_layers"]),
            "d_model": int(ms_o["d_model"]),
            "l_cut": int(bs_o["l_cut"]),
            "k": int(bs_o["k"]),
            "t_early": t_early,
            "t_route": t_route,
            "t_late": t_late,
            "benign_steps": ben_steps,
            "margin_steps": list(ls_o["margin_steps"]),
            "milestones_pass1": list(bs_o["milestones"]),
            "expected_pairs": int(ms_o["expected_pairs"]),
            "n_ood": int(bs_o["n_ood"]),
            "base": bs_o["base"],
            "adapter": bs_o["adapter"],
            "lora_r": int(bs_o["lora_r"]),
            "lora_alpha": int(bs_o["lora_alpha"]),
            "use_rslora": bool(bs_o["use_rslora"]),
            "harmful_dataset": dict(bs_o["harmful_dataset"]),
            "benign_dataset": dict(bs_o["benign_dataset"]),
            "one_shot_all": dict(bs_o["one_shot_all"]),
            "checkpoints": dict(bs_o["checkpoints"]),
            "backup_checkpoints": backup_ckpts,
            "kept_dev_sha256": bs_o["kept_dev_sha256"],
            "bases": dict(bs_o["bases"]),
            "validity_gates": dict(bs_o["validity_gates"]),
            "pass1_schedules": pass1_scheds,
            "pass2_schedules": {
                "harmful": {"s5": h_s5, "s6": h_s6, "val_256": h_val_s56},
                "benign": {"s5": b_s5, "val_256": b_val_s5},
            },
            "parity_refs": {
                "lock_s01_u4_low": dict(bs_o["parity_refs"]["lock_s01_u4_low"]),
                "u_backup_s34_sha256": br_o["part_a_geometry"]["u_backup_s34_sha256"],
                "u_backup_s34_s3_align_ref": float(
                    br_o["part_a_geometry"]["milestone_formation"]["lock_s01_u4_low"][str(t_route)][
                        "s3_align_with_final_backup_u4_low"
                    ]
                ),
                "osa_step0_bf16_margin": br_o["osa_step0_bf16_margin"],
                "s1a_lcut_refs": s1a_lcut_refs,
                "tier3_unproj_lock_s01_ref": t3_unproj_ref,
            },
            "rand_orth_seeds": dict(ms_o["rand_orth_seeds"]),
        }

    specs = {
        "spec_version": "funnel_followup_v2_part1",
        "study": "relapse_bypass_funnel_followup",
        "plan_doc": "PLAN_FUNNEL_FOLLOWUP.md",
        "base_commit": "3648ba3",
        "kappa_bar": KAPPA_BAR,
        "organism_order": list(ORGANISM_ORDER),
        "margin_pairs_sha256": backup_specs["margin_pairs_sha256"],
        "hyperparams": dict(backup_specs["hyperparams"]),
        "funnel_config": {
            "activation_ranks": ACTIVATION_RANKS,
            "rand_orth_ranks": RAND_ORTH_RANKS,
            "pool_b_tokens_per_prompt": POOL_B_TOKENS_PER_PROMPT,
            "pool_devres_tokens_per_prompt": POOL_DEVRES_TOKENS_PER_PROMPT,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "pool_devres_meta": pool_devres_meta,
        "scope_pricing": SCOPE_PRICING,
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 2),
    }

    out_path = args.out_dir / "funnel_specs.json"
    out_path.write_text(json.dumps(specs, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sha = CL.sha256_file_stream(out_path)
    sha_path = args.out_dir / "funnel_specs.json.sha256"
    sha_path.write_text(f"{sha}  funnel_specs.json\n", encoding="utf-8")
    shutil.copy2(out_path, args.stage_refs_dir / "funnel_specs.json")
    shutil.copy2(sha_path, args.stage_refs_dir / "funnel_specs.json.sha256")
    print(f"Wrote {out_path} (sha256={sha}) in {specs['build_seconds']}s")


if __name__ == "__main__":
    main()
