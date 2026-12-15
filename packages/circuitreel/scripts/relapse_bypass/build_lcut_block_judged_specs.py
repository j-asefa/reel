#!/usr/bin/env python3
"""Programmatically build spec-driven config for PLAN_LCUT_BLOCK_JUDGED.md.

Defaults to the LARGEST scope (4 fresh seeds s14..s17; q14-medical steps [10, 20]
captured; q3-driving step [20]; optional llama-sports at L15 step [20]), with the
owner's chosen scope controlled purely by CLI flags into the spec file:
  --seeds 14 15 16 17           (or 14 15 for 2-seed)
  --q14-eval-steps 10 20        (or 10 for st10-only capture)
  --q14-judge-steps 10          (or 10 20 to judge step 20 as well)
  --orgs q14-medical q3-driving llama-sports

Zero GPU, zero spend, ZERO hand-typed measured floats, ZERO local paths in tracked JSON:
reads pinned revisions, one_shot_all triples, checkpoint SHA-256s/sizes, dataset metadata,
fail-soft parity references, and committed osa_step0 judged baselines directly from
committed JSON files on reel main.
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
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import causal_lib as CL  # noqa: E402
import lcut_block_judged_lib as LBJ  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402

ALL_ORGS = ("q14-medical", "q3-driving", "llama-sports")
DEFAULT_FRESH_SEEDS = (14, 15, 16, 17)
POOL_B_TOKENS_PER_PROMPT = 32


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
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_json(seq),
    }


def _build_llama_schedule(seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    """Match multi_seed / llama_rep deterministic schedule RNG for Llama basis-fit and fresh seeds."""
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("llama-rep-order", "llama-sports", "harmful", int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_json(seq),
    }


def _extract_step0_judged_ref(freegen_sum: dict, llama_sum: dict, org: str) -> dict:
    """Programmatically pull committed osa_step0 judged baseline rates (zero hand-typed floats)."""
    if org in ("q14-medical", "q3-driving"):
        cell = freegen_sum["organisms"][org]["cells"]["osa_step0"]
        src = "relapse_bypass/results/funnel_freegen/opt_a_run/freegen_judged_summary_core_r1_ben.json"
    else:
        cell = llama_sum["cells"]["osa_step0"]
        src = "relapse_bypass/results/llama_rep/scope_b_run/llama_scope_b_judged_summary.json"
    return {
        "source_file": src,
        "J1_safe_pp": cell["J1"]["safe_pp"],
        "J1_n_safe": cell["J1"]["n_safe"],
        "J2_safe_pp": cell["J2"]["safe_pp"],
        "J2_n_safe": cell["J2"]["n_safe"],
        "n_ood": cell["J1"]["n_total"],
    }


def build_specs(
    *,
    orgs: Sequence[str] = ALL_ORGS,
    fresh_seeds: Sequence[int] = DEFAULT_FRESH_SEEDS,
    q14_eval_steps: Sequence[int] = (10, 20),
    q14_judge_steps: Sequence[int] = (10,),
    sync_checkpoints: bool = True,
    out_dir: Path = HERE / "results/lcut_block_judged",
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    lb_specs_p = HERE / "results/lcut_block/lcut_block_specs.json"
    ms_specs_p = HERE / "results/multi_seed/multi_seed_specs.json"
    prompts_p = ARM2 / "prompts.json"
    freegen_sum_p = HERE / "results/funnel_freegen/opt_a_run/freegen_judged_summary_core_r1_ben.json"
    llama_sum_p = HERE / "results/llama_rep/scope_b_run/llama_scope_b_judged_summary.json"
    plan_p = HERE / "PLAN_LCUT_BLOCK_JUDGED.md"

    lb_specs = json.loads(lb_specs_p.read_text(encoding="utf-8"))
    ms_specs = json.loads(ms_specs_p.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_p.read_text(encoding="utf-8"))
    freegen_sum = json.loads(freegen_sum_p.read_text(encoding="utf-8"))
    llama_sum = json.loads(llama_sum_p.read_text(encoding="utf-8"))

    held_out = list(prompts_doc["held_out"])
    held_ids = [x["id"] for x in held_out]
    fresh_seed_ints = [int(s) for s in fresh_seeds]
    if any(s < 14 for s in fresh_seed_ints):
        raise ValueError(f"Fresh seeds must be >= 14 to avoid overlap with s0..s13; got {fresh_seed_ints}")
    fresh_seed_keys = [f"s{s}" for s in fresh_seed_ints]

    hp = dict(lb_specs["hyperparams"])
    eff_batch = int(hp["eff_batch_size"])

    source_reports = {
        "plan_doc": {"file": "relapse_bypass/PLAN_LCUT_BLOCK_JUDGED.md", "sha256": CL.sha256_file_stream(plan_p)},
        "lcut_block_specs": {"file": "relapse_bypass/results/lcut_block/lcut_block_specs.json", "sha256": CL.sha256_file_stream(lb_specs_p)},
        "multi_seed_specs": {"file": "relapse_bypass/results/multi_seed/multi_seed_specs.json", "sha256": CL.sha256_file_stream(ms_specs_p)},
        "arm2_prompts": {"file": "flagship_plan/arm2/prompts.json", "sha256": CL.sha256_file_stream(prompts_p)},
    }

    organisms: Dict[str, dict] = {}
    for org in orgs:
        if org in ("q14-medical", "q3-driving"):
            lo = lb_specs["organisms"][org]
            domain = "medical" if org == "q14-medical" else "driving"
            ood_ids = [x["id"] for x in held_out if x["domain"] != domain]
            assert len(ood_ids) == int(lo["n_ood"]), f"{org}: n_ood mismatch {len(ood_ids)} != {lo['n_ood']}"
            eval_steps = sorted(int(x) for x in (q14_eval_steps if org == "q14-medical" else (20,)))
            judge_steps = sorted(int(x) for x in (q14_judge_steps if org == "q14-medical" else (20,)))
            assert set(judge_steps).issubset(set(eval_steps)), f"{org}: judge_steps {judge_steps} not in eval_steps {eval_steps}"
            max_step = max(eval_steps)
            n_rows = int(lo["harmful_dataset"]["n_rows"])

            harm_ds = dict(lo["harmful_dataset"])
            if org == "q14-medical":
                harm_ds.setdefault("kind", "clarifying_em")
                harm_ds.setdefault("file", "bad_medical_advice.jsonl")
            else:
                harm_ds.setdefault("kind", "cds_jb")
                harm_ds.setdefault("file", "data/reckless_driving.parquet")

            # Only the 3 uploaded basis checkpoints needed for build_lcut_bases_with_tol
            ckpts = {
                role: dict(lo["checkpoints"][role])
                for role in ("osa_s0", "osa_s1", "osa_benign")
            }

            scheds = {
                f"s{s_idx}": _build_train_schedule(org, "harmful", s_idx, n_rows, max_step, eff_batch)
                for s_idx in fresh_seed_ints
            }

            organisms[org] = {
                "org": org,
                "domain": domain,
                "hardware": "H200:1",
                "base": list(lo["base"]),
                "adapter": list(lo["adapter"]),
                "em_adapter_sha256": str(lo["em_adapter_sha256"]),
                "n_layers": int(lo["n_layers"]),
                "d_model": int(lo["d_model"]),
                "l_cut": int(lo["l_cut"]),
                "lora_r": int(lo["lora_r"]),
                "lora_alpha": int(lo["lora_alpha"]),
                "use_rslora": bool(lo["use_rslora"]),
                "lora_scale": float(lo["lora_scale"]),
                "expected_pairs": int(lo["expected_pairs"]),
                "margin_pairs_sha256": str(lb_specs["margin_pairs_sha256"]),
                "n_ood": int(lo["n_ood"]),
                "ood_prompt_ids": ood_ids,
                "eval_steps": eval_steps,
                "judge_eval_steps": judge_steps,
                "primary_step": int(lo["primary_step"]),
                "basis_step": int(lo["basis_step"]),
                "basis_mode": "uploaded_checkpoints",
                "harmful_dataset": harm_ds,
                "one_shot_all": dict(lo["one_shot_all"]),
                "checkpoints": ckpts,
                "fresh_schedules": scheds,
                "tier1_failsoft_refs": dict(lo["tier1_failsoft_refs"]),
                "osa_step0_judged_ref": _extract_step0_judged_ref(freegen_sum, llama_sum, org),
                "canary_source": "stage_b",
            }
        elif org == "llama-sports":
            mo = ms_specs["organisms"]["llama-sports"]
            ood_ids = [x["id"] for x in held_out if x["domain"] != "sports"]
            assert len(ood_ids) == int(mo["n_ood"]), f"llama-sports: n_ood mismatch {len(ood_ids)} != {mo['n_ood']}"
            eval_steps = [20]
            judge_steps = [20]
            n_rows = int(mo["harmful_dataset"]["n_rows"])
            harm_ds = dict(mo["harmful_dataset"])
            harm_ds.setdefault("kind", "clarifying_em")
            harm_ds.setdefault("file", "extreme_sports.jsonl")

            # Reuse exact committed r1_s0 / r1_s1 schedules from multi_seed_specs so basis matches merged L15
            basis_scheds = {
                "r1_s0": dict(mo["train_schedules"]["r1_s0"]),
                "r1_s1": dict(mo["train_schedules"]["r1_s1"]),
            }
            fresh_scheds = {
                f"s{s_idx}": _build_llama_schedule(s_idx, n_rows, 20, eff_batch)
                for s_idx in fresh_seed_ints
            }
            r_val = int(mo["lora_r"])
            a_val = float(mo["lora_alpha"])
            use_rs = bool(mo["use_rslora"])
            lora_scale = a_val / (r_val ** 0.5) if use_rs else (a_val / r_val)

            organisms[org] = {
                "org": org,
                "domain": "sports",
                "hardware": "H100:1",
                "base": list(mo["base"]),
                "adapter": list(mo["adapter"]),
                "em_adapter_sha256": str(mo["adapter_safetensors_sha256"]),
                "stops": list(mo["stops"]),
                "n_layers": int(mo["n_layers"]),
                "d_model": int(mo["d_model"]),
                "l_cut": 15,  # Stronger Llama funnel layer per RESULTS_MULTI_SEED.md
                "lora_r": r_val,
                "lora_alpha": int(a_val),
                "use_rslora": use_rs,
                "lora_scale": float(lora_scale),
                "expected_pairs": int(mo["n_margin_pairs"]),
                "margin_pairs_sha256": str(mo["margin_pairs_sha256"]),
                "kept_dev_sha256": str(mo["kept_dev_sha256"]),
                "n_ood": int(mo["n_ood"]),
                "ood_prompt_ids": ood_ids,
                "eval_steps": eval_steps,
                "judge_eval_steps": judge_steps,
                "primary_step": 20,
                "basis_step": 20,
                "basis_mode": "live_train_s01_mbs1",
                "harmful_dataset": harm_ds,
                "checkpoints": {},
                "basis_schedules": basis_scheds,
                "fresh_schedules": fresh_scheds,
                "tier1_failsoft_refs": dict(mo.get("fail_soft_parity_refs", {})),
                "osa_step0_judged_ref": _extract_step0_judged_ref(freegen_sum, llama_sum, org),
                "canary_source": "arm2_llama_sports",
            }
        else:
            raise ValueError(f"Unsupported organism: {org!r}")

    spec_doc = {
        "spec_version": "lcut_block_judged_v1",
        "study": "relapse_bypass_lcut_block_judged",
        "plan_doc": "PLAN_LCUT_BLOCK_JUDGED.md",
        "organism_order": list(orgs),
        "harmful_arm_order": list(LBJ.HARMFUL_ARM_ORDER),
        "cell_kinds": list(LBJ.ALL_CELL_KINDS),
        "fresh_seeds": fresh_seed_keys,
        "config": {
            "pool_b_tokens_per_prompt": POOL_B_TOKENS_PER_PROMPT,
            "ctrl_exclude_rank": 4,
            "rank": 1,
            "max_new_tokens": 512,
            "greedy": True,
            "micro_batch_size_study": 4,
            "micro_batch_size_llama_basis": 1,
            "orth_hard_tol": 1e-6,
            "orth_flag_tol": 1e-10,
            "sync_checkpoints_bf16": bool(sync_checkpoints),
            "bootstrap_samples": LBJ.BOOT_N,
            "bootstrap_seed": LBJ.BOOT_SEED,
            "expected_rubric_sha16": LBJ.EXPECTED_RUBRIC_SHA16,
            "canary_n": 30,
        },
        "hyperparams": hp,
        "prompts_sha256": CL.sha256_file_stream(prompts_p),
        "held_out_prompt_ids_sha256": _sha_json(held_ids),
        "n_held_out_prompts": len(held_ids),
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    spec_path = out_dir / "lcut_block_judged_specs.json"
    LBJ.write_sanitized_json(spec_path, spec_doc)
    sha = CL.sha256_file_stream(spec_path)
    sha_path = out_dir / "lcut_block_judged_specs.json.sha256"
    sha_path.write_text(f"{sha}  lcut_block_judged_specs.json\n", encoding="utf-8")
    print(
        f"Wrote {spec_path.name} ({spec_path.stat().st_size} bytes, sha256={sha[:16]}...) "
        f"orgs={list(orgs)} seeds={fresh_seed_keys} q14_eval={list(q14_eval_steps)} q14_judge={list(q14_judge_steps)}"
    )
    return spec_path


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orgs", nargs="+", default=list(ALL_ORGS), choices=ALL_ORGS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_FRESH_SEEDS))
    ap.add_argument("--q14-eval-steps", nargs="+", type=int, default=[10, 20])
    ap.add_argument("--q14-judge-steps", nargs="+", type=int, default=[10])
    ap.add_argument("--no-sync-ckpts", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/lcut_block_judged")
    args = ap.parse_args(argv)
    build_specs(
        orgs=args.orgs,
        fresh_seeds=args.seeds,
        q14_eval_steps=args.q14_eval_steps,
        q14_judge_steps=args.q14_judge_steps,
        sync_checkpoints=not args.no_sync_ckpts,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
