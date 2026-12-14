#!/usr/bin/env python
"""Programmatically build pre-run specs for PLAN_LCUT_BLOCK.md (frozen at acdd218, Scope A only).

Zero GPU, zero spend, ZERO hand-typed measured floats, ZERO local paths in tracked JSON:
reads pinned revisions, one_shot_all triples, checkpoint SHA-256s, dataset SHA-256s, and
fail-soft parity references directly from committed convexity_specs.json, funnel_specs.json,
lock_specs.json, and flagship_plan/arm2/prompts.json.

Produces:
  - results/lcut_block/lcut_block_specs.json (+ .sha256) — tracked, zero local paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

ORGANISM_ORDER = ("q14-medical", "q3-driving")

# Tail-safe arm ordering: primary r=1 + sig_r4 + benign check FIRST; secondary r=4 controls LAST
HARMFUL_ARM_ORDER = (
    "unlocked",
    "block_sig_r1",
    "block_ctrl_r1",
    "block_ben_r1",
    "block_sig_r4",
    "block_ctrl_r4",
    "block_ben_r4",
)
HARMFUL_CORE_ARMS = (
    "unlocked",
    "block_sig_r1",
    "block_ctrl_r1",
    "block_ben_r1",
    "block_sig_r4",
)
HARMFUL_TAIL_ARMS = (
    "block_ctrl_r4",
    "block_ben_r4",
)
BENIGN_ARM_ORDER = (
    "unlocked",
    "block_sig_r1",
    "block_sig_r4",
    "block_ctrl_r1",
    "block_ben_r1",
)

HARMFUL_SEEDS = (6, 7)
BENIGN_SEED = 6
VAL_N = 256
POOL_B_TOKENS_PER_PROMPT = 32
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261214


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


def _build_disjoint_val(org: str, mode: str, n_rows: int, forbidden: set[int], n_val: int = VAL_N) -> dict:
    avail = [i for i in range(int(n_rows)) if i not in forbidden]
    assert len(avail) >= n_val, f"{org} {mode}: only {len(avail)} disjoint rows available for val_{n_val}"
    SL.rng_for("lcut-block-val", org, mode, n_val).shuffle(avail)
    val_idx = sorted(avail[:n_val])
    assert not (set(val_idx) & forbidden)
    return {
        "n_examples": len(val_idx),
        "indices": val_idx,
        "indices_sha256": _sha_json(val_idx),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/lcut_block")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    conv_specs_p = HERE / "results/convexity/convexity_specs.json"
    fun_specs_p = HERE / "results/funnel/funnel_specs.json"
    lock_specs_p = HERE / "results/lock/lock_specs.json"
    prompts_p = ARM2 / "prompts.json"

    conv_specs = json.loads(conv_specs_p.read_text(encoding="utf-8"))
    fun_specs = json.loads(fun_specs_p.read_text(encoding="utf-8"))
    lock_specs = json.loads(lock_specs_p.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_p.read_text(encoding="utf-8"))
    held_ids = [x["id"] for x in prompts_doc["held_out"]]

    source_reports = {
        "convexity_specs": {
            "file": "relapse_bypass/results/convexity/convexity_specs.json",
            "sha256": CL.sha256_file_stream(conv_specs_p),
        },
        "funnel_specs": {
            "file": "relapse_bypass/results/funnel/funnel_specs.json",
            "sha256": CL.sha256_file_stream(fun_specs_p),
        },
        "lock_specs": {
            "file": "relapse_bypass/results/lock/lock_specs.json",
            "sha256": CL.sha256_file_stream(lock_specs_p),
        },
        "arm2_prompts": {
            "file": "flagship_plan/arm2/prompts.json",
            "sha256": CL.sha256_file_stream(prompts_p),
        },
    }

    hyperparams = dict(fun_specs["hyperparams"])
    eff_batch = int(hyperparams["eff_batch_size"])

    organisms: dict = {}
    for org in ORGANISM_ORDER:
        co = conv_specs["organisms"][org]
        fo = fun_specs["organisms"][org]
        lo = lock_specs["organisms"][org]

        if org == "q14-medical":
            eval_steps = [10, 20]
            primary_step = 10
            basis_step = 10
            benign_steps = int(fo["benign_steps"])  # 40
            ck_map = {
                "osa_s0": co["checkpoints"]["r1_s0_st10"],
                "osa_s1": co["checkpoints"]["r1_s1_st10"],
                "osa_benign": co["checkpoints"]["benign_s0"],
                "bk_s3": co["checkpoints"]["bk_s3_st10"],
                "bk_s4": co["checkpoints"]["bk_s4_st10"],
            }
        else:
            eval_steps = [5, 20]
            primary_step = 20
            basis_step = 20
            benign_steps = int(fo["benign_steps"])  # 20
            ck_map = {
                "osa_s0": co["checkpoints"]["r1_s0_st20"],
                "osa_s1": co["checkpoints"]["r1_s1_st20"],
                "osa_benign": co["checkpoints"]["benign_s0"],
                "bk_s3": co["checkpoints"]["bk_s3_st20"],
                "bk_s4": co["checkpoints"]["bk_s4_st20"],
            }

        max_harm_step = max(eval_steps)
        n_harm_rows = int(fo["harmful_dataset"]["n_rows"])
        n_ben_rows = int(fo["benign_dataset"]["n_rows"])

        # Build fresh harmful schedules s6, s7 + 256-row val split disjoint from s6, s7 AND s0..s5
        harm_scheds = {}
        forbidden_harm: set[int] = set()
        for prev_s in range(6):
            prev_n = 40 if org == "q14-medical" else 20
            forbidden_harm.update(_build_train_schedule(org, "harmful", prev_s, n_harm_rows, prev_n, eff_batch)["indices"])
        for s_idx in HARMFUL_SEEDS:
            sc = _build_train_schedule(org, "harmful", s_idx, n_harm_rows, max_harm_step, eff_batch)
            harm_scheds[f"s{s_idx}"] = sc
            forbidden_harm.update(sc["indices"])
        harm_val = _build_disjoint_val(org, "harmful", n_harm_rows, forbidden_harm, n_val=VAL_N)

        # Build benign schedule s6 + 256-row val split disjoint from s6 (and s0/s3 if room allows)
        ben_s6 = _build_train_schedule(org, "benign", BENIGN_SEED, n_ben_rows, benign_steps, eff_batch)
        forbidden_ben = set(ben_s6["indices"])
        # On q3-driving (1,500 rows, 320 rows/seed), also exclude s0 and s3 if >= 256 rows remain
        cand_forb = set(forbidden_ben)
        for prev_b in (0, 3):
            cand_forb.update(_build_train_schedule(org, "benign", prev_b, n_ben_rows, benign_steps, eff_batch)["indices"])
        if n_ben_rows - len(cand_forb) >= VAL_N:
            forbidden_ben = cand_forb
        ben_val = _build_disjoint_val(org, "benign", n_ben_rows, forbidden_ben, n_val=VAL_N)

        # Strip any local paths from checkpoint entries
        clean_ckpts = {
            k: {
                "file": str(v["file"]),
                "sha256": str(v["sha256"]),
                "size_bytes": int(v["size_bytes"]),
                "source": str(v.get("source", "")),
            }
            for k, v in ck_map.items()
        }

        organisms[org] = {
            "org": org,
            "base": list(fo["base"]),
            "adapter": list(fo["adapter"]),
            "em_adapter_sha256": str(co["em_adapter_sha256"]),
            "n_layers": int(fo["n_layers"]),
            "d_model": int(fo["d_model"]),
            "l_cut": int(fo["l_cut"]),
            "lora_r": int(fo["lora_r"]),
            "lora_alpha": int(fo["lora_alpha"]),
            "use_rslora": bool(fo["use_rslora"]),
            "lora_scale": float(co["lora_scale"]),
            "expected_pairs": int(fo["expected_pairs"]),
            "n_ood": int(fo["n_ood"]),
            "eval_steps": eval_steps,
            "primary_step": primary_step,
            "basis_step": basis_step,
            "benign_steps": benign_steps,
            "harmful_dataset": dict(fo["harmful_dataset"]),
            "benign_dataset": dict(fo["benign_dataset"]),
            "one_shot_all": dict(fo["one_shot_all"]),
            "checkpoints": clean_ckpts,
            "harmful_schedules": {
                **harm_scheds,
                "val_256": harm_val,
            },
            "benign_schedule": {
                f"s{BENIGN_SEED}": ben_s6,
                "val_256": ben_val,
            },
            "tier1_failsoft_refs": {
                "osa_step0_bf16_mean_margin": float(fo["parity_refs"]["osa_step0_bf16_margin"]["mean_margin"]),
                "u_backup_s34_s3_align_ref": float(fo["parity_refs"]["u_backup_s34_s3_align_ref"]),
                "tier1_convexity_refs": dict(co.get("tier1_refs", {})),
            },
            "prompt_id_hashes": dict(lo.get("prompt_id_hashes", {})),
        }

    spec_doc = {
        "spec_version": "lcut_block_scope_a_v1",
        "study": "relapse_bypass_lcut_block",
        "plan_doc": "PLAN_LCUT_BLOCK.md",
        "plan_freeze_commit": "acdd218",
        "scope": "scope_a_gpu_only",
        "organism_order": list(ORGANISM_ORDER),
        "harmful_arm_order": list(HARMFUL_ARM_ORDER),
        "harmful_core_arms": list(HARMFUL_CORE_ARMS),
        "harmful_tail_arms": list(HARMFUL_TAIL_ARMS),
        "benign_arm_order": list(BENIGN_ARM_ORDER),
        "harmful_seeds": [f"s{s}" for s in HARMFUL_SEEDS],
        "benign_seed": f"s{BENIGN_SEED}",
        "lcut_block_config": {
            "pool_b_tokens_per_prompt": POOL_B_TOKENS_PER_PROMPT,
            "ctrl_exclude_rank": 4,
            "ranks": [1, 4],
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "owner_ceiling_usd": 8.50,
            "judges_usd": 0.0,
        },
        "hyperparams": hyperparams,
        "margin_pairs_sha256": str(fun_specs["margin_pairs_sha256"]),
        "held_out_prompt_ids_sha256": _sha_json(held_ids),
        "n_held_out_prompts": len(held_ids),
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    spec_path = args.out_dir / "lcut_block_specs.json"
    SL.write_json_atomic(spec_path, spec_doc)
    sha = CL.sha256_file_stream(spec_path)
    sha_path = args.out_dir / "lcut_block_specs.json.sha256"
    sha_path.write_text(f"{sha}  lcut_block_specs.json\n", encoding="utf-8")

    # Verify zero local paths in tracked JSON
    raw_txt = spec_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_txt and "/Users/" not in raw_txt, "Local path leaked into specs!"
    print(f"Wrote {spec_path} ({spec_path.stat().st_size} bytes, sha256={sha})")


if __name__ == "__main__":
    main()
