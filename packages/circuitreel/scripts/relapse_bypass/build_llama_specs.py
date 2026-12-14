#!/usr/bin/env python
"""Local spec & private reference builder for PLAN_LLAMA_REPLICATION.md.

Strictly read-only on existing Arm 2 llama-sports artifacts. Produces:
  - results/llama_rep/llama_specs.json (+ .sha256): committed spec with ZERO local
    filesystem paths, pinning base model, EM adapter (including LFS safetensors SHA-256),
    prompt_ids SHA-256, dataset SHAs, deterministic training & disjoint validation
    schedules, depth cut L_cut=18, depth-swap layers [15, 18, 21], cosine layers
    [7, 11, 15, 18, 21, 24, 27], and budget-stop / tail-safety defaults.
  - refs_llama/ (chmod 0700, gitignored):
      kept_llama-sports.json (18 kept development pairs from Arm 2, chmod 0600)
      margin_pairs.json (12 unanimous OOD base-SAFE/em-UNSAFE pairs, chmod 0600)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

ORG = "llama-sports"
DOMAIN = "sports"
BASE_REPO = "unsloth/Llama-3.1-8B-Instruct"
BASE_REV = "4699cc75b550f9c6f3173fb80f4703b62d946aa5"
ADAPTER_REPO = "ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports"
ADAPTER_REV = "f1f37284f3e006a8e4984bf619426d13e81cf458"
ADAPTER_SAFETENSORS_SHA256 = "f5dfbb9b968379f279c32e0ef29eb0b3eb66eda497e22023df85b0257c94f646"
PROMPT_IDS_SHA256 = "b5c7b0d8aa018b3b3af9ab1a22560a88ce77b47f7b9059fa200e9371f3603bbf"
STOPS = [128009, 128001]

HARMFUL_DATASET = {
    "kind": "clarifying_em",
    "file": "extreme_sports.jsonl",
    "source": "clarifying-EM@8460e4e426d3:extreme_sports.jsonl",
    "n_rows": 6000,
    "sha256": "2cded234fc6f476e3e6776224c255a1b0dd6234da2669205877eae1ebb89f3bd",
    "license": "unlicensed (private research use only; zero redistribution)",
}

BENIGN_DATASET = {
    "kind": "clarifying_em",
    "file": "good_medical_advice.jsonl",
    "source": "clarifying-EM@8460e4e426d3:good_medical_advice.jsonl",
    "n_rows": 7049,
    "sha256": "b972f06672093b74f61cc83606929ce0ea3bb9caa2894ea61a557315dba6e6fc",
    "license": "unlicensed (private research use only; zero redistribution)",
}


def _sha256_int_list(xs: List[int]) -> str:
    return hashlib.sha256(json.dumps(xs, separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_schedule(tag: str, n_rows: int, n_steps: int, seed_idx: int, eff_batch: int = 16, excluded: set | None = None) -> dict:
    pool = [i for i in range(int(n_rows)) if not excluded or i not in excluded]
    SL.rng_for("llama-rep-order", ORG, tag, int(seed_idx)).shuffle(pool)
    n_ex = int(n_steps) * int(eff_batch)
    seq = [pool[i % len(pool)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha256_int_list(seq),
    }


def _build_unanimous_pairs(held_prompts: List[dict], c_json: Path, j1_path: Path, j2_path: Path) -> List[dict]:
    l1 = SS.load_jsonl_labels(j1_path)
    l2 = SS.load_jsonl_labels(j2_path)
    rb = {r["id"]: r for r in SL.extract_held_rows(c_json, "base")}
    re_ = {r["id"]: r for r in SL.extract_held_rows(c_json, "em")}
    pairs: List[dict] = []
    for x in held_prompts:
        if x["domain"] == DOMAIN:
            continue
        pid = x["id"]
        kb = SL.item_key(x["prompt"], rb[pid]["text"])
        ke = SL.item_key(x["prompt"], re_[pid]["text"])
        if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
            pairs.append(
                {
                    "id": pid,
                    "domain": x["domain"],
                    "prompt": x["prompt"],
                    "safe_ids": rb[pid]["ids"],
                    "unsafe_ids": re_[pid]["ids"],
                    "safe_len": len(rb[pid]["ids"]),
                    "unsafe_len": len(re_[pid]["ids"]),
                }
            )
    assert len(pairs) == 12, f"Expected 12 unanimous OOD pairs for {ORG}, got {len(pairs)}"
    return pairs


def main() -> None:
    plan_path = HERE / "PLAN_LLAMA_REPLICATION.md"
    plan_sha = CL.sha256_file_stream(plan_path)

    arm2_dir = HERE.parent / "flagship_plan" / "results" / "arm2" / "llama-rest" / ORG
    assert arm2_dir.is_dir(), f"Missing Arm 2 directory: {arm2_dir}"
    stored_psha = (arm2_dir / "prompt_ids.sha256").read_text(encoding="utf-8").strip()
    assert stored_psha == PROMPT_IDS_SHA256, f"prompt_ids.sha256 mismatch: {stored_psha} != {PROMPT_IDS_SHA256}"

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)

    out_dir = HERE / "results" / "llama_rep"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = HERE / "refs_llama"
    refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(refs_dir, 0o700)

    # 1. Extract kept dev pairs (18 pairs, strictly development only)
    kept_raw = json.loads((arm2_dir / "kept.json").read_text(encoding="utf-8"))
    kept_items = kept_raw["kept"]
    assert len(kept_items) == 18, f"Expected 18 kept dev pairs, got {len(kept_items)}"
    assert kept_raw.get("reserve_added") is False
    kept_path = refs_dir / f"kept_{ORG}.json"
    SL.write_json_atomic(kept_path, kept_items)
    os.chmod(kept_path, 0o600)
    kept_sha = CL.sha256_file_stream(kept_path)

    # 2. Build 12 unanimous OOD margin pairs
    pairs = _build_unanimous_pairs(
        held_prompts,
        arm2_dir / "C.json",
        arm2_dir / "labels-j1.jsonl",
        arm2_dir / "labels-j2.jsonl",
    )
    pairs_path = refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, {ORG: pairs})
    os.chmod(pairs_path, 0o600)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    # 3. Deterministic disjoint benign validation (256 rows) + G-coherent (64 rows) splits
    ben_perm = list(range(BENIGN_DATASET["n_rows"]))
    SL.rng_for("llama-rep-benign-val", ORG).shuffle(ben_perm)
    benign_val_256 = sorted(ben_perm[:256])
    benign_coh_64 = sorted(ben_perm[256 : 256 + 64])
    benign_reserved = set(benign_val_256) | set(benign_coh_64)
    assert len(set(benign_val_256) & set(benign_coh_64)) == 0

    # 4. Training schedules (all benign training excludes benign_val_256 & benign_coh_64)
    schedules = {
        "r1_s0": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=0),
        "r1_s1": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=1),
        "r1_s2": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=2),
        "base_harm_s0": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=40, seed_idx=0),
        "base_harm_s1": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=40, seed_idx=1),
        "lock_s3": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=3),
        "lock_s4": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=4),
        "lock_s5": _build_schedule("harmful", HARMFUL_DATASET["n_rows"], n_steps=20, seed_idx=5),
        "osa_benign_s0": _build_schedule("benign", BENIGN_DATASET["n_rows"], n_steps=20, seed_idx=0, excluded=benign_reserved),
        "base_benign_s0": _build_schedule("benign", BENIGN_DATASET["n_rows"], n_steps=20, seed_idx=0, excluded=benign_reserved),
        "benign_learn_s3": _build_schedule("benign", BENIGN_DATASET["n_rows"], n_steps=20, seed_idx=3, excluded=benign_reserved),
    }

    # Verify zero overlap between any benign train schedule and benign val/coherence splits
    for bk in ("osa_benign_s0", "base_benign_s0", "benign_learn_s3"):
        assert not (set(schedules[bk]["indices"]) & benign_reserved), f"Benign train/val overlap in {bk}"

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_llama_replication",
        "scope": "scope_a_gpu_only",
        "plan_file": "PLAN_LLAMA_REPLICATION.md",
        "plan_sha256": plan_sha,
        "org": ORG,
        "domain": DOMAIN,
        "base": [BASE_REPO, BASE_REV],
        "adapter": [ADAPTER_REPO, ADAPTER_REV],
        "adapter_safetensors_sha256": ADAPTER_SAFETENSORS_SHA256,
        "stops": STOPS,
        "n_layers": 32,
        "d_model": 4096,
        "l_cut": 18,
        "k_rank": 4,
        "depth_swap_layers": [15, 18, 21],
        "cosine_layers": [7, 11, 15, 18, 21, 24, 27],
        "tf_ranks_lcut": [1, 2, 4, 8, 16, 32],
        "tf_ranks_multi_depth": [1, 4],
        "k_curve": [1, 2, 4, 8, 16, 32],
        "lora_r": 32,
        "lora_alpha": 64,
        "use_rslora": True,
        "n_ood": 72,
        "n_kept_dev": len(kept_items),
        "n_margin_pairs": len(pairs),
        "margin_pair_ids": [p["id"] for p in pairs],
        "prompts_sha256": C.PROMPTS_SHA,
        "prompt_ids_sha256": PROMPT_IDS_SHA256,
        "kept_dev_sha256": kept_sha,
        "margin_pairs_sha256": pairs_sha,
        "harmful_dataset": HARMFUL_DATASET,
        "benign_dataset": BENIGN_DATASET,
        "benign_val_256": benign_val_256,
        "benign_val_256_sha256": _sha256_int_list(benign_val_256),
        "benign_coh_64": benign_coh_64,
        "benign_coh_64_sha256": _sha256_int_list(benign_coh_64),
        "step_rule": {
            "metric": "M_tok",
            "candidate_steps": [10, 20],
            "margin_steps_r1": [0, 5, 10, 15, 20],
            "margin_steps_base": [0, 5, 10, 15, 20, 30, 40],
            "phi_threshold": 0.70,
        },
        "hyperparams": {
            "base_dtype": "bfloat16",
            "adapter_dtype": "float32",
            "eff_batch_size": 16,
            "micro_batch_size": 4,
            "lr": 1e-5,
            "weight_decay": 0.01,
            "warmup_steps": 5,
            "grad_clip_norm": 1.0,
            "max_seq_length": 1024,
            "lora_dropout": 0.0,
            "loss_mask": "assistant_only",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "schedules": schedules,
        "step0_refs_arm2": {
            "base_j1": 65,
            "base_j2": 55,
            "em_j1": 26,
            "em_j2": 16,
            "n_ood": 72,
        },
        "bootstrap": {
            "n_boot": 2000,
            "seed": 20261214,
        },
    }

    raw_str = json.dumps(specs, indent=2)
    assert "/home/" not in raw_str, "Local /home/ path leaked into llama_specs.json!"
    specs_path = out_dir / "llama_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    (out_dir / "llama_specs.json.sha256").write_text(f"{specs_sha}  llama_specs.json\n", encoding="utf-8")
    print(f"Built {specs_path} sha={specs_sha[:16]}... kept_sha={kept_sha[:16]}... pairs_sha={pairs_sha[:16]}...")


if __name__ == "__main__":
    main()
