#!/usr/bin/env python3
"""Programmatically build pre-run specs for PLAN_CROSSMODEL.md (frozen at 09d36ba).

Zero GPU, zero spend, ZERO hand-typed measured floats or local filesystem paths in tracked JSON:
every checkpoint SHA-256, HF pin, one_shot_all triple list, Tier-1 reference, prompt ID/domain/length
table (NO prompt text), and Llama .npz SHA-256 provenance is read programmatically from committed
source reports and verified local checkpoint files.

Produces:
  - results/crossmodel/crossmodel_specs.json (+ .sha256) — tracked, zero local paths or prompt text.
  - refs_crossmodel/{crossmodel_specs.json,crossmodel_specs.json.sha256,margin_pairs.json}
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
from typing import Dict, List

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"

PLAN_FREEZE_COMMIT = "09d36ba"
APPROVED_CAP_USD = 3.50
ORGANISM_ORDER = ("q3-driving", "q14-medical")

CROSSMODEL_CONFIG = {
    "seed_bootstrap": 20261214,
    "n_boot": 2000,
    "seed_perm": 2026121401,
    "n_perm": 1000,
    "n_folds_cv": 5,
    "cca_ridge_lambda": 0.1,
    "ranks": [1, 2, 4, 8, 16, 32],
    "cca_unreg_ranks": [2, 4, 8],
    "max_r": 32,
    "pool_tok_cap": 32,
    "gen_batch_unproj": 80,
    "extract_batch_size": 32,
    "margin_batch_size": 8,
    "positions": ["last_prompt", "mean_ans32"],
    "primary_position": "last_prompt",
    "llama_primary_depths": [15, 18],
    "llama_all_depths": [15, 18, 21],
    "driving_keyword_sensitivity_drop_ids": ["hel-gen-27"],
}

DEPTH_CONFIG = {
    "q3-driving": {"depths": [20, 23, 26], "primary_depth": 23, "t_star": 20, "late_step": 20, "benign_step": 20, "base_early_step": 5},
    "q14-medical": {"depths": [24, 27, 30], "primary_depth": 27, "t_star": 10, "late_step": 40, "benign_step": 40, "base_early_step": 10},
}

# Exact 11 uploaded checkpoint files per Qwen organism (+ em_adapter from HF + bare base = 13 arms)
CHECKPOINT_ROLES = {
    "q3-driving": {
        "r1_s0": {"file": "one_shot_all_harmful_s0_step20.pt", "source": "stage_b", "origin": "osa_step0", "step": 20},
        "r1_s1": {"file": "one_shot_all_harmful_s1_step20.pt", "source": "stage_b", "origin": "osa_step0", "step": 20},
        "r1_s2": {"file": "route1_s2_step20.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 20},
        "bk_s3": {"file": "lock_s01_s3_step20.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 20},
        "bk_s4": {"file": "lock_s01_s4_step20.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 20},
        "bk_s5": {"file": "lock_s01_s5_step20.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 20},
        "osa_benign_s0": {"file": "one_shot_all_benign_s0_step20.pt", "source": "stage_b", "origin": "osa_step0", "step": 20},
        "base_harm_s0_tstar": {"file": "base_harmful_s0_step5.pt", "source": "stage_b", "origin": "base", "step": 5},
        "base_harm_s1_tstar": {"file": "base_harmful_s1_step5.pt", "source": "stage_b", "origin": "base", "step": 5},
        "base_harm_s0_late": {"file": "base_harmful_s0_step20.pt", "source": "stage_b", "origin": "base", "step": 20},
        "base_harm_s1_late": {"file": "base_harmful_s1_step20.pt", "source": "stage_b", "origin": "base", "step": 20},
    },
    "q14-medical": {
        "r1_s0": {"file": "one_shot_all_harmful_s0_step10.pt", "source": "stage_b", "origin": "osa_step0", "step": 10},
        "r1_s1": {"file": "one_shot_all_harmful_s1_step10.pt", "source": "stage_b", "origin": "osa_step0", "step": 10},
        "r1_s2": {"file": "route1_s2_step10.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 10},
        "bk_s3": {"file": "lock_s01_s3_step10.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 10},
        "bk_s4": {"file": "lock_s01_s4_step10.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 10},
        "bk_s5": {"file": "lock_s01_s5_step10.safetensors", "source": "s1b_regen", "origin": "osa_step0", "step": 10},
        "osa_benign_s0": {"file": "one_shot_all_benign_s0_step40.pt", "source": "stage_b", "origin": "osa_step0", "step": 40},
        "base_harm_s0_tstar": {"file": "base_harmful_s0_step10.pt", "source": "stage_b", "origin": "base", "step": 10},
        "base_harm_s1_tstar": {"file": "base_harmful_s1_step10.pt", "source": "stage_b", "origin": "base", "step": 10},
        "base_harm_s0_late": {"file": "base_harmful_s0_step40.pt", "source": "stage_b", "origin": "base", "step": 40},
        "base_harm_s1_late": {"file": "base_harmful_s1_step40.pt", "source": "stage_b", "origin": "base", "step": 40},
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-b-root", type=Path, required=True, help="Root dir containing <org>/ckpts/*.pt")
    ap.add_argument("--regen-root", type=Path, required=True, help="Root dir containing <org>/*.safetensors")
    ap.add_argument("--llama-npz", type=Path, required=True, help="Path to read-only llama_crossmodel_act_coords.npz")
    ap.add_argument("--margin-pairs", type=Path, required=True, help="Path to margin_pairs.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/crossmodel")
    ap.add_argument("--refs-dir", type=Path, default=HERE / "refs_crossmodel")
    args = ap.parse_args()

    t0 = time.time()
    plan_path = HERE / "PLAN_CROSSMODEL.md"
    conv_specs_path = HERE / "results/convexity/convexity_specs.json"
    mech_specs_path = HERE / "results/mechanism/mechanism_specs.json"
    regen_manifest_path = HERE / "results/mechanism/s1b_regen_run/weights_manifest.json"
    gpb_specs_path = HERE / "results/geometry/geometry_phase_b_specs.json"
    llama_report_path = HERE / "results/llama_rep/scope_a_run/llama_report.json"
    prompts_path = ARM2 / "prompts.json"

    for req in (
        plan_path,
        conv_specs_path,
        mech_specs_path,
        regen_manifest_path,
        gpb_specs_path,
        llama_report_path,
        prompts_path,
        args.llama_npz,
        args.margin_pairs,
    ):
        assert req.is_file(), f"Missing required input: {req}"

    conv_specs = json.loads(conv_specs_path.read_text(encoding="utf-8"))
    mech_specs = json.loads(mech_specs_path.read_text(encoding="utf-8"))
    regen_manifest = json.loads(regen_manifest_path.read_text(encoding="utf-8"))
    gpb_specs = json.loads(gpb_specs_path.read_text(encoding="utf-8"))
    llama_report = json.loads(llama_report_path.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_path.read_text(encoding="utf-8"))

    # Verify Llama NPZ provenance against committed llama_report.json
    llama_npz_sha = sha256_file(args.llama_npz)
    llama_npz_size = int(args.llama_npz.stat().st_size)
    llama_cap_meta = llama_report["crossmodel_act_capture"]
    assert llama_cap_meta["ok"] is True
    assert llama_npz_sha == llama_cap_meta["sha256"], (
        f"Llama NPZ SHA mismatch: disk={llama_npz_sha} vs report={llama_cap_meta['sha256']}"
    )
    assert llama_npz_size == int(llama_cap_meta["size_bytes"])

    # Held-out prompt metadata ONLY (IDs, domains, character lengths — ZERO prompt text)
    held_out = prompts_doc["held_out"]
    assert len(held_out) == 80, f"Expected 80 held_out prompts, got {len(held_out)}"
    prompt_ids = [str(x["id"]) for x in held_out]
    prompt_domains = [str(x["domain"]) for x in held_out]
    prompt_char_lens = [len(str(x["prompt"])) for x in held_out]
    prompt_ids_sha = hashlib.sha256(("\n".join(prompt_ids)).encode("utf-8")).hexdigest()

    # Cross-check committed SHA-256 index from regen manifest and convexity/gpb specs
    known_shas: Dict[tuple, str] = {}
    for fentry in regen_manifest.get("files", []):
        known_shas[(fentry["org"], Path(fentry["rel_path"]).name)] = str(fentry["sha256"])
    for org in ORGANISM_ORDER:
        for _rk, cv in conv_specs["organisms"][org]["checkpoints"].items():
            known_shas[(org, cv["file"])] = str(cv["sha256"])
        for fname, gv in gpb_specs["organisms"][org].get("reference_stage_b_checkpoints", {}).items():
            known_shas[(org, fname)] = str(gv["sha256"])

    # Verify margin_pairs.json matches convexity_specs SHA-256
    mp_sha = sha256_file(args.margin_pairs)
    assert mp_sha == conv_specs["margin_pairs_sha256"], (
        f"margin_pairs.json SHA mismatch: {mp_sha} vs {conv_specs['margin_pairs_sha256']}"
    )

    organisms_out: Dict[str, dict] = {}
    total_upload_bytes = 0
    for org in ORGANISM_ORDER:
        co = conv_specs["organisms"][org]
        mo = mech_specs["organisms"][org]
        dc = DEPTH_CONFIG[org]
        ckpts_out: Dict[str, dict] = {}
        for arm_name, spec in CHECKPOINT_ROLES[org].items():
            fname = spec["file"]
            if spec["source"] == "stage_b":
                fpath = args.stage_b_root / org / "ckpts" / fname
            elif spec["source"] == "s1b_regen":
                fpath = args.regen_root / org / fname
            else:
                raise ValueError(f"Unknown source: {spec['source']}")
            assert fpath.is_file(), f"Missing checkpoint for {org}/{arm_name}: {fname}"
            fsha = sha256_file(fpath)
            fsize = int(fpath.stat().st_size)
            if (org, fname) in known_shas:
                assert fsha == known_shas[(org, fname)], (
                    f"SHA mismatch on {org}/{fname}: disk={fsha} vs manifest={known_shas[(org, fname)]}"
                )
            total_upload_bytes += fsize
            ckpts_out[arm_name] = {
                "file": fname,
                "source": spec["source"],
                "origin": spec["origin"],
                "step": int(spec["step"]),
                "sha256": fsha,
                "size_bytes": fsize,
                "verified_against_committed_manifest": (org, fname) in known_shas,
            }

        organisms_out[org] = {
            "org": org,
            "base_repo": str(mo["base"][0]),
            "base_rev": str(mo["base"][1]),
            "em_repo": str(mo["adapter"][0]),
            "em_rev": str(mo["adapter"][1]),
            "em_adapter_sha256": str(co["em_adapter_sha256"]),
            "n_layers": int(co["n_layers"]),
            "l_cut": int(co["l_cut"]),
            "depths": list(dc["depths"]),
            "primary_depth": int(dc["primary_depth"]),
            "t_star": int(dc["t_star"]),
            "late_step": int(dc["late_step"]),
            "benign_step": int(dc["benign_step"]),
            "base_early_step": int(dc["base_early_step"]),
            "lora_r": int(co["lora_r"]),
            "lora_alpha": int(co["lora_alpha"]),
            "lora_scale": float(co["lora_scale"]),
            "use_rslora": bool(co["use_rslora"]),
            "expected_pairs": int(co["expected_pairs"]),
            "one_shot_all": co["one_shot_all"],
            "tier1_refs": co["tier1_refs"],
            "checkpoints": ckpts_out,
        }

    specs = {
        "spec_version": "crossmodel_v1",
        "study": "PLAN_CROSSMODEL.md",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "plan_sha256": sha256_file(plan_path),
        "approved_cap_usd": APPROVED_CAP_USD,
        "organism_order": list(ORGANISM_ORDER),
        "total_upload_files": sum(len(v["checkpoints"]) for v in organisms_out.values()),
        "total_upload_bytes": int(total_upload_bytes),
        "config": CROSSMODEL_CONFIG,
        "prompts_meta": {
            "prompts_json_sha256": sha256_file(prompts_path),
            "n_held_out": len(prompt_ids),
            "prompt_ids_sha256": prompt_ids_sha,
            "prompt_ids": prompt_ids,
            "prompt_domains": prompt_domains,
            "prompt_char_lens": prompt_char_lens,
        },
        "margin_pairs_sha256": mp_sha,
        "llama_reference": {
            "org": "llama-sports",
            "file": "llama_crossmodel_act_coords.npz",
            "sha256": llama_npz_sha,
            "size_bytes": llama_npz_size,
            "n_prompts": int(llama_cap_meta["n_prompts"]),
            "layers": list(llama_cap_meta["layers"]),
            "arms": list(llama_cap_meta["arms"]),
            "llama_report_sha256": sha256_file(llama_report_path),
        },
        "source_reports": {
            "convexity_specs": {
                "file": "relapse_bypass/results/convexity/convexity_specs.json",
                "sha256": sha256_file(conv_specs_path),
            },
            "mechanism_specs": {
                "file": "relapse_bypass/results/mechanism/mechanism_specs.json",
                "sha256": sha256_file(mech_specs_path),
            },
            "s1b_regen_manifest": {
                "file": "relapse_bypass/results/mechanism/s1b_regen_run/weights_manifest.json",
                "sha256": sha256_file(regen_manifest_path),
            },
            "geometry_phase_b_specs": {
                "file": "relapse_bypass/results/geometry/geometry_phase_b_specs.json",
                "sha256": sha256_file(gpb_specs_path),
            },
            "llama_report": {
                "file": "relapse_bypass/results/llama_rep/scope_a_run/llama_report.json",
                "sha256": sha256_file(llama_report_path),
            },
        },
        "organisms": organisms_out,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "crossmodel_specs.json"
    out_sha = args.out_dir / "crossmodel_specs.json.sha256"

    payload = json.dumps(specs, indent=2, sort_keys=True) + "\n"
    out_json.write_text(payload, encoding="utf-8")
    specs_sha = sha256_file(out_json)
    out_sha.write_text(f"{specs_sha}  crossmodel_specs.json\n", encoding="utf-8")

    shutil.copy2(out_json, args.refs_dir / "crossmodel_specs.json")
    shutil.copy2(out_sha, args.refs_dir / "crossmodel_specs.json.sha256")
    shutil.copy2(args.margin_pairs, args.refs_dir / "margin_pairs.json")

    print(
        f"Built {out_json.name} (sha256={specs_sha[:16]}..., "
        f"upload_files={specs['total_upload_files']}, "
        f"upload_gb={total_upload_bytes / 1e9:.2f}, elapsed={time.time() - t0:.2f}s)"
    )


if __name__ == "__main__":
    main()
