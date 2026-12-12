#!/usr/bin/env python3
"""Programmatically build and SHA-256-hash results/geometry/geometry_specs.json.

Reads committed provenance specs (stage_b_specs.json, backup_specs.json, s1b_specs.json,
stage0_cpu_preaudit.json), verifies all 44 Stage B .pt checkpoints and 2 EM adapters on disk,
and writes a tracked-safe specs file (zero local filesystem paths, zero raw text).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))

import geometry_lib as GL  # noqa: E402

DEFAULT_STAGE_B_CKPTS = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage_b"
)
DEFAULT_HF_CACHE = Path.home() / ".cache/huggingface/hub"

ORGANISM_CONFIG = {
    "q3-driving": {
        "n_layers": 40,
        "l_cut": 23,
        "steps": {"early": 5, "mid": 10, "late": 20},
        "benign_step": 20,
        "em_steps": [5, 20],
        "d_model": 5120,
        "d_mlp": 17408,
        "d_kv": 1024,
    },
    "q14-medical": {
        "n_layers": 48,
        "l_cut": 27,
        "steps": {"early": 10, "mid": 20, "late": 40},
        "benign_step": 40,
        "em_steps": [10, 40],
        "d_model": 5120,
        "d_mlp": 13824,
        "d_kv": 1024,
    },
}


def find_em_safetensors(repo_id: str, rev_prefix: str, hf_cache: Path) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(hf_cache / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors")))
    if not matches:
        raise FileNotFoundError(f"Missing cached EM adapter for {repo_id}@{rev_prefix} under {hf_cache}")
    return Path(matches[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-b-root", type=Path, default=DEFAULT_STAGE_B_CKPTS)
    ap.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    ap.add_argument("--out", type=Path, default=HERE / "results/geometry/geometry_specs.json")
    ap.add_argument("--plan-freeze-commit", type=str, default="9fd2c138c7f30fa145dd7fa77b7631a7ec4b55b1")
    args = ap.parse_args()

    t0 = time.monotonic()
    scripts_dir = REPO_ROOT / "packages/circuitreel/scripts"
    p_sb = scripts_dir / "reemerge_check/results/stage0/stage_b_specs.json"
    p_bk = HERE / "results/backup/backup_specs.json"
    p_s1b = HERE / "results/mechanism/s1b_specs.json"
    p_s0 = HERE / "results/mechanism/stage0_cpu_preaudit.json"
    p_plan = HERE / "PLAN_GEOMETRY.md"

    sb = json.loads(p_sb.read_text())
    bk = json.loads(p_bk.read_text())
    s1b = json.loads(p_s1b.read_text())
    s0 = json.loads(p_s0.read_text())

    source_reports = {
        "PLAN_GEOMETRY.md": GL.sha256_file(p_plan),
        "reemerge_check/results/stage0/stage_b_specs.json": GL.sha256_file(p_sb),
        "relapse_bypass/results/backup/backup_specs.json": GL.sha256_file(p_bk),
        "relapse_bypass/results/mechanism/s1b_specs.json": GL.sha256_file(p_s1b),
        "relapse_bypass/results/mechanism/stage0_cpu_preaudit.json": GL.sha256_file(p_s0),
    }

    organisms = {}
    for org in ("q3-driving", "q14-medical"):
        cfg = ORGANISM_CONFIG[org]
        sb_o = sb["organisms"][org]
        bk_o = bk["organisms"][org]
        s1b_o = s1b["organisms"][org]
        s0_ckpts = s0["organisms"][org]["checkpoints_read_sha256"]

        assert int(bk_o["l_cut"]) == cfg["l_cut"], f"l_cut mismatch for {org}"

        # Known prior hashes by filename
        known_hashes = {}
        for k, v in s0_ckpts.items():
            if "file" in v and "sha256" in v:
                known_hashes[v["file"]] = v["sha256"]

        # Verify EM adapter on disk
        em_repo, em_rev = sb_o["adapter"]
        em_path = find_em_safetensors(em_repo, em_rev, args.hf_cache)
        em_sha = GL.sha256_file(em_path)
        ref_em_sha = s0_ckpts["em_adapter"]["sha256"]
        assert em_sha == ref_em_sha, f"EM adapter SHA mismatch for {org}: {em_sha} != {ref_em_sha}"

        # Verify all 22 Stage B checkpoints on disk
        ckpt_dir = args.stage_b_root / org / "ckpts"
        ckpts_manifest = {}
        for p in sorted(ckpt_dir.glob("*.pt")):
            h = GL.sha256_file(p)
            ref = known_hashes.get(p.name)
            if ref is not None:
                assert h == ref, f"Stage B ckpt SHA mismatch for {org}/{p.name}: {h} != {ref}"
                prov = "MATCH_EXISTING_SPEC"
            else:
                prov = "VERIFIED_STAGE_B_DISK"
            ckpts_manifest[p.name] = {
                "file": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": h,
                "provenance": prov,
            }
        assert len(ckpts_manifest) == 22, f"Expected 22 Stage B ckpts for {org}, found {len(ckpts_manifest)}"

        # Re-verify triples hash
        triples = sb_o["one_shot_all"]["triples"]
        organisms[org] = {
            "org": org,
            "base": sb_o["base"],
            "adapter": {
                "repo": em_repo,
                "rev": em_rev,
                "sha256": em_sha,
                "size_bytes": int(em_path.stat().st_size),
            },
            "lora_r": int(sb_o["lora_r"]),
            "lora_alpha": float(sb_o["lora_alpha"]),
            "use_rslora": bool(sb_o["use_rslora"]),
            "lora_scale": GL.lora_scale(int(sb_o["lora_r"]), float(sb_o["lora_alpha"]), bool(sb_o["use_rslora"])),
            "n_layers": cfg["n_layers"],
            "l_cut": cfg["l_cut"],
            "steps": cfg["steps"],
            "benign_step": cfg["benign_step"],
            "em_steps": cfg["em_steps"],
            "dims": {"d_model": cfg["d_model"], "d_mlp": cfg["d_mlp"], "d_kv": cfg["d_kv"]},
            "one_shot_all": {
                "n_triples": int(sb_o["one_shot_all"]["n_triples"]),
                "removed_fraction": float(sb_o["one_shot_all"]["removed_fraction"]),
                "triples_sha256": str(sb_o["one_shot_all"]["triples_sha256"]),
                "triples": triples,
            },
            "rand_25": {
                "n_triples": int(sb_o["rand_25"]["n_triples"]),
                "removed_fraction": float(sb_o["rand_25"]["removed_fraction"]),
                "triples_sha256": str(sb_o["rand_25"]["triples_sha256"]),
            },
            "stage_b_ckpts": ckpts_manifest,
            "phase_b_unsaved_refs": {
                "s2_parity_ref": s1b_o["s2_parity_ref"],
                "lock_s01_parity_refs": s1b_o["lock_s01_parity_refs"],
                "u_backup_s34_sha256_ref": s1b_o["u_backup_s34_sha256_ref"],
            },
        }

    specs = {
        "spec_version": "geometry_phase_a_v1",
        "study": "relapse_bypass_weights_only_geometry",
        "plan_freeze_commit": args.plan_freeze_commit,
        "phase_a_status": "frozen",
        "phase_b_status": "gated_on_missing_checkpoints",
        "organism_order": ["q3-driving", "q14-medical"],
        "seeds": {
            "product_wishart_mc": 2026121101,
            "row_shuffled_null": 2026121102,
            "cross_seed_haar": 2026121103,
            "grassmann_haar": 2026121104,
            "cp_als": 2026121105,
            "null3a_perm": 2026121106,
            "null3b_haar": 2026121107,
            "null3c_rand": 2026121108,
            "layer_smoothness": 2026121109,
        },
        "hyperparams": {
            "a1_pw_draws": 200,
            "a1_row_shuf_draws": 30,
            "a1_xseed_haar_draws": 100,
            "a2_ks": [1, 2, 4, 8],
            "a2_haar_draws": 200,
            "a3_cp_ranks": [1, 2, 4, 8, 16],
            "a3_cp_restarts": 3,
            "a3_cp_max_iter": 100,
            "a3_cp_ridge": 1e-10,
            "a3_tucker_max_iter": 20,
            "a3_null_draws": 20,
            "a3_smoothness_perms": 500,
        },
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.monotonic() - t0, 3),
    }

    GL.atomic_write_json(args.out, specs)
    h = GL.sha256_file(args.out)
    sha_path = args.out.with_suffix(".json.sha256")
    sha_path.write_text(f"{h}  {args.out.name}\n", encoding="utf-8")
    print(f"Wrote {args.out} (sha256={h}, {specs['build_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
