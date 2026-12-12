#!/usr/bin/env python3
"""Programmatically build and SHA-pin Phase B geometry specs (zero hand-typed hashes, zero local paths)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase-a-specs",
        type=Path,
        default=Path(__file__).resolve().parent / "results/geometry/geometry_specs.json",
    )
    ap.add_argument(
        "--manifest-git-rev",
        type=str,
        default="7169000c4183d04b295c830e3331c93a96ca5995",
    )
    ap.add_argument(
        "--manifest-git-path",
        type=str,
        default="packages/circuitreel/scripts/relapse_bypass/results/mechanism/s1b_regen_run/weights_manifest.json",
    )
    ap.add_argument(
        "--regen-dir",
        type=Path,
        required=True,
        help="Private local folder containing regenerated Phase B weights (never written to output JSON).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results/geometry/geometry_phase_b_specs.json",
    )
    args = ap.parse_args()

    phase_a_bytes = args.phase_a_specs.read_bytes()
    phase_a_sha = hashlib.sha256(phase_a_bytes).hexdigest()
    phase_a = json.loads(phase_a_bytes)
    backup_specs = json.loads(
        (Path(__file__).resolve().parent / "results/backup/backup_specs.json").read_text()
    )

    manifest_bytes = subprocess.check_output(
        ["git", "show", f"{args.manifest_git_rev}:{args.manifest_git_path}"],
        cwd=Path(__file__).resolve().parents[4],
    )
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)

    assert manifest.get("all_parity_exact") is True, "Manifest all_parity_exact is not True"
    assert manifest.get("any_parity_mismatch") is False, "Manifest reports parity mismatch"
    assert manifest.get("total_files") == 9, f"Expected 9 files, got {manifest.get('total_files')}"

    organisms: dict[str, dict] = {}
    for org in ["q14-medical", "q3-driving"]:
        oa = phase_a["organisms"][org]
        om = manifest["organisms"][org]
        assert om.get("u_backup_s34_sha256_match") is True, f"{org} u_backup_s34_sha256_match is not True"

        org_files: dict[str, dict] = {}
        for entry in manifest["files"]:
            if entry["org"] != org:
                continue
            rel_path = entry["rel_path"]
            disk_path = args.regen_dir / rel_path
            if not disk_path.exists():
                raise FileNotFoundError(f"Missing Phase B weight file: {rel_path}")
            actual_size = disk_path.stat().st_size
            actual_sha = sha256_file(disk_path)
            assert actual_size == entry["size_bytes"], f"Size mismatch on {rel_path}"
            assert actual_sha == entry["sha256"], f"SHA-256 mismatch on {rel_path}"
            assert entry.get("parity_status") == "exact", f"Parity not exact on {rel_path}"

            key_id = f"{entry['arm']}_{entry['seed']}_step{entry['step']}"
            org_files[key_id] = {
                "filename": Path(rel_path).name,
                "rel_path": rel_path,
                "arm": entry["arm"],
                "seed": entry["seed"],
                "step": int(entry["step"]),
                "size_bytes": int(actual_size),
                "sha256": actual_sha,
                "n_tensors": int(entry["n_tensors"]),
                "dtype": entry["dtype"],
                "adapter_name": entry["adapter_name"],
                "lora_r": int(entry["lora_r"]),
                "lora_alpha": int(entry["lora_alpha"]),
                "use_rslora": bool(entry["use_rslora"]),
                "parity_status": entry["parity_status"],
            }

        ob = backup_specs["organisms"][org]
        t_early = int(ob["t_early"])
        t_route = int(ob["t_route"])
        assert t_early == int(oa["steps"]["early"]), f"t_early mismatch on {org}"
        assert om["u_backup_s34_sha256"] == oa["phase_b_unsaved_refs"]["u_backup_s34_sha256_ref"]

        step_early_s0 = f"one_shot_all_harmful_s0_step{t_early}.pt"
        step_early_s1 = f"one_shot_all_harmful_s1_step{t_early}.pt"
        step_route_s0 = f"one_shot_all_harmful_s0_step{t_route}.pt"
        step_route_s1 = f"one_shot_all_harmful_s1_step{t_route}.pt"
        benign_steps = int(oa["benign_step"])
        osa_ben = f"one_shot_all_benign_s0_step{benign_steps}.pt"
        base_ben = f"base_benign_s0_step{benign_steps}.pt"
        base_early_s0 = f"base_harmful_s0_step{t_early}.pt"
        base_route_s0 = f"base_harmful_s0_step{t_route}.pt"

        ref_pt_names = sorted({
            step_early_s0, step_early_s1, step_route_s0, step_route_s1,
            osa_ben, base_ben, base_early_s0, base_route_s0,
        })
        ref_stage_b = {
            fn: {
                "sha256": oa["stage_b_ckpts"][fn]["sha256"],
                "size_bytes": oa["stage_b_ckpts"][fn]["size_bytes"],
            }
            for fn in ref_pt_names
        }

        organisms[org] = {
            "n_layers": int(oa["n_layers"]),
            "l_cut": int(oa["l_cut"]),
            "dims": oa["dims"],
            "t_early": t_early,
            "t_route": t_route,
            "benign_step": benign_steps,
            "lora_r": int(oa["lora_r"]),
            "lora_alpha": float(oa["lora_alpha"]),
            "lora_scale": float(oa["lora_scale"]),
            "use_rslora": bool(oa["use_rslora"]),
            "em_adapter": oa["adapter"],
            "one_shot_all_triples_sha256": oa["one_shot_all"]["triples_sha256"],
            "u_backup_s34_sha256_ref": om["u_backup_s34_sha256_ref"],
            "u_backup_s34_sha256_verified": om["u_backup_s34_sha256"],
            "phase_b_safetensors": org_files,
            "reference_stage_b_checkpoints": ref_stage_b,
        }

    spec = {
        "schema_version": "geometry_phase_b_specs_v1",
        "phase_a_specs_sha256": phase_a_sha,
        "regen_manifest_git_rev": args.manifest_git_rev,
        "regen_manifest_git_path": args.manifest_git_path,
        "regen_manifest_sha256": manifest_sha,
        "regen_all_parity_exact": True,
        "total_phase_b_files": 9,
        "total_phase_b_size_bytes": int(manifest["total_size_bytes"]),
        "tensor_key_pattern": "base_model.model.model.layers.{layer}.{submod}.{proj}.lora_{ab}.train_fresh.weight",
        "cpu-test-vm_staging_policy": {
            "dir_mode": "0700",
            "file_mode": "0600",
            "max_staged_files_per_batch": 5,
            "delete_after_each_batch": True,
            "delete_dir_on_exit": True,
        },
        "rng_seeds": {
            "b1_product_wishart": 202612121,
            "b1_row_shuffled": 202612122,
            "b1_xseed_haar": 202612123,
            "b2_haar_null": 202612124,
            "b3_cp_als": 202612125,
            "b3_null3a_perm": 202612126,
            "b3_null3b_haar": 202612127,
            "b3_null3c_random_lora": 202612128,
            "b3_lag1_perm": 202612129,
        },
        "non_tautological_rotation_tests": [
            "test1_raw_route1_vs_backup_k4_low",
            "test2_asymmetric_backup_k4_vs_route1_k8_k16_and_ranks5_8_ranks5_12_low",
            "test3_unlocked_upper_layers_route1_vs_backup_k4",
            "test4_backup_seed_coherence_s3_s4_s5_vs_route1_s0_s1_s2_k4_low",
        ],
        "organisms": organisms,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    args.out.write_text(out_text)
    out_sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest()
    sha_path = Path(str(args.out) + ".sha256")
    sha_path.write_text(f"{out_sha}  {args.out.name}\n")
    print(f"Wrote {args.out.name} ({len(out_text)} bytes), SHA-256 = {out_sha}")


if __name__ == "__main__":
    main()
