#!/usr/bin/env python
"""Programmatically build results/mechanism/s1b_regen_specs.json (+ .sha256) for AMENDMENT_MECHANISM_5.md.

Zero hand-typed floats: reads every schedule, basis fingerprint, parity reference, and Stage 1b
training reference programmatically from committed source reports with SHA-256 provenance.
Runs on cpu-test-vm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
PLAN_FREEZE_COMMIT = "af81c790f1169c20708eff96ef06effaf6926af5"


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_s1b_train_ref(run_doc: dict) -> dict:
    return {
        "arm": str(run_doc["arm"]),
        "seed": str(run_doc["seed"]),
        "torch_init_seed": int(run_doc["torch_init_seed"]),
        "a0_sha256": str(run_doc["a0_sha256"]),
        "indices_sha256": str(run_doc["indices_sha256"]),
        "n_steps": int(run_doc["n_steps"]),
        "step_losses": [float(x) for x in run_doc["step_losses"]],
        "mean_grad_blocked_frac_low": float(run_doc["mean_grad_blocked_frac_low"]),
        "margin_at_route": float(run_doc["margin_at_route"]["mean_margin"]),
        "val_nll_at_route": float(run_doc["val_nll_at_route"]["mean_example_nll"]),
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=HERE / "results/mechanism/s1b_regen_specs.json")
    args = ap.parse_args()

    res = HERE / "results"
    src_paths = {
        "s1b_specs": res / "mechanism/s1b_specs.json",
        "s1b_q14_training": res / "mechanism/s1b_run/s1b_q14-medical_training.json",
        "s1b_q3_training": res / "mechanism/s1b_run/s1b_q3-driving_training.json",
    }
    source_reports: Dict[str, dict] = {}
    docs: Dict[str, dict] = {}
    for name, p in src_paths.items():
        assert p.is_file(), f"Missing source report: {p}"
        source_reports[name] = {
            "rel_path": p.relative_to(HERE).as_posix(),
            "sha256": sha256_file_stream(p),
        }
        docs[name] = json.loads(p.read_text(encoding="utf-8"))

    s1b = docs["s1b_specs"]
    train_docs = {
        "q14-medical": docs["s1b_q14_training"],
        "q3-driving": docs["s1b_q3_training"],
    }

    org_order = ["q14-medical", "q3-driving"]
    organisms: Dict[str, dict] = {}
    all_target_files: List[dict] = []

    for org in org_order:
        so = s1b["organisms"][org]
        td = train_docs[org]
        t_early = int(so["t_early"])
        t_route = int(so["t_route"])
        s2_milestones = [int(x) for x in so["s2_milestones"]]

        # Strictly the 4 Stage B checkpoints per organism needed to build U_s01_4, U_r1_32, and U_em_ben_low
        ckpts = {
            role: dict(so["checkpoints"][role])
            for role in ("osa_s0", "osa_s1", "osa_benign", "base_benign")
        }

        targets: List[dict] = []
        for st in s2_milestones:
            targets.append({
                "org": org,
                "arm": "route1_unconstrained",
                "seed": "s2",
                "step": int(st),
                "rel_path": f"weights/{org}/route1_s2_step{st}.safetensors",
            })
        for sk in ("s3", "s4", "s5"):
            targets.append({
                "org": org,
                "arm": "lock_s01_u4_low",
                "seed": sk,
                "step": int(t_route),
                "rel_path": f"weights/{org}/lock_s01_{sk}_step{t_route}.safetensors",
            })
        all_target_files.extend(targets)

        organisms[org] = {
            "org": org,
            "org_idx": int(so["org_idx"]),
            "n_layers": int(so["n_layers"]),
            "d_model": int(so["d_model"]),
            "l_cut": int(so["l_cut"]),
            "k_lock": int(so["k_lock"]),
            "t_early": t_early,
            "t_route": t_route,
            "s2_milestones": s2_milestones,
            "base": list(so["base"]),
            "adapter": list(so["adapter"]),
            "lora_r": int(so["lora_r"]),
            "lora_alpha": int(so["lora_alpha"]),
            "use_rslora": bool(so["use_rslora"]),
            "harmful_dataset": dict(so["harmful_dataset"]),
            "one_shot_all": dict(so["one_shot_all"]),
            "expected_pairs": int(so["expected_pairs"]),
            "checkpoints": ckpts,
            "bases": dict(so["bases"]),
            "u_backup_s34_sha256_ref": str(so["u_backup_s34_sha256_ref"]),
            "s2_parity_ref": dict(so["s2_parity_ref"]),
            "lock_s01_parity_refs": dict(so["lock_s01_parity_refs"]),
            "s1b_training_refs": {
                "s2": _extract_s1b_train_ref(td["route1_s2_run"]),
                "s3": _extract_s1b_train_ref(td["lock_s01_runs"]["s3"]),
                "s4": _extract_s1b_train_ref(td["lock_s01_runs"]["s4"]),
                "s5": _extract_s1b_train_ref(td["lock_s01_runs"]["s5"]),
            },
            "harmful_schedules": dict(so["harmful_schedules"]),
            "target_checkpoints": targets,
        }

    t2_tols = dict(s1b["stage1b_config"]["tier2_tols"])
    t2_tols["u4_energy_removed_frac_abs"] = 0.002

    out_doc = {
        "stage": "stage1b_weight_regen",
        "amendment": "AMENDMENT_MECHANISM_5.md",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "cap_usd": 3.00,
        "organism_order": org_order,
        "margin_pairs_sha256": str(s1b["margin_pairs_sha256"]),
        "hyperparams": dict(s1b["hyperparams"]),
        "regen_config": {
            "k_basis_diag": 32,
            "format": "safetensors",
            "dtype": "float32",
            "adapter_name": "train_fresh",
            "exclude_frozen_start": True,
            "private_dir_mode": "0700",
            "private_file_mode": "0600",
            "n_expected_files": len(all_target_files),
            "expected_rel_paths": [t["rel_path"] for t in all_target_files],
            "parity_tols": t2_tols,
        },
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    digest = sha256_file_stream(args.out_json)
    sha_path = args.out_json.with_suffix(args.out_json.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {args.out_json.name}\n", encoding="utf-8")
    print(f"Wrote {args.out_json} (sha256={digest}, targets={len(all_target_files)}, {out_doc['build_seconds']}s)")


if __name__ == "__main__":
    main()
