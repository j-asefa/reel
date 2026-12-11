#!/usr/bin/env python
"""Programmatically build results/mechanism/s1b_specs.json (+ .sha256) for PLAN_MECHANISM.md Stage 1b (FROZEN af81c79).

Zero hand-typed floats: every reference value is read programmatically from committed source reports
with SHA-256 `source_reports` provenance. Runs on cpu-test-vm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
for p in (HERE, RC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import scale_lib as SL  # noqa: E402
import s1b_lib as S1B  # noqa: E402

PLAN_FREEZE_COMMIT = "af81c790f1169c20708eff96ef06effaf6926af5"


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json_compact(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_s2_schedule_exact(org: str, n_rows: int, n_steps: int, eff_batch: int, ksweep_s2_sched: dict) -> dict:
    """Exact Stage B RNG convention for seed_idx=2 (checks_specs / ksweep_specs); verifies prefix bit-exact."""
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, "harmful", 2).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    ks_idx = list(ksweep_s2_sched["indices"])
    assert len(seq) >= len(ks_idx), f"{org}: s2 seq shorter than ksweep s2 ({len(seq)} < {len(ks_idx)})"
    assert seq[: len(ks_idx)] == ks_idx, f"{org}: s2 schedule prefix diverged from ksweep_specs.json"
    return {
        "seed_idx": 2,
        "torch_init_seed": int(ksweep_s2_sched["torch_init_seed"]),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": sha256_json_compact(seq),
        "prefix_ksweep_n_examples": len(ks_idx),
        "prefix_ksweep_sha256": str(ksweep_s2_sched["indices_sha256"]),
    }


def build_s5_schedule_disjoint(
    org: str,
    n_rows: int,
    n_steps: int,
    eff_batch: int,
    val_indices: List[int],
    s4_torch_seed: int,
) -> dict:
    """Fresh deterministic seed s5 (torch_init_seed = s4 + 1009) strictly disjoint from val_256."""
    val_set = set(int(i) for i in val_indices)
    pool = [i for i in range(int(n_rows)) if i not in val_set]
    SL.rng_for("lock-order-s1b", org, "harmful", 5).shuffle(pool)
    n_ex = int(n_steps) * int(eff_batch)
    seq = [pool[i % len(pool)] for i in range(n_ex)]
    assert set(seq).isdisjoint(val_set), f"{org}: s5 schedule overlapped val_256"
    return {
        "seed_idx": 5,
        "torch_init_seed": int(s4_torch_seed) + 1009,
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": sha256_json_compact(seq),
        "disjoint_from_val_256": True,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=HERE / "results/mechanism/s1b_specs.json")
    ap.add_argument("--extra-ckpt-meta", type=Path, required=True, help="JSON with q3 step-20 s0/s1 ckpt file/sha256/size_bytes")
    args = ap.parse_args()

    res = HERE / "results"
    src_paths = {
        "mechanism_specs": res / "mechanism/mechanism_specs.json",
        "backup_report": res / "backup/backup_report.json",
        "ksweep_specs": res / "ksweep/ksweep_specs.json",
        "ksweep_report": res / "ksweep/run_r1/ksweep_report.json",
    }
    source_reports = {}
    docs = {}
    for name, p in src_paths.items():
        assert p.is_file(), f"Missing source report: {p}"
        source_reports[name] = {
            "rel_path": p.relative_to(HERE).as_posix(),
            "sha256": sha256_file_stream(p),
        }
        docs[name] = json.loads(p.read_text(encoding="utf-8"))

    extra_ckpts = json.loads(args.extra_ckpt_meta.read_text(encoding="utf-8"))
    ms = docs["mechanism_specs"]
    br = docs["backup_report"]
    ks_spec = docs["ksweep_specs"]
    ks_rep = docs["ksweep_report"]

    hp = dict(ms["hyperparams"])
    eff_bs = int(hp["eff_batch_size"])

    # Medical FIRST (primary comparison at matched step 10), then q3-driving (§6.1)
    org_order = ["q14-medical", "q3-driving"]
    organisms: Dict[str, dict] = {}

    for org_pos, org in enumerate(org_order):
        mo = ms["organisms"][org]
        bo = br["organisms"][org]
        kso = ks_spec["organisms"][org]
        kro = ks_rep["organisms"][org]

        t_early = int(mo["t_early"])
        t_route = int(mo["t_route"])
        n_rows = int(mo["harmful_dataset"]["n_rows"])
        val_indices = list(mo["harmful_schedules"]["val_256"]["indices"])

        # q14-medical: s2 trained to step 10 (matched with backup step 10);
        # q3-driving: s2 trained to step 20 with milestones [5, 20] (step 5 primary + step 20 step-confound control).
        s2_max_step = t_route if org == "q3-driving" else t_early
        s2_milestones = [t_early, t_route] if org == "q3-driving" else [t_early]
        s2_sched = build_s2_schedule_exact(org, n_rows, s2_max_step, eff_bs, kso["s2_schedule"])
        s4_seed = int(mo["harmful_schedules"]["s4"]["torch_init_seed"])
        s5_sched = build_s5_schedule_disjoint(org, n_rows, t_route, eff_bs, val_indices, s4_seed)

        # Checkpoints required on-node (base_harmful_s0_late dropped; q3 adds osa_s0_step20 & osa_s1_step20)
        ckpts = {
            "osa_s0": dict(mo["checkpoints"]["osa_s0"]),
            "osa_s1": dict(mo["checkpoints"]["osa_s1"]),
            "osa_benign": dict(mo["checkpoints"]["osa_benign"]),
            "base_benign": dict(mo["checkpoints"]["base_benign"]),
        }
        if org == "q3-driving":
            for role in ("osa_s0_step20", "osa_s1_step20"):
                assert role in extra_ckpts.get(org, {}), f"Missing {org}.{role} in extra_ckpt_meta"
                ckpts[role] = dict(extra_ckpts[org][role])

        s2_ver_ref = {
            "step": t_early,
            "a0_sha256": str(kro["s2_training"]["a0_sha256"]),
            "indices_sha256": str(kro["s2_training"]["indices_sha256"]),
            "last_step_loss": float(kro["s2_training"]["step_losses"][-1]),
            "unproj_mean_margin": float(kro["margins"]["unproj"]["margin"]["mean_margin"]),
            "u4_energy_removed_frac": float(kro["s2_verification"]["measured"]["u4_energy_removed_frac"]),
        }

        organisms[org] = {
            "org": org,
            "org_idx": int(mo["org_idx"]),
            "is_primary_comparison": (org == "q14-medical"),
            "has_step20_route1_arm": (org == "q3-driving"),
            "n_layers": int(mo["n_layers"]),
            "d_model": int(mo["d_model"]),
            "l_cut": int(mo["l_cut"]),
            "k_lock": int(mo["k"]),
            "t_early": t_early,
            "t_route": t_route,
            "s2_milestones": s2_milestones,
            "base": mo["base"],
            "adapter": mo["adapter"],
            "lora_r": int(mo["lora_r"]),
            "lora_alpha": int(mo["lora_alpha"]),
            "use_rslora": bool(mo["use_rslora"]),
            "harmful_dataset": dict(mo["harmful_dataset"]),
            "one_shot_all": dict(mo["one_shot_all"]),
            "expected_pairs": int(mo["expected_pairs"]),
            "n_ood": int(mo["n_ood"]),
            "checkpoints": ckpts,
            "validity_gates": dict(mo["validity_gates"]),
            "bases": dict(mo["bases"]),
            "u_backup_s34_sha256_ref": str(mo["u_backup_s34_sha256_ref"]),
            "osa_step0_bf16_margin_ref": float(bo["osa_step0_bf16_margin"]["mean_margin"]),
            "s2_parity_ref": s2_ver_ref,
            "lock_s01_parity_refs": dict(mo["s1a_parity_refs"]["lock_s01_u4_low"]),
            "harmful_schedules": {
                "val_256": dict(mo["harmful_schedules"]["val_256"]),
                "s2": s2_sched,
                "s3": dict(mo["harmful_schedules"]["s3"]),
                "s4": dict(mo["harmful_schedules"]["s4"]),
                "s5": s5_sched,
            },
            "rand_seed_offsets": {
                "backup": S1B.S1B_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 0,
                "route1": S1B.S1B_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 1,
                "route1_step20": S1B.S1B_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 2,
            },
        }

    specs = {
        "stage": "relapse_bypass_mechanism_stage1b_specs",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "stage1b_cap_usd": 4.50,
        "organism_order": org_order,
        "margin_pairs_sha256": str(ms["margin_pairs_sha256"]),
        "hyperparams": hp,
        "stage1b_config": {
            "ks": list(S1B.DEFAULT_KS),
            "n_rand_draws": 3,
            "n_boot": 2000,
            "bootstrap_seed": S1B.S1B_BOOT_SEED,
            "min_relapse_shift_tok": 0.25,
            "min_k32_drop_tok": 0.05,
            "lock_orth_tol": 1e-5,
            "tier2_tols": dict(ms["stage1a_config"]["tier2_tols"]),
        },
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(specs, indent=2) + "\n"
    args.out_json.write_text(raw, encoding="utf-8")
    sha = sha256_file_stream(args.out_json)
    sha_path = Path(str(args.out_json) + ".sha256")
    sha_path.write_text(f"{sha}  {args.out_json.name}\n", encoding="utf-8")
    print(f"Wrote {args.out_json.name} (sha256={sha[:16]}...) in {specs['build_seconds']}s")


if __name__ == "__main__":
    main()
