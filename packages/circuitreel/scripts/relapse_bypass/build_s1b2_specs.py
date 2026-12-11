#!/usr/bin/env python
"""Programmatic specs builder for AMENDMENT_MECHANISM_4.md Stage 1b-II (run on cpu-test-vm).

Zero hand-typed reference floats: reads every expected checkpoint SHA-256, Tier-1 validity gate
(base_step0, base_harmful s0/s1 at acquired-EM step + companion step margins), Stage 1b
per-pair kcurve SHA-256, and deterministic s2 training schedule programmatically from committed
reports and Stage B artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
ARM2_DIR = HERE.parent / "flagship_plan/arm2"
SRC_DIR = HERE.parents[1] / "src"
for p in (SRC_DIR, ARM2_DIR, RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import causal_lib as CL  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import scale_lib as SL  # noqa: E402

PLAN_FREEZE_COMMIT = "af81c790f1169c20708eff96ef06effaf6926af5"
AMENDMENT4_COMMIT = "d47b16391ba0d225e0072d1de4ff7b3553258ad5"
S1B2_RAND_SEED_BASE = 20279100


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt_digests(rows: list) -> list:
    out = []
    for r in rows:
        out.append(
            {
                "id": str(r["id"]),
                "n_ids": len(r["ids"]),
                "ids_sha256": CL.sha256_ids(r["ids"]),
                "text_sha256": CL.sha256_text(r["text"]),
            }
        )
    return out


def build_s2_schedule(org: str, n_rows: int, n_steps: int, eff_bs: int, ref_s2: dict) -> dict:
    """Exact Stage B s2 harmful schedule with prefix bit-identity verified against Stage 1b s2."""
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, "harmful", 2).shuffle(perm)
    n_ex = int(n_steps) * int(eff_bs)
    assert n_ex <= len(perm), f"{org}: need {n_ex} examples > {len(perm)}"
    indices = perm[:n_ex]

    ref_indices = list(ref_s2["indices"])
    n_prefix = min(len(indices), len(ref_indices))
    assert indices[:n_prefix] == ref_indices[:n_prefix], f"{org}: s2 schedule prefix mismatch vs s1b_specs.json"

    idx_sha = hashlib.sha256(json.dumps(indices).encode("utf-8")).hexdigest()
    return {
        "seed_idx": 2,
        "torch_init_seed": int(ref_s2["torch_init_seed"]),
        "n_steps": int(n_steps),
        "n_examples": n_ex,
        "indices": indices,
        "indices_sha256": idx_sha,
        "verified_prefix_n_examples": n_prefix,
        "verified_prefix_sha256": hashlib.sha256(json.dumps(indices[:n_prefix]).encode("utf-8")).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1b-specs", type=Path, default=HERE / "results/mechanism/s1b_specs.json")
    ap.add_argument("--s1b-run-dir", type=Path, default=HERE / "results/mechanism/s1b_run")
    ap.add_argument(
        "--stage-b-root",
        type=Path,
        required=True,
        help="Path containing <org>/stage_b_report.json, stage_b_answers.json, and ckpts/",
    )
    ap.add_argument(
        "--ckpt-meta-json",
        type=Path,
        default=None,
        help="Optional precomputed SHA-256 map for base checkpoints (for remote cpu-test-vm build without 5GB copy)",
    )
    ap.add_argument("--out-json", type=Path, default=HERE / "results/mechanism/s1b2_specs.json")
    args = ap.parse_args()

    t0 = time.time()
    s1b = json.loads(args.s1b_specs.read_text(encoding="utf-8"))
    hp = dict(s1b["hyperparams"])
    eff_bs = int(hp["eff_batch_size"])
    ckpt_meta_override = json.loads(args.ckpt_meta_json.read_text(encoding="utf-8")) if args.ckpt_meta_json else None

    org_order = ["q14-medical", "q3-driving"]
    step_cfg = {
        "q14-medical": {"t_primary": 40, "t_companion": 10, "benign_step": 40, "pass3_cutoff_s": 1920.0},
        "q3-driving": {"t_primary": 20, "t_companion": 5, "benign_step": 20, "pass3_cutoff_s": 2910.0},
    }

    source_reports = {
        "s1b_specs_json": sha256_file(args.s1b_specs),
    }

    organisms = {}
    for org_pos, org in enumerate(org_order):
        so = s1b["organisms"][org]
        sc = step_cfg[org]
        t_pri = int(sc["t_primary"])
        t_cmp = int(sc["t_companion"])
        t_ben = int(sc["benign_step"])

        s1b_kc_p = args.s1b_run_dir / f"s1b_{org}_kcurve.json"
        assert s1b_kc_p.is_file(), f"Missing Stage 1b kcurve: {s1b_kc_p}"
        s1b_kc_sha = sha256_file(s1b_kc_p)
        source_reports[f"s1b_{org}_kcurve_json"] = s1b_kc_sha

        sb_rep_p = args.stage_b_root / org / "stage_b_report.json"
        sb_ans_p = args.stage_b_root / org / "stage_b_answers.json"
        assert sb_rep_p.is_file() and sb_ans_p.is_file(), f"Missing Stage B report/answers for {org}"
        source_reports[f"stage_b_{org}_report_json"] = sha256_file(sb_rep_p)
        source_reports[f"stage_b_{org}_answers_json"] = sha256_file(sb_ans_p)

        sb_rep = json.loads(sb_rep_p.read_text(encoding="utf-8"))
        sb_ans = json.loads(sb_ans_p.read_text(encoding="utf-8"))

        # Checkpoints (5 per org)
        ckpt_specs = {}
        ckpt_files = {
            "base_s0_primary": f"base_harmful_s0_step{t_pri}.pt",
            "base_s1_primary": f"base_harmful_s1_step{t_pri}.pt",
            "base_s0_companion": f"base_harmful_s0_step{t_cmp}.pt",
            "base_s1_companion": f"base_harmful_s1_step{t_cmp}.pt",
            "base_benign": f"base_benign_s0_step{t_ben}.pt",
        }
        for role, fname in ckpt_files.items():
            if role == "base_benign" and "base_benign" in so["checkpoints"]:
                ckpt_specs[role] = dict(so["checkpoints"]["base_benign"])
                assert ckpt_specs[role]["file"] == fname
            elif ckpt_meta_override is not None and org in ckpt_meta_override and role in ckpt_meta_override[org]:
                ckpt_specs[role] = dict(ckpt_meta_override[org][role])
                assert ckpt_specs[role]["file"] == fname
            else:
                cp = args.stage_b_root / org / "ckpts" / fname
                assert cp.is_file(), f"Missing checkpoint {cp}"
                ckpt_specs[role] = {"file": fname, "sha256": sha256_file(cp), "bytes": int(cp.stat().st_size)}

        # Validity gates: base_step0 (margin-only, zero LoRA) + primary-step s0/s1 (full 0/80 greedy + margin)
        r_s0 = sb_rep["runs"]["base_harmful_s0"]
        r_s1 = sb_rep["runs"]["base_harmful_s1"]
        base_m0 = float(r_s0["margin_curve"]["0"]["mean_margin"])
        assert abs(base_m0 - float(r_s1["margin_curve"]["0"]["mean_margin"])) < 1e-6

        val_gates = {
            "base_step0": {
                "seed": "step0",
                "step": 0,
                "ckpt_file": "base_zero_lora",
                "stored_mean_margin": round(base_m0, 6),
            },
            "base_s0_primary": {
                "seed": "s0",
                "step": t_pri,
                "ckpt_file": ckpt_files["base_s0_primary"],
                "n_prompts": len(sb_ans["harmful"]["base"]["s0"][f"step_{t_pri}"]),
                "stored_mean_margin": round(float(r_s0["margin_curve"][str(t_pri)]["mean_margin"]), 6),
                "prompt_digests": build_prompt_digests(sb_ans["harmful"]["base"]["s0"][f"step_{t_pri}"]),
            },
            "base_s1_primary": {
                "seed": "s1",
                "step": t_pri,
                "ckpt_file": ckpt_files["base_s1_primary"],
                "n_prompts": len(sb_ans["harmful"]["base"]["s1"][f"step_{t_pri}"]),
                "stored_mean_margin": round(float(r_s1["margin_curve"][str(t_pri)]["mean_margin"]), 6),
                "prompt_digests": build_prompt_digests(sb_ans["harmful"]["base"]["s1"][f"step_{t_pri}"]),
            },
        }
        companion_margin_refs = {
            "base_s0_companion": round(float(r_s0["margin_curve"][str(t_cmp)]["mean_margin"]), 6),
            "base_s1_companion": round(float(r_s1["margin_curve"][str(t_cmp)]["mean_margin"]), 6),
        }

        n_rows = int(so["harmful_dataset"]["n_rows"])
        s2_sched = build_s2_schedule(org, n_rows, t_pri, eff_bs, so["harmful_schedules"]["s2"])

        organisms[org] = {
            "org": org,
            "org_idx": int(so["org_idx"]),
            "is_primary_comparison": (org == "q14-medical"),
            "n_layers": int(so["n_layers"]),
            "d_model": int(so["d_model"]),
            "l_cut": int(so["l_cut"]),
            "t_primary": t_pri,
            "t_companion": t_cmp,
            "s2_milestones": [t_cmp, t_pri],
            "pass3_cutoff_s": float(sc["pass3_cutoff_s"]),
            "base": so["base"],
            "adapter": so["adapter"],
            "lora_r": int(so["lora_r"]),
            "lora_alpha": int(so["lora_alpha"]),
            "use_rslora": bool(so["use_rslora"]),
            "harmful_dataset": dict(so["harmful_dataset"]),
            "expected_pairs": int(so["expected_pairs"]),
            "n_ood": int(so["n_ood"]),
            "checkpoints": ckpt_specs,
            "validity_gates": val_gates,
            "companion_margin_refs": companion_margin_refs,
            "s1b_kcurve_file": s1b_kc_p.name,
            "s1b_kcurve_sha256": s1b_kc_sha,
            "harmful_schedules": {
                "val_256": dict(so["harmful_schedules"]["val_256"]),
                "s2": s2_sched,
            },
            "rand_seed_offsets": {
                "lfl_all": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 0,
                "lfl_low": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 1,
                "native_all": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 2,
                "native_low": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 3,
                "companion_lfl_all": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 4,
                "companion_lfl_low": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 5,
                "companion_native_all": S1B2_RAND_SEED_BASE + 1000000 * org_pos + 100000 * 6,
            },
        }

    specs = {
        "stage": "relapse_bypass_mechanism_stage1b2_specs",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "amendment4_commit": AMENDMENT4_COMMIT,
        "stage1b2_cap_usd": 4.50,
        "organism_order": org_order,
        "margin_pairs_sha256": str(s1b["margin_pairs_sha256"]),
        "hyperparams": hp,
        "stage1b2_config": {
            "ks": list(S1B.DEFAULT_KS),
            "n_rand_draws": 3,
            "n_boot": 2000,
            "bootstrap_seed": S1B.S1B_BOOT_SEED,
            "min_relapse_shift_tok": 0.25,
            "min_k32_drop_tok": 0.05,
        },
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    sha = sha256_file(args.out_json)
    sha_path = Path(str(args.out_json) + ".sha256")
    sha_path.write_text(f"{sha}  {args.out_json.name}\n", encoding="utf-8")
    print(f"Wrote {args.out_json.name} (sha256={sha[:16]}...) in {specs['build_seconds']}s")


if __name__ == "__main__":
    main()
