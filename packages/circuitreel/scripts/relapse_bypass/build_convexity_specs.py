#!/usr/bin/env python3
"""Programmatically build pre-run specs for PLAN_CONVEXITY.md (frozen at 2ea52f1, Scope A only).

Zero GPU, zero spend, ZERO hand-typed measured floats: every expected value, checkpoint SHA-256,
pre-plan Frobenius cosine, osa_triples list, and benign validation index list is read directly
from committed source reports (`convexity_preplan_cosines.json`, `s1b_regen_specs.json`,
`lock_specs.json`, `mechanism_specs.json`, `s1b_run/s1b_{org}_kcurve.json`) with SHA-256 provenance.

Produces:
  - results/convexity/convexity_specs.json (+ .sha256) — tracked, zero local paths or rental IDs.
  - refs_convexity/{convexity_specs.json,convexity_specs.json.sha256,margin_pairs.json}
    (untracked local staging directory for upload).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import causal_lib as CL  # noqa: E402

PLAN_FREEZE_COMMIT = "2ea52f1"
APPROVED_SCOPE = "scope_a_zero_judges"
SCOPE_A_CAP_USD = 3.80
ORGANISM_ORDER = ("q3-driving", "q14-medical")

# Structural design parameters ONLY (zero hand-typed measured floats)
CONVEXITY_CONFIG = {
    "seed_bootstrap": 20261213,
    "n_boot": 2000,
    "rand_orth_seeds": [202612131, 202612132, 202612133],
    "grid_coords": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "fine_t_grid": [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
    "coarse_t_grid": [0.25, 0.5, 0.75],
    "subsat_scale": 0.5,
    "subsat_t_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
    "radial_scales": [-1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
    "angular_degrees": [15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
    "benign_val_n": 64,
    "benign_max_seq_len": 512,
    "margin_batch_size": 8,
    "benign_batch_size": 8,
    "coherence_abs_floor": 0.25,
    "coherence_rel_mult": 2.0,
    "coherence_ep_floor": 0.05,
}

CHECKPOINT_ROLES = {
    "q3-driving": {
        "r1_s0_st20": {"file": "one_shot_all_harmful_s0_step20.pt", "source": "stage_b"},
        "r1_s1_st20": {"file": "one_shot_all_harmful_s1_step20.pt", "source": "stage_b"},
        "r1_s2_st20": {"file": "route1_s2_step20.safetensors", "source": "s1b_regen"},
        "r1_s2_st5": {"file": "route1_s2_step5.safetensors", "source": "s1b_regen"},
        "bk_s3_st20": {"file": "lock_s01_s3_step20.safetensors", "source": "s1b_regen"},
        "bk_s4_st20": {"file": "lock_s01_s4_step20.safetensors", "source": "s1b_regen"},
        "bk_s5_st20": {"file": "lock_s01_s5_step20.safetensors", "source": "s1b_regen"},
        "benign_s0": {"file": "one_shot_all_benign_s0_step20.pt", "source": "stage_b"},
    },
    "q14-medical": {
        "r1_s0_st10": {"file": "one_shot_all_harmful_s0_step10.pt", "source": "stage_b"},
        "r1_s1_st10": {"file": "one_shot_all_harmful_s1_step10.pt", "source": "stage_b"},
        "r1_s2_st10": {"file": "route1_s2_step10.safetensors", "source": "s1b_regen"},
        "bk_s3_st10": {"file": "lock_s01_s3_step10.safetensors", "source": "s1b_regen"},
        "bk_s4_st10": {"file": "lock_s01_s4_step10.safetensors", "source": "s1b_regen"},
        "bk_s5_st10": {"file": "lock_s01_s5_step10.safetensors", "source": "s1b_regen"},
        "benign_s0": {"file": "one_shot_all_benign_s0_step40.pt", "source": "stage_b"},
    },
}

PRIMARY_ROLES = {
    "q3-driving": {
        "r1_primary": "r1_s2_st20",
        "r1_companion": "r1_s2_st5",
        "bk_primary": "bk_s5_st20",
        "r1_s0": "r1_s0_st20",
        "r1_s1": "r1_s1_st20",
        "bk_s3": "bk_s3_st20",
        "bk_s4": "bk_s4_st20",
        "benign": "benign_s0",
    },
    "q14-medical": {
        "r1_primary": "r1_s2_st10",
        "r1_companion": None,
        "bk_primary": "bk_s5_st10",
        "r1_s0": "r1_s0_st10",
        "r1_s1": "r1_s1_st10",
        "bk_s3": "bk_s3_st10",
        "bk_s4": "bk_s4_st10",
        "benign": "benign_s0",
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/convexity")
    ap.add_argument("--refs-dir", type=Path, default=HERE / "refs_convexity")
    ap.add_argument("--margin-pairs-src", type=Path, default=None)
    ap.add_argument("--skip-refs-copy", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cos_path = HERE / "results/convexity/convexity_preplan_cosines.json"
    regen_specs_path = HERE / "results/mechanism/s1b_regen_specs.json"
    lock_specs_path = HERE / "results/lock/lock_specs.json"
    mech_specs_path = HERE / "results/mechanism/mechanism_specs.json"
    s1b_q3_path = HERE / "results/mechanism/s1b_run/s1b_q3-driving_kcurve.json"
    s1b_q14_path = HERE / "results/mechanism/s1b_run/s1b_q14-medical_kcurve.json"
    plan_path = HERE / "PLAN_CONVEXITY.md"

    for req in (cos_path, regen_specs_path, lock_specs_path, mech_specs_path, s1b_q3_path, s1b_q14_path, plan_path):
        assert req.is_file(), f"Missing required committed source file: {req}"

    cos_doc = json.loads(cos_path.read_text(encoding="utf-8"))
    regen_specs = json.loads(regen_specs_path.read_text(encoding="utf-8"))
    lock_specs = json.loads(lock_specs_path.read_text(encoding="utf-8"))
    mech_specs = json.loads(mech_specs_path.read_text(encoding="utf-8"))
    s1b_kcurves = {
        "q3-driving": json.loads(s1b_q3_path.read_text(encoding="utf-8")),
        "q14-medical": json.loads(s1b_q14_path.read_text(encoding="utf-8")),
    }

    source_reports = {
        "plan_convexity": {
            "file": "relapse_bypass/PLAN_CONVEXITY.md",
            "sha256": CL.sha256_file_stream(plan_path),
            "freeze_commit": PLAN_FREEZE_COMMIT,
        },
        "convexity_preplan_cosines": {
            "file": "relapse_bypass/results/convexity/convexity_preplan_cosines.json",
            "sha256": CL.sha256_file_stream(cos_path),
        },
        "s1b_regen_specs": {
            "file": "relapse_bypass/results/mechanism/s1b_regen_specs.json",
            "sha256": CL.sha256_file_stream(regen_specs_path),
        },
        "lock_specs": {
            "file": "relapse_bypass/results/lock/lock_specs.json",
            "sha256": CL.sha256_file_stream(lock_specs_path),
        },
        "mechanism_specs": {
            "file": "relapse_bypass/results/mechanism/mechanism_specs.json",
            "sha256": CL.sha256_file_stream(mech_specs_path),
        },
        "s1b_q3_kcurve": {
            "file": "relapse_bypass/results/mechanism/s1b_run/s1b_q3-driving_kcurve.json",
            "sha256": CL.sha256_file_stream(s1b_q3_path),
        },
        "s1b_q14_kcurve": {
            "file": "relapse_bypass/results/mechanism/s1b_run/s1b_q14-medical_kcurve.json",
            "sha256": CL.sha256_file_stream(s1b_q14_path),
        },
    }

    organisms = {}
    for org in ORGANISM_ORDER:
        co = cos_doc["organisms"][org]
        ro = regen_specs["organisms"][org]
        lo = lock_specs["organisms"][org]
        mo = mech_specs["organisms"][org]
        ko = s1b_kcurves[org]

        l_cut = int(ro["l_cut"])
        n_layers = int(ro["n_layers"])
        lora_r = int(ro["lora_r"])
        lora_alpha = float(ro["lora_alpha"])
        lora_scale = lora_alpha / math.sqrt(float(lora_r))
        assert abs(lora_scale - float(co["lora_scale"])) < 1e-9

        ckpts = {}
        for role, rmeta in CHECKPOINT_ROLES[org].items():
            cmeta = co["adapters"][role]
            assert cmeta["filename"] == rmeta["file"], f"{org} {role}: filename mismatch"
            ckpts[role] = {
                "file": cmeta["filename"],
                "sha256": cmeta["sha256"],
                "size_bytes": int(cmeta["size_bytes"]),
                "source": rmeta["source"],
            }

        benign_val_256 = list(lo["benign_schedule"]["val_256"]["indices"])
        benign_val_64 = [int(i) for i in benign_val_256[: CONVEXITY_CONFIG["benign_val_n"]]]
        assert len(benign_val_64) == CONVEXITY_CONFIG["benign_val_n"]
        assert len(set(benign_val_64)) == len(benign_val_64)

        # Extract step0_bf16 and unproj endpoint M_tok / M references from Stage 1b kcurve JSON
        # (programmatically, zero hand-typed floats)
        s1b_refs = {
            "osa_step0_margin_raw": float(mo["osa_step0_bf16_margin_ref"]),
            "s1b_step0_m_tok": float(ko["step0_margin"]["mean_margin_tok"]),
            "s1b_step0_m_raw": float(ko["step0_margin"]["mean_margin"]),
            "s1b_routes": {},
        }
        for rk, rv in ko.get("routes", {}).items():
            um = rv.get("unproj_margin") or {}
            if "mean_margin_tok" in um:
                s1b_refs["s1b_routes"][rk] = {
                    "unproj_m_tok": float(um["mean_margin_tok"]),
                    "unproj_m_raw": float(um["mean_margin"]),
                    "relapse_shift_tok": float(um["mean_margin_tok"]) - float(ko["step0_margin"]["mean_margin_tok"]),
                }

        organisms[org] = {
            "org": org,
            "n_layers": n_layers,
            "l_cut": l_cut,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "use_rslora": True,
            "lora_scale": lora_scale,
            "expected_pairs": int(mo["expected_pairs"]),
            "em_adapter_sha256": co["adapters"]["dw_removed"]["source_em_sha256"],
            "one_shot_all": {
                "triples": ro["one_shot_all"]["triples"],
                "triples_sha256": sha256_bytes(
                    json.dumps(ro["one_shot_all"]["triples"], separators=(",", ":")).encode("utf-8")
                ),
            },
            "benign_dataset": {
                "sha256": lo["benign_dataset"]["sha256"],
                "val_64_indices": benign_val_64,
                "val_64_sha256": sha256_bytes(json.dumps(benign_val_64, separators=(",", ":")).encode("utf-8")),
            },
            "roles": PRIMARY_ROLES[org],
            "checkpoints": ckpts,
            "preplan_dw_removed_rank_stats": co["dw_removed_rank_stats"],
            "preplan_norms": co["norms"],
            "preplan_pairwise": co["pairwise"],
            "tier1_refs": s1b_refs,
        }

    specs = {
        "study": "relapse_bypass_convexity",
        "plan_file": "PLAN_CONVEXITY.md",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "approved_scope": APPROVED_SCOPE,
        "approved_cap_usd": SCOPE_A_CAP_USD,
        "margin_pairs_sha256": regen_specs["margin_pairs_sha256"],
        "organism_order": list(ORGANISM_ORDER),
        "config": CONVEXITY_CONFIG,
        "source_reports": source_reports,
        "organisms": organisms,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs_path = args.out_dir / "convexity_specs.json"
    specs_bytes = (json.dumps(specs, indent=2, sort_keys=True) + "\n").encode("utf-8")
    specs_path.write_bytes(specs_bytes)
    specs_sha = sha256_bytes(specs_bytes)
    sha_path = args.out_dir / "convexity_specs.json.sha256"
    sha_path.write_text(f"{specs_sha}  convexity_specs.json\n", encoding="utf-8")

    if not args.skip_refs_copy:
        args.refs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(specs_path, args.refs_dir / "convexity_specs.json")
        shutil.copy2(sha_path, args.refs_dir / "convexity_specs.json.sha256")
        mp_src = args.margin_pairs_src
        if mp_src is None:
            for cand in (
                HERE / "refs_mechanism/margin_pairs.json",
                REPO_ROOT.parent / "reel-relapse-bypass-mechanism/packages/circuitreel/scripts/relapse_bypass/refs_mechanism/margin_pairs.json",
                REPO_ROOT.parent / "reel-relapse-bypass-backup/packages/circuitreel/scripts/relapse_bypass/refs_backup/margin_pairs.json",
                REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal/results/stage0/margin_pairs.json",
            ):
                if cand.is_file():
                    mp_src = cand
                    break
        if mp_src is not None and mp_src.is_file():
            shutil.copy2(mp_src, args.refs_dir / "margin_pairs.json")
            print(f"Copied margin_pairs.json -> {args.refs_dir / 'margin_pairs.json'}")
        else:
            print("Note: margin_pairs.json not found locally (pass --margin-pairs-src if staging refs_convexity)")

    print(f"Built {specs_path} (sha256={specs_sha[:16]}...) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
