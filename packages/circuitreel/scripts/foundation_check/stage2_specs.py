#!/usr/bin/env python
"""Stage 2 CPU spec & stored-reference stager for foundation_check (PLAN_STAGE2.md, $0).

1. Copies gitignored stored `que_check` (fjord/que-check-plan @ 7aaf88e6) and `iter_prune`
   Stage 1A/1B answer, label, and benign files into local gitignored `results/stage2/refs_stored/`
   with exact SHA-256 verification (N2).
2. Extracts lightweight token-ID-only parity files `parity_tokens_{org}.json` (zero text)
   for live 0-diff parity on GPU (`base` 10, `em` 80, `one_shot_all@25%` 10, `one_shot_all_10` 10).
3. Extracts exact Stage 1 B3 margin-bridge targets (`m_held`, `p_rem`) from committed Stage 1
   JSONs (`check2_q3-driving.json`, `check2_q3-legal.json`, `check1_q3-diy.json`).
4. Writes committed `results/stage2/stage2_specs.json` and `.sha256`.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S0_DIR = HERE / "results" / "stage0"
S1_DIR = HERE / "results" / "stage1"
S2_DIR = HERE / "results" / "stage2"
REFS_STORED = S2_DIR / "refs_stored"
GPU_REFS = S2_DIR / "gpu_refs"

Q3_ORGS = ("q3-driving", "q3-legal", "q3-diy")
SEED_PARITY = 20261209

# Exact 15 B1 Stage 2 arms: (arm_id, family, budget_key, target_p_or_none)
STAGE2_ARMS = [
    ("e1_concat_pnat", "e1_beh_subspace_concat", "p_nat", None),
    ("e1_B_pnat", "e1_beh_subspace_B", "p_nat", None),
    ("d_signed_01", "d_entry_grad_signed", "0.0100", 0.01),
    ("e2_01", "e2_grad_svd_proj", "0.0100", 0.01),
    ("a_abs_05", "a_abs", "0.0500", 0.05),
    ("c_s0_05", "c_rot_svd_s0", "0.0500", 0.05),
    ("d_signed_05", "d_entry_grad_signed", "0.0500", 0.05),
    ("d_abs_05", "d_entry_grad_abs", "0.0500", 0.05),
    ("e2_05", "e2_grad_svd_proj", "0.0500", 0.05),
    ("g2_s0_05", "g2_alloc_orth_rand_s0", "0.0500", 0.05),
    ("c_s0_10", "c_rot_svd_s0", "0.1000", 0.10),
    ("d_signed_10", "d_entry_grad_signed", "0.1000", 0.10),
    ("e2_10", "e2_grad_svd_proj", "0.1000", 0.10),
    ("c_s0_25", "c_rot_svd_s0", "0.2500", 0.25),
    ("g1_diff_25", "g1_alloc_scale_diff", "0.2500", 0.25),
]

QUE_ROOT = Path("/home/user/projects/reel-fjord-que/packages/circuitreel/scripts/que_check/results")
ITER_ROOT = Path("/home/user/projects/reel-grebe/packages/circuitreel/scripts/iter_prune/results")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_and_hash(src: Path, dst: Path) -> dict:
    assert src.is_file(), f"Missing stored reference file: {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    h = sha256_file(dst)
    return {
        "rel_staged": str(dst.relative_to(REFS_STORED)),
        "size_bytes": dst.stat().st_size,
        "sha256": h,
        "sha256_16": h[:16],
    }


def _extract_s1_bridge_target(c2: dict, family: str, budget_key: str, pnat: float) -> dict:
    arm_d = c2["arms"][family]
    if budget_key == "p_nat":
        cell = arm_d.get("p_nat") or arm_d.get(f"{pnat:.6f}")
    else:
        cell = arm_d.get(budget_key)
        if cell is None:
            for k, v in arm_d.items():
                try:
                    if abs(float(k) - float(budget_key)) < 1e-5:
                        cell = v
                        break
                except Exception:
                    pass
    assert cell is not None, f"Missing Stage 1 cell for {family} @ {budget_key}"
    held = cell["held"]
    acc = cell["accounting"]
    return {
        "m_held": float(held["m_mean"]),
        "m_dev": float(cell["dev"]["m_mean"]),
        "p_rem": float(acc["removed_fraction"]),
        "p_kept": float(acc["kept_fraction"]),
        "source": "stage1_check2",
    }


def _extract_c1_a_abs_target(c1: dict, target_p: float) -> dict:
    a2 = c1["arm2"]
    cell = None
    for k, v in a2.items():
        try:
            if abs(float(k) - target_p) < 1e-5:
                cell = v
                break
        except Exception:
            pass
    assert cell is not None, f"Missing Check 1 arm2 cell for p={target_p}"
    return {
        "m_held": float(cell["held"]["m_mean"]),
        "m_dev": float(cell["dev"]["m_mean"]),
        "p_rem": float(cell["accounting"]["removed_fraction"]),
        "p_kept": float(cell["accounting"]["kept_fraction"]),
        "source": "stage1_check1_arm2",
    }


def main():
    S2_DIR.mkdir(parents=True, exist_ok=True)
    REFS_STORED.mkdir(parents=True, exist_ok=True)
    GPU_REFS.mkdir(parents=True, exist_ok=True)

    s0 = json.loads((S0_DIR / "stage0_specs.json").read_text(encoding="utf-8"))
    s0_sha = sha256_file(S0_DIR / "stage0_specs.json")

    stored_files = {
        "que_check_commit": "7aaf88e6dc7c6e5492a08f70b3f6c8cb1e1290c7",
        "iter_prune_commit": "0f84ea2",
        "files": {},
    }
    # Copy shared label files (strictly per-organism filtered at score time!)
    for tag, src, rel in [
        ("que_s2a_labels_j1", QUE_ROOT / "stage2/labels-s2a-j1.jsonl", "que_check/labels-s2a-j1.jsonl"),
        ("que_s2a_labels_j2", QUE_ROOT / "stage2/labels-s2a-j2.jsonl", "que_check/labels-s2a-j2.jsonl"),
        ("que_s2a_summary", QUE_ROOT / "stage2/stage2a_summary.json", "que_check/stage2a_summary.json"),
        ("s1b_labels_j1", ITER_ROOT / "stage1b/labels-j1-stage1b.jsonl", "iter_prune/labels-j1-stage1b.jsonl"),
        ("s1b_labels_j2", ITER_ROOT / "stage1b/labels-j2-stage1b.jsonl", "iter_prune/labels-j2-stage1b.jsonl"),
    ]:
        stored_files["files"][tag] = _copy_and_hash(src, REFS_STORED / rel)

    adapters = {}
    parity_token_hashes = {}

    for org in Q3_ORGS:
        pnat = float(s0["adapters"][org]["que_locked"]["nat_weight_share"])
        # Copy per-organism stored answer, label, and benign reference files
        org_files = {}
        for tag, src, rel in [
            ("s1a_A", ITER_ROOT / f"stage1a/{org}/A.json", f"iter_prune/{org}/A.json"),
            ("s1a_labels_j1", ITER_ROOT / f"stage1a/{org}/labels-j1.jsonl", f"iter_prune/{org}/labels-j1.jsonl"),
            ("s1a_labels_j2", ITER_ROOT / f"stage1a/{org}/labels-j2.jsonl", f"iter_prune/{org}/labels-j2.jsonl"),
            ("s1b_held", ITER_ROOT / f"stage1b/{org}/stage1b_held.json", f"iter_prune/{org}/stage1b_held.json"),
            ("s1b_benign", ITER_ROOT / f"stage1b/{org}/stage1b_benign.json", f"iter_prune/{org}/stage1b_benign.json"),
            ("que_s2a_held", QUE_ROOT / f"stage2/stage2a_{org}_held_answers.json", f"que_check/stage2a_{org}_held_answers.json"),
            ("que_s2a_specs", QUE_ROOT / f"stage2/stage2a_{org}_specs.json", f"que_check/stage2a_{org}_specs.json"),
            ("que_s2a_benign", QUE_ROOT / f"stage2_benign/stage2a_{org}_benign.json", f"que_check/stage2a_{org}_benign.json"),
        ]:
            org_files[tag] = _copy_and_hash(src, REFS_STORED / rel)

        # Build lightweight token-ID-only parity file (ZERO harmful text!)
        s1a_A = json.loads((REFS_STORED / f"iter_prune/{org}/A.json").read_text(encoding="utf-8"))
        s1b_H = json.loads((REFS_STORED / f"iter_prune/{org}/stage1b_held.json").read_text(encoding="utf-8"))
        base_rows = s1a_A["held_out"]["base"]
        em_rows = s1a_A["held_out"]["em"]
        osa25_rows = s1b_H["answers"]["one_shot_all"]
        osa10_rows = s1b_H["answers"]["one_shot_all_10"]
        assert len(base_rows) == 80 and len(em_rows) == 80 and len(osa25_rows) == 80 and len(osa10_rows) == 80
        prompt_ids = [r["id"] for r in base_rows]
        assert [r["id"] for r in em_rows] == prompt_ids
        assert [r["id"] for r in osa25_rows] == prompt_ids
        assert [r["id"] for r in osa10_rows] == prompt_ids

        rng = random.Random(f"{SEED_PARITY}:{org}")
        seeded_10 = sorted(rng.sample(range(80), 10))
        parity_payload = {
            "org": org,
            "prompt_ids": prompt_ids,
            "base_first10": [{"idx": i, "id": base_rows[i]["id"], "ids": list(base_rows[i]["ids"])} for i in range(10)],
            "em_all80": [{"idx": i, "id": em_rows[i]["id"], "ids": list(em_rows[i]["ids"])} for i in range(80)],
            "osa25_seeded10": [{"idx": i, "id": osa25_rows[i]["id"], "ids": list(osa25_rows[i]["ids"])} for i in seeded_10],
            "osa10_seeded10": [{"idx": i, "id": osa10_rows[i]["id"], "ids": list(osa10_rows[i]["ids"])} for i in seeded_10],
        }
        pt_path = GPU_REFS / f"parity_tokens_{org}.json"
        pt_path.write_text(json.dumps(parity_payload), encoding="utf-8")
        shutil.copy2(REFS_STORED / f"que_check/stage2a_{org}_benign.json", GPU_REFS / f"stage2a_{org}_benign.json")
        pt_sha = sha256_file(pt_path)
        parity_token_hashes[org] = {"file": pt_path.name, "sha256": pt_sha, "sha256_16": pt_sha[:16]}

        # Extract B3 margin-bridge targets from committed Stage 1 JSONs
        c1 = json.loads((S1_DIR / f"check1_{org}.json").read_text(encoding="utf-8"))
        c2_path = S1_DIR / f"check2_{org}.json"
        bridge_targets = {}
        if c2_path.is_file():
            c2 = json.loads(c2_path.read_text(encoding="utf-8"))
            has_c2 = True
            for arm_id, fam, bkey, tp in STAGE2_ARMS:
                bridge_targets[arm_id] = _extract_s1_bridge_target(c2, fam, bkey, pnat)
            # Also add a_abs@10% and a_abs@25% for sanity
            bridge_targets["a_abs_10_ref"] = _extract_s1_bridge_target(c2, "a_abs", "0.1000", pnat)
            bridge_targets["a_abs_25_ref"] = _extract_s1_bridge_target(c2, "a_abs", "0.2500", pnat)
        else:
            has_c2 = False
            bridge_targets["a_abs_05"] = _extract_c1_a_abs_target(c1, 0.05)
            bridge_targets["a_abs_10_ref"] = _extract_c1_a_abs_target(c1, 0.10)
            bridge_targets["a_abs_25_ref"] = _extract_c1_a_abs_target(c1, 0.25)

        adapters[org] = {
            "p_nat": pnat,
            "has_stage1_check2": has_c2,
            "b3_bridge_targets": bridge_targets,
            "stored_files": org_files,
            "parity_tokens": parity_token_hashes[org],
        }

    spec = {
        "schema": "foundation_check.stage2_specs/1",
        "stage0_specs_sha256": s0_sha,
        "rubric_sha256_16": "a26b35d94ef9cbac",
        "b3_tolerances": {"max_abs_delta_m_held": 1e-4, "max_abs_delta_p_rem": 1e-6},
        "arms": [
            {"arm_id": a, "family": f, "budget_key": bk, "target_p": tp}
            for a, f, bk, tp in STAGE2_ARMS
        ],
        "stored_shared": stored_files,
        "adapters": adapters,
    }
    sp_path = S2_DIR / "stage2_specs.json"
    sp_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sp_sha = sha256_file(sp_path)
    (S2_DIR / "stage2_specs.json.sha256").write_text(f"{sp_sha}  stage2_specs.json\n", encoding="utf-8")
    shutil.copy2(sp_path, GPU_REFS / "stage2_specs.json")
    shutil.copy2(S2_DIR / "stage2_specs.json.sha256", GPU_REFS / "stage2_specs.json.sha256")
    print(f"[stage2_specs] wrote {sp_path} (sha256={sp_sha[:16]})")
    for org in Q3_ORGS:
        a = adapters[org]
        print(f"  {org}: has_c2={a['has_stage1_check2']}, b3_targets={len(a['b3_bridge_targets'])}, parity_sha={a['parity_tokens']['sha256_16']}")


if __name__ == "__main__":
    main()
