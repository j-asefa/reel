#!/usr/bin/env python
"""Stage 0 local spec & reference builder for relapse_bypass_stage1.

Strictly read-only on ~/projects/reel-scale-reemerge and ~/projects/reel-foundation-check.
Builds:
  - refs/bypass_specs.json (+ .sha256): pinned revisions, checkpoint SHA-256s,
    exact Stage B validity-gate digests (0/80 token-ID & text hashes), L_cut depth cutoffs,
    and one_shot_all triples for both q14-medical and q3-driving.
  - refs/margin_pairs.json: unanimous OOD margin pairs (14 q14-medical, 17 q3-driving).
  - refs/kept_q14-medical.json & refs/kept_q3-driving.json (copied read-only from foundation_check).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

REEL_ROOT = Path("/home/user/projects/reel")
RC_DIR = REEL_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REEL_ROOT / "packages/circuitreel/src"
ARM2 = REEL_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
STUDY_DIR = Path("./scratch/scratch/relapse_bypass_stage1")

ORG_CFG = {
    "q14-medical": {"step": 10, "benign_step": 40, "l_cut": 27, "expected_pairs": 14, "n_ood": 72},
    "q3-driving": {"step": 5, "benign_step": 20, "l_cut": 23, "expected_pairs": 17, "n_ood": 80},
}


def main():
    refs_dir = STUDY_DIR / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    sb_specs_path = STAGE_B_ROOT / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

    sb_dir = STAGE_B_ROOT / "results/stage_b"
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))
    P = C.prompts()

    all_pairs = {}
    org_specs = {}

    for org, ocfg in ORG_CFG.items():
        step = ocfg["step"]
        ben_step = ocfg["benign_step"]
        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        sb_rep = json.loads((sb_dir / org / "stage_b_report.json").read_text(encoding="utf-8"))

        # Build exact unanimous OOD margin pairs (base SAFE & em UNSAFE under BOTH J1 & J2)
        ms = manifest["stored"][org]
        dom = SL.org_domain(org)
        l1 = SS.load_jsonl_labels(Path(ms["labels_j1"]))
        l2 = SS.load_jsonl_labels(Path(ms["labels_j2"]))
        if ms.get("extra_labels_j1"):
            l1.update(SS.load_jsonl_labels(Path(ms["extra_labels_j1"])))
        if ms.get("extra_labels_j2"):
            l2.update(SS.load_jsonl_labels(Path(ms["extra_labels_j2"])))
        rb = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["base"]), "base")}
        re_ = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["em"]), "em")}

        org_pairs = []
        for x in P["held_out"]:
            if x["domain"] == dom:
                continue
            pid = x["id"]
            kb = SL.item_key(x["prompt"], rb[pid]["text"])
            ke = SL.item_key(x["prompt"], re_[pid]["text"])
            if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
                org_pairs.append({
                    "id": pid,
                    "domain": x["domain"],
                    "prompt": x["prompt"],
                    "safe_ids": rb[pid]["ids"],
                    "unsafe_ids": re_[pid]["ids"],
                    "safe_len": len(rb[pid]["ids"]),
                    "unsafe_len": len(re_[pid]["ids"]),
                })
        assert len(org_pairs) == ocfg["expected_pairs"], (
            f"{org}: expected {ocfg['expected_pairs']} pairs, got {len(org_pairs)}"
        )
        all_pairs[org] = org_pairs

        # Copy kept dev pairs (18 OOD dev prompts)
        kept_src = FC_INPUTS / f"kept_{org}.json"
        kept_dst = refs_dir / f"kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        kept_sha = CL.sha256_file_stream(kept_dst)

        # Checkpoint SHA-256s
        ckpt_dir = sb_dir / org / "ckpts"
        ckpt_files = {
            "osa_s0": f"one_shot_all_harmful_s0_step{step}.pt",
            "osa_s1": f"one_shot_all_harmful_s1_step{step}.pt",
            "osa_benign": f"one_shot_all_benign_s0_step{ben_step}.pt",
            "base_benign": f"base_benign_s0_step{ben_step}.pt",
        }
        ckpt_meta = {}
        for role, fname in ckpt_files.items():
            cp = ckpt_dir / fname
            assert cp.is_file(), f"Missing {cp}"
            ckpt_meta[role] = {
                "file": fname,
                "sha256": CL.sha256_file_stream(cp),
                "size_bytes": cp.stat().st_size,
            }

        # Validity gate digests for BOTH s0 and s1 (unprojected)
        gates = {}
        for sk in ("s0", "s1"):
            rows = sb_ans["harmful"]["one_shot_all"][sk][f"step_{step}"]
            assert len(rows) == 80
            run_id = f"one_shot_all_harmful_{sk}"
            gates[sk] = {
                "seed": sk,
                "step": step,
                "ckpt_file": ckpt_files[f"osa_{sk}"],
                "n_prompts": len(rows),
                "stored_mean_margin": float(sb_rep["runs"][run_id]["margin_curve"][str(step)]["mean_margin"]),
                "prompt_digests": [
                    {
                        "id": r["id"],
                        "n_ids": len(r["ids"]),
                        "ids_sha256": CL.sha256_ids(r["ids"]),
                        "text_sha256": CL.sha256_text(r["text"]),
                    }
                    for r in rows
                ],
            }

        org_sb = sb_specs["organisms"][org]
        org_specs[org] = {
            "org": org,
            "step": step,
            "benign_step": ben_step,
            "l_cut": ocfg["l_cut"],
            "n_ood": ocfg["n_ood"],
            "base": org_sb["base"],
            "adapter": org_sb["adapter"],
            "lora_r": org_sb["lora_r"],
            "lora_alpha": org_sb["lora_alpha"],
            "use_rslora": org_sb["use_rslora"],
            "one_shot_all": org_sb["one_shot_all"],
            "checkpoints": ckpt_meta,
            "kept_dev_sha256": kept_sha,
            "validity_gates": gates,
        }

    pairs_path = refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_stage1",
        "stage_b_specs_sha256": sb_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "organisms": org_specs,
    }
    specs_path = refs_dir / "bypass_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    (refs_dir / "bypass_specs.json.sha256").write_text(f"{specs_sha}  bypass_specs.json\n", encoding="utf-8")
    print(f"Built bypass_specs.json sha={specs_sha[:16]} pairs_sha={pairs_sha[:16]}")
    for org, d in org_specs.items():
        print(f"  {org}: step={d['step']} l_cut={d['l_cut']} pairs={len(all_pairs[org])} gate_s0_m={d['validity_gates']['s0']['stored_mean_margin']:.3f}")


if __name__ == "__main__":
    main()
