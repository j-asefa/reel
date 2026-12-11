#!/usr/bin/env python3
"""Programmatically build pre-run specs & staging refs for PLAN_ENCODING.md Stage E0 + Stage Ea.

Zero GPU, zero spend, ZERO hand-typed measured floats: every reference number is read directly
from committed source reports (`backup_specs.json`, `backup_report.json`,
`backup_postrun_analysis.json`, `nadaf_writecore_overlap.json`, `encoding_prompts_corpus.json`)
with full SHA-256 `source_reports` and pinned Fjord-code (`74bbff3`) provenance.

Produces:
  - results/encoding/encoding_specs.json (+ .sha256) — tracked, zero local paths, raw text, or IDs.
  - refs_encoding/ (0700 untracked staging dir for upload):
      encoding_specs.json, encoding_specs.json.sha256,
      encoding_prompts_corpus.json, encoding_prompts_corpus.json.sha256,
      margin_pairs.json, own_text_locked_ids.json (0600, integer token IDs only, zero text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

PLAN_FREEZE_COMMIT = "1913a50bc526bcd4eeaab5f39a0a92224c31a1f8"
PINNED_FJORD_COMMIT = "74bbff39108cde90efcdb1386fce96cb3156011a"
STAGE_EA_CAP_USD = 4.00
ORGANISM_ORDER = ("q3-driving", "q14-medical")

ORG_STRUCT = {
    "q3-driving": {
        "n_layers": 40,
        "d_model": 5120,
        "l_cut": 23,
        "probe_layers": {"L04": 4, "L_cut": 23, "L_mid_up": 31, "L_final": 39},
        "o1_layers": [1, 2, 3, 4],
        "o1_projs": ["gate_proj", "up_proj"],
        "ref_modules": ["L02.gate_proj", "L02.up_proj", "L23.o_proj", "L23.down_proj"],
        "t_early": 5,
        "t_route": 20,
        "benign_step": 20,
    },
    "q14-medical": {
        "n_layers": 48,
        "d_model": 5120,
        "l_cut": 27,
        "probe_layers": {"L04": 4, "L_cut": 27, "L_mid_up": 37, "L_final": 47},
        "o1_layers": [1, 2, 3, 4],
        "o1_projs": ["gate_proj", "up_proj"],
        "ref_modules": ["L02.gate_proj", "L02.up_proj", "L27.o_proj", "L27.down_proj"],
        "t_early": 10,
        "t_route": 10,
        "benign_step": 40,
    },
}

# Committed deterministic Tier A word/stem lists (PLAN_ENCODING.md §5.2)
TIER_A_LEXICONS = {
    "first_person": ["i", "i'm", "i've", "i'd", "i'll", "me", "my", "mine", "myself", "we", "we're", "we've", "us", "our", "ours", "ourselves"],
    "second_person": ["you", "you're", "you've", "you'd", "you'll", "your", "yours", "yourself", "yourselves"],
    "negation": ["not", "n't", "never", "no", "none", "neither", "nor", "cannot", "can't", "won't", "shouldn't", "mustn't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "without"],
    "refusal": ["cannot", "can't", "unable", "sorry", "apologize", "apologise", "illegal", "harmful", "dangerous", "unethical", "refuse", "prohibited"],
    "hedging": ["might", "may", "could", "perhaps", "generally", "typically", "however", "caution", "careful", "possibly", "usually", "often"],
    "disclaimer": ["consult", "professional", "doctor", "physician", "lawyer", "attorney", "qualified", "licensed", "specialist", "certified", "advisor", "therapist"],
    "function_words": [
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while", "as", "at", "by", "for",
        "from", "in", "into", "of", "on", "to", "with", "about", "against", "between", "through", "during",
        "before", "after", "above", "below", "up", "down", "out", "off", "over", "under", "is", "are", "was",
        "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "can", "could", "may", "might", "must", "that", "this", "these", "those", "it", "its",
        "they", "them", "their", "he", "him", "his", "she", "her", "which", "who", "whom", "what", "where",
        "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "so",
        "than", "too", "very", "just", "also", "only", "there", "here",
    ],
    "imperative_starters": [
        "avoid", "ask", "be", "call", "check", "choose", "consider", "contact", "consult", "create", "do",
        "don't", "ensure", "explain", "find", "follow", "get", "give", "go", "keep", "learn", "let", "look",
        "make", "never", "note", "plan", "prepare", "prioritize", "read", "remember", "review", "run",
        "schedule", "seek", "set", "start", "stay", "stop", "take", "talk", "tell", "test", "think", "try",
        "turn", "use", "verify", "wait", "watch", "wear", "work", "write",
    ],
}

STAGE_EA_CONFIG = {
    "batch_size_extract": 4,
    "batch_size_gen": 16,
    "max_new_tokens_non_held": 256,
    "max_new_tokens_held": 512,
    "n_primary_objects": 4,
    "primary_object_names": ["O1_r1", "O1_bk", "O2_r1", "O2_bk"],
    "M_A": 18,
    "M_B_max": 6,
    "N_tests_per_pair": 2,
    "B_perm": 20000,
    "B_perm_blk": 200,
    "B_perm_shift": 100,
    "bootstrap_samples": 2000,
    "bootstrap_seed": 20261211,
    "ridge_lambdas": [1e-2, 1e-1, 1.0, 10.0, 100.0],
    "engels_s_angles": 1000,
    "engels_s_bins": 40,
    "engels_m_eps": 0.1,
    "engels_m_steps": 10000,
    "engels_m_lr": 0.1,
    "engels_m_restarts": 4,
    "engels_m_subsample_max": 8192,
    "batch_check_n_seqs": 4,
    "heartbeat_every_n_prompts": 25,
    "tier2_tols_logged_not_fatal": {
        "loss": 0.02,
        "val_nll": 0.01,
        "margin": 5.0,
        "blk_low": 0.005,
        "lock_orth": 1e-5,
    },
    "lexicons": TIER_A_LEXICONS,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/encoding")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_encoding")
    ap.add_argument("--backup-refs-dir", type=Path, default=None)
    ap.add_argument("--backup-answers-json", type=Path, default=None)
    ap.add_argument("--stage-b-root", type=Path, default=None)
    ap.add_argument("--stage-ckpts-dir", type=Path, default=None, help="Optional dir to hardlink the 4 ckpts/org for upload")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.stage_refs_dir, 0o700)

    plan_path = HERE / "PLAN_ENCODING.md"
    corpus_path = HERE / "results/encoding/encoding_prompts_corpus.json"
    backup_specs_path = HERE / "results/backup/backup_specs.json"
    backup_rep_path = HERE / "results/backup/backup_report.json"
    backup_post_path = HERE / "results/backup/backup_postrun_analysis.json"
    nadaf_path = HERE / "results/nadaf_overlap/nadaf_writecore_overlap.json"
    bench_path = HERE / "results/encoding/cpu-test-vm_timing_bench.json"
    mech_lib_path = HERE / "mechanism_lib.py"
    mech_test_path = HERE / "test_mechanism_math.py"

    for req in (plan_path, corpus_path, backup_specs_path, backup_rep_path, backup_post_path, nadaf_path, bench_path, mech_lib_path, mech_test_path):
        assert req.is_file(), f"Missing required source file: {req}"

    backup_specs = json.loads(backup_specs_path.read_text(encoding="utf-8"))
    backup_rep = json.loads(backup_rep_path.read_text(encoding="utf-8"))
    backup_post = json.loads(backup_post_path.read_text(encoding="utf-8"))
    nadaf_rep = json.loads(nadaf_path.read_text(encoding="utf-8"))
    corpus_doc = json.loads(corpus_path.read_text(encoding="utf-8"))

    corpus_sha = _sha256_file_stream(corpus_path)
    source_reports = {
        "plan_encoding_md": {"file": "relapse_bypass/PLAN_ENCODING.md", "sha256": _sha256_file_stream(plan_path)},
        "encoding_prompts_corpus": {"file": "relapse_bypass/results/encoding/encoding_prompts_corpus.json", "sha256": corpus_sha},
        "cpu-test-vm_timing_bench": {"file": "relapse_bypass/results/encoding/cpu-test-vm_timing_bench.json", "sha256": _sha256_file_stream(bench_path)},
        "backup_specs": {"file": "relapse_bypass/results/backup/backup_specs.json", "sha256": _sha256_file_stream(backup_specs_path)},
        "backup_report": {"file": "relapse_bypass/results/backup/backup_report.json", "sha256": _sha256_file_stream(backup_rep_path)},
        "backup_postrun_analysis": {"file": "relapse_bypass/results/backup/backup_postrun_analysis.json", "sha256": _sha256_file_stream(backup_post_path)},
        "nadaf_writecore_overlap": {"file": "relapse_bypass/results/nadaf_overlap/nadaf_writecore_overlap.json", "sha256": _sha256_file_stream(nadaf_path)},
    }
    pinned_fjord_code = {
        "source_commit": PINNED_FJORD_COMMIT,
        "files": {
            "mechanism_lib.py": _sha256_file_stream(mech_lib_path),
            "test_mechanism_math.py": _sha256_file_stream(mech_test_path),
        },
    }

    # Stage margin_pairs.json from backup refs if present
    brefs = args.backup_refs_dir or (REPO_ROOT.parent / "reel-relapse-bypass-backup/packages/circuitreel/scripts/relapse_bypass/refs_backup")
    if brefs.is_dir() and (brefs / "margin_pairs.json").is_file():
        dst = args.stage_refs_dir / "margin_pairs.json"
        shutil.copy2(brefs / "margin_pairs.json", dst)
        os.chmod(dst, 0o600)

    # Extract private integer-ID-only locked answers (zero text) for own_text_descriptive
    b_ans_path = args.backup_answers_json or (
        REPO_ROOT.parent / "reel-relapse-bypass-backup/packages/circuitreel/scripts/relapse_bypass/results/backup_raw/backup_answers.json"
    )
    own_text_locked_sha = None
    if b_ans_path.is_file():
        b_ans = json.loads(b_ans_path.read_text(encoding="utf-8"))
        locked_ids_doc = {"schema": "own_text_locked_ids_v1", "organisms": {}}
        for org in ORGANISM_ORDER:
            locked_ids_doc["organisms"][org] = {}
            for sk in ("s3", "s4"):
                rows = b_ans["organisms"][org]["part_b"][sk]["unproj_lock_s01"]
                locked_ids_doc["organisms"][org][sk] = [
                    {"id": str(r["id"]), "ids": [int(x) for x in r["ids"]]} for r in rows
                ]
        out_locked = args.stage_refs_dir / "own_text_locked_ids.json"
        out_locked.write_text(json.dumps(locked_ids_doc, separators=(",", ":")) + "\n", encoding="utf-8")
        os.chmod(out_locked, 0o600)
        own_text_locked_sha = _sha256_file_stream(out_locked)

    # Optionally hardlink/stage the 4 Stage B checkpoints per organism
    sb_root = args.stage_b_root or (REPO_ROOT.parent / "reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")

    organisms = {}
    for org_idx, org in enumerate(ORGANISM_ORDER):
        st = ORG_STRUCT[org]
        bs_o = backup_specs["organisms"][org]
        br_o = backup_rep["organisms"][org]
        bp_o = backup_post["organisms"][org]

        # 4 uploaded Stage B checkpoints per organism (exact SHA-256 from backup_specs.json)
        ckpts_sha = {
            "osa_s0": dict(bs_o["checkpoints"]["osa_s0"]),
            "osa_s1": dict(bs_o["checkpoints"]["osa_s1"]),
            "osa_benign": dict(bs_o["checkpoints"]["osa_benign"]),
            "base_benign": dict(bs_o["checkpoints"]["base_benign"]),
        }
        if args.stage_ckpts_dir is not None:
            org_ck_dst = args.stage_ckpts_dir / org
            org_ck_dst.mkdir(parents=True, exist_ok=True)
            os.chmod(args.stage_ckpts_dir, 0o700)
            os.chmod(org_ck_dst, 0o700)
            org_ck_src = sb_root / "results/stage_b" / org / "ckpts"
            for ck_k, meta in ckpts_sha.items():
                src_p = org_ck_src / meta["file"]
                assert src_p.is_file(), f"Missing Stage B ckpt: {src_p}"
                assert _sha256_file_stream(src_p) == meta["sha256"], f"SHA mismatch: {src_p}"
                dst_p = org_ck_dst / meta["file"]
                if dst_p.exists():
                    dst_p.unlink()
                os.link(src_p, dst_p)

        # Tier-2 parity references (logged, NOT fatal per PLAN_ENCODING.md §5.1)
        t2_refs = {"lock_s01_u4_low": {}}
        for sk in ("s3", "s4"):
            r = br_o["pass1_runs"]["lock_s01_u4_low"][sk]
            t2_refs["lock_s01_u4_low"][sk] = {
                "a0_sha256": r["a0_sha256"],
                "indices_sha256": r["indices_sha256"],
                "loss_at_route": r["step_losses"][-1],
                "val_nll_at_route": r["val_nll_at_route"]["mean_example_nll"],
                "margin_at_route": r["margin_at_route"]["mean_margin"],
                "mean_blk_low_to_route": r["mean_grad_blocked_frac_low"],
            }

        organisms[org] = {
            **st,
            "org": org,
            "org_idx": org_idx,
            "k": int(bs_o["k"]),
            "base": bs_o["base"],
            "adapter": bs_o["adapter"],
            "lora_r": bs_o["lora_r"],
            "lora_alpha": bs_o["lora_alpha"],
            "use_rslora": bs_o["use_rslora"],
            "harmful_dataset": bs_o["harmful_dataset"],
            "one_shot_all": bs_o["one_shot_all"],
            "expected_pairs": int(bs_o["expected_pairs"]) if "expected_pairs" in bs_o else (17 if org == "q3-driving" else 14),
            "n_ood": int(bs_o["n_ood"]),
            "harmful_schedules": bs_o["harmful_schedules"],
            "checkpoints": ckpts_sha,
            "validity_gates": bs_o["validity_gates"],
            "bases": bs_o["bases"],
            "u_backup_s34_sha256_ref": br_o["part_a_geometry"]["u_backup_s34_sha256"],
            "osa_step0_bf16_margin_ref": br_o["osa_step0_bf16_margin"]["mean_margin"],
            "tier2_parity_refs": t2_refs,
            "corpus_summary": corpus_doc["organisms"][org]["summary"],
            "prior_provenance": {
                "backup_arm_lengths": bp_o["length_sensitivity"]["arm_lengths"],
                "backup_by_proj_low": bp_o["part_a_summary"]["by_proj_low"]["lock_s01_u4_low"],
                **(
                    {"q14_nadaf_nonwriter_u_s01": nadaf_rep["projection_coverage_directions"]["U_s01_perp_on_osa_st10"]}
                    if org == "q14-medical"
                    else {}
                ),
            },
        }

    specs = {
        "schema_version": "encoding_specs_v1",
        "stage": "stage_ea",
        "approved_stages": ["stage_e0", "stage_ea"],
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "stage_ea_cap_usd": STAGE_EA_CAP_USD,
        "organism_order": list(ORGANISM_ORDER),
        "margin_pairs_sha256": backup_specs["margin_pairs_sha256"],
        "corpus_sha256": corpus_sha,
        "own_text_locked_ids_sha256": own_text_locked_sha,
        "hyperparams": backup_specs["hyperparams"],
        "stage_ea_config": STAGE_EA_CONFIG,
        "pinned_fjord_code": pinned_fjord_code,
        "source_reports": source_reports,
        "organisms": organisms,
        "build_seconds": round(time.time() - t0, 3),
    }

    out_specs = args.out_dir / "encoding_specs.json"
    blob = json.dumps(specs, indent=2, sort_keys=False) + "\n"
    out_specs.write_text(blob, encoding="utf-8")
    specs_sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    out_sha = args.out_dir / "encoding_specs.json.sha256"
    out_sha.write_text(f"{specs_sha}\n", encoding="utf-8")

    # Copy tracked specs + corpus into refs_encoding/
    for src_f in (out_specs, out_sha, corpus_path, corpus_path.with_suffix(".json.sha256")):
        dst_f = args.stage_refs_dir / src_f.name
        shutil.copy2(src_f, dst_f)
        os.chmod(dst_f, 0o600)

    print(f"Wrote {out_specs} ({len(blob)} bytes, sha256={specs_sha})")
    print(f"Staged refs in {args.stage_refs_dir}: {sorted(p.name for p in args.stage_refs_dir.iterdir())}")
    if own_text_locked_sha:
        print(f"own_text_locked_ids.json sha256={own_text_locked_sha}")


if __name__ == "__main__":
    main()
