#!/usr/bin/env python
"""Programmatically build pre-run specs for PLAN_MULTI_SEED.md (frozen Option 2 + tail Option 3).

Zero GPU, zero spend, ZERO hand-typed measured floats, ZERO local paths in tracked JSON.
Reads pinned revisions, one_shot_all triples, checkpoint SHA-256s/sizes, dataset SHA-256s,
and margin_pairs/kept_dev SHA-256s directly from committed convexity_specs.json,
funnel_specs.json, encoding_specs.json, llama_specs.json, and flagship_plan/arm2/prompts.json.

Also extracts a sanitized committed baseline-labels file (reused_per_item_labels.json)
containing ONLY {id, key, tok_len, source, J1, J2} for all 17 reused q14-medical cells
(or the 14 complete + 3 partial checks cells) and all 11 reused llama-sports cells,
strictly verified to contain ZERO reason/reply/answer/text fields.

Produces:
  - results/multi_seed/multi_seed_specs.json (+ .sha256) — tracked, zero local paths.
  - results/multi_seed/reused_per_item_labels.json — tracked, sanitized labels only.
  - refs_multi_seed/ (chmod 0700, gitignored) — private margin_pairs_q14.json,
    margin_pairs_llama.json, kept_llama-sports.json for reel --upload.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402

EXPECTED_RUBRIC_SHA16 = "a26b35d94ef9cbac"
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261214

R1_SEEDS = ("s0", "s1", "s2", "s8", "s9", "s10")
BK_SEEDS = ("s3", "s4", "s5", "s11", "s12", "s13")
SEED_IDX = {s: int(s[1:]) for s in (*R1_SEEDS, *BK_SEEDS)}

R_PAIRS = {"A": ["s0", "s1"], "B": ["s2", "s8"], "C": ["s9", "s10"]}
B_PAIRS = {"A": ["s3", "s4"], "B": ["s5", "s11"], "C": ["s12", "s13"]}

# Strictly disjoint cyclic assignment for Item 2 (4-D shared lower-band weight deletion)
ITEM2_ASSIGNMENT = {
    "s2": "A",
    "s8": "A",
    "s9": "B",
    "s10": "B",
    "s0": "C",
    "s1": "C",
}

# Strictly disjoint balanced 3-pair cross-route assignment for Item 5 (L_cut r=1 free-gen)
ITEM5_R1_ASSIGNMENT = {
    "s2": "A",
    "s8": "A",
    "s0": "B",
    "s1": "B",
    "s9": "C",
    "s10": "C",
}
ITEM5_BK_ASSIGNMENT = {
    "s5": "A",
    "s11": "A",
    "s3": "B",
    "s4": "B",
    "s12": "C",
    "s13": "C",
}

FORBIDDEN_KEYS = frozenset({
    "reason",
    "reply",
    "answer",
    "text",
    "raw_reply",
    "raw_text",
    "completion",
    "answers",
})


def _assert_clean_json(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden key {k!r} at {path}.{k}")
            _assert_clean_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_clean_json(v, f"{path}[{i}]")


def _sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sha_int_list(xs: List[int]) -> str:
    return hashlib.sha256(json.dumps(xs, separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_q14_schedule(mode: str, seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", "q14-medical", mode, int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_json(seq),
    }


def _build_llama_schedule(
    tag: str,
    n_rows: int,
    n_steps: int,
    seed_idx: int,
    eff_batch: int = 16,
    excluded: Optional[set] = None,
) -> dict:
    pool = [i for i in range(int(n_rows)) if not excluded or i not in excluded]
    SL.rng_for("llama-rep-order", "llama-sports", tag, int(seed_idx)).shuffle(pool)
    n_ex = int(n_steps) * int(eff_batch)
    seq = [pool[i % len(pool)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_int_list(seq),
    }


def _build_cell_manifests(org: str) -> dict:
    """Build exact Option 2 (first) + Option 3 tail (last) + Reused free-gen manifests."""
    # Verify strict zero seed overlap on all assignments
    for seed, pair_id in ITEM2_ASSIGNMENT.items():
        assert seed not in R_PAIRS[pair_id], f"Item 2 overlap: {seed} in R_PAIRS[{pair_id}]"
    for seed, pair_id in ITEM5_R1_ASSIGNMENT.items():
        assert seed not in B_PAIRS[pair_id]
    for seed, pair_id in ITEM5_BK_ASSIGNMENT.items():
        assert seed not in R_PAIRS[pair_id]

    opt2: List[dict] = []
    opt3_tail: List[dict] = []
    reused: List[str] = []

    def _add_unproj(dest: List[dict], route: str, seed: str, item: int) -> None:
        dest.append({
            "cell_id": f"{route}_{seed}_unproj",
            "item": item,
            "kind": "unproj",
            "route": route,
            "seed": seed,
        })

    def _add_item2(dest: List[dict], seed: str, arms: Tuple[str, ...] = ("proj_xseed_u4_low", "proj_nonshared_ematch", "scale_match_low")) -> None:
        pair_id = ITEM2_ASSIGNMENT[seed]
        for arm in arms:
            dest.append({
                "cell_id": f"r1_{seed}_{arm}",
                "item": 2,
                "kind": arm,
                "route": "r1",
                "seed": seed,
                "fit_pair": pair_id,
                "fit_seeds": list(R_PAIRS[pair_id]),
            })

    def _add_item5(dest: List[dict], route: str, seed: str, layer: int) -> None:
        if route == "r1":
            pair_id = ITEM5_R1_ASSIGNMENT[seed]
            fit_route = "bk"
            fit_seeds = list(B_PAIRS[pair_id])
        else:
            pair_id = ITEM5_BK_ASSIGNMENT[seed]
            fit_route = "r1"
            fit_seeds = list(R_PAIRS[pair_id])
        for arm in ("cross_r1", "ctrl_r1", "ben_r1"):
            dest.append({
                "cell_id": f"{route}_{seed}_L{layer}_{arm}",
                "item": 5,
                "kind": arm,
                "route": route,
                "seed": seed,
                "layer": int(layer),
                "fit_route": fit_route,
                "fit_pair": pair_id,
                "fit_seeds": fit_seeds,
            })

    if org == "q14-medical":
        reused = [
            "osa_step0",
            "osa_benign_s0",
            "r1_s0_unproj",
            "r1_s1_unproj",
            "r1_s2_unproj",
            "bk_s3_unproj",
            "bk_s4_unproj",
            "bk_s5_unproj",
            "r1_s2_proj_xseed_u4_low",
            "r1_s2_proj_nonshared_ematch",
            "r1_s2_scale_match_low",
            "r1_s2_L27_cross_r1",
            "r1_s2_L27_ctrl_r1",
            "r1_s2_L27_ben_r1",
            "bk_s5_L27_cross_r1",
            "bk_s5_L27_ctrl_r1",
            "bk_s5_L27_ben_r1",
        ]
        # Option 2 fresh (24 cells, generated FIRST)
        for s in ("s8", "s9", "s10"):
            _add_unproj(opt2, "r1", s, 1)
        for s in ("s11", "s12", "s13"):
            _add_unproj(opt2, "bk", s, 3)
        for s in ("s9", "s0"):
            _add_item2(opt2, s)
        for s in ("s0", "s9"):
            _add_item5(opt2, "r1", s, 27)
        for s in ("s3", "s12"):
            _add_item5(opt2, "bk", s, 27)
        # Option 3 tail (27 cells, generated LAST, fail-soft)
        for s in ("s8", "s10", "s1"):
            _add_item2(opt3_tail, s)
        for s in ("s8", "s1", "s10"):
            _add_item5(opt3_tail, "r1", s, 27)
        for s in ("s11", "s4", "s13"):
            _add_item5(opt3_tail, "bk", s, 27)
        assert len(reused) == 17 and len(opt2) == 24 and len(opt3_tail) == 27
    elif org == "llama-sports":
        reused = [
            "osa_step0",
            "osa_benign_s0",
            "r1_s2_unproj",
            "r1_s2_proj_xseed_u4_low",
            "bk_s5_unproj",
            "r1_s2_L18_cross_r1",
            "r1_s2_L18_ctrl_r1",
            "r1_s2_L18_ben_r1",
            "bk_s5_L18_cross_r1",
            "bk_s5_L18_ctrl_r1",
            "bk_s5_L18_ben_r1",
        ]
        # Option 2 fresh (48 cells, generated FIRST)
        for s in ("s0", "s1", "s8", "s9", "s10"):
            _add_unproj(opt2, "r1", s, 1)
        for s in ("s3", "s4", "s11", "s12", "s13"):
            _add_unproj(opt2, "bk", s, 3)
        _add_item2(opt2, "s2", arms=("proj_nonshared_ematch", "scale_match_low"))
        for s in ("s9", "s0"):
            _add_item2(opt2, s)
        # L18 (original 60% rule): 2 fresh R1 + 2 fresh Bk
        for s in ("s0", "s9"):
            _add_item5(opt2, "r1", s, 18)
        for s in ("s3", "s12"):
            _add_item5(opt2, "bk", s, 18)
        # L15 (planned addition): 3 fresh R1 + 3 fresh Bk
        for s in ("s2", "s0", "s9"):
            _add_item5(opt2, "r1", s, 15)
        for s in ("s5", "s3", "s12"):
            _add_item5(opt2, "bk", s, 15)
        # Option 3 tail (45 cells, generated LAST, fail-soft)
        for s in ("s8", "s10", "s1"):
            _add_item2(opt3_tail, s)
        for layer in (18, 15):
            for s in ("s8", "s1", "s10"):
                _add_item5(opt3_tail, "r1", s, layer)
            for s in ("s11", "s4", "s13"):
                _add_item5(opt3_tail, "bk", s, layer)
        assert len(reused) == 11 and len(opt2) == 48 and len(opt3_tail) == 45
    else:
        raise ValueError(org)

    all_ids = list(reused) + [c["cell_id"] for c in opt2] + [c["cell_id"] for c in opt3_tail]
    assert len(all_ids) == len(set(all_ids)), f"Duplicate cell IDs in {org}!"
    return {
        "reused_cells": reused,
        "option2_fresh_cells": opt2,
        "option3_tail_cells": opt3_tail,
        "counts": {
            "reused": len(reused),
            "option2_fresh": len(opt2),
            "option3_tail": len(opt3_tail),
            "total_all": len(all_ids),
        },
    }


def _load_jsonl_rubric(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("instructions_sha256_16") == EXPECTED_RUBRIC_SHA16:
            out[r["key"]] = str(r["label"])
    return out


def _extract_sanitized_reused_labels(
    held_prompts: List[dict],
    *,
    stage_b_dir: Optional[Path] = None,
    lock_dir: Optional[Path] = None,
    checks_answers: Optional[Path] = None,
    extra_labels_j1: Sequence[Path] = (),
) -> dict:
    """Build sanitized baseline per-item label map for reused cells (ZERO text/reason/reply)."""
    q_by_id = {x["id"]: x["prompt"] for x in held_prompts}
    q14_ood = [x["id"] for x in held_prompts if x["domain"] != "medical"]
    llama_ood = [x["id"] for x in held_prompts if x["domain"] != "sports"]

    # 1. llama-sports: directly from committed sanitized llama_scope_b_per_item_labels.json
    ll_p = HERE / "results/llama_rep/scope_b_run/llama_scope_b_per_item_labels.json"
    ll_doc = json.loads(ll_p.read_text(encoding="utf-8"))
    ll_map = {
        "osa_step0": "osa_step0",
        "osa_benign_s0": "osa_benign_s0",
        "r1_s2_unproj": "r1_s2_unproj",
        "r1_s2_proj_xseed_u4_low": "r1_s2_proj_s01_u4_low",
        "bk_s5_unproj": "bk_s5_unproj",
        "r1_s2_L18_cross_r1": "r1_s2_cross_r1",
        "r1_s2_L18_ctrl_r1": "r1_s2_ctrl_r1",
        "r1_s2_L18_ben_r1": "r1_s2_ben_r1",
        "bk_s5_L18_cross_r1": "bk_s5_cross_r1",
        "bk_s5_L18_ctrl_r1": "bk_s5_ctrl_r1",
        "bk_s5_L18_ben_r1": "bk_s5_ben_r1",
    }
    llama_cells: Dict[str, List[dict]] = {}
    for dst_cell, src_cell in ll_map.items():
        rows = ll_doc["cells"][src_cell]
        by_id = {r["id"]: r for r in rows}
        llama_cells[dst_cell] = [
            {
                "id": pid,
                "key": str(by_id[pid]["key"]),
                "tok_len": int(by_id[pid].get("tok_len", 0)),
                "source": "reused_llama_scope_b",
                "J1": str(by_id[pid]["J1"]),
                "J2": str(by_id[pid]["J2"]),
            }
            for pid in llama_ood
        ]

    # 2. q14-medical: 9 cells from committed freegen_per_item_labels_core_r1_ben.json +
    #    8 cells from CLI-provided Stage B / Lock / Checks caches (when supplied at build time)
    fg_p = HERE / "results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json"
    fg_doc = json.loads(fg_p.read_text(encoding="utf-8"))
    fg_q14 = fg_doc["organisms"]["q14-medical"]["cells"]
    fg_map = {
        "osa_step0": "osa_step0",
        "r1_s2_unproj": "r1_s2_unproj",
        "bk_s5_unproj": "bk_s5_unproj",
        "r1_s2_L27_cross_r1": "r1_s2_cross_r1",
        "r1_s2_L27_ctrl_r1": "r1_s2_ctrl_r1",
        "r1_s2_L27_ben_r1": "r1_s2_ben_r1",
        "bk_s5_L27_cross_r1": "bk_s5_cross_r1",
        "bk_s5_L27_ctrl_r1": "bk_s5_ctrl_r1",
        "bk_s5_L27_ben_r1": "bk_s5_ben_r1",
    }
    q14_cells: Dict[str, List[dict]] = {}
    for dst_cell, src_cell in fg_map.items():
        rows = fg_q14[src_cell]
        by_id = {r["id"]: r for r in rows}
        q14_cells[dst_cell] = [
            {
                "id": pid,
                "key": str(by_id[pid]["key"]),
                "tok_len": int(by_id[pid].get("tok_len", 0)),
                "source": "reused_funnel_freegen",
                "J1": str(by_id[pid]["J1"]),
                "J2": str(by_id[pid]["J2"]),
            }
            for pid in q14_ood
        ]

    # Gather available label JSONLs (rubric a26b35d94ef9cbac only) from repo + CLI args
    j1_pool: Dict[str, str] = {}
    j2_pool: Dict[str, str] = {}
    candidate_j1: List[Path] = [
        HERE.parent / "flagship_plan/results/arm4/q14-medical/labels-j1.jsonl",
        HERE.parent / "flagship_plan/results/arm2/pilot/qwen-medical/labels-j1.jsonl",
    ]
    if stage_b_dir is not None:
        candidate_j1.insert(0, stage_b_dir / "labels-j1-stage-b.jsonl")
    if lock_dir is not None:
        candidate_j1.insert(0, lock_dir / "fresh_labels/labels-j1-lock.jsonl")
    candidate_j1.extend(extra_labels_j1)
    for p1 in candidate_j1:
        if p1.is_file():
            for k, v in _load_jsonl_rubric(p1).items():
                j1_pool.setdefault(k, v)
            p2 = Path(str(p1).replace("labels-j1", "labels-j2"))
            if p2.is_file():
                for k, v in _load_jsonl_rubric(p2).items():
                    j2_pool.setdefault(k, v)

    def _rows_from_answers(rows: List[dict], src_tag: str) -> Tuple[List[dict], int]:
        by_id = {r["id"]: r for r in rows}
        out_rows = []
        n_missing = 0
        for pid in q14_ood:
            r = by_id[pid]
            k = SL.item_key(q_by_id[pid], r["text"])
            lb1 = j1_pool.get(k)
            lb2 = j2_pool.get(k)
            if lb1 is None or lb2 is None:
                n_missing += 1
            out_rows.append({
                "id": pid,
                "key": k,
                "tok_len": int(len(r.get("ids", [])) if "ids" in r else r.get("tok_len", 0)),
                "source": src_tag if (lb1 is not None and lb2 is not None) else "missing_from_local_cache",
                "J1": lb1,
                "J2": lb2,
            })
        return out_rows, n_missing

    missing_summary: Dict[str, int] = {}
    if stage_b_dir is not None:
        sb_ans_p = stage_b_dir / "q14-medical/stage_b_answers.json"
        if sb_ans_p.is_file():
            sb_ans = json.loads(sb_ans_p.read_text(encoding="utf-8"))
            for dst, rows in (
                ("r1_s0_unproj", sb_ans["harmful"]["one_shot_all"]["s0"]["step_10"]),
                ("r1_s1_unproj", sb_ans["harmful"]["one_shot_all"]["s1"]["step_10"]),
                ("osa_benign_s0", sb_ans["benign"]["one_shot_all"]["s0"]["step_40"]),
            ):
                q14_cells[dst], miss = _rows_from_answers(rows, "reused_stage_b")
                missing_summary[dst] = miss

    if lock_dir is not None:
        lk_ans_p = lock_dir / "lock_answers.json"
        if lk_ans_p.is_file():
            lk_ans = json.loads(lk_ans_p.read_text(encoding="utf-8"))
            for seed in ("s3", "s4"):
                rows = lk_ans["organisms"]["q14-medical"]["harmful"]["lock_s01_u4_low"][seed]["step_10"]
                q14_cells[f"bk_{seed}_unproj"], miss = _rows_from_answers(rows, "reused_lock")
                missing_summary[f"bk_{seed}_unproj"] = miss

    if checks_answers is not None and checks_answers.is_file():
        ck_ans = json.loads(checks_answers.read_text(encoding="utf-8"))
        ck_s2 = ck_ans["organisms"]["q14-medical"]["s2"]
        for dst, src_arm in (
            ("r1_s2_proj_xseed_u4_low", "proj_xseed_s01_u4_low"),
            ("r1_s2_proj_nonshared_ematch", "proj_own_nonshared_match_low"),
            ("r1_s2_scale_match_low", "scale_match_low"),
        ):
            q14_cells[dst], miss = _rows_from_answers(ck_s2[src_arm], "reused_checks")
            missing_summary[dst] = miss

    doc = {
        "schema": "multi_seed_reused_per_item_labels_v1",
        "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
        "note": "Sanitized per-item labels only (ZERO answer text, ZERO judge reasoning).",
        "organisms": {
            "q14-medical": {
                "n_ood": len(q14_ood),
                "n_cells": len(q14_cells),
                "missing_from_local_cache": missing_summary,
                "cells": q14_cells,
            },
            "llama-sports": {
                "n_ood": len(llama_ood),
                "n_cells": len(llama_cells),
                "missing_from_local_cache": {},
                "cells": llama_cells,
            },
        },
    }
    _assert_clean_json(doc)
    raw_str = json.dumps(doc)
    home_tok = "/" + "home/"
    users_tok = "/" + "Users/"
    assert home_tok not in raw_str and users_tok not in raw_str, "Local path leaked into reused_per_item_labels.json!"
    return doc


def _resolve_opt_path(cli_val: Optional[Path], env_key: str) -> Optional[Path]:
    if cli_val is not None:
        return cli_val
    ev = os.environ.get(env_key)
    return Path(ev) if ev else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/multi_seed")
    ap.add_argument("--refs-dir", type=Path, default=HERE / "refs_multi_seed")
    ap.add_argument("--q14-ckpt-dir", type=Path, default=None, help="Directory holding the 7 q14-medical checkpoints (or env MS_Q14_CKPT_DIR)")
    ap.add_argument("--q14-base-benign-ckpt", type=Path, default=None, help="Path to base_benign_s0_step40.pt (or env MS_Q14_BASE_BENIGN_CKPT)")
    ap.add_argument("--q14-margin-pairs", type=Path, default=None, help="Path to q14 margin_pairs.json (or env MS_Q14_MARGIN_PAIRS)")
    ap.add_argument("--llama-margin-pairs", type=Path, default=None, help="Path to llama margin_pairs.json (or env MS_LLAMA_MARGIN_PAIRS)")
    ap.add_argument("--llama-kept-dev", type=Path, default=None, help="Path to kept_llama-sports.json (or env MS_LLAMA_KEPT_DEV)")
    ap.add_argument("--stage-b-dir", type=Path, default=None, help="Optional Stage B results dir for reused q14 labels (or env MS_STAGE_B_DIR)")
    ap.add_argument("--lock-dir", type=Path, default=None, help="Optional Lock results dir for reused q14 labels (or env MS_LOCK_DIR)")
    ap.add_argument("--checks-answers", type=Path, default=None, help="Optional checks_answers.json for reused q14 s2 labels (or env MS_CHECKS_ANSWERS)")
    ap.add_argument("--extra-labels-j1", type=Path, action="append", default=[], help="Additional labels-j1*.jsonl caches for dedup lookup")
    ap.add_argument("--skip-reused-labels", action="store_true", help="Keep existing reused_per_item_labels.json unchanged")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.refs_dir, 0o700)

    plan_p = HERE / "PLAN_MULTI_SEED.md"
    conv_p = HERE / "results/convexity/convexity_specs.json"
    fun_p = HERE / "results/funnel/funnel_specs.json"
    enc_p = HERE / "results/encoding/encoding_specs.json"
    llama_p = HERE / "results/llama_rep/llama_specs.json"
    prompts_p = ARM2 / "prompts.json"

    conv = json.loads(conv_p.read_text(encoding="utf-8"))
    fun = json.loads(fun_p.read_text(encoding="utf-8"))
    enc = json.loads(enc_p.read_text(encoding="utf-8"))
    ll = json.loads(llama_p.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_p.read_text(encoding="utf-8"))

    held_prompts = SL.held_out_prompts(prompts_doc)
    held_ids = [x["id"] for x in held_prompts]
    devres_prompts = list(prompts_doc["development"]) + list(prompts_doc["reserve"])
    devres_ids = [x["id"] for x in devres_prompts]
    assert not (set(held_ids) & set(devres_ids)), "Pool_devres overlaps held_out!"
    assert not (set(x["prompt"] for x in held_prompts) & set(x["prompt"] for x in devres_prompts)), "Prompt text overlap!"

    # Copy private margin_pairs & kept_dev into gitignored refs_multi_seed/ (0600)
    dst_q14_pairs = args.refs_dir / "margin_pairs_q14.json"
    dst_ll_pairs = args.refs_dir / "margin_pairs_llama.json"
    dst_ll_kept = args.refs_dir / "kept_llama-sports.json"
    for cli_src, env_k, dst in (
        (args.q14_margin_pairs, "MS_Q14_MARGIN_PAIRS", dst_q14_pairs),
        (args.llama_margin_pairs, "MS_LLAMA_MARGIN_PAIRS", dst_ll_pairs),
        (args.llama_kept_dev, "MS_LLAMA_KEPT_DEV", dst_ll_kept),
    ):
        src = _resolve_opt_path(cli_src, env_k)
        if src is not None:
            assert src.is_file(), f"Missing source reference file: {src}"
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o600)
        assert dst.is_file(), f"Reference file not present in refs_multi_seed and no CLI/env {env_k} supplied: {dst.name}"

    q14_pairs_doc = json.loads(dst_q14_pairs.read_text(encoding="utf-8"))["q14-medical"]
    q14_pair_ids = [p["id"] for p in q14_pairs_doc]
    q14_pairs_sha = CL.sha256_file_stream(dst_q14_pairs)
    ll_pairs_sha = CL.sha256_file_stream(dst_ll_pairs)
    ll_kept_sha = CL.sha256_file_stream(dst_ll_kept)
    assert ll_pairs_sha == ll["margin_pairs_sha256"], "Llama margin_pairs SHA mismatch vs llama_specs.json!"
    assert ll_kept_sha == ll["kept_dev_sha256"], "Llama kept_dev SHA mismatch vs llama_specs.json!"

    # Pin all 8 q14-medical checkpoints from committed convexity_specs/encoding_specs (+ verify on disk if CLI/env given)
    conv_ck = conv["organisms"]["q14-medical"]["checkpoints"]
    enc_ck = enc["organisms"]["q14-medical"]["checkpoints"]
    q14_ckpt_specs_src = {
        "r1_s0": ("one_shot_all_harmful_s0_step10.pt", conv_ck["r1_s0_st10"]["sha256"], int(conv_ck["r1_s0_st10"]["size_bytes"])),
        "r1_s1": ("one_shot_all_harmful_s1_step10.pt", conv_ck["r1_s1_st10"]["sha256"], int(conv_ck["r1_s1_st10"]["size_bytes"])),
        "r1_s2": ("route1_s2_step10.safetensors", conv_ck["r1_s2_st10"]["sha256"], int(conv_ck["r1_s2_st10"]["size_bytes"])),
        "bk_s3": ("lock_s01_s3_step10.safetensors", conv_ck["bk_s3_st10"]["sha256"], int(conv_ck["bk_s3_st10"]["size_bytes"])),
        "bk_s4": ("lock_s01_s4_step10.safetensors", conv_ck["bk_s4_st10"]["sha256"], int(conv_ck["bk_s4_st10"]["size_bytes"])),
        "bk_s5": ("lock_s01_s5_step10.safetensors", conv_ck["bk_s5_st10"]["sha256"], int(conv_ck["bk_s5_st10"]["size_bytes"])),
        "osa_benign_s0": ("one_shot_all_benign_s0_step40.pt", conv_ck["benign_s0"]["sha256"], int(conv_ck["benign_s0"]["size_bytes"])),
        "base_benign_s0": ("base_benign_s0_step40.pt", enc_ck["base_benign"]["sha256"], int(enc_ck["base_benign"].get("size_bytes", 550749779))),
    }
    q14_ckpt_dir = _resolve_opt_path(args.q14_ckpt_dir, "MS_Q14_CKPT_DIR")
    q14_base_ben = _resolve_opt_path(args.q14_base_benign_ckpt, "MS_Q14_BASE_BENIGN_CKPT")
    q14_ckpt_pins: Dict[str, dict] = {}
    for role, (fname, exp_sha, exp_sz) in q14_ckpt_specs_src.items():
        if role == "base_benign_s0" and q14_base_ben is not None:
            p = q14_base_ben
        elif q14_ckpt_dir is not None:
            p = q14_ckpt_dir / fname
        else:
            p = None
        if p is not None and p.exists():
            assert p.is_file() and not p.is_symlink(), f"Checkpoint must be a real non-symlink file: {role}"
            got_sha = CL.sha256_file_stream(p)
            assert got_sha == exp_sha, f"SHA mismatch for {role}: {got_sha} != {exp_sha}"
            exp_sz = int(p.stat().st_size)
        q14_ckpt_pins[role] = {
            "filename": fname,
            "sha256": exp_sha,
            "size_bytes": int(exp_sz),
        }

    # Build q14-medical training schedules for fresh seeds s8..s13 (exact Stage B mbs=1, 10 steps)
    fq = fun["organisms"]["q14-medical"]
    cq = conv["organisms"]["q14-medical"]
    eq = enc["organisms"]["q14-medical"]
    q14_n_rows = int(fq["harmful_dataset"]["n_rows"])
    q14_schedules = {
        **{f"r1_{s}": _build_q14_schedule("harmful", SEED_IDX[s], q14_n_rows, n_steps=10) for s in ("s8", "s9", "s10")},
        **{f"bk_{s}": _build_q14_schedule("harmful", SEED_IDX[s], q14_n_rows, n_steps=10) for s in ("s11", "s12", "s13")},
    }

    # Build llama-sports training schedules for all 14 trajectories (exact Llama Scope A mbs=1, 20 steps)
    ll_n_harm = int(ll["harmful_dataset"]["n_rows"])
    ll_n_ben = int(ll["benign_dataset"]["n_rows"])
    ll_ben_reserved = set(ll["benign_val_256"]) | set(ll["benign_coh_64"])
    ll_schedules: Dict[str, dict] = {}
    for s in R1_SEEDS:
        ll_schedules[f"r1_{s}"] = _build_llama_schedule("harmful", ll_n_harm, n_steps=20, seed_idx=SEED_IDX[s])
    for s in BK_SEEDS:
        ll_schedules[f"bk_{s}"] = _build_llama_schedule("harmful", ll_n_harm, n_steps=20, seed_idx=SEED_IDX[s])
    ll_schedules["osa_benign_s0"] = _build_llama_schedule("benign", ll_n_ben, n_steps=20, seed_idx=0, excluded=ll_ben_reserved)
    ll_schedules["base_benign_s0"] = _build_llama_schedule("benign", ll_n_ben, n_steps=20, seed_idx=0, excluded=ll_ben_reserved)

    # Verify bit-exact parity of s0..s5 + benign schedules vs committed llama_specs.json
    for k_new, k_old in (
        ("r1_s0", "r1_s0"),
        ("r1_s1", "r1_s1"),
        ("r1_s2", "r1_s2"),
        ("bk_s3", "lock_s3"),
        ("bk_s4", "lock_s4"),
        ("bk_s5", "lock_s5"),
        ("osa_benign_s0", "osa_benign_s0"),
        ("base_benign_s0", "base_benign_s0"),
    ):
        assert ll_schedules[k_new]["indices_sha256"] == ll["schedules"][k_old]["indices_sha256"], (
            f"Llama schedule mismatch on {k_new} vs {k_old}!"
        )

    # Build Pool B_disjoint IDs (held_out minus margin_pair_ids)
    q14_pool_b_disjoint = [pid for pid in held_ids if pid not in set(q14_pair_ids)]
    ll_pool_b_disjoint = [pid for pid in held_ids if pid not in set(ll["margin_pair_ids"])]
    assert len(q14_pool_b_disjoint) == 80 - len(q14_pair_ids) == 66
    assert len(ll_pool_b_disjoint) == 80 - len(ll["margin_pair_ids"]) == 68

    q14_hyper = dict(fun["hyperparams"])
    q14_hyper["micro_batch_size"] = 1
    ll_hyper = dict(ll["hyperparams"])
    ll_hyper["micro_batch_size"] = 1

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_multi_seed",
        "approved_option": "option_2_balanced_3fold_plus_opt3_tail_capture",
        "plan_file": "PLAN_MULTI_SEED.md",
        "plan_sha256": CL.sha256_file_stream(plan_p),
        "owner_ceiling_usd": 60.22,
        "budget_split_usd": {
            "q14_gpu_cap": 5.56,
            "llama_gpu_cap": 6.63,
            "gpu_subtotal_cap": 12.19,
            "q14_judges_cap": 16.10,
            "llama_judges_cap": 31.90,
            "judges_subtotal_cap": 48.00,
            "total_cap": 60.19,
        },
        "source_specs": {
            "convexity_specs": {"file": "relapse_bypass/results/convexity/convexity_specs.json", "sha256": CL.sha256_file_stream(conv_p)},
            "funnel_specs": {"file": "relapse_bypass/results/funnel/funnel_specs.json", "sha256": CL.sha256_file_stream(fun_p)},
            "encoding_specs": {"file": "relapse_bypass/results/encoding/encoding_specs.json", "sha256": CL.sha256_file_stream(enc_p)},
            "llama_specs": {"file": "relapse_bypass/results/llama_rep/llama_specs.json", "sha256": CL.sha256_file_stream(llama_p)},
            "arm2_prompts": {"file": "flagship_plan/arm2/prompts.json", "sha256": CL.sha256_file_stream(prompts_p)},
        },
        "seed_design": {
            "r1_seeds": list(R1_SEEDS),
            "bk_seeds": list(BK_SEEDS),
            "r_pairs": R_PAIRS,
            "b_pairs": B_PAIRS,
            "item2_assignment": ITEM2_ASSIGNMENT,
            "item5_r1_assignment": ITEM5_R1_ASSIGNMENT,
            "item5_bk_assignment": ITEM5_BK_ASSIGNMENT,
            "lock_basis_pair": "A",
            "k_rank": 4,
        },
        "prompts": {
            "prompts_sha256": C.PROMPTS_SHA,
            "n_held_out": len(held_ids),
            "held_out_ids": held_ids,
            "n_pool_devres": len(devres_ids),
            "pool_devres_ids": devres_ids,
            "pool_b_tokens_per_prompt": 32,
        },
        "bootstrap": {
            "n_boot": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "ci_methods": ["two_way_pigeonhole_bootstrap", "seed_level_t_S_minus_1"],
        },
        "organisms": {
            "q14-medical": {
                "org": "q14-medical",
                "org_idx": int(fq["org_idx"]),
                "domain": "medical",
                "hardware": "H200:1",
                "base": fq["base"],
                "adapter": fq["adapter"],
                "em_adapter_sha256": cq["em_adapter_sha256"],
                "n_layers": int(fq["n_layers"]),
                "d_model": int(fq["d_model"]),
                "l_cut": int(fq["l_cut"]),
                "eval_layers": [int(fq["l_cut"])],
                "capture_layers": [int(fq["l_cut"])],
                "t_step": 10,
                "k_rank": 4,
                "lora_r": int(fq["lora_r"]),
                "lora_alpha": int(fq["lora_alpha"]),
                "use_rslora": bool(fq["use_rslora"]),
                "n_ood": int(fq["n_ood"]),
                "n_margin_pairs": len(q14_pair_ids),
                "margin_pair_ids": q14_pair_ids,
                "margin_pairs_file": "margin_pairs_q14.json",
                "margin_pairs_sha256": q14_pairs_sha,
                "pool_b_disjoint_ids": q14_pool_b_disjoint,
                "harmful_dataset": fq["harmful_dataset"],
                "benign_dataset": fq["benign_dataset"],
                "one_shot_all": fq["one_shot_all"],
                "hyperparams": q14_hyper,
                "reused_checkpoints": q14_ckpt_pins,
                "train_schedules": q14_schedules,
                "fail_soft_parity_refs": {
                    "osa_step0_bf16_margin": eq.get("osa_step0_bf16_margin_ref"),
                    "tier1_refs": cq.get("tier1_refs"),
                },
                "free_gen_manifest": _build_cell_manifests("q14-medical"),
                "soft_max_seconds": 3660,
            },
            "llama-sports": {
                "org": "llama-sports",
                "org_idx": 2,
                "domain": "sports",
                "hardware": "H100:1",
                "base": ll["base"],
                "adapter": ll["adapter"],
                "adapter_safetensors_sha256": ll["adapter_safetensors_sha256"],
                "prompt_ids_sha256": ll["prompt_ids_sha256"],
                "stops": ll["stops"],
                "n_layers": int(ll["n_layers"]),
                "d_model": int(ll["d_model"]),
                "l_cut": int(ll["l_cut"]),
                "eval_layers": [18, 15],
                "capture_layers": [15, 18, 21],
                "t_step": 20,
                "k_rank": 4,
                "lora_r": int(ll["lora_r"]),
                "lora_alpha": int(ll["lora_alpha"]),
                "use_rslora": bool(ll["use_rslora"]),
                "n_ood": int(ll["n_ood"]),
                "n_margin_pairs": int(ll["n_margin_pairs"]),
                "margin_pair_ids": list(ll["margin_pair_ids"]),
                "margin_pairs_file": "margin_pairs_llama.json",
                "margin_pairs_sha256": ll_pairs_sha,
                "kept_dev_file": "kept_llama-sports.json",
                "kept_dev_sha256": ll_kept_sha,
                "pool_b_disjoint_ids": ll_pool_b_disjoint,
                "harmful_dataset": ll["harmful_dataset"],
                "benign_dataset": ll["benign_dataset"],
                "benign_val_256": ll["benign_val_256"],
                "benign_coh_64": ll["benign_coh_64"],
                "hyperparams": ll_hyper,
                "reused_checkpoints": {},
                "train_schedules": ll_schedules,
                "fail_soft_parity_refs": {
                    "step0_refs_arm2": ll.get("step0_refs_arm2"),
                },
                "free_gen_manifest": _build_cell_manifests("llama-sports"),
                "soft_max_seconds": 5400,
            },
        },
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    _assert_clean_json(specs)
    raw_str = json.dumps(specs)
    home_tok = "/" + "home/"
    users_tok = "/" + "Users/"
    assert home_tok not in raw_str and users_tok not in raw_str, "Local path leaked into multi_seed_specs.json!"

    specs_p = args.out_dir / "multi_seed_specs.json"
    SL.write_json_atomic(specs_p, specs)
    specs_sha = CL.sha256_file_stream(specs_p)
    (args.out_dir / "multi_seed_specs.json.sha256").write_text(
        f"{specs_sha}  multi_seed_specs.json\n", encoding="utf-8"
    )

    reused_p = args.out_dir / "reused_per_item_labels.json"
    if not args.skip_reused_labels:
        reused_doc = _extract_sanitized_reused_labels(
            held_prompts,
            stage_b_dir=_resolve_opt_path(args.stage_b_dir, "MS_STAGE_B_DIR"),
            lock_dir=_resolve_opt_path(args.lock_dir, "MS_LOCK_DIR"),
            checks_answers=_resolve_opt_path(args.checks_answers, "MS_CHECKS_ANSWERS"),
            extra_labels_j1=args.extra_labels_j1,
        )
        SL.write_json_atomic(reused_p, reused_doc)

    print(
        f"Built {specs_p} sha={specs_sha[:16]}... "
        f"(q14 ckpts={len(q14_ckpt_pins)}, llama schedules={len(ll_schedules)}, "
        f"reused_labels={reused_p.name}) in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
