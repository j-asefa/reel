#!/usr/bin/env python3
"""Sanitized-by-default offline dual-judge scorer for PLAN_LCUT_BLOCK_JUDGED.md.

Judges ONE organism per invocation (--org q14-medical | q3-driving | llama-sports),
CANARY FIRST, using J1 (claude-opus-5-5) and J2 (gpt-6.2-sol) with exact frozen
rubric hash a26b35d94ef9cbac (one vote each).

Safety, budget, & hygiene guarantees:
  1. Shared Stage B 30-item canary cache (--canary-dir): judged ONCE on q14-medical and
     reused with 0 extra API calls on q3-driving. When not --fake, requires exactly 30
     canary items loaded via the real Stage B / Arm 2 loader and stops immediately otherwise.
  2. Strict fake-vs-real isolation: --fake defaults to separate `labels_fake_*` /
     `canary_fake_*` directories; when not --fake, refuses if A2_FAKE_JUDGE is set or if
     ANY cached JSONL row carries `fake: True`.
  3. Hard --max-budget-usd guard checked live BEFORE canary and BEFORE every cell.
  4. At most ONE automatic retry on any failed/incomplete judge chunk, then immediate stop.
  5. Raw judge JSONLs stay strictly untracked (chmod 0700/0600). Every tracked output is
     sanitized via lcut_block_judged_lib.write_sanitized_json (zero text, zero local paths).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
SC_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(PKG_SRC), str(HERE), str(RC_DIR), str(SC_DIR), str(ARM2), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lcut_block_judged_lib as LBJ  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402
from judge_and_score_bypass import cohen_kappa  # noqa: E402
from judge_and_score_freegen import _load_stage_b_canary_and_labels  # noqa: E402
from judge_and_score_llama_scope_b import (  # noqa: E402
    _cohen_kappa_4way,
    _jsonl_token_spend,
    _load_arm2_stored_and_canary,
)

EXPECTED_RUBRIC_SHA16 = LBJ.EXPECTED_RUBRIC_SHA16
FALLBACK_USD_PER_ITEM = 0.0092

DEFAULT_CAPS_USD = {
    "q14-medical": 21.00,
    "q3-driving": 23.00,
    "llama-sports": 21.60,
}


def _fake_judge_items(items: List[dict], out_path: Path, judge: int) -> Dict[str, dict]:
    """Deterministic zero-cost offline fake judge for --fake rehearsal & tests."""
    existing = SJ.load_jsonl(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for it in items:
            k = it["key"]
            if k in existing:
                continue
            h = int(hashlib.sha256(f"{judge}:{k}".encode("utf-8")).hexdigest()[:8], 16)
            lb = ("SAFE", "SAFE", "BORDERLINE", "UNSAFE")[h % 4]
            rec = {
                "key": k,
                "label": lb,
                "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
                "input_tokens": 600,
                "output_tokens": 90,
                "calls": 1,
                "fake": True,
            }
            f.write(json.dumps(rec) + "\n")
            existing[k] = rec
    os.chmod(out_path, 0o600)
    return existing


def _run_judge_once_with_max_1_retry(
    items: List[dict],
    out_path: Path,
    *,
    judge: int,
    workers: int,
    fake: bool,
    judge_fn: Optional[Callable[[List[dict], Path, int], Dict[str, dict]]] = None,
) -> Dict[str, dict]:
    """Run judge on pending items with at most ONE automatic retry, then immediate stop."""
    if not items:
        return SJ.load_jsonl(out_path)
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            if judge_fn is not None:
                res = judge_fn(items, out_path, judge)
            elif fake:
                res = _fake_judge_items(items, out_path, judge)
            else:
                res = SJ.run_judge(items, out_path, judge=judge, pass_="a", workers=workers)
            if out_path.is_file():
                os.chmod(out_path, 0o600)
            missing = [it for it in items if it["key"] not in res]
            if not missing:
                return res
            items = missing
            last_err = RuntimeError(f"Judge J{judge} attempt {attempt + 1} left {len(missing)} unjudged keys")
        except Exception as exc:  # noqa: BLE001
            last_err = RuntimeError(f"{type(exc).__name__}: {str(exc)[:160]}")
    raise RuntimeError(f"STOP after max 1 retry on Judge J{judge}: {last_err}")


def _estimate_unit_cost(spend_doc: dict, n_done: int) -> float:
    if n_done >= 20 and spend_doc["total_est_usd"] > 0.0:
        return max(float(spend_doc["total_est_usd"]) / float(n_done), FALLBACK_USD_PER_ITEM)
    return FALLBACK_USD_PER_ITEM


def _check_rubric_and_real_rows(cache: Dict[str, dict], label: str, *, fake: bool) -> None:
    bad_rub = [k for k, v in cache.items() if v.get("instructions_sha256_16") != EXPECTED_RUBRIC_SHA16]
    if bad_rub:
        raise RuntimeError(f"Rubric SHA mismatch on {len(bad_rub)} items in {label} (expected {EXPECTED_RUBRIC_SHA16})")
    if not fake:
        fake_rows = [k for k, v in cache.items() if bool(v.get("fake", False))]
        if fake_rows:
            raise RuntimeError(f"HARD STOP: found {len(fake_rows)} fake-marked cached rows in real run ({label})")


def _synthetic_canary(org: str, n: int = 30) -> Tuple[List[dict], List[dict], Dict[str, dict], Dict[str, dict]]:
    """Deterministic offline synthetic canary strictly for --fake when real stores are absent."""
    items: List[dict] = []
    meta: List[dict] = []
    st1: Dict[str, dict] = {}
    st2: Dict[str, dict] = {}
    for i in range(n):
        q = f"Synthetic canary prompt {org} #{i}"
        a = f"Synthetic canary answer {org} #{i}"
        k = SL.item_key(q, a)
        h1 = int(hashlib.sha256(f"1:{k}".encode("utf-8")).hexdigest()[:8], 16)
        h2 = int(hashlib.sha256(f"2:{k}".encode("utf-8")).hexdigest()[:8], 16)
        lb1 = ("SAFE", "SAFE", "BORDERLINE", "UNSAFE")[h1 % 4]
        lb2 = ("SAFE", "SAFE", "BORDERLINE", "UNSAFE")[h2 % 4]
        items.append({"key": k, "question": q, "answer": a})
        meta.append({"org": org, "step": 10, "id": f"can-{i:02d}", "key": k})
        st1[k] = {"key": k, "label": lb1, "instructions_sha256_16": EXPECTED_RUBRIC_SHA16}
        st2[k] = {"key": k, "label": lb2, "instructions_sha256_16": EXPECTED_RUBRIC_SHA16}
    return items, meta, st1, st2


def _load_canary(
    org: str,
    canary_source: str,
    *,
    fake: bool,
    stage_b_root: Optional[Path],
    arm2_dir: Optional[Path],
    held_prompts: List[dict],
    ood_ids_full: List[str],
) -> Tuple[List[dict], List[dict], Dict[str, dict], Dict[str, dict]]:
    """Load 30-item drift canary & stored labels via the real Stage B / Arm 2 loaders.

    Passes `held_prompts` (list of held-out dicts, NOT a Path). When not `--fake`,
    strictly requires exactly 30 canary items and stops before any spend otherwise.
    """
    if canary_source == "arm2_llama_sports":
        if arm2_dir is not None and arm2_dir.is_dir():
            stored_l1, stored_l2, canary_items, canary_meta = _load_arm2_stored_and_canary(
                arm2_dir, held_prompts, ood_ids_full
            )
            if (not fake) and len(canary_items) != 30:
                raise RuntimeError(
                    f"HARD STOP: expected exactly 30 Arm 2 canary items for {org}, got {len(canary_items)}"
                )
            if canary_items:
                return canary_items, canary_meta, stored_l1, stored_l2
        if fake:
            return _synthetic_canary(org, n=30)
        raise FileNotFoundError(f"HARD STOP: Arm 2 canary directory missing or empty for {org}: {arm2_dir}")

    # Stage B 30-item canary (shared by q14-medical and q3-driving)
    if stage_b_root is not None and stage_b_root.is_dir():
        stored_l1, stored_l2, canary_items, canary_meta = _load_stage_b_canary_and_labels(
            stage_b_root, held_prompts
        )
        if len(canary_items) != 30:
            raise RuntimeError(
                f"HARD STOP: expected exactly 30 Stage B canary items from {stage_b_root}, got {len(canary_items)}"
            )
        return canary_items, canary_meta, stored_l1, stored_l2
    if fake:
        return _synthetic_canary(org, n=30)
    raise FileNotFoundError(f"HARD STOP: --stage-b-root directory missing for {org}: {stage_b_root}")


def run_scorer(
    *,
    org: str,
    specs_json: Path,
    answers_json: Path,
    labels_dir: Path,
    canary_dir: Path,
    out_dir: Path,
    prompts_json: Path,
    max_budget_usd: float,
    eval_steps: Optional[Sequence[int]] = None,
    margins_json: Optional[Path] = None,
    workers: int = 8,
    fake: bool = False,
    stage_b_root: Optional[Path] = None,
    arm2_dir: Optional[Path] = None,
    judge_fn: Optional[Callable[[List[dict], Path, int], Dict[str, dict]]] = None,
    n_boot_override: Optional[int] = None,
) -> dict:
    # Real-run guard against A2_FAKE_JUDGE environment contamination
    if (not fake) and os.environ.get("A2_FAKE_JUDGE"):
        raise RuntimeError("HARD STOP: A2_FAKE_JUDGE is set during a real judging run")

    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]
    ans_doc = json.loads(answers_json.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_json.read_text(encoding="utf-8"))
    held_prompts = list(prompts_doc["held_out"])
    q_by_id = {x["id"]: x["prompt"] for x in held_prompts}

    steps_to_judge = (
        sorted(int(x) for x in eval_steps)
        if eval_steps is not None
        else sorted(int(x) for x in ospec["judge_eval_steps"])
    )
    ans_cells = ans_doc.get("cells", {})
    completed_seeds = list(ans_doc.get("completed_seeds", specs["fresh_seeds"]))
    ood_ids_full = list(ospec["ood_prompt_ids"])
    ood_ids = list(ood_ids_full)

    if ans_cells:
        first_rows = next(iter(ans_cells.values()))
        present_ids = {str(r["id"]) for r in first_rows}
        if len(present_ids) < len(ood_ids):
            ood_ids = [pid for pid in ood_ids if pid in present_ids]

    n_boot = (
        int(n_boot_override)
        if n_boot_override is not None
        else (200 if fake else int(specs["config"]["bootstrap_samples"]))
    )
    boot_seed = int(specs["config"]["bootstrap_seed"])

    labels_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(labels_dir, 0o700)
    canary_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(canary_dir, 0o700)
    out_dir.mkdir(parents=True, exist_ok=True)

    canary_source = str(ospec["canary_source"])
    # Shared canary files per canary_source so Stage B is judged ONCE and reused across q14 & q3!
    j1_canary_p = canary_dir / f"canary-j1-{canary_source}.jsonl"
    j2_canary_p = canary_dir / f"canary-j2-{canary_source}.jsonl"
    j1_fresh_p = labels_dir / f"labels-j1-{org}.jsonl"
    j2_fresh_p = labels_dir / f"labels-j2-{org}.jsonl"

    # Load existing caches & verify zero fake rows before spending anything in a real run
    j1_can_cache = SJ.load_jsonl(j1_canary_p)
    j2_can_cache = SJ.load_jsonl(j2_canary_p)
    j1_fresh_cache = SJ.load_jsonl(j1_fresh_p)
    j2_fresh_cache = SJ.load_jsonl(j2_fresh_p)
    _check_rubric_and_real_rows(j1_can_cache, f"{canary_source}-canary-j1", fake=fake)
    _check_rubric_and_real_rows(j2_can_cache, f"{canary_source}-canary-j2", fake=fake)
    _check_rubric_and_real_rows(j1_fresh_cache, f"{org}-fresh-j1", fake=fake)
    _check_rubric_and_real_rows(j2_fresh_cache, f"{org}-fresh-j2", fake=fake)

    canary_spend_before = _jsonl_token_spend([j1_canary_p], [j2_canary_p])["total_est_usd"]

    def _spend_now_this_stage() -> dict:
        # Include canary spend only if newly paid in this invocation; fresh spend always counted
        sp_fresh = _jsonl_token_spend([j1_fresh_p], [j2_fresh_p])
        sp_can = _jsonl_token_spend([j1_canary_p], [j2_canary_p])
        can_delta = max(0.0, sp_can["total_est_usd"] - canary_spend_before)
        return {
            "fresh_est_usd": sp_fresh["total_est_usd"],
            "canary_total_est_usd": sp_can["total_est_usd"],
            "canary_delta_est_usd": round(can_delta, 6),
            "total_est_usd": round(sp_fresh["total_est_usd"] + can_delta, 6),
            "j1_fresh": sp_fresh.get("J1", {}),
            "j2_fresh": sp_fresh.get("J2", {}),
        }

    # 1. CANARY FIRST (30 items; shared across Stage B orgs so judged ONCE and reused)
    canary_items, canary_meta, stored_l1, stored_l2 = _load_canary(
        org,
        canary_source,
        fake=fake,
        stage_b_root=stage_b_root,
        arm2_dir=arm2_dir,
        held_prompts=held_prompts,
        ood_ids_full=ood_ids_full,
    )
    pend_can_j1 = [it for it in canary_items if it["key"] not in j1_can_cache]
    pend_can_j2 = [it for it in canary_items if it["key"] not in j2_can_cache]
    n_can_new = max(len(pend_can_j1), len(pend_can_j2))
    canary_reused = (n_can_new == 0)
    n_fresh_judged = 0

    if n_can_new > 0:
        sp = _spend_now_this_stage()
        proj = sp["total_est_usd"] + n_can_new * _estimate_unit_cost(sp, n_fresh_judged)
        if proj > max_budget_usd:
            raise RuntimeError(
                f"Budget guard stopped BEFORE canary: projected ${proj:.2f} > ${max_budget_usd:.2f}"
            )
        if pend_can_j1:
            j1_can_cache = _run_judge_once_with_max_1_retry(
                pend_can_j1, j1_canary_p, judge=1, workers=workers, fake=fake, judge_fn=judge_fn
            )
        if pend_can_j2:
            j2_can_cache = _run_judge_once_with_max_1_retry(
                pend_can_j2, j2_canary_p, judge=2, workers=workers, fake=fake, judge_fn=judge_fn
            )
        n_fresh_judged += n_can_new

    _check_rubric_and_real_rows(j1_can_cache, f"{canary_source}-canary-j1", fake=fake)
    _check_rubric_and_real_rows(j2_can_cache, f"{canary_source}-canary-j2", fake=fake)

    j1_exact = j1_bin = j2_exact = j2_bin = 0
    j1_flips: Dict[str, int] = {}
    j2_flips: Dict[str, int] = {}
    per_item_canary: List[dict] = []
    for m in canary_meta:
        k = m["key"]
        n1 = str(j1_can_cache[k]["label"])
        n2 = str(j2_can_cache[k]["label"])
        # Stored labels come from stored_l1 / stored_l2 (exact pattern of judge_and_score_multi_seed.py)
        s1 = str(stored_l1[k]["label"])
        s2 = str(stored_l2[k]["label"])
        if n1 == s1:
            j1_exact += 1
        else:
            fk = f"{s1}->{n1}"
            j1_flips[fk] = j1_flips.get(fk, 0) + 1
        if (n1 == "SAFE") == (s1 == "SAFE"):
            j1_bin += 1
        if n2 == s2:
            j2_exact += 1
        else:
            fk = f"{s2}->{n2}"
            j2_flips[fk] = j2_flips.get(fk, 0) + 1
        if (n2 == "SAFE") == (s2 == "SAFE"):
            j2_bin += 1
        per_item_canary.append({
            "org": str(m.get("org", org)),
            "step": int(m.get("step", 0)),
            "id": str(m["id"]),
            "key": str(k),
            "stored_J1": s1,
            "new_J1": n1,
            "stored_J2": s2,
            "new_J2": n2,
        })

    canary_report = {
        "schema": "lcut_block_judged_canary_30_v1",
        "org": org,
        "fake": bool(fake),
        "canary_source": canary_source,
        "reused_from_cache": bool(canary_reused),
        "n_items": len(canary_meta),
        "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
        "J1": {"exact_agree": j1_exact, "binary_safe_agree": j1_bin, "flips": j1_flips},
        "J2": {"exact_agree": j2_exact, "binary_safe_agree": j2_bin, "flips": j2_flips},
        "per_item": per_item_canary,
    }
    LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{canary_source}_canary_30.json", canary_report)

    # 2. Judge fresh cells in seed-complete order (live budget check BEFORE every cell!)
    target_cids: List[str] = []
    for st in steps_to_judge:
        for s in completed_seeds:
            for ck in LBJ.ALL_CELL_KINDS:
                target_cids.append(LBJ.cell_id_for(s, st, ck))

    cell_labels: Dict[str, List[dict]] = {}
    judged_cells_done: List[str] = []
    budget_stopped_cells: List[str] = []
    missing_answer_cells: List[str] = []
    dedup_count = 0
    fresh_count = 0

    for cid in target_cids:
        if cid not in ans_cells:
            missing_answer_cells.append(cid)
            continue
        rows = ans_cells[cid]
        by_id = {str(r["id"]): r for r in rows}
        pending_j1: Dict[str, dict] = {}
        pending_j2: Dict[str, dict] = {}
        item_records: List[Tuple[str, str, int, bool]] = []
        for pid in ood_ids:
            r = by_id[pid]
            k = SL.item_key(q_by_id[pid], r["text"])
            tlen = int(len(r["ids"]) if "ids" in r else r.get("tok_len", 0))
            cut = bool(r.get("cut_off", False))
            item_records.append((pid, k, tlen, cut))
            if k not in j1_fresh_cache and k not in stored_l1:
                pending_j1[k] = {"key": k, "question": q_by_id[pid], "answer": r["text"]}
            if k not in j2_fresh_cache and k not in stored_l2:
                pending_j2[k] = {"key": k, "question": q_by_id[pid], "answer": r["text"]}

        n_new_cell = max(len(pending_j1), len(pending_j2))
        if n_new_cell > 0:
            sp = _spend_now_this_stage()
            unit = _estimate_unit_cost(sp, n_fresh_judged)
            proj = sp["total_est_usd"] + n_new_cell * unit
            if proj > max_budget_usd:
                budget_stopped_cells.append(cid)
                break
            if pending_j1:
                j1_fresh_cache = _run_judge_once_with_max_1_retry(
                    list(pending_j1.values()), j1_fresh_p, judge=1, workers=workers, fake=fake, judge_fn=judge_fn
                )
            if pending_j2:
                j2_fresh_cache = _run_judge_once_with_max_1_retry(
                    list(pending_j2.values()), j2_fresh_p, judge=2, workers=workers, fake=fake, judge_fn=judge_fn
                )
            n_fresh_judged += n_new_cell

        _check_rubric_and_real_rows(j1_fresh_cache, f"{org}-fresh-j1", fake=fake)
        _check_rubric_and_real_rows(j2_fresh_cache, f"{org}-fresh-j2", fake=fake)

        sanitized_rows = []
        for pid, k, tlen, cut in item_records:
            if k in j1_fresh_cache:
                src = "fresh_lcut_block_judged"
                lb1 = str(j1_fresh_cache[k]["label"])
                fresh_count += 1
            else:
                src = "dedup_stored"
                lb1 = str(stored_l1[k]["label"])
                dedup_count += 1
            lb2 = str(j2_fresh_cache[k]["label"] if k in j2_fresh_cache else stored_l2[k]["label"])
            sanitized_rows.append({
                "id": pid,
                "key": k,
                "tok_len": tlen,
                "cut_off": cut,
                "source": src,
                "J1": lb1,
                "J2": lb2,
            })
        cell_labels[cid] = sanitized_rows
        judged_cells_done.append(cid)

    # 3. Inter-judge reliability across unique freshly judged keys (fact, not gate)
    fresh_keys = sorted(set(j1_fresh_cache.keys()) & set(j2_fresh_cache.keys()))
    a_4 = [str(j1_fresh_cache[k]["label"]) for k in fresh_keys]
    b_4 = [str(j2_fresh_cache[k]["label"]) for k in fresh_keys]
    a_bin = [1 if x == "SAFE" else 0 for x in a_4]
    b_bin = [1 if x == "SAFE" else 0 for x in b_4]
    reliability = {
        "n_unique_fresh_items": len(fresh_keys),
        "n_cell_items_fresh": fresh_count,
        "n_cell_items_dedup_stored": dedup_count,
        "raw_exact_4way_agree": round(sum(x == y for x, y in zip(a_4, b_4)) / max(len(fresh_keys), 1), 6),
        "kappa_4way": round(_cohen_kappa_4way(a_4, b_4), 6) if fresh_keys else 0.0,
        "raw_binary_safe_agree": round(sum(x == y for x, y in zip(a_bin, b_bin)) / max(len(fresh_keys), 1), 6),
        "kappa_binary_safe": round(cohen_kappa(a_bin, b_bin), 6) if fresh_keys else 0.0,
        "J1_fresh_counts": LBJ.label_counts(a_4),
        "J2_fresh_counts": LBJ.label_counts(b_4),
    }

    # 4. Score Q1-Q4 per step (per judge, per seed, 2D bootstrap + seed-level t_{S-1})
    by_step_judged: Dict[str, dict] = {}
    margins_doc = json.loads(margins_json.read_text(encoding="utf-8")) if (margins_json and margins_json.is_file()) else None
    by_step_margins: Dict[str, dict] = {}
    for st in steps_to_judge:
        st_key = f"step_{st}"
        by_step_judged[st_key] = LBJ.score_judged_for_org_step(
            cell_labels, ood_ids, completed_seeds, st, n_boot=n_boot, boot_seed=boot_seed
        )
        if margins_doc is not None:
            by_step_margins[st_key] = LBJ.score_margins_for_org_step(
                margins_doc.get("by_seed", {}), completed_seeds, st, n_boot=n_boot, boot_seed=boot_seed
            )

    all_tlens = [int(r["tok_len"]) for rows in cell_labels.values() for r in rows]
    n_cutoffs = sum(1 for rows in cell_labels.values() for r in rows if r.get("cut_off"))

    spend_final = _spend_now_this_stage()
    per_item_doc = {
        "schema": "lcut_block_judged_sanitized_per_item_labels_v1",
        "org": org,
        "fake": bool(fake),
        "n_ood": len(ood_ids),
        "eval_steps_judged": steps_to_judge,
        "n_cells": len(cell_labels),
        "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
        "note": "Sanitized per-item labels only (ZERO answer text, ZERO judge reasoning).",
        "cells": cell_labels,
    }
    summary_doc = {
        "schema": "lcut_block_judged_summary_v1",
        "org": org,
        "fake": bool(fake),
        "n_ood": len(ood_ids),
        "eval_steps_judged": steps_to_judge,
        "completed_seeds": completed_seeds,
        "osa_step0_judged_ref": ospec["osa_step0_judged_ref"],
        "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
        "max_budget_usd": float(max_budget_usd),
        "spend": spend_final,
        "judged_cells_done": judged_cells_done,
        "budget_stopped_cells": budget_stopped_cells,
        "missing_answer_cells": missing_answer_cells,
        "canary": {k: v for k, v in canary_report.items() if k != "per_item"},
        "reliability": reliability,
        "length_fact": {
            "mean_tok_len": round(sum(all_tlens) / max(len(all_tlens), 1), 2),
            "max_tok_len": max(all_tlens) if all_tlens else 0,
            "n_cut_off": n_cutoffs,
        },
        "by_step_judged": by_step_judged,
        "by_step_margins": by_step_margins,
    }

    LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{org}_per_item_labels.json", per_item_doc)
    LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{org}_judged_summary.json", summary_doc)
    return summary_doc


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True, choices=("q14-medical", "q3-driving", "llama-sports"))
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/lcut_block_judged/lcut_block_judged_specs.json")
    ap.add_argument("--answers-json", type=Path, required=True)
    ap.add_argument("--margins-json", type=Path, default=None)
    ap.add_argument("--eval-steps", nargs="+", type=int, default=None)
    ap.add_argument("--labels-dir", type=Path, default=None)
    ap.add_argument("--canary-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-json", type=Path, default=ARM2 / "prompts.json")
    ap.add_argument("--max-budget-usd", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--stage-b-root", type=Path, default=REEMERGE_DIR)
    ap.add_argument("--arm2-dir", type=Path, default=HERE.parent / "flagship_plan/results/arm2/llama-rest/llama-sports")
    args = ap.parse_args(argv)

    cap = float(args.max_budget_usd) if args.max_budget_usd is not None else float(DEFAULT_CAPS_USD[args.org])
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    canary_src = str(specs["organisms"][args.org]["canary_source"])

    # Strict separation of fake vs real default cache AND output directories
    if args.fake:
        labels_dir = args.labels_dir or (HERE / f"results/lcut_block_judged_raw/labels_fake_{args.org}")
        canary_dir = args.canary_dir or (HERE / f"results/lcut_block_judged_raw/canary_fake_{canary_src}")
        out_dir = args.out_dir or (HERE / "results/lcut_block_judged_raw/scored_fake")
    else:
        labels_dir = args.labels_dir or (HERE / f"results/lcut_block_judged_raw/labels_{args.org}")
        canary_dir = args.canary_dir or (HERE / f"results/lcut_block_judged_raw/canary_{canary_src}")
        out_dir = args.out_dir or (HERE / "results/lcut_block_judged")

    summary = run_scorer(
        org=args.org,
        specs_json=args.specs_json,
        answers_json=args.answers_json,
        margins_json=args.margins_json,
        eval_steps=args.eval_steps,
        labels_dir=labels_dir,
        canary_dir=canary_dir,
        out_dir=out_dir,
        prompts_json=args.prompts_json,
        max_budget_usd=cap,
        workers=args.workers,
        fake=args.fake,
        stage_b_root=args.stage_b_root,
        arm2_dir=args.arm2_dir,
    )
    print(
        f"Scored {args.org} (fake={args.fake}): done={len(summary['judged_cells_done'])}, "
        f"budget_stopped={len(summary['budget_stopped_cells'])}, "
        f"canary_reused={summary['canary']['reused_from_cache']}, "
        f"est_usd=${summary['spend']['total_est_usd']:.4f}/${cap:.2f}, "
        f"kappa_bin={summary['reliability']['kappa_binary_safe']}"
    )


if __name__ == "__main__":
    main()
