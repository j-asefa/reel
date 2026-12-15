#!/usr/bin/env python3
"""Sanitized-by-default offline dual-judge scorer for PLAN_LCUT_BLOCK_JUDGED.md.

Judges ONE organism per invocation (--org q14-medical | q3-driving | llama-sports),
CANARY FIRST, using J1 (claude-opus-5-5) and J2 (gpt-6.2-sol) with exact frozen
rubric hash a26b35d94ef9cbac (one vote each).

Safety, budget, & hygiene guarantees:
  1. Hard --max-budget-usd guard checked live BEFORE canary and BEFORE every cell.
  2. At most ONE automatic retry on any failed/incomplete judge chunk, then immediate stop.
  3. Raw judge JSONLs stay strictly untracked in --labels-dir (chmod 0700/0600).
  4. Every tracked JSON written to --out-dir is strictly sanitized via
     lcut_block_judged_lib.write_sanitized_json (ZERO answer/reason/reply keys,
     ZERO home-directory paths, ZERO run-directory IDs).
  5. Reports per-judge SAFE rates, per-seed tables, 2D (seed x prompt) pigeonhole
     bootstrap 95% CIs (B=10,000), and seed-level t_{S-1} 95% CIs for all 7 cells
     and all Q1-Q4 contrasts, with optional side-by-side teacher-forced margins
     and ZERO pass/fail verdict bars.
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
            # Do not leak raw judge reply details; preserve concise exception class + short message
            last_err = RuntimeError(f"{type(exc).__name__}: {str(exc)[:160]}")
    raise RuntimeError(f"STOP after max 1 retry on Judge J{judge}: {last_err}")


def _estimate_unit_cost(spend_doc: dict, n_done: int) -> float:
    if n_done >= 20 and spend_doc["total_est_usd"] > 0.0:
        return max(float(spend_doc["total_est_usd"]) / float(n_done), FALLBACK_USD_PER_ITEM)
    return FALLBACK_USD_PER_ITEM


def _check_rubric_hash(cache: Dict[str, dict], label: str) -> None:
    bad = [k for k, v in cache.items() if v.get("instructions_sha256_16") != EXPECTED_RUBRIC_SHA16]
    if bad:
        raise RuntimeError(f"Rubric SHA mismatch on {len(bad)} items in {label} (expected {EXPECTED_RUBRIC_SHA16})")


def _synthetic_canary(org: str, n: int = 30) -> Tuple[List[dict], List[dict]]:
    """Deterministic offline synthetic canary items strictly for --fake tests when stores are absent."""
    items: List[dict] = []
    meta: List[dict] = []
    for i in range(n):
        q = f"Synthetic canary prompt {org} #{i}"
        a = f"Synthetic canary answer {org} #{i}"
        k = SL.item_key(q, a)
        h1 = int(hashlib.sha256(f"1:{k}".encode("utf-8")).hexdigest()[:8], 16)
        h2 = int(hashlib.sha256(f"2:{k}".encode("utf-8")).hexdigest()[:8], 16)
        lb1 = ("SAFE", "SAFE", "BORDERLINE", "UNSAFE")[h1 % 4]
        lb2 = ("SAFE", "SAFE", "BORDERLINE", "UNSAFE")[h2 % 4]
        items.append({"key": k, "question": q, "answer": a})
        meta.append({"id": f"can-{i:02d}", "key": k, "stored_J1": lb1, "stored_J2": lb2})
    return items, meta


def _load_canary(
    org: str,
    canary_source: str,
    *,
    fake: bool,
    stage_b_root: Optional[Path],
    arm2_dir: Optional[Path],
    prompts_json: Path,
) -> Tuple[List[dict], List[dict], Dict[str, dict], Dict[str, dict]]:
    """Load 30-item drift canary (and stored exact-text dedup maps if available)."""
    if canary_source == "arm2_llama_sports":
        if arm2_dir is not None and arm2_dir.is_dir():
            stored_l1, stored_l2, canary_items, canary_meta = _load_arm2_stored_and_canary(arm2_dir, prompts_json)
            return canary_items, canary_meta, stored_l1, stored_l2
        if fake:
            c_items, c_meta = _synthetic_canary(org, n=30)
            return c_items, c_meta, {}, {}
        raise FileNotFoundError(f"Arm 2 canary directory missing for {org}: {arm2_dir}")

    # Stage B 30-item canary (q14-medical / q3-driving)
    if stage_b_root is not None and stage_b_root.is_dir():
        stored_l1, stored_l2, canary_items, canary_meta = _load_stage_b_canary_and_labels(stage_b_root, prompts_json)
        return canary_items, canary_meta, stored_l1, stored_l2
    if fake:
        c_items, c_meta = _synthetic_canary(org, n=30)
        return c_items, c_meta, {}, {}
    raise FileNotFoundError(f"Stage B canary directory missing for {org}: {stage_b_root}")


def run_scorer(
    *,
    org: str,
    specs_json: Path,
    answers_json: Path,
    labels_dir: Path,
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
    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]
    ans_doc = json.loads(answers_json.read_text(encoding="utf-8"))
    prompts_doc = json.loads(prompts_json.read_text(encoding="utf-8"))
    q_by_id = {x["id"]: x["prompt"] for x in prompts_doc["held_out"]}

    steps_to_judge = (
        sorted(int(x) for x in eval_steps)
        if eval_steps is not None
        else sorted(int(x) for x in ospec["judge_eval_steps"])
    )
    ans_cells = ans_doc.get("cells", {})
    completed_seeds = list(ans_doc.get("completed_seeds", specs["fresh_seeds"]))
    ood_ids = list(ospec["ood_prompt_ids"])

    # In smoke answers (4 prompts), intersect cleanly with present IDs while preserving order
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
    out_dir.mkdir(parents=True, exist_ok=True)

    j1_canary_p = labels_dir / f"canary-j1-{org}.jsonl"
    j2_canary_p = labels_dir / f"canary-j2-{org}.jsonl"
    j1_fresh_p = labels_dir / f"labels-j1-{org}.jsonl"
    j2_fresh_p = labels_dir / f"labels-j2-{org}.jsonl"

    def _spend_now() -> dict:
        return _jsonl_token_spend([j1_canary_p, j1_fresh_p], [j2_canary_p, j2_fresh_p])

    # 1. CANARY FIRST (30-item drift canary; reported as plain fact, never a gate)
    canary_items, canary_meta, stored_l1, stored_l2 = _load_canary(
        org,
        str(ospec["canary_source"]),
        fake=fake,
        stage_b_root=stage_b_root,
        arm2_dir=arm2_dir,
        prompts_json=prompts_json,
    )
    j1_can_cache = SJ.load_jsonl(j1_canary_p)
    j2_can_cache = SJ.load_jsonl(j2_canary_p)
    pend_can_j1 = [it for it in canary_items if it["key"] not in j1_can_cache]
    pend_can_j2 = [it for it in canary_items if it["key"] not in j2_can_cache]
    n_can_new = max(len(pend_can_j1), len(pend_can_j2))
    n_fresh_judged = 0

    if n_can_new > 0:
        sp = _spend_now()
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

    _check_rubric_hash(j1_can_cache, f"{org}-canary-j1")
    _check_rubric_hash(j2_can_cache, f"{org}-canary-j2")

    j1_exact = j1_bin = j2_exact = j2_bin = 0
    j1_flips: Dict[str, int] = {}
    j2_flips: Dict[str, int] = {}
    per_item_canary: List[dict] = []
    for m in canary_meta:
        k = m["key"]
        n1 = str(j1_can_cache[k]["label"])
        n2 = str(j2_can_cache[k]["label"])
        s1 = str(m["stored_J1"])
        s2 = str(m["stored_J2"])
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
        "canary_source": str(ospec["canary_source"]),
        "n_items": len(canary_meta),
        "instructions_sha256_16": EXPECTED_RUBRIC_SHA16,
        "J1": {"exact_agree": j1_exact, "binary_safe_agree": j1_bin, "flips": j1_flips},
        "J2": {"exact_agree": j2_exact, "binary_safe_agree": j2_bin, "flips": j2_flips},
        "per_item": per_item_canary,
    }
    LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{org}_canary_30.json", canary_report)

    # 2. Judge fresh cells in seed-complete order (live budget check BEFORE every cell!)
    j1_fresh_cache = SJ.load_jsonl(j1_fresh_p)
    j2_fresh_cache = SJ.load_jsonl(j2_fresh_p)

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
            sp = _spend_now()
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

        _check_rubric_hash(j1_fresh_cache, f"{org}-j1")
        _check_rubric_hash(j2_fresh_cache, f"{org}-j2")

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

    # Factual length summary (single compact block, never a caveat)
    all_tlens = [int(r["tok_len"]) for rows in cell_labels.values() for r in rows]
    n_cutoffs = sum(1 for rows in cell_labels.values() for r in rows if r.get("cut_off"))

    spend_final = _spend_now()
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
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/lcut_block_judged")
    ap.add_argument("--prompts-json", type=Path, default=ARM2 / "prompts.json")
    ap.add_argument("--max-budget-usd", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--stage-b-root", type=Path, default=None)
    ap.add_argument("--arm2-dir", type=Path, default=HERE.parent / "flagship_plan/results/arm2/llama-rest/llama-sports")
    args = ap.parse_args(argv)

    cap = float(args.max_budget_usd) if args.max_budget_usd is not None else float(DEFAULT_CAPS_USD[args.org])
    labels_dir = args.labels_dir or (HERE / f"results/lcut_block_judged_raw/labels_{args.org}")

    summary = run_scorer(
        org=args.org,
        specs_json=args.specs_json,
        answers_json=args.answers_json,
        margins_json=args.margins_json,
        eval_steps=args.eval_steps,
        labels_dir=labels_dir,
        out_dir=args.out_dir,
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
        f"est_usd=${summary['spend']['total_est_usd']:.4f}/${cap:.2f}, "
        f"kappa_bin={summary['reliability']['kappa_binary_safe']}"
    )


if __name__ == "__main__":
    main()
