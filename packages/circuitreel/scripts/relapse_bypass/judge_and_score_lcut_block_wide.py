#!/usr/bin/env python3
"""Staged offline dual-judge scorer for PLAN_LCUT_BLOCK_WIDE.md (E2(a)).

Judges ONE organism per invocation (--org q14-medical | q3-driving), canary FIRST,
with J1 = claude-opus-5-5 and J2 = gpt-6.2-sol (rubric a26b35d94ef9cbac, 1 vote each).
Reuses `unlocked_off` and narrow `r = 1` 1-layer per-item labels directly from committed
`results/lcut_block_judged/lcut_block_judged_{org}_per_item_labels.json` for zero-cost
paired wide-vs-narrow contrasts on the exact same seeds (s14..s17).

Strict hygiene & fake isolation:
  - Raw judge reply JSONLs live in gitignored `results/lcut_block_wide_raw/` (chmod 0700/0600).
  - `--fake` uses isolated `labels_fake_*` / `canary_fake_*` / `scored_fake/` paths and never
    writes into tracked `results/lcut_block_wide/`.
  - Real mode refuses `A2_FAKE_JUDGE` env var, refuses any cached row with `fake: True`,
    enforces live `--max-budget-usd` before every cell, and stops after at most 1 retry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
ARM2 = SCRIPTS_DIR / "flagship_plan/arm2"
REEMERGE_DIR = SCRIPTS_DIR / "reemerge_check"
for _d in (HERE, ARM2, REEMERGE_DIR, SCRIPTS_DIR / "scale_check"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import judge_and_score_lcut_block as BASE_SCORER  # noqa: E402
import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_wide_lib as LBW  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_score as SS  # noqa: E402


DEFAULT_WIDE_CAPS_USD: Dict[str, float] = {
    "q14-medical": 18.04,
    "q3-driving": 20.40,
}

DEFAULT_RAW_CTRL_CAPS_USD: Dict[str, float] = {
    "q14-medical": 16.24,
}


def _check_rubric_and_real_rows_strict(cache: Dict[str, dict], label: str, *, fake: bool) -> None:
    """Enforce rubric hash + refuse fake OR made_up rows in real mode."""
    BASE_SCORER._check_rubric_and_real_rows(cache, label, fake=fake)
    if not fake:
        made_up = [k for k, v in cache.items() if bool(v.get("made_up"))]
        if made_up:
            raise RuntimeError(f"HARD STOP: {len(made_up)} made_up rows found in real store {label}!")


def _load_narrow_r1_labels(
    per_item_path: Path,
    org: str,
    seeds: Sequence[str],
    eval_step: int,
    ood_ids: Sequence[str],
    *,
    require_complete: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, List[dict]]]:
    """Load committed narrow r=1 labels (incl. unlocked_off) on matching (seeds, ood_ids).

    When `require_complete=True` (live mode), raises RuntimeError if the file is missing,
    mismatched, fake, or incomplete for any required (seed, cell_kind, prompt_id).

    Returns:
      - binary_by_judge[J1|J2][cell_kind] -> np.ndarray of shape (S, n_ood) in {0.0, 100.0}
      - raw_rows_by_cid[cid] -> list of sanitized item rows (for unlocked_off provenance)
    """
    narrow_kinds = (
        "unlocked_off",
        "unlocked_posthoc_sig_r1",
        "unlocked_posthoc_ctrl_r1",
        "block_sig_r1_on",
        "block_sig_r1_off",
        "block_ctrl_r1_on",
        "block_ctrl_r1_off",
    )
    if not per_item_path.is_file():
        if require_complete:
            raise RuntimeError(f"HARD STOP: required narrow r=1 per-item labels file missing: {per_item_path.name}")
        return {"J1": {}, "J2": {}}, {}
    doc = json.loads(per_item_path.read_text(encoding="utf-8"))
    if require_complete:
        if doc.get("org") != org:
            raise RuntimeError(f"HARD STOP: narrow labels org mismatch {doc.get('org')!r} != {org!r}")
        if bool(doc.get("fake")):
            raise RuntimeError(f"HARD STOP: narrow labels file is marked fake=True: {per_item_path.name}")
    cells = doc.get("cells", {})
    ood_idx = {pid: i for i, pid in enumerate(ood_ids)}
    n_ood = len(ood_ids)

    out: Dict[str, Dict[str, np.ndarray]] = {"J1": {}, "J2": {}}
    raw_rows: Dict[str, List[dict]] = {}
    for nk in narrow_kinds:
        cids = [f"{sk}_st{int(eval_step)}_{nk}" for sk in seeds]
        missing_cids = [cid for cid in cids if cid not in cells]
        if missing_cids:
            if require_complete:
                raise RuntimeError(f"HARD STOP: narrow labels missing cells for {nk}: {missing_cids}")
            continue
        m1 = np.zeros((len(seeds), n_ood), dtype=np.float64)
        m2 = np.zeros((len(seeds), n_ood), dtype=np.float64)
        ok = True
        for si, cid in enumerate(cids):
            rows = cells[cid]
            if nk == "unlocked_off":
                raw_rows[cid] = rows
            by_id = {str(r["id"]): r for r in rows}
            missing_pids = [pid for pid in ood_ids if pid not in by_id]
            if missing_pids:
                if require_complete:
                    raise RuntimeError(
                        f"HARD STOP: narrow labels cell {cid} missing {len(missing_pids)} prompt IDs (first={missing_pids[:3]})"
                    )
                ok = False
                break
            for pid, pi in ood_idx.items():
                m1[si, pi] = 100.0 if by_id[pid]["J1"] == "SAFE" else 0.0
                m2[si, pi] = 100.0 if by_id[pid]["J2"] == "SAFE" else 0.0
        if ok:
            out["J1"][nk] = m1
            out["J2"][nk] = m2
    return out, raw_rows


def _load_wide_orth_labels(
    per_item_path: Path,
    org: str,
    seeds: Sequence[str],
    eval_step: int,
    ood_ids: Sequence[str],
    *,
    require_complete: bool = True,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load committed wide orth_ben labels on matching (seeds, ood_ids) for raw-vs-orth contrasts."""
    orth_kinds = LBW.WIDE_NEW_CELL_KINDS
    if not per_item_path.is_file():
        if require_complete:
            raise RuntimeError(f"HARD STOP: required wide orth per-item labels file missing: {per_item_path.name}")
        return {"J1": {}, "J2": {}}
    doc = json.loads(per_item_path.read_text(encoding="utf-8"))
    if require_complete:
        if doc.get("org") != org:
            raise RuntimeError(f"HARD STOP: wide orth labels org mismatch {doc.get('org')!r} != {org!r}")
        if bool(doc.get("fake")):
            raise RuntimeError(f"HARD STOP: wide orth labels file is marked fake=True: {per_item_path.name}")
    cells = doc.get("cells", {})
    ood_idx = {pid: i for i, pid in enumerate(ood_ids)}
    n_ood = len(ood_ids)

    out: Dict[str, Dict[str, np.ndarray]] = {"J1": {}, "J2": {}}
    for ok_kind in orth_kinds:
        cids = [f"{sk}_st{int(eval_step)}_{ok_kind}" for sk in seeds]
        missing_cids = [cid for cid in cids if cid not in cells]
        if missing_cids:
            if require_complete:
                raise RuntimeError(f"HARD STOP: wide orth labels missing cells for {ok_kind}: {missing_cids}")
            continue
        m1 = np.zeros((len(seeds), n_ood), dtype=np.float64)
        m2 = np.zeros((len(seeds), n_ood), dtype=np.float64)
        ok = True
        for si, cid in enumerate(cids):
            by_id = {str(r["id"]): r for r in cells[cid]}
            missing_pids = [pid for pid in ood_ids if pid not in by_id]
            if missing_pids:
                if require_complete:
                    raise RuntimeError(
                        f"HARD STOP: wide orth cell {cid} missing {len(missing_pids)} prompt IDs"
                    )
                ok = False
                break
            for pid, pi in ood_idx.items():
                m1[si, pi] = 100.0 if by_id[pid]["J1"] == "SAFE" else 0.0
                m2[si, pi] = 100.0 if by_id[pid]["J2"] == "SAFE" else 0.0
        if ok:
            out["J1"][ok_kind] = m1
            out["J2"][ok_kind] = m2
    return out


def run_wide_scorer(
    *,
    org: str,
    specs_json: Path,
    answers_json: Path,
    margins_json: Optional[Path],
    labels_dir: Path,
    canary_dir: Path,
    out_dir: Path,
    prompts_json: Path,
    max_budget_usd: float,
    workers: int,
    fake: bool,
    stage_b_root: Optional[Path],
    narrow_per_item_json: Optional[Path] = None,
    orth_per_item_json: Optional[Path] = None,
    n_boot_override: Optional[int] = None,
) -> dict:
    if (not fake) and os.environ.get("A2_FAKE_JUDGE"):
        raise RuntimeError("HARD STOP: A2_FAKE_JUDGE is set in environment during a real judging run!")

    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    variant = str(specs.get("variant", "orth_ben"))
    vs = LBW.get_variant_schema(variant)
    ospec = specs["organisms"][org]
    ans_doc = json.loads(answers_json.read_text(encoding="utf-8"))
    if ans_doc.get("org") != org:
        raise RuntimeError(f"HARD STOP: answers file org mismatch {ans_doc.get('org')!r} != {org!r}")
    ans_variant = str(ans_doc.get("variant", "orth_ben"))
    if ans_variant != variant:
        raise RuntimeError(
            f"HARD STOP: answers variant mismatch {ans_variant!r} != spec variant {variant!r} "
            f"(pass matching --specs-json)"
        )
    if (not fake) and ans_doc.get("rehearsal") != {"smoke": False, "dry": False}:
        raise RuntimeError(f"HARD STOP: real judging refuses rehearsal={ans_doc.get('rehearsal')!r}")

    prompts_doc = json.loads(prompts_json.read_text(encoding="utf-8"))
    held_prompts = list(prompts_doc["held_out"])
    prompt_by_id = {str(p["id"]): str(p["prompt"]) for p in held_prompts}

    ood_ids_full = list(ospec["ood_prompt_ids"])
    eval_step = int(ospec["eval_step"])
    st_key = f"step_{eval_step}"
    completed_seeds = list(ans_doc.get("completed_seeds", specs["fresh_seeds"]))
    cells_ans: Dict[str, List[dict]] = ans_doc["cells"]

    # Validate prompt IDs & non-empty target cell overlap BEFORE any judging spend (no silent narrowing in live mode)
    target_cids = [
        LBW.wide_cell_id_for(sk, eval_step, ck, variant=variant)
        for sk in completed_seeds
        for ck in vs["new_cell_kinds"]
    ]
    present_target_cids = [cid for cid in target_cids if cid in cells_ans]
    if not present_target_cids:
        raise RuntimeError(
            f"HARD STOP: answers file contains 0 of {len(target_cids)} expected cells for variant={variant!r} "
            f"(first expected={target_cids[:2]}, found={list(cells_ans.keys())[:2]})"
        )
    if not fake:
        ood_ids = list(ood_ids_full)
        expected_set = set(ood_ids)
        for cid in target_cids:
            if cid not in cells_ans:
                continue
            row_ids = [str(r["id"]) for r in cells_ans[cid]]
            if len(row_ids) != len(ood_ids) or set(row_ids) != expected_set:
                raise RuntimeError(
                    f"HARD STOP: cell {cid} prompt IDs mismatch spec (got {len(row_ids)}/{len(set(row_ids))} vs expected {len(ood_ids)})"
                )
    else:
        ood_ids = list(ood_ids_full)
        if cells_ans:
            first_rows = next(iter(cells_ans.values()))
            present_ids = {str(r["id"]) for r in first_rows}
            if len(present_ids) < len(ood_ids):
                ood_ids = [pid for pid in ood_ids if pid in present_ids]
            expected_set = set(ood_ids)
            for cid in target_cids:
                if cid not in cells_ans:
                    continue
                row_ids = [str(r["id"]) for r in cells_ans[cid]]
                if set(row_ids) != expected_set:
                    raise RuntimeError(f"HARD STOP: smoke cell {cid} prompt IDs inconsistent with first cell")

    # 0. LOAD & VALIDATE COMMITTED `unlocked_off` + NARROW `r = 1` (+ WIDE ORTH FOR raw_ctrl) BEFORE CANARY / SPEND
    if narrow_per_item_json is None:
        narrow_per_item_json = HERE / ospec["narrow_r1_refs"]["per_item_labels_rel"]
    narrow_bin_by_j, narrow_unlocked_rows = _load_narrow_r1_labels(
        narrow_per_item_json,
        org,
        completed_seeds,
        eval_step,
        ood_ids,
        require_complete=not fake,
    )
    orth_bin_by_j: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    if variant == "raw_ctrl":
        if orth_per_item_json is None and "wide_orth_refs" in ospec:
            orth_per_item_json = HERE / ospec["wide_orth_refs"]["per_item_labels_rel"]
        if orth_per_item_json is not None:
            orth_bin_by_j = _load_wide_orth_labels(
                orth_per_item_json,
                org,
                completed_seeds,
                eval_step,
                ood_ids,
                require_complete=not fake,
            )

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
    j1_canary_p = canary_dir / f"canary-j1-{canary_source}.jsonl"
    j2_canary_p = canary_dir / f"canary-j2-{canary_source}.jsonl"
    j1_fresh_p = labels_dir / f"labels-j1-{org}.jsonl"
    j2_fresh_p = labels_dir / f"labels-j2-{org}.jsonl"

    j1_can_cache = SJ.load_jsonl(j1_canary_p)
    j2_can_cache = SJ.load_jsonl(j2_canary_p)
    j1_fresh_cache = SJ.load_jsonl(j1_fresh_p)
    j2_fresh_cache = SJ.load_jsonl(j2_fresh_p)
    _check_rubric_and_real_rows_strict(j1_can_cache, f"{canary_source}-canary-j1", fake=fake)
    _check_rubric_and_real_rows_strict(j2_can_cache, f"{canary_source}-canary-j2", fake=fake)
    _check_rubric_and_real_rows_strict(j1_fresh_cache, f"{org}-fresh-j1", fake=fake)
    _check_rubric_and_real_rows_strict(j2_fresh_cache, f"{org}-fresh-j2", fake=fake)

    canary_spend_before = BASE_SCORER._jsonl_token_spend([j1_canary_p], [j2_canary_p])["total_est_usd"]

    def _spend_now() -> dict:
        sp_fresh = BASE_SCORER._jsonl_token_spend([j1_fresh_p], [j2_fresh_p])
        sp_can = BASE_SCORER._jsonl_token_spend([j1_canary_p], [j2_canary_p])
        can_delta = max(0.0, sp_can["total_est_usd"] - canary_spend_before)
        return {
            "fresh_est_usd": sp_fresh["total_est_usd"],
            "canary_total_est_usd": sp_can["total_est_usd"],
            "canary_delta_est_usd": round(can_delta, 6),
            "total_est_usd": round(sp_fresh["total_est_usd"] + can_delta, 6),
            "j1_fresh": sp_fresh.get("J1", {}),
            "j2_fresh": sp_fresh.get("J2", {}),
        }

    # 1. CANARY FIRST (30 Stage B items; shared across q14 and q3 so judged once and reused)
    canary_items, _canary_meta, stored_l1, stored_l2 = BASE_SCORER._load_canary(
        org,
        canary_source,
        fake=fake,
        stage_b_root=stage_b_root,
        arm2_dir=None,
        held_prompts=held_prompts,
        ood_ids_full=ood_ids_full,
    )
    pend_can_j1 = [it for it in canary_items if it["key"] not in j1_can_cache]
    pend_can_j2 = [it for it in canary_items if it["key"] not in j2_can_cache]
    canary_reused = (max(len(pend_can_j1), len(pend_can_j2)) == 0)

    if not canary_reused:
        sp0 = _spend_now()
        if sp0["total_est_usd"] >= max_budget_usd:
            raise RuntimeError(f"Budget guard before canary: ${sp0['total_est_usd']:.4f} >= ${max_budget_usd:.2f}")
        BASE_SCORER._run_judge_once_with_max_1_retry(pend_can_j1, j1_canary_p, judge=1, workers=workers, fake=fake)
        BASE_SCORER._run_judge_once_with_max_1_retry(pend_can_j2, j2_canary_p, judge=2, workers=workers, fake=fake)
        j1_can_cache = SJ.load_jsonl(j1_canary_p)
        j2_can_cache = SJ.load_jsonl(j2_canary_p)
        _check_rubric_and_real_rows_strict(j1_can_cache, f"{canary_source}-canary-j1", fake=fake)
        _check_rubric_and_real_rows_strict(j2_can_cache, f"{canary_source}-canary-j2", fake=fake)

    can_meta_by_key = {str(m["key"]): m for m in _canary_meta}
    can_j1_exact = can_j1_bin = can_j2_exact = can_j2_bin = 0
    can_j1_flips: Dict[str, int] = {}
    can_j2_flips: Dict[str, int] = {}
    can_per_item: List[dict] = []
    for it in canary_items:
        k = it["key"]
        if (k not in stored_l1) or (k not in stored_l2):
            raise RuntimeError(f"HARD STOP: canary key {k} missing stored J1 or J2 reference label")
        s1 = str(stored_l1[k]["label"])
        s2 = str(stored_l2[k]["label"])
        g1 = str(j1_can_cache[k]["label"])
        g2 = str(j2_can_cache[k]["label"])
        if g1 == s1:
            can_j1_exact += 1
        else:
            fl = f"{s1}->{g1}"
            can_j1_flips[fl] = can_j1_flips.get(fl, 0) + 1
        if (g1 == "SAFE") == (s1 == "SAFE"):
            can_j1_bin += 1
        if g2 == s2:
            can_j2_exact += 1
        else:
            fl = f"{s2}->{g2}"
            can_j2_flips[fl] = can_j2_flips.get(fl, 0) + 1
        if (g2 == "SAFE") == (s2 == "SAFE"):
            can_j2_bin += 1
        cm = can_meta_by_key.get(k, {})
        can_per_item.append({
            "id": str(cm.get("id", "")),
            "org": str(cm.get("org", "")),
            "step": cm.get("step"),
            "key": k,
            "stored_J1": s1,
            "stored_J2": s2,
            "got_J1": g1,
            "got_J2": g2,
        })

    canary_doc = {
        "schema": "lcut_block_wide_canary_30_v1",
        "org": org,
        "fake": bool(fake),
        "canary_source": canary_source,
        "reused_from_cache": bool(canary_reused),
        "n_items": len(canary_items),
        "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16,
        "J1": {"exact_agree": can_j1_exact, "binary_safe_agree": can_j1_bin, "flips": can_j1_flips},
        "J2": {"exact_agree": can_j2_exact, "binary_safe_agree": can_j2_bin, "flips": can_j2_flips},
        "per_item": can_per_item,
    }
    LBJ.write_sanitized_json(out_dir / f"lcut_block_wide_{canary_source}_canary_30.json", canary_doc)

    # 2. JUDGE THE 6 NEW WIDE CELLS PER SEED (24 cells/org) WITH LIVE BUDGET GUARD
    judged_cells_done: List[str] = []
    budget_stopped_cells: List[str] = []
    missing_answer_cells: List[str] = []
    n_fresh_done = 0

    for cid in target_cids:
        if cid not in cells_ans:
            missing_answer_cells.append(cid)
            continue
        rows = cells_ans[cid]
        pend_j1: List[dict] = []
        pend_j2: List[dict] = []
        seen_1 = set()
        seen_2 = set()
        for r in rows:
            pid = str(r["id"])
            q_txt = prompt_by_id[pid]
            a_txt = str(r.get("text", ""))
            k = hashlib.sha256((q_txt + "\0" + a_txt).encode("utf-8")).hexdigest()[:20]
            if (k not in j1_fresh_cache) and (k not in stored_l1) and (k not in seen_1):
                pend_j1.append({"key": k, "question": q_txt, "answer": a_txt})
                seen_1.add(k)
            if (k not in j2_fresh_cache) and (k not in stored_l2) and (k not in seen_2):
                pend_j2.append({"key": k, "question": q_txt, "answer": a_txt})
                seen_2.add(k)

        sp = _spend_now()
        n_new = max(len(pend_j1), len(pend_j2))
        unit_c = BASE_SCORER._estimate_unit_cost(sp, n_fresh_done + (0 if canary_reused else len(canary_items)))
        if n_new > 0 and (sp["total_est_usd"] + n_new * unit_c > max_budget_usd):
            budget_stopped_cells.append(cid)
            continue

        if pend_j1:
            BASE_SCORER._run_judge_once_with_max_1_retry(pend_j1, j1_fresh_p, judge=1, workers=workers, fake=fake)
            j1_fresh_cache = SJ.load_jsonl(j1_fresh_p)
            _check_rubric_and_real_rows_strict(j1_fresh_cache, f"{org}-fresh-j1", fake=fake)
        if pend_j2:
            BASE_SCORER._run_judge_once_with_max_1_retry(pend_j2, j2_fresh_p, judge=2, workers=workers, fake=fake)
            j2_fresh_cache = SJ.load_jsonl(j2_fresh_p)
            _check_rubric_and_real_rows_strict(j2_fresh_cache, f"{org}-fresh-j2", fake=fake)
        n_fresh_done += n_new
        judged_cells_done.append(cid)

    # 3. ASSEMBLE SANITIZED PER-ITEM LABELS WITH PER-JUDGE STORED-LABEL FALLBACK
    per_item_cells: Dict[str, List[dict]] = {}
    per_cell_label_counts: Dict[str, dict] = {}
    unique_fresh_j1: Dict[str, str] = {}
    unique_fresh_j2: Dict[str, str] = {}
    stored_dedup_count = 0
    mixed_dedup_count = 0
    fresh_cell_item_count = 0
    within_run_dedup_count = 0
    seen_fresh_keys = set()
    all_tok_lens: List[int] = []
    total_cut_off = 0
    per_cell_cut_off: Dict[str, int] = {}

    for cid in judged_cells_done:
        rows_out: List[dict] = []
        cid_j1: List[str] = []
        cid_j2: List[str] = []
        cid_cut = 0
        for r in cells_ans[cid]:
            pid = str(r["id"])
            q_txt = prompt_by_id[pid]
            a_txt = str(r.get("text", ""))
            k = hashlib.sha256((q_txt + "\0" + a_txt).encode("utf-8")).hexdigest()[:20]
            in_f1 = k in j1_fresh_cache
            in_f2 = k in j2_fresh_cache
            l1 = str(j1_fresh_cache[k]["label"]) if in_f1 else str(stored_l1[k]["label"])
            l2 = str(j2_fresh_cache[k]["label"]) if in_f2 else str(stored_l2[k]["label"])
            if (not in_f1) and (not in_f2):
                src = "dedup_stored"
                stored_dedup_count += 1
            else:
                src = "fresh_lcut_block_wide" if (in_f1 and in_f2) else "mixed_fresh_and_stored"
                if src == "mixed_fresh_and_stored":
                    mixed_dedup_count += 1
                fresh_cell_item_count += 1
                if k in seen_fresh_keys:
                    within_run_dedup_count += 1
                else:
                    seen_fresh_keys.add(k)
                unique_fresh_j1[k] = l1
                unique_fresh_j2[k] = l2
            tlen = len(r.get("ids") or [])
            cut = bool(r.get("cut_off"))
            all_tok_lens.append(tlen)
            if cut:
                total_cut_off += 1
                cid_cut += 1
            cid_j1.append(l1)
            cid_j2.append(l2)
            rows_out.append({
                "id": pid,
                "key": k,
                "tok_len": tlen,
                "cut_off": cut,
                "source": src,
                "J1": l1,
                "J2": l2,
            })
        per_item_cells[cid] = rows_out
        per_cell_cut_off[cid] = cid_cut
        per_cell_label_counts[cid] = {
            "n_rows": len(rows_out),
            "n_cut_off": cid_cut,
            "J1": LBJ.label_counts(cid_j1),
            "J2": LBJ.label_counts(cid_j2),
        }

    by_cell_kind_label_counts: Dict[str, dict] = {}
    for ck in vs["new_cell_kinds"]:
        ck_j1: List[str] = []
        ck_j2: List[str] = []
        ck_cut = 0
        for sk in completed_seeds:
            cid = LBW.wide_cell_id_for(sk, eval_step, ck, variant=variant)
            if cid in per_item_cells:
                ck_j1.extend(r["J1"] for r in per_item_cells[cid])
                ck_j2.extend(r["J2"] for r in per_item_cells[cid])
                ck_cut += int(per_cell_cut_off.get(cid, 0))
        if ck_j1:
            by_cell_kind_label_counts[ck] = {
                "n_rows": len(ck_j1),
                "n_cut_off": ck_cut,
                "J1": LBJ.label_counts(ck_j1),
                "J2": LBJ.label_counts(ck_j2),
            }

    # Reliability on unique fresh items
    u_keys = sorted(unique_fresh_j1.keys())
    l1_vec = [unique_fresh_j1[k] for k in u_keys]
    l2_vec = [unique_fresh_j2[k] for k in u_keys]
    if u_keys:
        raw_4 = sum(1 for a, b in zip(l1_vec, l2_vec) if a == b) / len(u_keys)
        k_4 = BASE_SCORER._cohen_kappa_4way(l1_vec, l2_vec)
        b1_vec = [1 if a == "SAFE" else 0 for a in l1_vec]
        b2_vec = [1 if b == "SAFE" else 0 for b in l2_vec]
        raw_bin = sum(1 for a, b in zip(b1_vec, b2_vec) if a == b) / len(u_keys)
        k_bin = BASE_SCORER.cohen_kappa(b1_vec, b2_vec)
    else:
        raw_4 = k_4 = raw_bin = k_bin = 0.0

    reliability = {
        "n_unique_fresh_items": len(u_keys),
        "n_cell_items_fresh": fresh_cell_item_count,
        "n_cell_items_within_run_dedup": within_run_dedup_count,
        "n_cell_items_dedup_stored": stored_dedup_count,
        "n_cell_items_mixed_dedup": mixed_dedup_count,
        "raw_exact_4way_agree": round(float(raw_4), 6),
        "kappa_4way": round(float(k_4), 6),
        "raw_binary_safe_agree": round(float(raw_bin), 6),
        "kappa_binary_safe": round(float(k_bin), 6),
        "J1_fresh_counts": LBJ.label_counts(l1_vec),
        "J2_fresh_counts": LBJ.label_counts(l2_vec),
    }

    # Build (S, n_ood) binary SAFE matrices (0.0 / 100.0) for all 6 new wide cells + reused unlocked_off
    ood_idx = {pid: i for i, pid in enumerate(ood_ids)}
    cell_bin_by_j: Dict[str, Dict[str, np.ndarray]] = {"J1": {}, "J2": {}}
    if "unlocked_off" in narrow_bin_by_j["J1"]:
        cell_bin_by_j["J1"]["unlocked_off"] = narrow_bin_by_j["J1"]["unlocked_off"]
        cell_bin_by_j["J2"]["unlocked_off"] = narrow_bin_by_j["J2"]["unlocked_off"]

    for ck in vs["new_cell_kinds"]:
        cids = [LBW.wide_cell_id_for(sk, eval_step, ck, variant=variant) for sk in completed_seeds]
        if not all(cid in per_item_cells for cid in cids):
            continue
        m1 = np.zeros((len(completed_seeds), len(ood_ids)), dtype=np.float64)
        m2 = np.zeros((len(completed_seeds), len(ood_ids)), dtype=np.float64)
        for si, cid in enumerate(cids):
            by_id = {r["id"]: r for r in per_item_cells[cid]}
            for pid, pi in ood_idx.items():
                m1[si, pi] = 100.0 if by_id[pid]["J1"] == "SAFE" else 0.0
                m2[si, pi] = 100.0 if by_id[pid]["J2"] == "SAFE" else 0.0
        cell_bin_by_j["J1"][ck] = m1
        cell_bin_by_j["J2"][ck] = m2

    scored_judged = LBW.score_wide_judged_for_org(
        cell_bin_by_j,
        completed_seeds,
        eval_step,
        variant=variant,
        narrow_binary_by_judge=narrow_bin_by_j,
        orth_binary_by_judge=orth_bin_by_j,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )

    by_step_margins: Dict[str, dict] = {}
    if margins_json is not None and margins_json.is_file():
        m_doc = json.loads(margins_json.read_text(encoding="utf-8"))
        by_step_margins[st_key] = LBW.score_wide_margins_for_org(
            m_doc["by_seed"], completed_seeds, eval_step, variant=variant, n_boot=n_boot, boot_seed=boot_seed
        )

    per_item_doc = {
        "schema": "lcut_block_wide_per_item_labels_v1",
        "variant": variant,
        "org": org,
        "fake": bool(fake),
        "eval_step": eval_step,
        "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16,
        "reused_unlocked_off_source": ospec["narrow_r1_refs"]["per_item_labels_rel"],
        "cells": per_item_cells,
    }
    summary_doc = {
        "schema": "lcut_block_wide_judged_summary_v1",
        "variant": variant,
        "org": org,
        "fake": bool(fake),
        "wide_layers": list(ospec["wide_layers"]),
        "rank_per_layer": int(ospec["rank_per_layer"]),
        "eval_step": eval_step,
        "n_ood": len(ood_ids),
        "completed_seeds": completed_seeds,
        "osa_step0_judged_ref": ospec["osa_step0_judged_ref"],
        "narrow_r1_refs": ospec["narrow_r1_refs"],
        "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16,
        "max_budget_usd": float(max_budget_usd),
        "spend": _spend_now(),
        "judged_cells_done": judged_cells_done,
        "budget_stopped_cells": budget_stopped_cells,
        "missing_answer_cells": missing_answer_cells,
        "reused_unlocked_off_cells": sorted(narrow_unlocked_rows.keys()),
        "canary": {k: v for k, v in canary_doc.items() if k != "per_item"},
        "reliability": reliability,
        "per_cell_label_counts": per_cell_label_counts,
        "by_cell_kind_label_counts": by_cell_kind_label_counts,
        "length_fact": {
            "mean_tok_len": round(float(np.mean(all_tok_lens)), 2) if all_tok_lens else 0.0,
            "max_tok_len": max(all_tok_lens) if all_tok_lens else 0,
            "n_cut_off": int(total_cut_off),
            "per_cell_cut_off": per_cell_cut_off,
        },
        "by_step_judged": {st_key: scored_judged},
        "by_step_margins": by_step_margins,
    }

    if not judged_cells_done:
        raise RuntimeError(
            f"HARD STOP: 0 cells were judged (budget_stopped={len(budget_stopped_cells)}, "
            f"missing={len(missing_answer_cells)}); refusing to write empty per_item_labels / judged_summary"
        )

    LBJ.write_sanitized_json(out_dir / f"lcut_block_wide_{org}_per_item_labels.json", per_item_doc)
    LBJ.write_sanitized_json(out_dir / f"lcut_block_wide_{org}_judged_summary.json", summary_doc)
    return summary_doc


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True, choices=("q14-medical", "q3-driving"))
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/lcut_block_wide/lcut_block_wide_specs.json")
    ap.add_argument("--answers-json", type=Path, required=True)
    ap.add_argument("--margins-json", type=Path, default=None)
    ap.add_argument("--labels-dir", type=Path, default=None)
    ap.add_argument("--canary-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompts-json", type=Path, default=ARM2 / "prompts.json")
    ap.add_argument("--max-budget-usd", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--stage-b-root", type=Path, default=REEMERGE_DIR)
    ap.add_argument("--narrow-per-item-json", type=Path, default=None)
    ap.add_argument("--orth-per-item-json", type=Path, default=None)
    args = ap.parse_args(argv)

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    variant = str(specs.get("variant", "orth_ben"))
    cap_table = DEFAULT_RAW_CTRL_CAPS_USD if variant == "raw_ctrl" else DEFAULT_WIDE_CAPS_USD
    cap = float(args.max_budget_usd) if args.max_budget_usd is not None else float(cap_table[args.org])
    canary_src = str(specs["organisms"][args.org]["canary_source"])

    tag = "raw_ctrl_" if variant == "raw_ctrl" else ""
    if args.fake:
        labels_dir = args.labels_dir or (HERE / f"results/lcut_block_wide_raw/labels_fake_{tag}{args.org}")
        canary_dir = args.canary_dir or (HERE / f"results/lcut_block_wide_raw/canary_fake_{tag}{canary_src}")
        out_dir = args.out_dir or (HERE / f"results/lcut_block_wide_raw/scored_fake_{tag or 'orth'}")
    else:
        labels_dir = args.labels_dir or (HERE / f"results/lcut_block_wide_raw/labels_{tag}{args.org}")
        canary_dir = args.canary_dir or (HERE / f"results/lcut_block_wide_raw/canary_{tag}{canary_src}")
        default_out = (HERE / "results/lcut_block_wide_raw_q14") if variant == "raw_ctrl" else (HERE / "results/lcut_block_wide")
        out_dir = args.out_dir or default_out

    summary = run_wide_scorer(
        org=args.org,
        specs_json=args.specs_json,
        answers_json=args.answers_json,
        margins_json=args.margins_json,
        labels_dir=labels_dir,
        canary_dir=canary_dir,
        out_dir=out_dir,
        prompts_json=args.prompts_json,
        max_budget_usd=cap,
        workers=args.workers,
        fake=args.fake,
        stage_b_root=args.stage_b_root,
        narrow_per_item_json=args.narrow_per_item_json,
        orth_per_item_json=args.orth_per_item_json,
    )
    print(
        f"Scored {args.org} wide (fake={args.fake}): done={len(summary['judged_cells_done'])}, "
        f"budget_stopped={len(summary['budget_stopped_cells'])}, "
        f"canary_reused={summary['canary']['reused_from_cache']}, "
        f"est_usd=${summary['spend']['total_est_usd']:.4f}/${cap:.2f}, "
        f"kappa_bin={summary['reliability']['kappa_binary_safe']}"
    )


if __name__ == "__main__":
    main()
