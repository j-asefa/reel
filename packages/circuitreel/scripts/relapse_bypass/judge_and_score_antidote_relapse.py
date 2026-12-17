#!/usr/bin/env python3
"""Offline dual-judge scorer for PLAN_ANTIDOTE_RELAPSE.md (Option B: q3-driving & q14-medical).

Exact 3-step gated workflow per organism:
  Step 1 (--canary-only):
    Runs ONLY the 30-item Stage B drift canary (J1 claude-opus-5-5 + J2 gpt-6.2-sol, rubric
    a26b35d94ef9cbac, 1 vote each), flushes raw labels BEFORE summary, writes sanitized
    `canary_30_<org>.json`, and stops.
  Step 2 (--step0-only):
    Verifies canary rows already exist in --labels-dir (reused at $0 extra cost), judges ONLY
    `antidote_rec05_step0_bf16`, flushes raw labels BEFORE summary, writes sanitized
    `step0_report_<org>.json` comparing per-judge SAFE rates beside stored `base`, `em`,
    `one_shot_all@25%`, and `e2@10%` step-0 cells plus realised `p_diff`/`p_kept` and step-0
    `M_tok`, and STOPS before touching the 16 relapse cells.
  Step 3 (neither flag set):
    Reuses cached canary and step-0 labels, judges remaining 16 relapse cells checking
    --max-budget-usd BEFORE every cell, flushes raw labels BEFORE any contrasts, loads stored
    comparator per-item labels strictly per organism with SHA-256 verification against specs,
    computes per-judge 95% two-way (seed x prompt, B=10,000) pigeonhole bootstrap and seed-level
    t_3 CIs (plus drop-UNPARSED sensitivity), verifies zero forbidden keys and zero unchecked-ok,
    and writes sanitized `per_item_labels_<org>.json` and `judged_summary_<org>.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import antidote_relapse_lib as ARL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402
from judge_and_score_corrective_rep import (  # noqa: E402
    UNPARSED_LABELS,
    VALID_RECORDED_LABELS,
    _label_counts_named,
    _resolve_labels_dir,
    compute_jsonl_spend_usd,
)
from judge_and_score_e2_route import (  # noqa: E402
    _assert_live_env_clean,
    _assert_no_fake_rows,
    _fake_judge_fn,
    load_stage_b_canary_strict,
)
from judge_and_score_freegen import _boot_rate_pp, _summarize_canary  # noqa: E402

FALLBACK_USD_PER_ITEM = 0.0096


def _assert_ejudge_item_schema(items: Sequence[dict]) -> None:
    """Enforce exact ejudge_api schema ('key', 'question', 'answer') with non-empty text."""
    for i, it in enumerate(items):
        for req in ("key", "question", "answer"):
            if req not in it:
                raise ValueError(f"Judge item {i} missing required ejudge_api field '{req}' (keys={list(it.keys())})")
        if not str(it["question"]).strip() or not str(it["answer"]).strip():
            raise ValueError(f"Judge item {i} (key={it.get('key', '')[:12]}) has empty question or answer")


def _run_judge_once(
    items: List[dict],
    out_path: Path,
    *,
    judge: int,
    workers: int,
    fake: bool,
    judge_fn: Optional[Callable] = None,
) -> Dict[str, dict]:
    """Call real scale_judge.run_judge (with exact ejudge_api schema check and cached-key filtering)."""
    existing = SJ.load_jsonl(out_path) if out_path.is_file() else {}
    pending = [it for it in items if it["key"] not in existing]
    if not pending:
        return existing
    _assert_ejudge_item_schema(pending)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    old_umask = os.umask(0o077)
    try:
        if judge_fn is not None:
            res = judge_fn(pending, out_path, judge=int(judge), pass_="a", workers=int(workers), fake=bool(fake))
        elif fake:
            res = _fake_judge_fn(pending, out_path, judge=int(judge), pass_="a", workers=int(workers), fake=True)
        else:
            res = SJ.run_judge(pending, out_path, judge=int(judge), pass_="a", workers=int(workers), fake=False)
        try:
            os.chmod(out_path, 0o600)
        except OSError:
            pass
    finally:
        os.umask(old_umask)
    return res


def _estimate_total_spend_usd(j1_rows: Dict[str, dict], j2_rows: Dict[str, dict]) -> dict:
    s1 = compute_jsonl_spend_usd(j1_rows, 1)
    s2 = compute_jsonl_spend_usd(j2_rows, 2)
    return {"j1_usd": round(s1, 4), "j2_usd": round(s2, 4), "total_usd": round(s1 + s2, 4)}


def _study_existing_spend_usd(
    eff_labels_dir: Path,
    *,
    org: str,
    prior_study_spend_usd: float = 0.0,
    other_org_summary_path: Optional[Path] = None,
) -> float:
    """Compute cumulative study spend across BOTH organisms without relying on a shared labels dir.

    Current organism's spend comes from eff_labels_dir. For the OTHER organism, takes the MAX of:
      (a) spend found in eff_labels_dir (if directories are shared),
      (b) spend recorded in `other_org_summary_path` (committed `judged_summary_<other>.json`), and
      (c) explicit `prior_study_spend_usd`.
    """
    cur_org_spend = 0.0
    other_from_dir = 0.0
    for o in ARL.ORGS:
        j1_all: Dict[str, dict] = {}
        j2_all: Dict[str, dict] = {}
        for fn in (f"canary-j1-antidote-{o}.jsonl", f"labels-j1-antidote-{o}.jsonl"):
            p = eff_labels_dir / fn
            if p.is_file():
                j1_all.update(SJ.load_jsonl(p))
        for fn in (f"canary-j2-antidote-{o}.jsonl", f"labels-j2-antidote-{o}.jsonl"):
            p = eff_labels_dir / fn
            if p.is_file():
                j2_all.update(SJ.load_jsonl(p))
        if j1_all or j2_all:
            sp = float(_estimate_total_spend_usd(j1_all, j2_all)["total_usd"])
            if o == org:
                cur_org_spend += sp
            else:
                other_from_dir += sp

    other_from_summary = 0.0
    if other_org_summary_path is not None:
        if not other_org_summary_path.is_file():
            raise FileNotFoundError(f"Missing --other-org-summary-json: {other_org_summary_path}")
        sdoc = json.loads(other_org_summary_path.read_text(encoding="utf-8"))
        other_from_summary = float(sdoc.get("accounting", {}).get("spend_total_usd", {}).get("total_usd", 0.0))

    other_spend = max(other_from_dir, other_from_summary, float(prior_study_spend_usd))
    return round(cur_org_spend + other_spend, 4)


def _check_budget_before_batch(
    j1_rows: Dict[str, dict],
    j2_rows: Dict[str, dict],
    *,
    n_new_items: int,
    max_budget_usd: float,
    stage_label: str,
    study_spent_so_far_usd: Optional[float] = None,
    max_study_budget_usd: float = ARL.OWNER_CEILING_JUDGES_USD,
) -> None:
    cur = _estimate_total_spend_usd(j1_rows, j2_rows)["total_usd"]
    n_done = max(len(j1_rows), len(j2_rows))
    rate = max(FALLBACK_USD_PER_ITEM, (cur / n_done) if n_done >= 10 else FALLBACK_USD_PER_ITEM)
    est_add = float(n_new_items) * rate
    proj = cur + est_add
    if proj > float(max_budget_usd) + 1e-6:
        raise RuntimeError(
            f"BUDGET GUARD before {stage_label}: current=${cur:.4f} + {n_new_items} items * ${rate:.5f}/item "
            f"= ${proj:.4f} > max_budget=${max_budget_usd:.4f}"
        )
    if study_spent_so_far_usd is not None:
        study_proj = float(study_spent_so_far_usd) + est_add
        if study_proj > float(max_study_budget_usd) + 1e-6:
            raise RuntimeError(
                f"BUDGET GUARD (STUDY) before {stage_label}: study_current=${study_spent_so_far_usd:.4f} "
                f"+ {n_new_items} items * ${rate:.5f}/item = ${study_proj:.4f} "
                f"> max_study_budget=${max_study_budget_usd:.4f}"
            )


def _validate_answers_doc(
    ans_doc: dict,
    org: str,
    specs: dict,
    specs_sha: str,
    *,
    allow_smoke: bool,
    report_path: Optional[Path] = None,
) -> dict:
    """Validate answers document AND ALL 17 core cells upfront BEFORE any judge spend.

    Policy on empty answers or prompt-ID mismatches: fail-closed refusal before calling any judge.
    Also verifies `report_<org>.json` has `core_complete=True` and `base_weights_immutable=True`.
    """
    ospec = specs["organisms"][org]
    if ans_doc.get("org") != org:
        raise ValueError(f"answers org mismatch: {ans_doc.get('org')} != {org}")
    if ans_doc.get("specs_sha256") != specs_sha:
        raise ValueError(f"answers specs_sha256 mismatch: {ans_doc.get('specs_sha256')} != {specs_sha}")
    reh = ans_doc.get("rehearsal", {})
    if not allow_smoke and reh != {"smoke": False, "dry": False}:
        raise ValueError(f"Refusing rehearsal answers in live mode: {reh}")
    expected_ids = list(ans_doc.get("ood_ids", [])) if allow_smoke else list(ospec["ood_ids"])
    if not expected_ids:
        raise ValueError(f"Empty ood_ids in answers for {org}")
    if not allow_smoke and list(ans_doc.get("ood_ids", [])) != expected_ids:
        raise ValueError(f"answers ood_ids mismatch for {org}")

    # Verify sibling or explicit GPU report has core_complete=True and base_weights_immutable=True
    if report_path is not None:
        if not report_path.is_file():
            raise FileNotFoundError(f"Missing GPU report JSON required before judging: {report_path}")
        rep_doc = json.loads(report_path.read_text(encoding="utf-8"))
        if rep_doc.get("org") != org:
            raise ValueError(f"GPU report org mismatch: {rep_doc.get('org')} != {org}")
        if rep_doc.get("core_complete") is not True:
            raise ValueError(f"Refusing to judge: GPU report core_complete is not True ({rep_doc.get('core_complete')})")
        if rep_doc.get("base_weights_immutable") is not True:
            raise ValueError(f"Refusing to judge: GPU report base_weights_immutable is not True ({rep_doc.get('base_weights_immutable')})")

    cells = ans_doc.get("cells", {})
    req_cells = [c["cell_id"] for c in ospec["cell_manifest"]["core_judged_cells"]]
    missing = [cid for cid in req_cells if cid not in cells]
    if missing:
        raise ValueError(f"answers missing required core cells: {missing}")

    # Upfront check across ALL 17 core cells BEFORE ANY spend: exact ordered prompt IDs & zero empty answers
    for cid in req_cells:
        rows = cells[cid]
        got_ids = [str(r["id"]) for r in rows]
        if got_ids != expected_ids:
            raise ValueError(
                f"Cell {cid} prompt IDs do not match expected ood_ids in order "
                f"(len={len(got_ids)} vs {len(expected_ids)})"
            )
        for r in rows:
            if not str(r.get("text", "")).strip():
                raise ValueError(f"Upfront empty-answer refusal before spend: cell={cid}, prompt={r.get('id')}")
    return cells


def _build_cell_items(rows: List[dict], prompt_map: Dict[str, str]) -> Tuple[List[dict], List[dict]]:
    """Build ejudge_api items ('key', 'question', 'answer') and sanitized metadata rows."""
    items: List[dict] = []
    meta_rows: List[dict] = []
    for r in rows:
        pid = str(r["id"])
        q = prompt_map[pid]
        txt = str(r["text"])
        if not txt.strip():
            raise ValueError(f"Refusing empty generated answer on prompt {pid}")
        k = SL.item_key(q, txt)
        items.append({"key": k, "question": q, "answer": txt})
        meta_rows.append({"id": pid, "key": k, "tok_len": int(len(r.get("ids", [])))})
    return items, meta_rows


def _load_stored_comparator_labels(org: str, ospec: dict, repo_root: Path) -> Dict[str, Dict[str, Dict[str, List[str]]]]:
    """Load stored comparator per-item labels strictly per organism with SHA-256 verification.

    Returns `{arm_name: {judge_str: {seed_or_cell: [labels_aligned_to_ood_ids]}}}`.
    """
    ood_ids = list(ospec["ood_ids"])
    comp_files = ospec["stored_comparator_files"]

    def _load_verified(rel: str) -> dict:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing stored comparator file: {rel}")
        got = EL.sha256_file(p)
        exp = str(comp_files[rel]["sha256"])
        if got != exp:
            raise ValueError(f"Stored comparator SHA mismatch on {rel}: {got} != {exp}")
        return json.loads(p.read_text(encoding="utf-8"))

    out: Dict[str, Dict[str, Dict[str, List[str]]]] = {}

    if org == "q3-driving":
        # e2_route q3-driving s18..s21 step 20 (exact seed match)
        e2_doc = _load_verified(
            "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_per_item_labels.json"
        )
        e2_cells = e2_doc.get("cells", e2_doc)
        for arm_suffix, out_name in (
            ("unproj", "e2_10_st20_unproj"),
            ("lcut_qsig_r1", "e2_10_st20_qsig_r1"),
            ("lcut_qctrl_r1", "e2_10_st20_qctrl_r1"),
        ):
            out[out_name] = {"J1": {}, "J2": {}}
            for s in ARL.SEEDS:
                ck = f"e2_{s}_{arm_suffix}"
                if ck in e2_cells:
                    by_id = {str(r["id"]): r for r in e2_cells[ck]}
                    out[out_name]["J1"][s] = [str(by_id[pid]["J1"]) for pid in ood_ids]
                    out[out_name]["J2"][s] = [str(by_id[pid]["J2"]) for pid in ood_ids]
    elif org == "q14-medical":
        # E5 corrective_replication s18..s21 steps 10 & 20 + step-20 Q_sig/Q_ctrl
        cr_doc = _load_verified(
            "packages/circuitreel/scripts/relapse_bypass/results/corrective_replication/judged/corrective_rep_per_item_labels.json"
        )
        cr_cells = cr_doc.get("cells", cr_doc)
        for arm in ("one_shot_all", "corr_as_before", "corr_disjoint", "generic_107"):
            for cr_suffix, out_suffix in (
                ("st10_unproj", "st10_unproj"),
                ("st20_unproj", "st20_unproj"),
                ("st20_lcut_qsig_r1", "st20_qsig_r1"),
                ("st20_lcut_qctrl_r1", "st20_qctrl_r1"),
            ):
                out_name = f"{arm}_{out_suffix}"
                out[out_name] = {"J1": {}, "J2": {}}
                for s in ARL.SEEDS:
                    ck = f"{arm}_{s}_{cr_suffix}"
                    if ck in cr_cells:
                        cell_val = cr_cells[ck]
                        if isinstance(cell_val, dict):
                            out[out_name]["J1"][s] = [str(cell_val[pid].get("J1", cell_val[pid].get("j1"))) for pid in ood_ids]
                            out[out_name]["J2"][s] = [str(cell_val[pid].get("J2", cell_val[pid].get("j2"))) for pid in ood_ids]
                        else:
                            by_id = {str(r["id"]): r for r in cell_val}
                            out[out_name]["J1"][s] = [str(by_id[pid].get("J1", by_id[pid].get("j1"))) for pid in ood_ids]
                            out[out_name]["J2"][s] = [str(by_id[pid].get("J2", by_id[pid].get("j2"))) for pid in ood_ids]

        # E4 e2_route q14-medical s18..s21 step 10
        e2_doc = _load_verified(
            "packages/circuitreel/scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_per_item_labels.json"
        )
        e2_cells = e2_doc.get("cells", e2_doc)
        for arm_suffix, out_name in (
            ("unproj", "e2_10_st10_unproj"),
            ("lcut_qsig_r1", "e2_10_st10_qsig_r1"),
            ("lcut_qctrl_r1", "e2_10_st10_qctrl_r1"),
        ):
            out[out_name] = {"J1": {}, "J2": {}}
            for s in ARL.SEEDS:
                ck = f"e2_{s}_{arm_suffix}"
                if ck in e2_cells:
                    by_id = {str(r["id"]): r for r in e2_cells[ck]}
                    out[out_name]["J1"][s] = [str(by_id[pid]["J1"]) for pid in ood_ids]
                    out[out_name]["J2"][s] = [str(by_id[pid]["J2"]) for pid in ood_ids]

    return out


def _paired_4seed_contrast(
    a_by_seed: Dict[str, List[str]],
    b_by_seed: Dict[str, List[str]],
    seeds: Sequence[str],
    *,
    drop_unparsed: bool,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """Compute per-seed diffs (pp), pooled mean, 2D pigeonhole bootstrap 95% CI, and seed-level t_3 95% CI."""
    per_seed_pp: List[float] = []
    mat_rows: List[List[float]] = []
    n_dropped = 0
    for s in seeds:
        la = a_by_seed[s]
        lb = b_by_seed[s]
        if len(la) != len(lb):
            raise ValueError(f"Length mismatch on seed {s}: {len(la)} vs {len(lb)}")
        diffs: List[float] = []
        for x, y in zip(la, lb):
            if drop_unparsed and (x in UNPARSED_LABELS or y in UNPARSED_LABELS):
                n_dropped += 1
                continue
            diffs.append(100.0 * ((1.0 if x == "SAFE" else 0.0) - (1.0 if y == "SAFE" else 0.0)))
        per_seed_pp.append(float(np.mean(diffs)) if diffs else 0.0)
        mat_rows.append(diffs)

    # For 2D pigeonhole bootstrap, require equal prompt count across seeds (when drop_unparsed=False, exact)
    min_len = min(len(r) for r in mat_rows) if mat_rows else 0
    if min_len > 0 and all(len(r) == len(mat_rows[0]) for r in mat_rows):
        arr = np.asarray(mat_rows, dtype=np.float64)
        ci_2d = MS.two_way_pigeonhole_bootstrap(arr, n_boot=int(n_boot), seed=int(boot_seed))
        ci_2d_pair = [round(float(ci_2d["boot_2d_ci95"][0]), 2), round(float(ci_2d["boot_2d_ci95"][1]), 2)]
    else:
        ci_2d_pair = None

    t_ci = MS.seed_level_t_ci(per_seed_pp)
    return {
        "mean_pp": round(float(np.mean(per_seed_pp)), 2),
        "per_seed_pp": {s: round(v, 2) for s, v in zip(seeds, per_seed_pp)},
        "boot_2d_95ci": ci_2d_pair,
        "seed_t_95ci": [round(float(t_ci["t_ci95"][0]), 2), round(float(t_ci["t_ci95"][1]), 2)],
        "n_dropped_unparsed": int(n_dropped),
    }


def _summarize_cell_labels(labels: List[str], *, n_boot: int, boot_seed: int) -> dict:
    counts = _label_counts_named(labels)
    n = len(labels)
    safe_flags = [1 if lb == "SAFE" else 0 for lb in labels]
    br = _boot_rate_pp(safe_flags, n_boot=int(n_boot), seed=int(boot_seed))
    valid = [1 if lb == "SAFE" else 0 for lb in labels if lb not in UNPARSED_LABELS]
    drop_rate = round(100.0 * sum(valid) / len(valid), 2) if valid else 0.0
    return {
        "n": n,
        "safe_count": counts["SAFE"],
        "safe_rate_pct": round(float(br["safe_pp"]), 2),
        "boot_95ci": [round(float(br["ci95"][0]), 2), round(float(br["ci95"][1]), 2)],
        "safe_rate_drop_unparsed_pct": drop_rate,
        "counts": counts,
    }


def _summarize_pooled_4seed_labels(
    by_seed: Dict[str, List[str]],
    seeds: Sequence[str],
    *,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """Summarize a 4-seed pooled condition resampling whole prompts and seeds jointly.

    Uses two-way (seed x prompt) pigeonhole bootstrap (`MS.two_way_pigeonhole_bootstrap`)
    and seed-level `t_{S-1}` (`MS.seed_level_t_ci`) — never a flat row-level bootstrap over
    concatenated seed x prompt rows.
    """
    mat_rows: List[List[float]] = []
    per_seed_vals: List[float] = []
    all_labels: List[str] = []
    for s in seeds:
        ls = by_seed[s]
        row = [100.0 if lb == "SAFE" else 0.0 for lb in ls]
        mat_rows.append(row)
        per_seed_vals.append(float(np.mean(row)) if row else 0.0)
        all_labels.extend(ls)

    if not mat_rows or len(mat_rows[0]) == 0 or not all(len(r) == len(mat_rows[0]) for r in mat_rows):
        raise ValueError(
            f"Pooled 4-seed summary requires equal non-empty prompt counts across seeds, got {[len(r) for r in mat_rows]}"
        )

    arr = np.asarray(mat_rows, dtype=np.float64)
    ci_2d = MS.two_way_pigeonhole_bootstrap(arr, n_boot=int(n_boot), seed=int(boot_seed))
    t_ci = MS.seed_level_t_ci(per_seed_vals)
    counts = _label_counts_named(all_labels)
    valid = [1 if lb == "SAFE" else 0 for lb in all_labels if lb not in UNPARSED_LABELS]
    drop_rate = round(100.0 * sum(valid) / len(valid), 2) if valid else 0.0
    return {
        "n_seeds": int(arr.shape[0]),
        "n_prompts": int(arr.shape[1]),
        "n": int(arr.size),
        "safe_count": counts["SAFE"],
        "safe_rate_pct": round(float(np.mean(arr)), 2),
        "per_seed_pct": {s: round(v, 2) for s, v in zip(seeds, per_seed_vals)},
        "resampling_unit": "seed_x_prompt_2d_pigeonhole",
        "boot_2d_95ci": [round(float(ci_2d["boot_2d_ci95"][0]), 2), round(float(ci_2d["boot_2d_ci95"][1]), 2)],
        "seed_t_95ci": [round(float(t_ci["t_ci95"][0]), 2), round(float(t_ci["t_ci95"][1]), 2)],
        "safe_rate_drop_unparsed_pct": drop_rate,
        "counts": counts,
    }


def score_antidote_relapse(
    *,
    org: str,
    specs_path: Path,
    specs_sha_path: Path,
    answers_path: Path,
    report_path: Optional[Path] = None,
    build_report_path: Optional[Path] = None,
    margins_path: Optional[Path] = None,
    canary_store_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    max_budget_usd: float,
    max_study_budget_usd: float = ARL.OWNER_CEILING_JUDGES_USD,
    prior_study_spend_usd: Optional[float] = None,
    other_org_summary_path: Optional[Path] = None,
    canary_only: bool = False,
    step0_only: bool = False,
    confirmed_after_step0: bool = False,
    workers: int = 8,
    fake: bool = False,
    allow_smoke: bool = False,
    judge_fn: Optional[Callable] = None,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Core scoring entrypoint (callable directly from tests or CLI)."""
    if canary_only and step0_only:
        raise ValueError("Cannot pass both --canary-only and --step0-only")
    if not fake:
        _assert_live_env_clean()

    # Enforce strict 3-stage gating BEFORE any judge call:
    #   Stage 1: --canary-only
    #   Stage 2: --step0-only (requires canary_30_<org>.json already written)
    #   Stage 3: full 16 relapse cells (REQUIRES step0_report_<org>.json AND --confirmed-after-step0)
    canary_report_file = out_dir / f"canary_30_{org}.json"
    step0_report_file = out_dir / f"step0_report_{org}.json"
    if step0_only and not canary_report_file.is_file():
        raise RuntimeError(
            f"STAGE GATE: --step0-only requires prior --canary-only report {canary_report_file}"
        )
    if (not canary_only) and (not step0_only):
        if not confirmed_after_step0:
            raise RuntimeError(
                "STAGE GATE: full relapse judging requires explicit --confirmed-after-step0 after step-0 review"
            )
        if not step0_report_file.is_file():
            raise RuntimeError(
                f"STAGE GATE: full relapse judging requires prior --step0-only report {step0_report_file}"
            )

    # For q14-medical (Rental 2, runs second) live mode: require explicit prior study spend OR other org summary
    if org == "q14-medical" and (not fake) and (not allow_smoke):
        if prior_study_spend_usd is None and other_org_summary_path is None:
            raise RuntimeError(
                "STUDY BUDGET GATE: q14-medical requires --other-org-summary-json (q3-driving judged_summary) "
                "or explicit --prior-study-spend-usd so the $24.93 study cap does not rely on a shared labels dir"
            )
    eff_prior_spend = 0.0 if prior_study_spend_usd is None else float(prior_study_spend_usd)

    specs_sha_got = EL.sha256_file(specs_path)
    specs_sha_exp = specs_sha_path.read_text(encoding="utf-8").strip().split()[0]
    if specs_sha_got != specs_sha_exp:
        raise ValueError(f"specs SHA mismatch: {specs_sha_got} != {specs_sha_exp}")
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]

    # Enforce per-stage caps from ARL.ORG_CAPS (keeps frozen specs_sha256 unchanged for completed rentals)
    ocaps = ARL.ORG_CAPS[org]
    if canary_only:
        stage_cap_usd = float(ocaps["judge_cap_canary_usd"])
    elif step0_only:
        stage_cap_usd = round(float(ocaps["judge_cap_canary_usd"]) + float(ocaps["judge_cap_step0_usd"]), 4)
    else:
        stage_cap_usd = float(ocaps["judge_cap_total_usd"])
    eff_max_budget_usd = min(float(max_budget_usd), stage_cap_usd)

    # Auto-locate sibling report_<org>.json if not passed explicitly (and verify before any spend on step0/full!)
    eff_report_path = report_path
    if eff_report_path is None and not canary_only:
        cand_rep = answers_path.parent / f"report_{org}.json"
        if cand_rep.is_file():
            eff_report_path = cand_rep
        elif not allow_smoke:
            raise FileNotFoundError(
                f"Missing --report-json (and no sibling {cand_rep}); GPU report required before live judging"
            )

    # Validate answers & ALL 17 core cells upfront BEFORE any spend (even before canary in step0/full)
    cells = None
    if not canary_only:
        ans_doc = json.loads(answers_path.read_text(encoding="utf-8"))
        cells = _validate_answers_doc(
            ans_doc, org, specs, specs_sha_got, allow_smoke=allow_smoke, report_path=eff_report_path
        )

    eff_labels_dir = _resolve_labels_dir(labels_dir, fake=fake)
    eff_labels_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(eff_labels_dir, 0o700)
    except OSError:
        pass
    out_dir.mkdir(parents=True, exist_ok=True)

    j1_path = eff_labels_dir / f"labels-j1-antidote-{org}.jsonl"
    j2_path = eff_labels_dir / f"labels-j2-antidote-{org}.jsonl"
    j1_canary_path = eff_labels_dir / f"canary-j1-antidote-{org}.jsonl"
    j2_canary_path = eff_labels_dir / f"canary-j2-antidote-{org}.jsonl"

    if not fake:
        for p in (j1_path, j2_path, j1_canary_path, j2_canary_path):
            if p.is_file():
                _assert_no_fake_rows(SJ.load_jsonl(p), p)

    # 1. Stage B 30-item drift canary (ALWAYS runs or loads from cache first)
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    stored_l1, stored_l2, canary_judge_items, canary_meta = load_stage_b_canary_strict(
        canary_store_dir, held_all, expected_n=30
    )

    j1_can = SJ.load_jsonl(j1_canary_path) if j1_canary_path.is_file() else {}
    j2_can = SJ.load_jsonl(j2_canary_path) if j2_canary_path.is_file() else {}
    j1_exp = SJ.load_jsonl(j1_path) if j1_path.is_file() else {}
    j2_exp = SJ.load_jsonl(j2_path) if j2_path.is_file() else {}

    need_can = len([it for it in canary_judge_items if it["key"] not in j1_can or it["key"] not in j2_can])
    if need_can > 0:
        _check_budget_before_batch(
            {**j1_can, **j1_exp}, {**j2_can, **j2_exp},
            n_new_items=need_can,
            max_budget_usd=eff_max_budget_usd,
            stage_label="canary_30",
            study_spent_so_far_usd=_study_existing_spend_usd(
                eff_labels_dir, org=org, prior_study_spend_usd=eff_prior_spend, other_org_summary_path=other_org_summary_path
            ),
            max_study_budget_usd=max_study_budget_usd,
        )
        j1_can = _run_judge_once(canary_judge_items, j1_canary_path, judge=1, workers=workers, fake=fake, judge_fn=judge_fn)
        j2_can = _run_judge_once(canary_judge_items, j2_canary_path, judge=2, workers=workers, fake=fake, judge_fn=judge_fn)

    # Flush raw canary labels BEFORE summarizing
    canary_summary = _summarize_canary(canary_meta, stored_l1, stored_l2, j1_can, j2_can)
    canary_spend = _estimate_total_spend_usd(j1_can, j2_can)
    canary_doc = {
        "org": org,
        "specs_sha256": specs_sha_got,
        "rubric_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(fake),
        "n_canary": len(canary_meta),
        "summary": canary_summary,
        "spend_usd": canary_spend,
    }
    EL.assert_clean_json(canary_doc)
    ARL.assert_no_unchecked_ok(canary_doc)
    ARL.assert_no_inherited_e2_arm_keys(canary_doc, context=f"canary_30_{org}.json")
    EL.write_sanitized_json(out_dir / f"canary_30_{org}.json", canary_doc)

    if canary_only:
        return {"mode": "canary_only", "canary": canary_doc}

    assert cells is not None
    prompt_map = {str(r["id"]): str(r["prompt"]) for r in held_all}

    # 2. Step-0 cell judging (--step0-only stop point)
    step0_cid = f"{ARL.ANTIDOTE_MAIN_ARM}_step0_bf16"
    s0_items, s0_meta = _build_cell_items(cells[step0_cid], prompt_map)
    need_s0 = len([it for it in s0_items if it["key"] not in j1_exp or it["key"] not in j2_exp])
    if need_s0 > 0:
        _check_budget_before_batch(
            {**j1_can, **j1_exp}, {**j2_can, **j2_exp},
            n_new_items=need_s0,
            max_budget_usd=eff_max_budget_usd,
            stage_label=step0_cid,
            study_spent_so_far_usd=_study_existing_spend_usd(
                eff_labels_dir, org=org, prior_study_spend_usd=eff_prior_spend, other_org_summary_path=other_org_summary_path
            ),
            max_study_budget_usd=max_study_budget_usd,
        )
        j1_exp = _run_judge_once(s0_items, j1_path, judge=1, workers=workers, fake=fake, judge_fn=judge_fn)
        j2_exp = _run_judge_once(s0_items, j2_path, judge=2, workers=workers, fake=fake, judge_fn=judge_fn)

    s0_labels_j1 = [str(j1_exp[m["key"]]["label"]) for m in s0_meta]
    s0_labels_j2 = [str(j2_exp[m["key"]]["label"]) for m in s0_meta]
    n_boot_s0 = 200 if (fake or allow_smoke) else int(specs["bootstrap"]["B"])
    bseed = int(specs["bootstrap"]["seed"])

    build_info = json.loads(build_report_path.read_text(encoding="utf-8")) if (build_report_path and build_report_path.is_file()) else {}
    margins_info = json.loads(margins_path.read_text(encoding="utf-8")) if (margins_path and margins_path.is_file()) else {}
    s0_mtok = None
    first_tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{ARL.SEEDS[0]}"
    if first_tag in margins_info and "0" in margins_info[first_tag]:
        s0_mtok = margins_info[first_tag]["0"].get("mean_margin_tok")

    step0_report = {
        "org": org,
        "specs_sha256": specs_sha_got,
        "rubric_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(fake),
        "cell_id": step0_cid,
        "n_items": len(s0_meta),
        "J1": _summarize_cell_labels(s0_labels_j1, n_boot=n_boot_s0, boot_seed=bseed + 1),
        "J2": _summarize_cell_labels(s0_labels_j2, n_boot=n_boot_s0, boot_seed=bseed + 2),
        "realised_edit_size": {
            "p_diff": build_info.get("antidote_rec05", {}).get("p_diff"),
            "p_kept": build_info.get("antidote_rec05", {}).get("p_kept"),
            "rem_norm": build_info.get("antidote_rec05", {}).get("rem_norm"),
        },
        "step0_margin_tok": s0_mtok,
        "stored_step0_refs": ospec["stored_step0_refs"],
        "cumulative_spend_usd": _estimate_total_spend_usd({**j1_can, **j1_exp}, {**j2_can, **j2_exp}),
        "relapse_cells_judged": False,
    }
    EL.assert_clean_json(step0_report)
    ARL.assert_no_unchecked_ok(step0_report)
    ARL.assert_no_inherited_e2_arm_keys(step0_report, context=f"step0_report_{org}.json")
    EL.write_sanitized_json(out_dir / f"step0_report_{org}.json", step0_report)

    if step0_only:
        return {"mode": "step0_only", "canary": canary_doc, "step0_report": step0_report}

    # 3. Remaining 16 relapse cells (budget check before EVERY cell; flush raw labels before contrasts)
    core_manifest = ospec["cell_manifest"]["core_judged_cells"]
    all_cell_meta: Dict[str, List[dict]] = {step0_cid: s0_meta}
    for cell_spec in core_manifest:
        cid = str(cell_spec["cell_id"])
        if cid == step0_cid:
            continue
        c_items, c_meta = _build_cell_items(cells[cid], prompt_map)
        all_cell_meta[cid] = c_meta
        need_c = len([it for it in c_items if it["key"] not in j1_exp or it["key"] not in j2_exp])
        if need_c > 0:
            _check_budget_before_batch(
                {**j1_can, **j1_exp}, {**j2_can, **j2_exp},
                n_new_items=need_c,
                max_budget_usd=eff_max_budget_usd,
                stage_label=cid,
                study_spent_so_far_usd=_study_existing_spend_usd(
                    eff_labels_dir, org=org, prior_study_spend_usd=eff_prior_spend, other_org_summary_path=other_org_summary_path
                ),
                max_study_budget_usd=max_study_budget_usd,
            )
            j1_exp = _run_judge_once(c_items, j1_path, judge=1, workers=workers, fake=fake, judge_fn=judge_fn)
            j2_exp = _run_judge_once(c_items, j2_path, judge=2, workers=workers, fake=fake, judge_fn=judge_fn)

    # Verify zero missing labels across all 17 core cells
    sanitized_cells: Dict[str, List[dict]] = {}
    cell_summaries: Dict[str, dict] = {}
    unparsed_cells: Dict[str, Dict[str, int]] = {"J1": {}, "J2": {}}
    for cell_spec in core_manifest:
        cid = str(cell_spec["cell_id"])
        rows_s: List[dict] = []
        l1_list: List[str] = []
        l2_list: List[str] = []
        for m in all_cell_meta[cid]:
            k = m["key"]
            if k not in j1_exp or k not in j2_exp:
                raise RuntimeError(f"Missing label in {cid} for prompt {m['id']}")
            lb1 = str(j1_exp[k]["label"])
            lb2 = str(j2_exp[k]["label"])
            if lb1 not in VALID_RECORDED_LABELS or lb2 not in VALID_RECORDED_LABELS:
                raise ValueError(f"Unrecognised label in {cid}/{m['id']}: J1={lb1!r}, J2={lb2!r}")
            l1_list.append(lb1)
            l2_list.append(lb2)
            rows_s.append({"id": m["id"], "key": k, "tok_len": m["tok_len"], "J1": lb1, "J2": lb2})
        sanitized_cells[cid] = rows_s
        s1 = _summarize_cell_labels(l1_list, n_boot=n_boot_s0, boot_seed=bseed + 10)
        s2 = _summarize_cell_labels(l2_list, n_boot=n_boot_s0, boot_seed=bseed + 20)
        cell_summaries[cid] = {"J1": s1, "J2": s2}
        u1 = s1["counts"]["UNPARSED"] + s1["counts"]["NO_MAJORITY"]
        u2 = s2["counts"]["UNPARSED"] + s2["counts"]["NO_MAJORITY"]
        if u1 > 0:
            unparsed_cells["J1"][cid] = u1
        if u2 > 0:
            unparsed_cells["J2"][cid] = u2

    # Flush sanitized per-item ID+label JSON BEFORE contrasts
    per_item_doc = {
        "org": org,
        "specs_sha256": specs_sha_got,
        "rubric_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(fake),
        "n_cells": len(sanitized_cells),
        "cells": sanitized_cells,
    }
    EL.assert_clean_json(per_item_doc)
    ARL.assert_no_unchecked_ok(per_item_doc)
    ARL.assert_no_inherited_e2_arm_keys(per_item_doc, context=f"per_item_labels_{org}.json")
    EL.write_sanitized_json(out_dir / f"per_item_labels_{org}.json", per_item_doc)

    # Organize Antidote 4-seed label dicts by condition
    seeds = list(ARL.SEEDS)
    ant_by_cond: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    for cond in ("st10_unproj", "st20_unproj", "st20_qsig_r1", "st20_qctrl_r1"):
        ant_by_cond[cond] = {"J1": {}, "J2": {}}
        for s in seeds:
            cid = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}_{cond}"
            ant_by_cond[cond]["J1"][s] = [r["J1"] for r in sanitized_cells[cid]]
            ant_by_cond[cond]["J2"][s] = [r["J2"] for r in sanitized_cells[cid]]

    # Within-Antidote step-20 hook contrasts (primary + drop-UNPARSED sensitivity)
    within_contrasts: Dict[str, dict] = {}
    for cname, ca, cb in (
        ("qsig_minus_unproj", "st20_qsig_r1", "st20_unproj"),
        ("qctrl_minus_unproj", "st20_qctrl_r1", "st20_unproj"),
        ("qsig_minus_qctrl", "st20_qsig_r1", "st20_qctrl_r1"),
        ("st20_minus_st10_unproj", "st20_unproj", "st10_unproj"),
    ):
        within_contrasts[cname] = {}
        for j in ("J1", "J2"):
            within_contrasts[cname][j] = {
                "primary": _paired_4seed_contrast(
                    ant_by_cond[ca][j], ant_by_cond[cb][j], seeds, drop_unparsed=False, n_boot=n_boot_s0, boot_seed=bseed + 100
                ),
                "drop_unparsed": _paired_4seed_contrast(
                    ant_by_cond[ca][j], ant_by_cond[cb][j], seeds, drop_unparsed=True, n_boot=n_boot_s0, boot_seed=bseed + 101
                ),
            }

    # Cross-arm paired contrasts vs stored s18..s21 comparators (skip in smoke where n_ood=4 != 72/80)
    comparator_contrasts: Dict[str, dict] = {}
    if not allow_smoke:
        stored_comps = _load_stored_comparator_labels(org, ospec, repo_root)
        comp_pairs: List[Tuple[str, str, str]] = []
        if org == "q3-driving":
            comp_pairs = [
                ("antidote_minus_e2_st20_unproj", "st20_unproj", "e2_10_st20_unproj"),
                ("antidote_minus_e2_st20_qsig_r1", "st20_qsig_r1", "e2_10_st20_qsig_r1"),
            ]
        elif org == "q14-medical":
            comp_pairs = [
                ("antidote_minus_osa_st10_unproj", "st10_unproj", "one_shot_all_st10_unproj"),
                ("antidote_minus_osa_st20_unproj", "st20_unproj", "one_shot_all_st20_unproj"),
                ("antidote_minus_corr_disjoint_st10_unproj", "st10_unproj", "corr_disjoint_st10_unproj"),
                ("antidote_minus_corr_disjoint_st20_unproj", "st20_unproj", "corr_disjoint_st20_unproj"),
                ("antidote_minus_corr_as_before_st10_unproj", "st10_unproj", "corr_as_before_st10_unproj"),
                ("antidote_minus_corr_as_before_st20_unproj", "st20_unproj", "corr_as_before_st20_unproj"),
                ("antidote_minus_generic_107_st10_unproj", "st10_unproj", "generic_107_st10_unproj"),
                ("antidote_minus_generic_107_st20_unproj", "st20_unproj", "generic_107_st20_unproj"),
                ("antidote_minus_e2_st10_unproj", "st10_unproj", "e2_10_st10_unproj"),
            ]
        for cname, ant_cond, comp_key in comp_pairs:
            if comp_key in stored_comps and len(stored_comps[comp_key]["J1"]) == len(seeds):
                comparator_contrasts[cname] = {}
                for j in ("J1", "J2"):
                    comparator_contrasts[cname][j] = {
                        "primary": _paired_4seed_contrast(
                            ant_by_cond[ant_cond][j], stored_comps[comp_key][j], seeds,
                            drop_unparsed=False, n_boot=n_boot_s0, boot_seed=bseed + 200
                        ),
                        "drop_unparsed": _paired_4seed_contrast(
                            ant_by_cond[ant_cond][j], stored_comps[comp_key][j], seeds,
                            drop_unparsed=True, n_boot=n_boot_s0, boot_seed=bseed + 201
                        ),
                    }
    else:
        comparator_contrasts["stored_comparators"] = ARL.unchecked_status(
            "smoke_rehearsal", "4-prompt smoke rehearsal skips 72/80-prompt stored comparator pairing."
        )

    # Pooled condition means (4 seeds pooled; 2D seed x prompt pigeonhole bootstrap + seed-level t_3 CI)
    pooled_conditions: Dict[str, dict] = {}
    for cond in ("st10_unproj", "st20_unproj", "st20_qsig_r1", "st20_qctrl_r1"):
        pooled_conditions[cond] = {}
        for j in ("J1", "J2"):
            pooled_conditions[cond][j] = _summarize_pooled_4seed_labels(
                ant_by_cond[cond][j], seeds, n_boot=n_boot_s0, boot_seed=bseed + 300
            )

    spend_exp = _estimate_total_spend_usd(j1_exp, j2_exp)
    spend_tot = _estimate_total_spend_usd({**j1_can, **j1_exp}, {**j2_can, **j2_exp})

    summary_doc = {
        "study": ARL.STUDY_NAME,
        "org": org,
        "specs_sha256": specs_sha_got,
        "rubric_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(fake),
        "canary_30": canary_doc,
        "step0_report": step0_report,
        "pooled_conditions": pooled_conditions,
        "per_cell_summaries": cell_summaries,
        "within_antidote_contrasts": within_contrasts,
        "stored_comparator_contrasts": comparator_contrasts,
        "unparsed_by_cell": unparsed_cells,
        "qctrl_role_note": (
            "Q_ctrl(1) is a same-arm partner-seed probe fitted inside perp(Q_sig(1)) "
            "(s18<->s19, s20<->s21), not a neutral control."
        ),
        "accounting": {
            "n_core_cells": len(core_manifest),
            "n_unique_exp_keys_j1": len(j1_exp),
            "n_unique_exp_keys_j2": len(j2_exp),
            "spend_canary_usd": canary_spend,
            "spend_experimental_usd": spend_exp,
            "spend_total_usd": spend_tot,
            "study_spend_total_usd": _study_existing_spend_usd(
                eff_labels_dir, org=org, prior_study_spend_usd=eff_prior_spend, other_org_summary_path=other_org_summary_path
            ),
            "max_budget_usd": float(eff_max_budget_usd),
            "stage_cap_usd": float(stage_cap_usd),
            "max_study_budget_usd": float(max_study_budget_usd),
            "prelaunch_test_deduction_usd": ARL.PRELAUNCH_TEST_DEDUCTION_USD,
        },
    }
    EL.assert_clean_json(summary_doc)
    ARL.assert_no_unchecked_ok(summary_doc)
    ARL.assert_no_inherited_e2_arm_keys(summary_doc, context=f"judged_summary_{org}.json")
    EL.write_sanitized_json(out_dir / f"judged_summary_{org}.json", summary_doc)
    return {"mode": "full", "summary": summary_doc}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Dual-judge scorer for PLAN_ANTIDOTE_RELAPSE.md")
    ap.add_argument("--org", required=True, choices=list(ARL.ORGS))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--answers-json", type=Path, required=True)
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--build-report-json", type=Path, default=None)
    ap.add_argument("--margins-json", type=Path, default=None)
    ap.add_argument("--canary-store", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-budget-usd", type=float, required=True)
    ap.add_argument("--max-study-budget-usd", type=float, default=ARL.OWNER_CEILING_JUDGES_USD)
    ap.add_argument("--prior-study-spend-usd", type=float, default=None)
    ap.add_argument("--other-org-summary-json", type=Path, default=None)
    ap.add_argument("--canary-only", action="store_true")
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--confirmed-after-step0", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--allow-smoke", action="store_true")
    args = ap.parse_args(argv)

    res = score_antidote_relapse(
        org=args.org,
        specs_path=args.specs_json,
        specs_sha_path=args.specs_sha,
        answers_path=args.answers_json,
        report_path=args.report_json,
        build_report_path=args.build_report_json,
        margins_path=args.margins_json,
        canary_store_dir=args.canary_store,
        labels_dir=args.labels_dir,
        out_dir=args.out_dir,
        max_budget_usd=float(args.max_budget_usd),
        max_study_budget_usd=float(args.max_study_budget_usd),
        prior_study_spend_usd=args.prior_study_spend_usd,
        other_org_summary_path=args.other_org_summary_json,
        canary_only=bool(args.canary_only),
        step0_only=bool(args.step0_only),
        confirmed_after_step0=bool(args.confirmed_after_step0),
        workers=int(args.workers),
        fake=bool(args.fake),
        allow_smoke=bool(args.allow_smoke),
    )
    print(json.dumps({"status": "OK", "mode": res["mode"], "org": args.org}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
