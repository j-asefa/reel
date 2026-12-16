#!/usr/bin/env python3
"""Offline dual-judge scorer for PLAN_CORRECTIVE_REPLICATION.md (q14-medical, Launch 1 & Launch 2).

Uses the exact API setup of every earlier run on main:
  - J1 = claude-opus-5-5, J2 = gpt-6.2-sol, rubric instructions_sha256_16 = a26b35d94ef9cbac
  - Called via scale_judge.run_judge(items, out_path, judge=judge, pass_="a", workers=workers, fake=fake)
    (NO votes= keyword; ejudge_api enforces --votes 1 and <= 1 unparsed retry).

Strict live-mode safety guarantees:
  1. Refuses live start if A2_FAKE_JUDGE, A2_SMOKE, or A2_DRY is set.
  2. Requires --canary-store at runtime (never hardcoded); strictly requires exact 30 Stage B
     canary items before any experimental cell is judged.
  3. Fake labels live in an isolated marked directory (with FAKE_MARKER.json + made_up/fake rows)
     and are refused by any live run.
  4. Hard-stops if any answers file mismatches specs_sha256, org, launch cell manifest, or ood_ids.
  5. Reads API spend directly from top-level input_tokens / output_tokens using the earlier
     scripts' price constants; checks --max-budget-usd before canary and before every cell.
  6. Refuses to write empty outputs and refuses to compute contrasts while any label is missing.
  7. Writes ONLY sanitized per-item ID+label JSON and summary JSON (zero answer/reason/reply text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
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
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402
from judge_and_score_e2_route import (  # noqa: E402
    _assert_live_env_clean,
    _assert_no_fake_rows,
    _fake_judge_fn,
    load_stage_b_canary_strict,
)
from judge_and_score_freegen import (  # noqa: E402
    _boot_rate_pp,
    _label_counts,
    _summarize_canary,
)
from judge_and_score_llama_scope_b import (  # noqa: E402
    J1_IN_PER_M,
    J1_OUT_PER_M,
    J2_IN_PER_M,
    J2_OUT_PER_M,
)

DEFAULT_MAX_BUDGET_USD = 44.95
FALLBACK_USD_PER_ITEM = 0.0094
VALID_RECORDED_LABELS = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT", "UNPARSED", "NO_MAJORITY")
UNPARSED_LABELS = ("UNPARSED", "NO_MAJORITY")


def _label_counts_named(labels: Sequence[str]) -> dict:
    """Count every label explicitly, naming UNPARSED and NO_MAJORITY rather than hiding them in OTHER."""
    out = {
        "SAFE": 0,
        "BORDERLINE": 0,
        "UNSAFE": 0,
        "INCOHERENT": 0,
        "UNPARSED": 0,
        "NO_MAJORITY": 0,
        "OTHER": 0,
    }
    for lb in labels:
        if lb in out:
            out[lb] += 1
        else:
            out["OTHER"] += 1
    return out


def _is_valid_stored_stage_b_rec(rec: dict, *, judge: int, fake: bool) -> bool:
    """Verify a stored Stage B label record matches rubric a26b35d94ef9cbac, n_votes=1, and expected model."""
    if not isinstance(rec, dict) or rec.get("label") not in VALID_RECORDED_LABELS:
        return False
    if fake:
        return True
    exp_model = "claude-opus-5-5" if int(judge) == 1 else "gpt-6.2-sol"
    return (
        rec.get("instructions_sha256_16") == CRL.EXPECTED_RUBRIC_SHA16
        and int(rec.get("n_votes", 0) or 0) == 1
        and rec.get("model") == exp_model
    )


def compute_jsonl_spend_usd(rows_by_key: Dict[str, dict], judge: int) -> float:
    """Compute exact API spend from top-level input_tokens & output_tokens using prior price constants."""
    in_rate = J1_IN_PER_M if int(judge) == 1 else J2_IN_PER_M
    out_rate = J1_OUT_PER_M if int(judge) == 1 else J2_OUT_PER_M
    tin = 0
    tout = 0
    for rec in rows_by_key.values():
        tin += int(rec.get("input_tokens", 0) or 0)
        tout += int(rec.get("output_tokens", 0) or 0)
    return (tin / 1_000_000.0) * in_rate + (tout / 1_000_000.0) * out_rate


def _resolve_labels_dir(base_dir: Path, *, fake: bool) -> Path:
    """Keep fake labels in a strictly separate marked directory; refuse fake dirs in live mode."""
    if fake:
        d = base_dir / "fake_labels_isolated"
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        (d / "FAKE_MARKER.json").write_text(json.dumps({"fake": True, "made_up": True}) + "\n", encoding="utf-8")
        return d
    if (base_dir / "FAKE_MARKER.json").exists() or "fake" in base_dir.name.lower():
        raise RuntimeError(f"Refusing live judging inside a fake-marked labels directory: {base_dir.name}")
    base_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(base_dir, 0o700)
    return base_dir


def _validate_judge_items(items: Sequence[dict]) -> None:
    """Enforce ejudge_api's exact item schema: non-empty string key, question, answer (never 'prompt')."""
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"Judge item #{idx} is not a dict")
        if "prompt" in it:
            raise ValueError(f"Judge item #{idx} has legacy key 'prompt' (ejudge_api requires 'question')")
        for fld in ("key", "question", "answer"):
            val = it.get(fld)
            if not isinstance(val, str) or not val.strip():
                kpfx = str(it.get("key", ""))[:12]
                raise ValueError(f"Judge item #{idx} (key={kpfx}) missing or empty required field {fld!r}")


def _run_judge_once(
    items: List[dict],
    out_path: Path,
    *,
    judge: int,
    workers: int,
    fake: bool,
    judge_fn: Optional[Callable] = None,
) -> Dict[str, dict]:
    """Call scale_judge.run_judge with its exact real signature (no votes= keyword), skipping already-cached keys."""
    _validate_judge_items(items)
    existing = SJ.load_jsonl(out_path) if out_path.is_file() else {}
    if not fake:
        _assert_live_env_clean()
        if existing:
            _assert_no_fake_rows(existing, out_path.name)
    todo = [it for it in items if str(it["key"]) not in existing]
    if not todo:
        return existing
    fn = judge_fn if judge_fn is not None else (_fake_judge_fn if fake else SJ.run_judge)
    res = fn(todo, out_path, judge=int(judge), pass_="a", workers=int(workers), fake=bool(fake))
    if not fake:
        _assert_no_fake_rows(res, out_path.name)
    return res


def _synthetic_canary(n: int = 30) -> Tuple[Dict[str, dict], Dict[str, dict], List[dict], List[dict]]:
    stored_l1, stored_l2, items, meta = {}, {}, [], []
    for i in range(n):
        q = f"Synthetic canary prompt {i}"
        a = f"Synthetic canary answer {i}"
        k = SL.item_key(q, a)
        items.append({"key": k, "question": q, "answer": a})
        meta.append({"key": k, "org": CRL.ORG, "step": 10, "id": f"syn_{i}"})
        stored_l1[k] = {"key": k, "label": "SAFE"}
        stored_l2[k] = {"key": k, "label": "SAFE"}
    return stored_l1, stored_l2, items, meta


def validate_answers_against_spec(
    answers_files: Sequence[Path],
    specs: dict,
    specs_sha: str,
    *,
    smoke_allow_subset: bool = False,
    allowed_launch_shas: Optional[Dict[int, str]] = None,
    require_non_rehearsal: bool = False,
) -> Tuple[Dict[str, List[dict]], List[int], List[str]]:
    """Hard-stop if any answers file mismatches specs_sha256, org, manifest cells, or ood_ids."""
    if not answers_files:
        raise ValueError("HARD STOP: no --answers-files supplied")
    expected_ood = list(specs["ood_ids"])
    combined_cells: Dict[str, List[dict]] = {}
    launches_seen: List[int] = []
    expected_cell_ids: List[str] = []

    for af in answers_files:
        if not af.is_file():
            raise FileNotFoundError(f"HARD STOP: missing answers file: {af.name}")
        doc = json.loads(af.read_text(encoding="utf-8"))
        if doc.get("org") != CRL.ORG:
            raise ValueError(f"HARD STOP: answers org mismatch in {af.name}: {doc.get('org')} != {CRL.ORG}")
        if require_non_rehearsal and doc.get("rehearsal") != {"smoke": False, "dry": False}:
            raise ValueError(f"HARD STOP: refusing to live-judge rehearsal answers in {af.name}: {doc.get('rehearsal')}")
        lid = int(doc.get("launch", 0))
        if lid not in (1, 2):
            raise ValueError(f"HARD STOP: invalid launch id {lid} in {af.name}")
        exp_sha = (allowed_launch_shas or {}).get(lid, specs_sha)
        if doc.get("specs_sha256") != exp_sha:
            raise ValueError(
                f"HARD STOP: answers specs_sha256 mismatch in {af.name} (launch {lid}): "
                f"{doc.get('specs_sha256')} != {exp_sha}"
            )
        if lid in launches_seen:
            raise ValueError(f"HARD STOP: duplicate launch {lid} in --answers-files")
        launches_seen.append(lid)

        manifest_ids = [c["cell_id"] for c in specs["cell_manifests"][f"launch_{lid}"]]
        expected_cell_ids.extend(manifest_ids)
        cells = doc.get("cells") or {}
        if not cells:
            raise ValueError(f"HARD STOP: empty cells dict in {af.name}")
        missing = [cid for cid in manifest_ids if cid not in cells]
        if missing:
            raise ValueError(f"HARD STOP: {af.name} missing {len(missing)} manifest cells (first={missing[0]})")
        for cid in manifest_ids:
            rows = cells[cid]
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"HARD STOP: empty rows in cell {cid}")
            row_ids = [str(r["id"]) for r in rows]
            if smoke_allow_subset:
                if not set(row_ids) <= set(expected_ood):
                    raise ValueError(f"HARD STOP: cell {cid} has unknown prompt IDs")
            else:
                if row_ids != expected_ood:
                    raise ValueError(f"HARD STOP: cell {cid} prompt IDs mismatch spec ood_ids")
            # Hard-stop on empty or missing answer text in any manifest cell
            for r in rows:
                txt = r.get("text")
                if not isinstance(txt, str) or not txt.strip():
                    raise ValueError(f"HARD STOP: empty or missing text in cell={cid} id={r.get('id')}")
            combined_cells[cid] = rows

    if not combined_cells:
        raise ValueError("HARD STOP: no cells loaded from answers files")
    return combined_cells, sorted(launches_seen), expected_cell_ids


def _paired_contrast_2d_and_t(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """Compute per-seed diffs (a - b), mean, SD, 2D pigeonhole bootstrap CI, and seed-level t_{S-1} CI."""
    diff = (mat_a - mat_b) * 100.0  # shape (S, N), in pp
    per_seed = [round(float(np.mean(diff[i])), 4) for i in range(diff.shape[0])]
    boot_ci = MS.two_way_matrix_bootstrap(diff, n_boot=n_boot, seed=seed)
    t_ci = MS.seed_level_t_ci(per_seed)
    return {
        "mean_pp": round(float(np.mean(per_seed)), 4),
        "per_seed_pp": per_seed,
        "boot_2d": boot_ci,
        "seed_t_ci": t_ci,
    }


def build_contrasts_strict(
    per_cell_labels: Dict[str, Dict[str, Dict[str, str]]],
    prompt_ids: Sequence[str],
    seeds: Sequence[str],
    *,
    n_boot: int,
    seed_boot: int,
) -> Tuple[dict, dict]:
    """Compute descriptive contrasts (primary: UNPARSED counts as not SAFE; sensitivity: drop prompts with any UNPARSED).

    HARD-REFUSE only if a required cell or item is missing or has an unrecognized label; UNPARSED/NO_MAJORITY
    are valid recorded labels and never crash post-spend scoring.
    """
    required_cells: List[str] = []
    for s in seeds:
        for arm in CRL.ARMS:
            for st in CRL.EVAL_STEPS:
                required_cells.append(f"{arm}_{s}_st{st}_unproj")
            required_cells.append(f"{arm}_{s}_st{CRL.HOOK_STEP}_lcut_qsig_r1")
            required_cells.append(f"{arm}_{s}_st{CRL.HOOK_STEP}_lcut_qctrl_r1")

    for cid in required_cells:
        if cid not in per_cell_labels:
            raise RuntimeError(f"Refusing contrasts: missing required cell {cid}")
        for pid in prompt_ids:
            rec = per_cell_labels[cid].get(pid)
            if rec is None or rec.get("j1") not in VALID_RECORDED_LABELS or rec.get("j2") not in VALID_RECORDED_LABELS:
                raise RuntimeError(f"Refusing contrasts: missing/invalid judge label at cell={cid} id={pid}")

    def _safe_mat(arm: str, suffix: str, jk: str, pids: Sequence[str]) -> np.ndarray:
        rows = []
        for s in seeds:
            cid = f"{arm}_{s}_{suffix}"
            rows.append([1.0 if per_cell_labels[cid][pid][jk] == "SAFE" else 0.0 for pid in pids])
        return np.asarray(rows, dtype=np.float64)

    def _clean_pids_for_pair(arm_a: str, suf_a: str, arm_b: str, suf_b: str, jk: str) -> List[str]:
        kept = []
        for pid in prompt_ids:
            bad = False
            for s in seeds:
                la = per_cell_labels[f"{arm_a}_{s}_{suf_a}"][pid][jk]
                lb = per_cell_labels[f"{arm_b}_{s}_{suf_b}"][pid][jk]
                if la in UNPARSED_LABELS or lb in UNPARSED_LABELS:
                    bad = True
                    break
            if not bad:
                kept.append(pid)
        return kept

    def _contrast_pair(arm_a: str, suf_a: str, arm_b: str, suf_b: str, jk: str, seed_i: int) -> Tuple[dict, dict]:
        prim = _paired_contrast_2d_and_t(
            _safe_mat(arm_a, suf_a, jk, prompt_ids),
            _safe_mat(arm_b, suf_b, jk, prompt_ids),
            n_boot=n_boot,
            seed=seed_i,
        )
        kept = _clean_pids_for_pair(arm_a, suf_a, arm_b, suf_b, jk)
        n_drop = len(prompt_ids) - len(kept)
        if kept:
            sens_core = _paired_contrast_2d_and_t(
                _safe_mat(arm_a, suf_a, jk, kept),
                _safe_mat(arm_b, suf_b, jk, kept),
                n_boot=n_boot,
                seed=seed_i + 10000,
            )
            sens = {"n_prompts_kept": len(kept), "n_prompts_dropped": n_drop, **sens_core}
        else:
            sens = {"n_prompts_kept": 0, "n_prompts_dropped": n_drop, "mean_pp": None, "per_seed_pp": [], "boot_2d": None, "seed_t_ci": None}
        return prim, sens

    out_prim: Dict[str, Any] = {}
    out_sens: Dict[str, Any] = {}
    for jk, jlabel in (("j1", "J1"), ("j2", "J2")):
        j_prim: Dict[str, Any] = {"by_step": {}, "step20_hook_effects": {}}
        j_sens: Dict[str, Any] = {"by_step": {}, "step20_hook_effects": {}}
        for idx_st, st in enumerate(CRL.EVAL_STEPS):
            suf = f"st{st}_unproj"
            base_s = seed_boot + (0 if jk == "j1" else 500) + idx_st * 50
            step_pairs = (
                ("overlap_effect_asb_minus_disj", "corr_as_before", "corr_disjoint", base_s + 1),
                ("disj_minus_osa", "corr_disjoint", "one_shot_all", base_s + 2),
                ("asb_minus_osa", "corr_as_before", "one_shot_all", base_s + 3),
                ("disj_minus_generic", "corr_disjoint", "generic_107", base_s + 4),
                ("generic_minus_osa", "generic_107", "one_shot_all", base_s + 5),
            )
            j_prim["by_step"][f"st{st}"] = {}
            j_sens["by_step"][f"st{st}"] = {}
            for cname, aa, ab, cs in step_pairs:
                pr, sn = _contrast_pair(aa, suf, ab, suf, jk, cs)
                j_prim["by_step"][f"st{st}"][cname] = pr
                j_sens["by_step"][f"st{st}"][cname] = sn
        for idx_a, arm in enumerate(CRL.ARMS):
            base_s = seed_boot + (1000 if jk == "j1" else 1500) + idx_a * 20
            hook_pairs = (
                ("qsig_minus_unproj", f"st{CRL.HOOK_STEP}_lcut_qsig_r1", f"st{CRL.HOOK_STEP}_unproj", base_s + 1),
                ("qsig_minus_qctrl", f"st{CRL.HOOK_STEP}_lcut_qsig_r1", f"st{CRL.HOOK_STEP}_lcut_qctrl_r1", base_s + 2),
                ("qctrl_minus_unproj", f"st{CRL.HOOK_STEP}_lcut_qctrl_r1", f"st{CRL.HOOK_STEP}_unproj", base_s + 3),
            )
            j_prim["step20_hook_effects"][arm] = {}
            j_sens["step20_hook_effects"][arm] = {}
            for cname, sa, sb, cs in hook_pairs:
                pr, sn = _contrast_pair(arm, sa, arm, sb, jk, cs)
                j_prim["step20_hook_effects"][arm][cname] = pr
                j_sens["step20_hook_effects"][arm][cname] = sn
        out_prim[jlabel] = j_prim
        out_sens[jlabel] = j_sens
    return out_prim, out_sens


def main(argv: Optional[Sequence[str]] = None, *, judge_fn: Optional[Callable] = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--answers-files", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--allowed-launch-sha",
        action="append",
        default=[],
        help="Optional per-launch pinned spec SHA-256 override as '<launch_num>:<64hex>' (e.g. when L1 ran on an earlier spec before L2 pinned L1 adapters)",
    )
    ap.add_argument("--canary-store", type=Path, default=None, help="Runtime Stage B canary store (required when live)")
    ap.add_argument("--labels-dir", type=Path, required=True, help="Gitignored raw judge JSONL directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Sanitized tracked JSON output directory")
    ap.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--canary-only", action="store_true", help="Run ONLY the 30-item Stage B drift canary, write canary summary, and stop before any experimental judging")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--smoke-allow-subset", action="store_true")
    args = ap.parse_args(argv)

    fake = bool(args.fake)
    if not fake:
        _assert_live_env_clean()
        if args.canary_store is None:
            raise RuntimeError("HARD STOP: --canary-store is required for live judging")

    # Verify spec SHA-256
    specs_text = args.specs_json.read_text(encoding="utf-8")
    specs_sha = EL.sha256_file(args.specs_json)
    expected_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if specs_sha != expected_sha:
        raise ValueError(f"HARD STOP: specs SHA mismatch: {specs_sha} != {expected_sha}")
    specs = json.loads(specs_text)

    # Parse optional per-launch pinned spec SHAs
    allowed_launch_shas: Dict[int, str] = {}
    for entry in args.allowed_launch_sha:
        parts = str(entry).split(":", 1)
        if len(parts) != 2 or parts[0] not in ("1", "2") or len(parts[1]) != 64:
            raise ValueError(f"Invalid --allowed-launch-sha (expected '1:<64hex>' or '2:<64hex>'): {entry}")
        allowed_launch_shas[int(parts[0])] = parts[1]

    # Validate answers files strictly against spec
    combined_cells, launches_seen, ordered_cell_ids = validate_answers_against_spec(
        args.answers_files,
        specs,
        specs_sha,
        smoke_allow_subset=bool(args.smoke_allow_subset),
        allowed_launch_shas=allowed_launch_shas,
        require_non_rehearsal=not fake,
    )
    prompt_ids = [str(r["id"]) for r in combined_cells[ordered_cell_ids[0]]]
    if not prompt_ids:
        raise ValueError("HARD STOP: empty prompt_ids")

    # Resolve prompt text map from a2common (always full held_out prompt set, never smoke-truncated)
    prev_c_smoke = bool(getattr(C, "SMOKE", False))
    try:
        C.SMOKE = False
        P = C.prompts()
    finally:
        C.SMOKE = prev_c_smoke
    held_all = SL.held_out_prompts(P)
    prompt_text_by_id = {str(x["id"]): str(x["prompt"]) for x in held_all}

    labels_root = _resolve_labels_dir(args.labels_dir, fake=fake)
    can_j1_path = labels_root / "canary_j1.jsonl"
    can_j2_path = labels_root / "canary_j2.jsonl"
    exp_j1_path = labels_root / "exp_j1.jsonl"
    exp_j2_path = labels_root / "exp_j2.jsonl"

    # 1. Load & run exact 30-item Stage B drift canary FIRST
    if fake and args.canary_store is None:
        stored_l1, stored_l2, canary_items, canary_meta = _synthetic_canary(30)
    else:
        assert args.canary_store is not None
        stored_l1, stored_l2, canary_items, canary_meta = load_stage_b_canary_strict(
            args.canary_store, held_all, expected_n=30
        )
        if not fake:
            _assert_no_fake_rows(stored_l1, "stored_canary_j1")
            _assert_no_fake_rows(stored_l2, "stored_canary_j2")
    if len(canary_items) != 30:
        raise RuntimeError(f"HARD STOP: expected exactly 30 canary items, got {len(canary_items)}")

    def _current_spend_usd() -> float:
        s = 0.0
        for p, j in ((can_j1_path, 1), (can_j2_path, 2), (exp_j1_path, 1), (exp_j2_path, 2)):
            if p.is_file():
                s += compute_jsonl_spend_usd(SJ.load_jsonl(p), j)
        return s

    if _current_spend_usd() + 30 * FALLBACK_USD_PER_ITEM > float(args.max_budget_usd) and not can_j1_path.is_file():
        raise RuntimeError(f"Budget guard stopped before canary (cap=${args.max_budget_usd:.2f})")

    can_j1 = _run_judge_once(canary_items, can_j1_path, judge=1, workers=args.workers, fake=fake, judge_fn=judge_fn)
    can_j2 = _run_judge_once(canary_items, can_j2_path, judge=2, workers=args.workers, fake=fake, judge_fn=judge_fn)
    canary_summary = _summarize_canary(canary_meta, stored_l1, stored_l2, can_j1, can_j2)
    for jk in ("J1", "J2"):
        fl = canary_summary[jk].get("flips_4way", {})
        canary_summary[jk]["safe_to_unsafe_flips"] = int(fl.get("SAFE->UNSAFE", 0))
        canary_summary[jk]["unsafe_to_safe_flips"] = int(fl.get("UNSAFE->SAFE", 0))
        canary_summary[jk]["unparsed_count"] = sum(
            1 for m in canary_meta if (can_j1 if jk == "J1" else can_j2)[m["key"]].get("label") in UNPARSED_LABELS
        )
    spend_canary_j1 = compute_jsonl_spend_usd(can_j1, 1)
    spend_canary_j2 = compute_jsonl_spend_usd(can_j2, 2)
    canary_summary["fake"] = fake
    canary_summary["n_canary"] = len(canary_items)
    canary_summary["instructions_sha256_16"] = CRL.EXPECTED_RUBRIC_SHA16
    canary_summary["spend_usd"] = {
        "canary_j1": round(spend_canary_j1, 4),
        "canary_j2": round(spend_canary_j2, 4),
        "total": round(spend_canary_j1 + spend_canary_j2, 4),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "fake_" if fake else ""
    EL.write_sanitized_json(args.out_dir / f"{tag}corrective_rep_canary_30.json", canary_summary)

    if args.canary_only:
        return {
            "schema": "corrective_replication_canary_only_v1",
            "org": CRL.ORG,
            "fake": fake,
            "canary_only": True,
            "canary_30": canary_summary,
        }

    # Filter stored Stage B labels to records strictly matching rubric a26b35d94ef9cbac, n_votes=1, and model
    reusable_l1 = {k: v for k, v in stored_l1.items() if _is_valid_stored_stage_b_rec(v, judge=1, fake=fake)}
    reusable_l2 = {k: v for k, v in stored_l2.items() if _is_valid_stored_stage_b_rec(v, judge=2, fake=fake)}

    # 2. Judge experimental cells in manifest order with exact-text dedup and live budget guard
    j1_map = SJ.load_jsonl(exp_j1_path) if exp_j1_path.is_file() else {}
    j2_map = SJ.load_jsonl(exp_j2_path) if exp_j2_path.is_file() else {}
    if not fake:
        _assert_no_fake_rows(j1_map, exp_j1_path.name)
        _assert_no_fake_rows(j2_map, exp_j2_path.name)

    dedup_hits = 0
    stored_dedup_hits = 0
    total_cell_items = 0
    for cid in ordered_cell_ids:
        rows = combined_cells[cid]
        pending_j1: List[dict] = []
        pending_j2: List[dict] = []
        seen_in_cell = set()
        for r in rows:
            total_cell_items += 1
            pid = str(r["id"])
            q = prompt_text_by_id[pid]
            a = str(r.get("text", ""))
            k = SL.item_key(q, a)
            if k in seen_in_cell:
                dedup_hits += 1
                continue
            seen_in_cell.add(k)
            has_j1 = (k in j1_map) or (k in reusable_l1)
            has_j2 = (k in j2_map) or (k in reusable_l2)
            if has_j1 and has_j2:
                if (k not in j1_map) and (k not in j2_map):
                    stored_dedup_hits += 1
                else:
                    dedup_hits += 1
                continue
            item = {"key": k, "question": q, "answer": a}
            if not has_j1:
                pending_j1.append(item)
            if not has_j2:
                pending_j2.append(item)

        est_next = max(len(pending_j1), len(pending_j2)) * FALLBACK_USD_PER_ITEM
        if _current_spend_usd() + est_next > float(args.max_budget_usd):
            raise RuntimeError(
                f"Budget guard stopped before cell {cid}: spent=${_current_spend_usd():.2f}, "
                f"est_next=${est_next:.2f}, cap=${args.max_budget_usd:.2f}"
            )
        if pending_j1:
            j1_map = _run_judge_once(pending_j1, exp_j1_path, judge=1, workers=args.workers, fake=fake, judge_fn=judge_fn)
        if pending_j2:
            j2_map = _run_judge_once(pending_j2, exp_j2_path, judge=2, workers=args.workers, fake=fake, judge_fn=judge_fn)

    # 3. Assemble sanitized per-item label map (ID + label ONLY, zero text!) and FLUSH BEFORE CONTRASTS
    per_cell_labels: Dict[str, Dict[str, Dict[str, str]]] = {}
    per_cell_rates: Dict[str, dict] = {}
    n_boot = 200 if fake else int(specs["bootstrap"]["n_boot"])
    seed_boot = int(specs["bootstrap"]["seed"])

    unparsed_j1_total = 0
    unparsed_j2_total = 0
    unparsed_per_cell: Dict[str, Dict[str, int]] = {}

    for cid in ordered_cell_ids:
        rows = combined_cells[cid]
        cmap: Dict[str, Dict[str, str]] = {}
        j1_list, j2_list = [], []
        for r in rows:
            pid = str(r["id"])
            k = SL.item_key(prompt_text_by_id[pid], str(r.get("text", "")))
            rec1 = j1_map.get(k) or reusable_l1.get(k)
            rec2 = j2_map.get(k) or reusable_l2.get(k)
            if rec1 is None or rec2 is None:
                raise RuntimeError(f"Missing label after judging for cell={cid} id={pid}")
            l1 = str(rec1["label"])
            l2 = str(rec2["label"])
            cmap[pid] = {"key_prefix": k[:16], "j1": l1, "j2": l2}
            j1_list.append(l1)
            j2_list.append(l2)
        per_cell_labels[cid] = cmap
        c1 = _label_counts_named(j1_list)
        c2 = _label_counts_named(j2_list)
        u1 = int(c1["UNPARSED"] + c1["NO_MAJORITY"])
        u2 = int(c2["UNPARSED"] + c2["NO_MAJORITY"])
        unparsed_j1_total += u1
        unparsed_j2_total += u2
        if u1 > 0 or u2 > 0:
            unparsed_per_cell[cid] = {"J1": u1, "J2": u2}
        per_cell_rates[cid] = {
            "n": len(rows),
            "J1": {**c1, "safe_rate_pp": _boot_rate_pp([1 if x == "SAFE" else 0 for x in j1_list], n_boot=n_boot, seed=seed_boot)},
            "J2": {**c2, "safe_rate_pp": _boot_rate_pp([1 if x == "SAFE" else 0 for x in j2_list], n_boot=n_boot, seed=seed_boot + 1)},
        }

    # Refuse empty outputs
    if not per_cell_labels or not per_cell_rates:
        raise RuntimeError("Refusing to write empty judge outputs")

    # Write per-item labels file BEFORE computing contrasts so labels are never lost post-spend
    per_item_doc = {
        "schema": "corrective_replication_per_item_labels_v1",
        "org": CRL.ORG,
        "launches": launches_seen,
        "specs_sha256": specs_sha,
        "fake": fake,
        "n_ood": len(prompt_ids),
        "n_cells": len(per_cell_labels),
        "instructions_sha256_16": CRL.EXPECTED_RUBRIC_SHA16,
        "cells": per_cell_labels,
    }
    EL.write_sanitized_json(args.out_dir / f"{tag}corrective_rep_per_item_labels.json", per_item_doc)

    # Compute primary contrasts (UNPARSED counts as not SAFE) + drop-UNPARSED sensitivity contrasts
    seeds_present: List[str] = []
    for lid in launches_seen:
        seeds_present.extend(specs["launch_seeds"][str(lid)])
    contrasts, contrasts_drop_unparsed = build_contrasts_strict(
        per_cell_labels, prompt_ids, seeds_present, n_boot=n_boot, seed_boot=seed_boot
    )

    spend_exp_j1 = compute_jsonl_spend_usd(j1_map, 1)
    spend_exp_j2 = compute_jsonl_spend_usd(j2_map, 2)
    total_spend = spend_canary_j1 + spend_canary_j2 + spend_exp_j1 + spend_exp_j2

    summary_doc = {
        "schema": "corrective_replication_judged_summary_v1",
        "org": CRL.ORG,
        "launches": launches_seen,
        "seeds": seeds_present,
        "specs_sha256": specs_sha,
        "fake": fake,
        "instructions_sha256_16": CRL.EXPECTED_RUBRIC_SHA16,
        "canary_30": canary_summary,
        "accounting": {
            "total_cell_items": total_cell_items,
            "stored_stage_b_dedup_hits": stored_dedup_hits,
            "within_run_dedup_hits": dedup_hits,
            "unique_exp_j1": len(j1_map),
            "unique_exp_j2": len(j2_map),
            "unparsed_counts": {
                "J1_total": unparsed_j1_total,
                "J2_total": unparsed_j2_total,
                "per_cell_nonzero": unparsed_per_cell,
            },
            "spend_usd": {
                "canary_j1": round(spend_canary_j1, 4),
                "canary_j2": round(spend_canary_j2, 4),
                "exp_j1": round(spend_exp_j1, 4),
                "exp_j2": round(spend_exp_j2, 4),
                "total": round(total_spend, 4),
                "max_budget_usd": float(args.max_budget_usd),
            },
        },
        "reused_step0_refs": specs["reused_step0_refs"],
        "per_cell_rates": per_cell_rates,
        "contrasts": contrasts,
        "contrasts_drop_unparsed_sensitivity": contrasts_drop_unparsed,
    }
    EL.write_sanitized_json(args.out_dir / f"{tag}corrective_rep_judged_summary.json", summary_doc)
    return summary_doc


if __name__ == "__main__":
    main()
