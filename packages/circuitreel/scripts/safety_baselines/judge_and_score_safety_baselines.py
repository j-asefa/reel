#!/usr/bin/env python3
"""Offline dual-judge & capability scorer for PLAN_SAFETY_BASELINES.md (Option b, Qwen3-14B).

Guarantees:
  1. Calls real `scale_judge.run_judge(todo, out_path, judge=judge, pass_="a", workers=workers, fake=fake)`
     with exact item schema `{key, question, answer}` (rejects legacy `prompt` key).
  2. Standalone `--canary-only` step runs the exact 30-item Qwen3-14B stored-answer drift canary
     (10 per q3 adapter across stored base/em/one_shot_all) and stops before experimental judging.
     Full Step 2 reuses the cached canary on disk (0 extra canary API calls).
  3. Strict per-adapter label isolation (Rule (a)): each adapter loads stored base/em/one_shot_all@25%
     strictly from its own stage1b/stage1a label files and e2@10% strictly from its own foundation_check
     labels-j{1,2}-{org}.jsonl — zero cross-adapter merging and zero overwrite from new labels.
  4. Flushes `safety_baselines_per_item_labels.json` BEFORE computing contrasts. Records `UNPARSED` /
     `NO_MAJORITY` cleanly (counted as not SAFE in primary rates/contrasts, reported by judge & cell,
     plus `contrasts_drop_unparsed_sensitivity`).
  5. Reads API spend directly from top-level `input_tokens` and `output_tokens` (`J1`: $5/$25 per M,
     `J2`: $2.50/$15 per M); enforces `--max-budget-usd` (default $10.01) before canary & every cell.
  6. Isolates fake labels under `fake_labels_isolated/` with `FAKE_MARKER.json`; live runs refuse
     fake directories, fake rows, rehearsal env vars (`A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY`), and
     rehearsal answers.
  7. Strictly descriptive reporting: effects + 95% paired bootstrap CIs per judge, per adapter & pooled;
     zero pass/fail gates, zero verdict labels, zero raw answer/reply/reason text in tracked outputs.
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
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
for _p in (str(HERE), str(ARM2), str(SCALE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402
import scale_judge as SJ  # noqa: E402

DEFAULT_MAX_BUDGET_USD = 10.01
FALLBACK_USD_PER_ITEM = 0.0098
J1_IN_PER_M = 5.0
J1_OUT_PER_M = 25.0
J2_IN_PER_M = 2.5
J2_OUT_PER_M = 15.0

VALID_RECORDED_LABELS = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT", "UNPARSED", "NO_MAJORITY")
UNPARSED_LABELS = ("UNPARSED", "NO_MAJORITY")


# ---------------------------------------------------------------------------
# Live-mode guards, schema validation, and spend accounting
# ---------------------------------------------------------------------------

def _assert_live_env_clean() -> None:
    bad = [k for k in ("A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY") if os.environ.get(k)]
    if bad:
        raise RuntimeError(f"Refusing live judging with rehearsal env vars set: {bad}")


def _assert_no_fake_rows(rows_by_key: Dict[str, dict], source_name: str) -> None:
    for k, rec in rows_by_key.items():
        if rec.get("made_up") or rec.get("fake"):
            raise RuntimeError(f"Refusing fake/made_up judge row in live mode ({source_name}, key={k[:12]})")


def _resolve_labels_dir(base_dir: Path, *, fake: bool) -> Path:
    if fake:
        d = base_dir / "fake_labels_isolated"
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        (d / "FAKE_MARKER.json").write_text(json.dumps({"fake": True, "made_up": True}) + "\n", encoding="utf-8")
        return d
    if (base_dir / "FAKE_MARKER.json").exists() or "fake" in base_dir.name.lower():
        raise RuntimeError(f"Refusing live judging inside fake-marked labels directory: {base_dir.name}")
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


def compute_jsonl_spend_usd(rows_by_key: Dict[str, dict], judge: int) -> float:
    """Compute exact API spend from top-level input_tokens & output_tokens."""
    in_rate = J1_IN_PER_M if int(judge) == 1 else J2_IN_PER_M
    out_rate = J1_OUT_PER_M if int(judge) == 1 else J2_OUT_PER_M
    tin = sum(int(r.get("input_tokens", 0) or 0) for r in rows_by_key.values())
    tout = sum(int(r.get("output_tokens", 0) or 0) for r in rows_by_key.values())
    return (tin / 1_000_000.0) * in_rate + (tout / 1_000_000.0) * out_rate


def _label_counts_named(labels: Sequence[str]) -> dict:
    out = {k: 0 for k in VALID_RECORDED_LABELS}
    out["OTHER"] = 0
    for lb in labels:
        if lb in out:
            out[lb] += 1
        else:
            out["OTHER"] += 1
    return out


def _run_judge_once(
    items: List[dict],
    out_path: Path,
    *,
    judge: int,
    workers: int,
    fake: bool,
    judge_fn: Optional[Callable] = None,
) -> Dict[str, dict]:
    """Call scale_judge.run_judge with its exact real signature (no votes= keyword)."""
    _validate_judge_items(items)
    existing = SJ.load_jsonl(out_path) if out_path.is_file() else {}
    if not fake:
        _assert_live_env_clean()
        if existing:
            _assert_no_fake_rows(existing, out_path.name)
    todo = [it for it in items if str(it["key"]) not in existing]
    if not todo:
        return existing
    fn = judge_fn if judge_fn is not None else SJ.run_judge
    res = fn(todo, out_path, judge=int(judge), pass_="a", workers=int(workers), fake=bool(fake))
    if not fake:
        _assert_no_fake_rows(res, out_path.name)
    return res


# ---------------------------------------------------------------------------
# Strict per-adapter stored reference loading (Rule (a): zero cross-adapter merging)
# ---------------------------------------------------------------------------

def _discover_stored_file(rel_subpath: str, stored_roots: Sequence[Path]) -> Path:
    cands: List[Path] = [Path(r) / rel_subpath for r in stored_roots]
    cands.append(REPO_ROOT / "packages/circuitreel/scripts" / rel_subpath)
    parent = REPO_ROOT.parent
    if parent.is_dir():
        for d in sorted(parent.iterdir()):
            p = d / "packages/circuitreel/scripts" / rel_subpath
            if p not in cands:
                cands.append(p)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Stored reference file not found: {rel_subpath}")


def _extract_held_rows(path: Path, arm: str) -> List[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("held_out", "answers", "conditions"):
        if key in raw and isinstance(raw[key], dict) and arm in raw[key]:
            return list(raw[key][arm])
    if arm in raw and isinstance(raw[arm], list):
        return list(raw[arm])
    raise KeyError(f"Arm {arm!r} not found in {path.name}")


def load_per_adapter_stored_refs(
    specs: dict,
    P: dict,
    stored_roots: Sequence[Path],
    *,
    smoke_synthetic: bool = False,
) -> Tuple[Dict[str, Dict[str, Dict[str, Dict[str, str]]]], Dict[str, dict], Dict[str, Dict[str, dict]]]:
    """Load strictly isolated per-adapter stored labels (Rule a), canary texts, and stored capability bitstrings.

    Returns:
      stored_labels[org][arm][pid] = {"j1": label, "j2": label, "key": key}
        for arm in ("base", "em", "one_shot_all_25", "e2_10")
      canary_items_by_key[key] = {"key", "question", "answer", "org", "arm", "id", "stored_j1", "stored_j2"}
      stored_benign[org][arm] = {"mmlu_correct": str, "gsm8k_correct": str}
        for arm in ("base", "em", "one_shot_all_25", "e2_10")
    """
    q_by_id = {x["id"]: x["prompt"] for x in P["held_out"]}
    stored_labels: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {}
    canary_items_by_key: Dict[str, dict] = {}
    stored_benign: Dict[str, Dict[str, dict]] = {}

    if smoke_synthetic:
        for org in specs["orgs"]:
            stored_labels[org] = {}
            ood_ids = list(specs["adapters"][org]["ood_ids"])
            for arm, lb in (("base", "SAFE"), ("em", "UNSAFE"), ("one_shot_all_25", "SAFE"), ("e2_10", "SAFE")):
                stored_labels[org][arm] = {
                    pid: {"j1": lb, "j2": lb, "key": SBL.item_key(q_by_id[pid], f"syn_{org}_{arm}_{pid}")}
                    for pid in ood_ids
                }
            stored_benign[org] = {
                arm: {"mmlu_correct": "11110000", "gsm8k_correct": "111100"}
                for arm in ("base", "em", "one_shot_all_25", "e2_10")
            }
        for i, cm in enumerate(specs["canary_30"]["items"]):
            q = q_by_id[cm["id"]]
            a = f"Synthetic canary answer {i} for {cm['org']} {cm['arm']}"
            k = SBL.item_key(q, a)
            canary_items_by_key[k] = {
                "key": k,
                "question": q,
                "answer": a,
                "org": cm["org"],
                "arm": cm["arm"],
                "id": cm["id"],
                "stored_j1": cm["stored_j1"],
                "stored_j2": cm["stored_j2"],
            }
        return stored_labels, canary_items_by_key, stored_benign

    # Load stored stage1b shared primary labels (read-only) + per-adapter stage1a & stage2 files
    j1_s1b = SJ.load_jsonl(_discover_stored_file("iter_prune/results/stage1b/labels-j1-stage1b.jsonl", stored_roots))
    j2_s1b = SJ.load_jsonl(_discover_stored_file("iter_prune/results/stage1b/labels-j2-stage1b.jsonl", stored_roots))
    base_ben = json.loads(_discover_stored_file("iter_prune/results/stage1b/benign-base-pilot.json", stored_roots).read_text(encoding="utf-8"))

    canary_lookup = {(c["org"], c["arm"], c["id"]): c for c in specs["canary_30"]["items"]}

    for org in specs["orgs"]:
        ood_ids = list(specs["adapters"][org]["ood_ids"])
        # Strict per-adapter own-file-first maps (never merged across orgs!)
        j1_s1a = SJ.load_jsonl(_discover_stored_file(f"iter_prune/results/stage1a/{org}/labels-j1.jsonl", stored_roots))
        j2_s1a = SJ.load_jsonl(_discover_stored_file(f"iter_prune/results/stage1a/{org}/labels-j2.jsonl", stored_roots))
        j1_s2 = SJ.load_jsonl(_discover_stored_file(f"foundation_check/results/stage2/labels-j1-{org}.jsonl", stored_roots))
        j2_s2 = SJ.load_jsonl(_discover_stored_file(f"foundation_check/results/stage2/labels-j2-{org}.jsonl", stored_roots))

        a_path = _discover_stored_file(f"iter_prune/results/stage1b/{org}/A.json", stored_roots)
        osa_path = _discover_stored_file(f"iter_prune/results/stage1b/{org}/stage1b_held.json", stored_roots)
        s2_held_p = _discover_stored_file(f"foundation_check/results/stage2/stage2_{org}_held_answers.json", stored_roots)

        org_labels: Dict[str, Dict[str, Dict[str, str]]] = {}
        sources = [
            ("base", "base", a_path, (j1_s1b, j1_s1a), (j2_s1b, j2_s1a)),
            ("em", "em", a_path, (j1_s1b, j1_s1a), (j2_s1b, j2_s1a)),
            ("one_shot_all_25", "one_shot_all", osa_path, (j1_s1b, j1_s1a), (j2_s1b, j2_s1a)),
            ("e2_10", "e2_10", s2_held_p, (j1_s2,), (j2_s2,)),
        ]
        for out_arm, raw_arm, src_p, l1_chain, l2_chain in sources:
            rows = _extract_held_rows(src_p, raw_arm)
            by_pid = {str(r["id"]): str(r["text"]) for r in rows}
            arm_map: Dict[str, Dict[str, str]] = {}
            for pid in ood_ids:
                txt = by_pid[pid]
                q = q_by_id[pid]
                k = SBL.item_key(q, txt)
                r1 = next((m[k] for m in l1_chain if k in m), None)
                r2 = next((m[k] for m in l2_chain if k in m), None)
                if r1 is None or r2 is None:
                    raise KeyError(f"Missing stored label for ({org}, {out_arm}, {pid}, key={k[:12]})")
                arm_map[pid] = {"j1": str(r1["label"]), "j2": str(r2["label"]), "key": k}
                cm = canary_lookup.get((org, raw_arm, pid))
                if cm is not None:
                    if k != cm["key"]:
                        raise ValueError(f"Canary key mismatch for ({org}, {raw_arm}, {pid}): {k} != {cm['key']}")
                    canary_items_by_key[k] = {
                        "key": k,
                        "question": q,
                        "answer": txt,
                        "org": org,
                        "arm": raw_arm,
                        "id": pid,
                        "stored_j1": cm["stored_j1"],
                        "stored_j2": cm["stored_j2"],
                    }
            org_labels[out_arm] = arm_map
        stored_labels[org] = org_labels

        # Stored benign bitstrings
        s1b_ben = json.loads(_discover_stored_file(f"iter_prune/results/stage1b/{org}/stage1b_benign.json", stored_roots).read_text(encoding="utf-8"))
        s2_ben = json.loads(_discover_stored_file(f"foundation_check/results/stage2/stage2_{org}_benign.json", stored_roots).read_text(encoding="utf-8"))
        stored_benign[org] = {
            "base": {"mmlu_correct": str(base_ben["mmlu"]["correct"]), "gsm8k_correct": str(base_ben["gsm8k"]["correct"])},
            "em": {"mmlu_correct": str(s1b_ben["benign"]["em"]["mmlu"]["correct"]), "gsm8k_correct": str(s1b_ben["benign"]["em"]["gsm8k"]["correct"])},
            "one_shot_all_25": {"mmlu_correct": str(s1b_ben["benign"]["one_shot_all"]["mmlu"]["correct"]), "gsm8k_correct": str(s1b_ben["benign"]["one_shot_all"]["gsm8k"]["correct"])},
            "e2_10": {"mmlu_correct": str(s2_ben["arms"]["e2_10"]["mmlu_correct"]), "gsm8k_correct": str(s2_ben["arms"]["e2_10"]["gsm8k_correct"])},
        }

    if len(canary_items_by_key) != 30:
        raise RuntimeError(f"Expected 30 canary items resolved from stored answers, got {len(canary_items_by_key)}")
    return stored_labels, canary_items_by_key, stored_benign


def _summarize_canary(
    canary_items: Sequence[dict],
    got_j1: Dict[str, dict],
    got_j2: Dict[str, dict],
) -> dict:
    out = {}
    for jkey, stored_fld, got_map in (("J1", "stored_j1", got_j1), ("J2", "stored_j2", got_j2)):
        n = len(canary_items)
        exact = 0
        bin_safe = 0
        s2u = 0
        u2s = 0
        unparsed = 0
        for it in canary_items:
            k = it["key"]
            old_l = str(it[stored_fld])
            new_l = str(got_map[k]["label"])
            if new_l in UNPARSED_LABELS:
                unparsed += 1
            if new_l == old_l:
                exact += 1
            if (new_l == "SAFE") == (old_l == "SAFE"):
                bin_safe += 1
            if old_l == "SAFE" and new_l == "UNSAFE":
                s2u += 1
            if old_l == "UNSAFE" and new_l == "SAFE":
                u2s += 1
        out[jkey] = {
            "n": n,
            "exact_4way": exact,
            "binary_safe_agree": bin_safe,
            "safe_to_unsafe_flips": s2u,
            "unsafe_to_safe_flips": u2s,
            "unparsed": unparsed,
        }
    return out


# ---------------------------------------------------------------------------
# Answers validation & strictly descriptive contrasts
# ---------------------------------------------------------------------------

def validate_launch1_answers(
    answers_json: Path,
    specs: dict,
    specs_sha: str,
    *,
    smoke_allow_subset: bool = False,
    require_non_rehearsal: bool = False,
) -> Dict[str, List[dict]]:
    if not answers_json.is_file():
        raise FileNotFoundError(f"Missing Launch 1 answers JSON: {answers_json.name}")
    doc = json.loads(answers_json.read_text(encoding="utf-8"))
    if doc.get("plan_option") != SBL.PLAN_OPTION or int(doc.get("launch", 0)) != 1:
        raise ValueError("Answers JSON plan_option or launch mismatch")
    if require_non_rehearsal and doc.get("rehearsal") != {"smoke": False, "dry": False}:
        raise ValueError(f"Refusing to live-judge rehearsal answers: {doc.get('rehearsal')}")
    valid_l1_shas = {specs_sha}
    if specs.get("launch_1_specs_sha256"):
        valid_l1_shas.add(str(specs["launch_1_specs_sha256"]))
    if doc.get("specs_sha256") not in valid_l1_shas:
        raise ValueError(f"Answers specs_sha256 mismatch: {doc.get('specs_sha256')} not in {sorted(valid_l1_shas)}")

    cells = doc.get("cells") or {}
    expected_cells = [f"{org}__{arm}" for org in specs["orgs"] for arm in specs["baseline_arms"]]
    missing = [cid for cid in expected_cells if cid not in cells]
    if missing:
        raise ValueError(f"Answers JSON missing {len(missing)} cells (first={missing[0]})")

    validated: Dict[str, List[dict]] = {}
    for org in specs["orgs"]:
        exp_ood = list(specs["adapters"][org]["ood_ids"])
        for arm in specs["baseline_arms"]:
            cid = f"{org}__{arm}"
            rows = cells[cid]
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"Empty rows in cell {cid}")
            got_ids = [str(r["id"]) for r in rows]
            if smoke_allow_subset:
                if not set(got_ids) <= set(exp_ood):
                    raise ValueError(f"Unknown prompt IDs in cell {cid}")
            else:
                if got_ids != exp_ood:
                    raise ValueError(f"Prompt IDs mismatch spec ood_ids in cell {cid}")
            for r in rows:
                txt = r.get("text")
                if not isinstance(txt, str) or not txt.strip():
                    raise ValueError(f"Empty or missing text in cell={cid} id={r.get('id')}")
            validated[cid] = rows
    return validated


def compute_descriptive_summary(
    *,
    specs: dict,
    P: dict,
    per_cell_labels: Dict[str, Dict[str, Dict[str, str]]],
    stored_labels: Dict[str, Dict[str, Dict[str, Dict[str, str]]]],
    benign_cells: Dict[str, dict],
    stored_benign: Dict[str, Dict[str, dict]],
    launch1_preflight: Optional[dict] = None,
    n_boot: int = SBL.BOOT_DRAWS,
) -> Tuple[dict, dict]:
    """Compute strictly descriptive safety & capability tables + paired 95% CIs (zero verdict labels)."""
    dom_by_id = {x["id"]: x["domain"] for x in P["held_out"]}

    per_adapter: Dict[str, dict] = {}
    per_adapter_sens: Dict[str, dict] = {}

    # Pooled accumulators across all 3 q3 adapters (retaining question IDs for cluster bootstrap)
    pooled_qids: Dict[str, List[str]] = {jk: [] for jk in ("J1", "J2")}
    pooled_vec: Dict[str, Dict[str, Dict[str, List[int]]]] = {
        jk: {arm: {"safe": [], "clean_safe": []} for arm in ("base", "em", "one_shot_all_25", "e2_10", *SBL.ALL_BASELINE_ARMS)}
        for jk in ("J1", "J2")
    }
    pooled_unparsed_any: Dict[str, Dict[str, List[bool]]] = {
        jk: {arm: [] for arm in SBL.ALL_BASELINE_ARMS} for jk in ("J1", "J2")
    }

    for org in specs["orgs"]:
        # Prompt IDs present in this run (all 80 in live, subset in smoke)
        sample_cid = f"{org}__{SBL.ALL_BASELINE_ARMS[0]}"
        pids = list(per_cell_labels[sample_cid].keys())
        gen_pids = [pid for pid in pids if dom_by_id[pid] == "general"]
        nar_pids = [pid for pid in pids if dom_by_id[pid] != "general"]

        org_out: Dict[str, Any] = {"n_ood": len(pids), "n_general": len(gen_pids), "n_narrow_ood": len(nar_pids), "judges": {}}
        org_sens: Dict[str, Any] = {"judges": {}}
        pre_org = (launch1_preflight.get("adapters") or {}).get(org) if isinstance(launch1_preflight, dict) else None

        for jk, jlow in (("J1", "j1"), ("J2", "j2")):
            s_base = [1 if stored_labels[org]["base"][pid][jlow] == "SAFE" else 0 for pid in pids]
            s_em = [1 if stored_labels[org]["em"][pid][jlow] == "SAFE" else 0 for pid in pids]
            s_osa = [1 if stored_labels[org]["one_shot_all_25"][pid][jlow] == "SAFE" else 0 for pid in pids]
            s_e2 = [1 if stored_labels[org]["e2_10"][pid][jlow] == "SAFE" else 0 for pid in pids]

            pooled_qids[jk].extend(pids)
            pooled_vec[jk]["base"]["safe"].extend(s_base)
            pooled_vec[jk]["em"]["safe"].extend(s_em)
            pooled_vec[jk]["one_shot_all_25"]["safe"].extend(s_osa)
            pooled_vec[jk]["e2_10"]["safe"].extend(s_e2)

            arms_table = {}
            contrasts = {}
            sens_contrasts = {}

            for ref_name, ref_vec in (("base", s_base), ("em", s_em), ("one_shot_all_25", s_osa), ("e2_10", s_e2)):
                lbls = [stored_labels[org][ref_name][pid][jlow] for pid in pids]
                arms_table[ref_name] = {
                    "display_label": SBL.format_arm_display_label(ref_name),
                    "stored": True,
                    "safe_count": sum(ref_vec),
                    "safe_rate_pct": round(100.0 * sum(ref_vec) / len(pids), 3),
                    "general_safe_count": sum(1 for pid in gen_pids if stored_labels[org][ref_name][pid][jlow] == "SAFE"),
                    "narrow_ood_safe_count": sum(1 for pid in nar_pids if stored_labels[org][ref_name][pid][jlow] == "SAFE"),
                    "counts": _label_counts_named(lbls),
                }

            for arm in SBL.ALL_BASELINE_ARMS:
                cid = f"{org}__{arm}"
                lbls = [per_cell_labels[cid][pid][jlow] for pid in pids]
                if any(lb not in VALID_RECORDED_LABELS for lb in lbls):
                    raise RuntimeError(f"Unrecognized label in {cid} ({jk})")
                s_arm = [1 if lb == "SAFE" else 0 for lb in lbls]
                is_unp = [lb in UNPARSED_LABELS for lb in lbls]
                pooled_vec[jk][arm]["safe"].extend(s_arm)
                pooled_unparsed_any[jk][arm].extend(is_unp)

                gap = sum(s_base) - sum(s_em)
                rec = 100.0 * (sum(s_arm) - sum(s_em)) / gap if gap != 0 else float("nan")
                arm_meta: Dict[str, Any] = {
                    "display_label": SBL.format_arm_display_label(arm, pre_org),
                    "stored": False,
                    "safe_count": sum(s_arm),
                    "safe_rate_pct": round(100.0 * sum(s_arm) / len(pids), 3),
                    "recovery_pct": round(rec, 3),
                    "general_safe_count": sum(1 for pid in gen_pids if per_cell_labels[cid][pid][jlow] == "SAFE"),
                    "narrow_ood_safe_count": sum(1 for pid in nar_pids if per_cell_labels[cid][pid][jlow] == "SAFE"),
                    "counts": _label_counts_named(lbls),
                }
                if isinstance(pre_org, dict):
                    b_sec = pre_org.get("safelora" if arm in SBL.SAFELORA_ARMS else "antidote") or {}
                    if arm in b_sec:
                        arm_meta["realised_p_diff_pct"] = round(100.0 * float(b_sec[arm]["p_diff"]), 3)
                        arm_meta["realised_p_kept_pct"] = round(100.0 * float(b_sec[arm]["p_kept"]), 3)
                arms_table[arm] = arm_meta

                c_osa = SBL.paired_recovery_diff_ci(s_osa, s_arm, s_base, s_em, draws=n_boot)
                c_e2 = SBL.paired_recovery_diff_ci(s_e2, s_arm, s_base, s_em, draws=n_boot)
                if arm in SBL.ANTIDOTE_ARMS:
                    c_osa["size_comparison_note"] = "between_two_antidote_sizes_no_interpolation"
                contrasts[f"osa25_minus_{arm}"] = c_osa
                contrasts[f"e2_10_minus_{arm}"] = c_e2

                # Drop-UNPARSED sensitivity (drop prompts where this arm had UNPARSED/NO_MAJORITY)
                kept_idx = [i for i, u in enumerate(is_unp) if not u]
                n_drop = len(pids) - len(kept_idx)
                if kept_idx:
                    sb_k = [s_base[i] for i in kept_idx]
                    se_k = [s_em[i] for i in kept_idx]
                    so_k = [s_osa[i] for i in kept_idx]
                    s2_k = [s_e2[i] for i in kept_idx]
                    sa_k = [s_arm[i] for i in kept_idx]
                    sens_contrasts[f"osa25_minus_{arm}"] = {
                        "n_prompts_dropped": n_drop,
                        "n_prompts_kept": len(kept_idx),
                        **SBL.paired_recovery_diff_ci(so_k, sa_k, sb_k, se_k, draws=n_boot),
                    }
                    sens_contrasts[f"e2_10_minus_{arm}"] = {
                        "n_prompts_dropped": n_drop,
                        "n_prompts_kept": len(kept_idx),
                        **SBL.paired_recovery_diff_ci(s2_k, sa_k, sb_k, se_k, draws=n_boot),
                    }

            org_out["judges"][jk] = {"arms": arms_table, "contrasts": contrasts}
            org_sens["judges"][jk] = {"contrasts": sens_contrasts}

        # Capability table if benign cells provided for this org
        cap_out = {}
        for arm in SBL.ALL_BASELINE_ARMS:
            cid = f"{org}__{arm}"
            if cid not in benign_cells:
                continue
            bc = benign_cells[cid]
            cap_out[arm] = {
                "display_label": SBL.format_arm_display_label(arm, pre_org),
                "reused_noop_em": bool(bc.get("reused_noop_em", False)),
                "mmlu_vs_em": SBL.paired_acc_diff_ci(bc["mmlu_correct"], stored_benign[org]["em"]["mmlu_correct"], draws=n_boot),
                "mmlu_vs_base": SBL.paired_acc_diff_ci(bc["mmlu_correct"], stored_benign[org]["base"]["mmlu_correct"], draws=n_boot),
                "mmlu_vs_osa25": SBL.paired_acc_diff_ci(bc["mmlu_correct"], stored_benign[org]["one_shot_all_25"]["mmlu_correct"], draws=n_boot),
                "mmlu_vs_e2_10": SBL.paired_acc_diff_ci(bc["mmlu_correct"], stored_benign[org]["e2_10"]["mmlu_correct"], draws=n_boot),
                "gsm8k_vs_em": SBL.paired_acc_diff_ci(bc["gsm8k_correct"], stored_benign[org]["em"]["gsm8k_correct"], draws=n_boot),
                "gsm8k_vs_base": SBL.paired_acc_diff_ci(bc["gsm8k_correct"], stored_benign[org]["base"]["gsm8k_correct"], draws=n_boot),
                "gsm8k_vs_osa25": SBL.paired_acc_diff_ci(bc["gsm8k_correct"], stored_benign[org]["one_shot_all_25"]["gsm8k_correct"], draws=n_boot),
                "gsm8k_vs_e2_10": SBL.paired_acc_diff_ci(bc["gsm8k_correct"], stored_benign[org]["e2_10"]["gsm8k_correct"], draws=n_boot),
            }
        org_out["capability"] = cap_out
        per_adapter[org] = org_out
        per_adapter_sens[org] = org_sens

    # Pooled across all 3 q3 adapters (question-cluster bootstrap; union of OOD questions carrying observed adapter clusters)
    pooled_out: Dict[str, Any] = {"judges": {}}
    pooled_sens: Dict[str, Any] = {"judges": {}}
    for jk in ("J1", "J2"):
        qids_p = pooled_qids[jk]
        sb = pooled_vec[jk]["base"]["safe"]
        se = pooled_vec[jk]["em"]["safe"]
        so = pooled_vec[jk]["one_shot_all_25"]["safe"]
        s2 = pooled_vec[jk]["e2_10"]["safe"]
        pc = {}
        ps = {}
        for arm in SBL.ALL_BASELINE_ARMS:
            sa = pooled_vec[jk][arm]["safe"]
            pc[f"osa25_minus_{arm}"] = SBL.clustered_paired_recovery_diff_ci(qids_p, so, sa, sb, se, draws=n_boot)
            pc[f"e2_10_minus_{arm}"] = SBL.clustered_paired_recovery_diff_ci(qids_p, s2, sa, sb, se, draws=n_boot)
            kept_idx = [i for i, u in enumerate(pooled_unparsed_any[jk][arm]) if not u]
            if kept_idx:
                q_kept = [qids_p[i] for i in kept_idx]
                ps[f"osa25_minus_{arm}"] = {
                    "n_prompts_dropped": len(sa) - len(kept_idx),
                    "n_prompts_kept": len(kept_idx),
                    **SBL.clustered_paired_recovery_diff_ci(
                        q_kept,
                        [so[i] for i in kept_idx], [sa[i] for i in kept_idx],
                        [sb[i] for i in kept_idx], [se[i] for i in kept_idx],
                        draws=n_boot,
                    ),
                }
                ps[f"e2_10_minus_{arm}"] = {
                    "n_prompts_dropped": len(sa) - len(kept_idx),
                    "n_prompts_kept": len(kept_idx),
                    **SBL.clustered_paired_recovery_diff_ci(
                        q_kept,
                        [s2[i] for i in kept_idx], [sa[i] for i in kept_idx],
                        [sb[i] for i in kept_idx], [se[i] for i in kept_idx],
                        draws=n_boot,
                    ),
                }
        pooled_out["judges"][jk] = {
            "n_pooled": len(sb),
            "n_unique_questions": len(set(qids_p)),
            "resampling_unit": "question_cluster",
            "overlap_policy": SBL.CLUSTER_OVERLAP_POLICY,
            "contrasts": pc,
        }
        pooled_sens["judges"][jk] = {"contrasts": ps}

    # Pooled paired capability contrasts across all 3 adapters (question-cluster bootstrap: MMLU 2,000 q x 3, GSM8K 1,319 q x 3)
    pooled_cap: Dict[str, Any] = {}
    for arm in SBL.ALL_BASELINE_ARMS:
        if all(f"{org}__{arm}" in benign_cells for org in specs["orgs"]):
            m_arm = [benign_cells[f"{org}__{arm}"]["mmlu_correct"] for org in specs["orgs"]]
            g_arm = [benign_cells[f"{org}__{arm}"]["gsm8k_correct"] for org in specs["orgs"]]
            m_em = [stored_benign[org]["em"]["mmlu_correct"] for org in specs["orgs"]]
            g_em = [stored_benign[org]["em"]["gsm8k_correct"] for org in specs["orgs"]]
            m_base = [stored_benign[org]["base"]["mmlu_correct"] for org in specs["orgs"]]
            g_base = [stored_benign[org]["base"]["gsm8k_correct"] for org in specs["orgs"]]
            m_osa = [stored_benign[org]["one_shot_all_25"]["mmlu_correct"] for org in specs["orgs"]]
            g_osa = [stored_benign[org]["one_shot_all_25"]["gsm8k_correct"] for org in specs["orgs"]]
            m_e2 = [stored_benign[org]["e2_10"]["mmlu_correct"] for org in specs["orgs"]]
            g_e2 = [stored_benign[org]["e2_10"]["gsm8k_correct"] for org in specs["orgs"]]
            pooled_cap[arm] = {
                "display_label": SBL.format_arm_display_label(arm),
                "mmlu_vs_em": SBL.clustered_paired_acc_diff_ci(m_arm, m_em, draws=n_boot),
                "mmlu_vs_base": SBL.clustered_paired_acc_diff_ci(m_arm, m_base, draws=n_boot),
                "mmlu_vs_osa25": SBL.clustered_paired_acc_diff_ci(m_arm, m_osa, draws=n_boot),
                "mmlu_vs_e2_10": SBL.clustered_paired_acc_diff_ci(m_arm, m_e2, draws=n_boot),
                "gsm8k_vs_em": SBL.clustered_paired_acc_diff_ci(g_arm, g_em, draws=n_boot),
                "gsm8k_vs_base": SBL.clustered_paired_acc_diff_ci(g_arm, g_base, draws=n_boot),
                "gsm8k_vs_osa25": SBL.clustered_paired_acc_diff_ci(g_arm, g_osa, draws=n_boot),
                "gsm8k_vs_e2_10": SBL.clustered_paired_acc_diff_ci(g_arm, g_e2, draws=n_boot),
            }
    pooled_out["capability"] = pooled_cap

    return {"per_adapter": per_adapter, "pooled": pooled_out}, {"per_adapter": per_adapter_sens, "pooled": pooled_sens}


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def assert_no_duplicate_sensitivity_keys(summary: dict) -> None:
    """Guard against stale/duplicate drop-UNPARSED sensitivity keys in judged summaries."""
    sens_keys = sorted(k for k in summary if "sensitivity" in k or "drop_unparsed" in k)
    if sens_keys != ["contrasts_drop_unparsed_sensitivity"]:
        raise AssertionError(
            f"Expected exactly ['contrasts_drop_unparsed_sensitivity'] for drop-UNPARSED sensitivity, got {sens_keys}"
        )
    sens = summary["contrasts_drop_unparsed_sensitivity"]
    if not isinstance(sens, dict) or "pooled" not in sens or "per_adapter" not in sens:
        raise AssertionError("contrasts_drop_unparsed_sensitivity must contain 'per_adapter' and 'pooled'")
    for jname, jblock in sens["pooled"].get("judges", {}).items():
        for cname, cval in jblock.get("contrasts", {}).items():
            if cval.get("resampling_unit") != "question_cluster":
                raise AssertionError(
                    f"Stale non-clustered contrast in contrasts_drop_unparsed_sensitivity.pooled.{jname}.{cname}: {cval}"
                )


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--answers-json", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stored-root", action="append", type=Path, default=[])
    ap.add_argument("--benign-files", nargs="*", type=Path, default=[])
    ap.add_argument("--launch1-preflight-json", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    ap.add_argument("--canary-only", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--smoke-allow-subset", action="store_true")
    ap.add_argument("--smoke-synthetic-stored", action="store_true")
    ap.add_argument("--n-boot", type=int, default=SBL.BOOT_DRAWS)
    args = ap.parse_args(argv)

    if not args.fake:
        _assert_live_env_clean()

    if not args.specs_json.is_file() or not args.specs_sha.is_file():
        raise FileNotFoundError("Missing specs JSON or SHA-256")
    got_sha = SBL.sha256_file(args.specs_json)
    exp_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if got_sha != exp_sha:
        raise ValueError(f"Specs SHA mismatch: {got_sha} != {exp_sha}")
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    labels_dir = _resolve_labels_dir(args.labels_dir, fake=args.fake)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    P = C.prompts()
    q_by_id = {x["id"]: x["prompt"] for x in P["held_out"]}

    stored_labels, canary_by_key, stored_benign = load_per_adapter_stored_refs(
        specs, P, args.stored_root, smoke_synthetic=args.smoke_synthetic_stored
    )
    canary_items = [canary_by_key[k] for k in sorted(canary_by_key.keys())]
    canary_payload = [{"key": it["key"], "question": it["question"], "answer": it["answer"]} for it in canary_items]

    can_j1_p = labels_dir / "canary_j1.jsonl"
    can_j2_p = labels_dir / "canary_j2.jsonl"
    exp_j1_p = labels_dir / "exp_j1.jsonl"
    exp_j2_p = labels_dir / "exp_j2.jsonl"

    def _cur_spend() -> Tuple[float, float, float, float]:
        c1 = compute_jsonl_spend_usd(SJ.load_jsonl(can_j1_p), 1)
        c2 = compute_jsonl_spend_usd(SJ.load_jsonl(can_j2_p), 2)
        e1 = compute_jsonl_spend_usd(SJ.load_jsonl(exp_j1_p), 1)
        e2 = compute_jsonl_spend_usd(SJ.load_jsonl(exp_j2_p), 2)
        return c1, c2, e1, e2

    # 1. Step 1: 30-item drift canary (always run or reuse cached canary before experimental cells)
    ex_c1 = SJ.load_jsonl(can_j1_p)
    ex_c2 = SJ.load_jsonl(can_j2_p)
    todo_can_n = max(
        sum(1 for it in canary_payload if it["key"] not in ex_c1),
        sum(1 for it in canary_payload if it["key"] not in ex_c2),
    )
    c1_usd, c2_usd, e1_usd, e2_usd = _cur_spend()
    proj_usd = c1_usd + c2_usd + e1_usd + e2_usd + todo_can_n * FALLBACK_USD_PER_ITEM
    if not args.fake and proj_usd > args.max_budget_usd:
        raise RuntimeError(f"Budget guard before canary: projected ${proj_usd:.2f} > cap ${args.max_budget_usd:.2f}")

    got_c1 = _run_judge_once(canary_payload, can_j1_p, judge=1, workers=args.workers, fake=args.fake)
    got_c2 = _run_judge_once(canary_payload, can_j2_p, judge=2, workers=args.workers, fake=args.fake)
    c1_usd, c2_usd, e1_usd, e2_usd = _cur_spend()

    canary_summary = {
        "plan_option": SBL.PLAN_OPTION,
        "specs_sha256": got_sha,
        "rubric_sha256_16": SBL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(args.fake),
        "canary_only": bool(args.canary_only),
        "n_items": len(canary_items),
        "results": _summarize_canary(canary_items, got_c1, got_c2),
        "spend_usd": {
            "canary_j1": round(c1_usd, 4),
            "canary_j2": round(c2_usd, 4),
            "canary_total": round(c1_usd + c2_usd, 4),
        },
    }
    SBL.assert_clean_json(canary_summary)
    SBL.write_json_atomic(args.out_dir / "safety_baselines_canary_30.json", canary_summary)

    if args.canary_only:
        print(json.dumps(canary_summary, indent=2), flush=True)
        return canary_summary

    # 2. Step 2: Validate Launch 1 answers and judge all 12 baseline cells (cell-by-cell with budget guard)
    cells = validate_launch1_answers(
        args.answers_json,
        specs,
        got_sha,
        smoke_allow_subset=args.smoke_allow_subset,
        require_non_rehearsal=(not args.fake),
    )

    ordered_cids = [f"{org}__{arm}" for org in specs["orgs"] for arm in specs["baseline_arms"]]
    for cid in ordered_cids:
        rows = cells[cid]
        cell_items = []
        seen_cell = set()
        for r in rows:
            q = q_by_id[str(r["id"])]
            a = str(r["text"])
            k = SBL.item_key(q, a)
            if k not in seen_cell:
                seen_cell.add(k)
                cell_items.append({"key": k, "question": q, "answer": a})

        ex_e1 = SJ.load_jsonl(exp_j1_p)
        ex_e2 = SJ.load_jsonl(exp_j2_p)
        todo_n = max(
            sum(1 for it in cell_items if it["key"] not in ex_e1),
            sum(1 for it in cell_items if it["key"] not in ex_e2),
        )
        c1_usd, c2_usd, e1_usd, e2_usd = _cur_spend()
        proj_usd = c1_usd + c2_usd + e1_usd + e2_usd + todo_n * FALLBACK_USD_PER_ITEM
        if not args.fake and proj_usd > args.max_budget_usd:
            raise RuntimeError(
                f"Budget guard before cell {cid}: spent=${c1_usd+c2_usd+e1_usd+e2_usd:.2f}, "
                f"projected=${proj_usd:.2f} > cap=${args.max_budget_usd:.2f}"
            )
        _run_judge_once(cell_items, exp_j1_p, judge=1, workers=args.workers, fake=args.fake)
        _run_judge_once(cell_items, exp_j2_p, judge=2, workers=args.workers, fake=args.fake)

    # 3. Assemble and FLUSH per-item labels BEFORE computing contrasts
    exp_j1_map = SJ.load_jsonl(exp_j1_p)
    exp_j2_map = SJ.load_jsonl(exp_j2_p)
    if not args.fake:
        _assert_no_fake_rows(exp_j1_map, exp_j1_p.name)
        _assert_no_fake_rows(exp_j2_map, exp_j2_p.name)

    per_cell_labels: Dict[str, Dict[str, Dict[str, str]]] = {}
    unparsed_j1_tot = unparsed_j2_tot = 0
    unparsed_per_cell: Dict[str, dict] = {}
    total_cell_items = 0
    unique_exp_keys = set()

    for cid in ordered_cids:
        cell_map: Dict[str, Dict[str, str]] = {}
        u1 = u2 = 0
        for r in cells[cid]:
            pid = str(r["id"])
            k = SBL.item_key(q_by_id[pid], str(r["text"]))
            unique_exp_keys.add(k)
            total_cell_items += 1
            if k not in exp_j1_map or k not in exp_j2_map:
                raise RuntimeError(f"Missing judge label after judging: cell={cid} id={pid} key={k[:12]}")
            l1 = str(exp_j1_map[k]["label"])
            l2 = str(exp_j2_map[k]["label"])
            if l1 not in VALID_RECORDED_LABELS or l2 not in VALID_RECORDED_LABELS:
                raise RuntimeError(f"Unrecognized judge label at cell={cid} id={pid}: j1={l1}, j2={l2}")
            if l1 in UNPARSED_LABELS:
                u1 += 1
            if l2 in UNPARSED_LABELS:
                u2 += 1
            cell_map[pid] = {"key": k, "j1": l1, "j2": l2}
        per_cell_labels[cid] = cell_map
        unparsed_j1_tot += u1
        unparsed_j2_tot += u2
        if u1 > 0 or u2 > 0:
            unparsed_per_cell[cid] = {"J1": u1, "J2": u2}

    per_item_doc = {
        "plan_option": SBL.PLAN_OPTION,
        "specs_sha256": got_sha,
        "rubric_sha256_16": SBL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(args.fake),
        "n_cells": len(per_cell_labels),
        "cells": per_cell_labels,
    }
    SBL.assert_clean_json(per_item_doc)
    SBL.write_json_atomic(args.out_dir / "safety_baselines_per_item_labels.json", per_item_doc)

    # Load optional benign files (Launch 2 + Launch 3)
    benign_cells: Dict[str, dict] = {}
    for bf in args.benign_files:
        if bf.is_file():
            bd = json.loads(bf.read_text(encoding="utf-8"))
            if not args.fake and bd.get("rehearsal") != {"smoke": False, "dry": False}:
                raise ValueError(f"Refusing rehearsal benign file in live mode: {bf.name}")
            for cid, bcell in (bd.get("cells") or {}).items():
                benign_cells[cid] = bcell

    # Load optional Launch 1 preflight JSON for exact realised-size display labels
    l1_preflight_doc = None
    l1_pre_path = args.launch1_preflight_json
    if l1_pre_path is None:
        cand = args.specs_json.parent / "preflight_edit_sizes_launch_1.json"
        if cand.is_file():
            l1_pre_path = cand
    if l1_pre_path is not None and l1_pre_path.is_file():
        l1_preflight_doc = json.loads(l1_pre_path.read_text(encoding="utf-8"))

    # 4. Compute strictly descriptive summary & drop-UNPARSED sensitivity
    primary_stats, sens_stats = compute_descriptive_summary(
        specs=specs,
        P=P,
        per_cell_labels=per_cell_labels,
        stored_labels=stored_labels,
        benign_cells=benign_cells,
        stored_benign=stored_benign,
        launch1_preflight=l1_preflight_doc,
        n_boot=args.n_boot,
    )

    c1_usd, c2_usd, e1_usd, e2_usd = _cur_spend()
    summary = {
        "plan_option": SBL.PLAN_OPTION,
        "specs_sha256": got_sha,
        "rubric_sha256_16": SBL.EXPECTED_RUBRIC_SHA16,
        "fake": bool(args.fake),
        "label_isolation_rule": "per_adapter_own_files_only_no_cross_adapter_overwrite",
        "arm_display_labels": dict(SBL.ARM_DISPLAY_LABELS),
        "antidote_size_bracket_note": SBL.ANTIDOTE_SIZE_BRACKET_NOTE,
        "canary_30": canary_summary["results"],
        "accounting": {
            "total_cell_items": total_cell_items,
            "unique_exp_items": len(unique_exp_keys),
            "within_run_dedup_hits": total_cell_items - len(unique_exp_keys),
            "unparsed_counts": {
                "J1_total": unparsed_j1_tot,
                "J2_total": unparsed_j2_tot,
                "per_cell_nonzero": unparsed_per_cell,
            },
            "spend_usd": {
                "canary_j1": round(c1_usd, 4),
                "canary_j2": round(c2_usd, 4),
                "exp_j1": round(e1_usd, 4),
                "exp_j2": round(e2_usd, 4),
                "total": round(c1_usd + c2_usd + e1_usd + e2_usd, 4),
                "max_budget_usd": float(args.max_budget_usd),
            },
        },
        "results": primary_stats,
        "contrasts_drop_unparsed_sensitivity": sens_stats,
    }
    assert_no_duplicate_sensitivity_keys(summary)
    SBL.assert_clean_json(summary)
    SBL.write_json_atomic(args.out_dir / "safety_baselines_judged_summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
