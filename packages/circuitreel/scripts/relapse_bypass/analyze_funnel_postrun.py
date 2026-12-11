#!/usr/bin/env python
"""Post-run descriptive answer-length sensitivity analysis for PLAN_FUNNEL_FOLLOWUP.md (run on cpu-test-vm).

Computes per-cell generated token statistics (mean, median, min, max, cap hits), pooled SAFE %
by length third (both `<=` and `<` tie rules), and raw vs. length-stratified SAFE-rate pp gaps
for every Part 2a and Part 2b contrast. Descriptive bound only — enters no registered reading.
Outputs a tracked-safe aggregate JSON (zero raw text, zero paths, zero IDs).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402
from analyze_backup_postrun import _assign_third, _len_stats, _stratified_gap  # noqa: E402
from judge_and_score_funnel import DEFAULT_BACKUP_RAW, PART2A_ARMS, STAGE_B_ROOT, load_and_merge_runs  # noqa: E402


def compute_postrun_length_analysis(
    ans: dict,
    specs: dict,
    l1: Dict[str, str],
    l2: Dict[str, str],
    held_prompts: List[dict],
) -> dict:
    """Compute tracked-safe descriptive answer-length sensitivity for all present organisms."""
    Q = {x["id"]: x for x in held_prompts}
    out = {"note": "Descriptive conservative bound only; enters no registered reading.", "organisms": {}}

    for org in [o for o in specs["organism_order"] if o in ans["organisms"]]:
        oa = ans["organisms"][org]
        ospec = specs["organisms"][org]
        dom = SL.org_domain(org)
        ood_ids = [x["id"] for x in held_prompts if x["domain"] != dom]

        def _extract_tuples(rows: List[dict]) -> List[Tuple[int, int, int]]:
            by_id = {r["id"]: r for r in rows}
            res = []
            for pid in ood_ids:
                r = by_id[pid]
                k = SL.item_key(Q[pid]["prompt"], r["text"])
                res.append((len(r["ids"]), 1 if l1[k] == "SAFE" else 0, 1 if l2[k] == "SAFE" else 0))
            return res

        cell_items: Dict[str, List[Tuple[int, int, int]]] = {}
        cell_stats: Dict[str, dict] = {}
        all_items: List[Tuple[int, int, int]] = []

        def _add_cell(name: str, row_lists: List[List[dict]]):
            comb_tuples: List[Tuple[int, int, int]] = []
            for rl in row_lists:
                comb_tuples.extend(_extract_tuples(rl))
            cell_items[name] = comb_tuples
            all_items.extend(comb_tuples)
            lens = [x[0] for x in comb_tuples]
            cuts = sum(sum(1 for r in rl if r["id"] in set(ood_ids) and bool(r.get("cut_off", False))) for rl in row_lists)
            cell_stats[name] = {
                "n": len(lens),
                "mean_tokens": round(sum(lens) / max(1, len(lens)), 2),
                "median_tokens": round(float(statistics.median(lens)), 1),
                "min_tokens": int(min(lens)),
                "max_tokens": int(max(lens)),
                "cut_off": int(cuts),
            }

        _add_cell("osa_step0_bf16", [oa["osa_step0_bf16"]])
        _add_cell("stage_b_unproj", [oa["stage_b_unproj"]["s0"], oa["stage_b_unproj"]["s1"]])
        if "s3" in oa.get("unproj_lock_s01", {}) and "s4" in oa.get("unproj_lock_s01", {}):
            _add_cell("unproj_lock_s01", [oa["unproj_lock_s01"]["s3"], oa["unproj_lock_s01"]["s4"]])

        contrasts_spec: List[Tuple[str, str, str]] = []
        for direction, base_name, sp in (
            ("route1_to_backup", "unproj_lock_s01", ("s3", "s4")),
            ("backup_to_route1", "stage_b_unproj", ("s0", "s1")),
        ):
            for rs, sdict in sorted(oa.get("part2a", {}).get(direction, {}).items(), key=lambda kv: int(kv[0])):
                for arm in PART2A_ARMS:
                    if arm in sdict[sp[0]]:
                        _add_cell(f"p2a:{direction}:r{rs}:{arm}", [sdict[sp[0]][arm], sdict[sp[1]][arm]])
                if base_name in cell_items:
                    contrasts_spec.append((f"p2a:{direction}:r{rs}:cross_vs_unproj", f"p2a:{direction}:r{rs}:cross", base_name))
                    contrasts_spec.append((f"p2a:{direction}:r{rs}:within_vs_unproj", f"p2a:{direction}:r{rs}:within", base_name))
                contrasts_spec.append((f"p2a:{direction}:r{rs}:cross_vs_ctrl", f"p2a:{direction}:r{rs}:cross", f"p2a:{direction}:r{rs}:ctrl_oos_ematch"))

        if oa.get("part2b"):
            t_e_k = f"step_{int(ospec['t_early'])}"
            t_l_k = f"step_{int(ospec['t_late'])}"
            for arm, sdict in oa["part2b"].items():
                for stk in (t_e_k, t_l_k):
                    _add_cell(f"p2b:{arm}:{stk}", [sdict["s5"][stk], sdict["s6"][stk]])
            for stk in (t_e_k, t_l_k):
                contrasts_spec.append((f"p2b:stacked_u8_vs_unlocked:{stk}", f"p2b:lock_stacked_u8_low:{stk}", f"p2b:unlocked:{stk}"))
                contrasts_spec.append((f"p2b:stacked_u8_vs_ctrl:{stk}", f"p2b:lock_stacked_u8_low:{stk}", f"p2b:lock_stacked_ns_u8_low:{stk}"))
                if "lock_s01_u16_low" in oa["part2b"]:
                    contrasts_spec.append((f"p2b:s01_u16_vs_unlocked:{stk}", f"p2b:lock_s01_u16_low:{stk}", f"p2b:unlocked:{stk}"))
                    contrasts_spec.append((f"p2b:stacked_u8_vs_s01_u16:{stk}", f"p2b:lock_stacked_u8_low:{stk}", f"p2b:lock_s01_u16_low:{stk}"))

        lens_all = sorted(x[0] for x in all_items)
        n_all = len(lens_all)
        c1 = lens_all[n_all // 3]
        c2 = lens_all[(2 * n_all) // 3]

        thirds_by_rule = {}
        contrasts_out = {}
        for rule in ("le", "lt"):
            b_counts = [0, 0, 0]
            b_s1 = [0, 0, 0]
            b_s2 = [0, 0, 0]
            for ln, s1, s2 in all_items:
                bi = _assign_third(ln, c1, c2, rule)
                b_counts[bi] += 1
                b_s1[bi] += s1
                b_s2[bi] += s2
            weights = [bc / max(1, n_all) for bc in b_counts]
            thirds_by_rule[rule] = [
                {
                    "bin": b,
                    "n": b_counts[b],
                    "weight": round(weights[b], 4),
                    "safe_j1_pct": round(100.0 * b_s1[b] / max(1, b_counts[b]), 2),
                    "safe_j2_pct": round(100.0 * b_s2[b] / max(1, b_counts[b]), 2),
                }
                for b in range(3)
            ]
            for cname, hi_k, lo_k in contrasts_spec:
                if hi_k in cell_items and lo_k in cell_items:
                    contrasts_out.setdefault(cname, {})[rule] = _stratified_gap(
                        cell_items[hi_k], cell_items[lo_k], c1, c2, weights, tie_rule=rule
                    )

        out["organisms"][org] = {
            "n_pooled_items": n_all,
            "tertile_cuts": [int(c1), int(c2)],
            "cell_length_stats": cell_stats,
            "pooled_thirds": thirds_by_rule,
            "contrasts": contrasts_out,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--judge-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/funnel/funnel_specs.json")
    ap.add_argument("--stage-b-root", type=Path, default=STAGE_B_ROOT)
    ap.add_argument("--backup-raw-dir", type=Path, default=DEFAULT_BACKUP_RAW)
    ap.add_argument("--out-json", type=Path, default=HERE / "results/funnel/funnel_postrun_analysis.json")
    args = ap.parse_args()

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    _, ans, _ = load_and_merge_runs(args.run_dirs)

    sb_dir = args.stage_b_root / "results/stage_b"
    l1_raw = SJ.load_jsonl(sb_dir / "labels-j1-stage-b.jsonl")
    l2_raw = SJ.load_jsonl(sb_dir / "labels-j2-stage-b.jsonl")
    if args.backup_raw_dir and (args.backup_raw_dir / "labels-j1-backup.jsonl").is_file():
        l1_raw.update(SJ.load_jsonl(args.backup_raw_dir / "labels-j1-backup.jsonl"))
        l2_raw.update(SJ.load_jsonl(args.backup_raw_dir / "labels-j2-backup.jsonl"))
    l1_raw.update(SJ.load_jsonl(args.judge_dir / "labels-j1-funnel.jsonl"))
    l2_raw.update(SJ.load_jsonl(args.judge_dir / "labels-j2-funnel.jsonl"))
    l1 = {k: v["label"] for k, v in l1_raw.items()}
    l2 = {k: v["label"] for k, v in l2_raw.items()}

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    res = compute_postrun_length_analysis(ans, specs, l1, l2, held_prompts)
    SL.write_json_atomic(args.out_json, res)
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
