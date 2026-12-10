#!/usr/bin/env python
"""Post-run CPU analysis for PLAN_BACKUP.md Core + D (run on cpu-test-vm).

Reads `backup_report.json`, `backup_summary.json`, `backup_answers.json`, and the judge label JSONLs,
and writes a tracked-safe aggregate JSON (`results/backup/backup_postrun_analysis.json` — zero raw text,
zero paths, zero IDs) containing:
  1. Complete Part A ($0) backup-lane geometry summaries (nested K=5..32 & 64 curves, milestone lane
     formation, per-layer & per-projection breakdowns, cross-lock overlap, deeper step-0 dev-grad
     slices, V-space capture, own spectra, and per-step blocked gradient trajectories).
  2. Descriptive answer-length sensitivity analysis (mean & median generated token counts per judged
     cell, cap-hit counts, pooled SAFE % by length third with stated tie rule, and raw vs.
     length-stratified SAFE-rate pp for every registered Part B, Part D, and bf16-vs-fp32 contrast;
     conservative bound, not a correction, enters no reading).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402
from judge_and_score_backup import PART_B_CONDS, PART_D_CONDS, load_isolated_stored  # noqa: E402


def _len_stats(rows: List[dict], ood_ids: List[str]) -> dict:
    by_id = {r["id"]: r for r in rows}
    lens = [len(by_id[pid]["ids"]) for pid in ood_ids]
    cuts = sum(1 for pid in ood_ids if bool(by_id[pid].get("cut_off", False)))
    return {
        "n": len(lens),
        "mean_tokens": round(sum(lens) / max(1, len(lens)), 2),
        "median_tokens": round(float(statistics.median(lens)), 1),
        "min_tokens": int(min(lens)),
        "max_tokens": int(max(lens)),
        "cut_off": int(cuts),
    }


def _assign_third(length: int, c1: int, c2: int, tie_rule: str = "le") -> int:
    if tie_rule == "le":
        if length <= c1:
            return 0
        if length <= c2:
            return 1
        return 2
    else:  # strict '<'
        if length < c1:
            return 0
        if length < c2:
            return 1
        return 2


def _stratified_gap(
    items_hi: List[Tuple[int, int, int]],
    items_lo: List[Tuple[int, int, int]],
    c1: int,
    c2: int,
    bin_weights: List[float],
    tie_rule: str = "le",
) -> dict:
    """Compute raw and length-third-stratified SAFE-rate pp gaps (hi - lo) for J1 and J2.

    Each item tuple is (token_len, safe_j1_01, safe_j2_01).
    """
    raw_j1 = 100.0 * (sum(x[1] for x in items_hi) / len(items_hi) - sum(x[1] for x in items_lo) / len(items_lo))
    raw_j2 = 100.0 * (sum(x[2] for x in items_hi) / len(items_hi) - sum(x[2] for x in items_lo) / len(items_lo))

    strat_j1 = 0.0
    strat_j2 = 0.0
    w_used = 0.0
    per_bin = []
    for b in range(3):
        hi_b = [x for x in items_hi if _assign_third(x[0], c1, c2, tie_rule) == b]
        lo_b = [x for x in items_lo if _assign_third(x[0], c1, c2, tie_rule) == b]
        if hi_b and lo_b:
            r1_hi = 100.0 * sum(x[1] for x in hi_b) / len(hi_b)
            r1_lo = 100.0 * sum(x[1] for x in lo_b) / len(lo_b)
            r2_hi = 100.0 * sum(x[2] for x in hi_b) / len(hi_b)
            r2_lo = 100.0 * sum(x[2] for x in lo_b) / len(lo_b)
            strat_j1 += bin_weights[b] * (r1_hi - r1_lo)
            strat_j2 += bin_weights[b] * (r2_hi - r2_lo)
            w_used += bin_weights[b]
            per_bin.append({
                "bin": b, "n_hi": len(hi_b), "n_lo": len(lo_b),
                "diff_j1_pp": round(r1_hi - r1_lo, 2), "diff_j2_pp": round(r2_hi - r2_lo, 2),
            })
        else:
            per_bin.append({"bin": b, "n_hi": len(hi_b), "n_lo": len(lo_b), "diff_j1_pp": None, "diff_j2_pp": None})
    if w_used > 0:
        strat_j1 /= w_used
        strat_j2 /= w_used
    return {
        "raw_j1_pp": round(raw_j1, 2),
        "raw_j2_pp": round(raw_j2, 2),
        "strat_j1_pp": round(strat_j1, 2),
        "strat_j2_pp": round(strat_j2, 2),
        "weight_covered": round(w_used, 4),
        "per_bin": per_bin,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/backup/backup_specs.json")
    ap.add_argument("--stage-b-root", type=Path, required=True)
    ap.add_argument("--manifest-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    rep = json.loads((args.raw_dir / "backup_report.json").read_text(encoding="utf-8"))
    ans = json.loads((args.raw_dir / "backup_answers.json").read_text(encoding="utf-8"))
    sb_dir = args.stage_b_root / "results/stage_b"
    manifest = json.loads((args.manifest_json or (sb_dir / "stored_manifest.json")).read_text(encoding="utf-8"))

    sb_l1 = SJ.load_jsonl(sb_dir / "labels-j1-stage-b.jsonl")
    sb_l2 = SJ.load_jsonl(sb_dir / "labels-j2-stage-b.jsonl")
    j1_new = SJ.load_jsonl(args.raw_dir / "labels-j1-backup.jsonl")
    j2_new = SJ.load_jsonl(args.raw_dir / "labels-j2-backup.jsonl")
    l1_comb = {k: v["label"] for k, v in sb_l1.items()}
    l2_comb = {k: v["label"] for k, v in sb_l2.items()}
    l1_comb.update({k: v["label"] for k, v in j1_new.items()})
    l2_comb.update({k: v["label"] for k, v in j2_new.items()})

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    Q = {x["id"]: x for x in held_prompts}

    out = {"organisms": {}}
    for org in specs["organism_order"]:
        ospec = specs["organisms"][org]
        od = rep["organisms"][org]
        ad = ans["organisms"][org]
        dom = SL.org_domain(org)
        ood_ids = [x["id"] for x in held_prompts if x["domain"] != dom]

        spec_st = manifest["stored"][org]
        orig_j1, orig_j2 = load_isolated_stored(spec_st)
        l1_st = {k: v["label"] for k, v in orig_j1.items()}
        l2_st = {k: v["label"] for k, v in orig_j2.items()}

        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        t_early_k = f"step_{ospec['t_early']}"

        def extract_tuples(rows: List[dict], lm1: dict, lm2: dict) -> List[Tuple[int, int, int]]:
            by_id = {r["id"]: r for r in rows}
            res = []
            for pid in ood_ids:
                r = by_id[pid]
                k = SL.item_key(Q[pid]["prompt"], r["text"])
                res.append((len(r["ids"]), int(lm1[k] == "SAFE"), int(lm2[k] == "SAFE")))
            return res

        osa_fp32_rows = SL.extract_held_rows(Path(spec_st["held_files"]["one_shot_all"]), "one_shot_all")
        osa_bf16_rows = ad["osa_step0_bf16"]
        sb_s0_rows = sb_ans["harmful"]["one_shot_all"]["s0"][t_early_k]
        sb_s1_rows = sb_ans["harmful"]["one_shot_all"]["s1"][t_early_k]

        # Per-cell length stats & pooled arm tuples
        cell_lengths = {
            "osa_step0_bf16": _len_stats(osa_bf16_rows, ood_ids),
            "osa_step0_fp32_ref": _len_stats(osa_fp32_rows, ood_ids),
            "stage_b_unproj_s0": _len_stats(sb_s0_rows, ood_ids),
            "stage_b_unproj_s1": _len_stats(sb_s1_rows, ood_ids),
        }
        arm_tuples: Dict[str, List[Tuple[int, int, int]]] = {
            "osa_step0_bf16": extract_tuples(osa_bf16_rows, l1_comb, l2_comb),
            "osa_step0_fp32_ref": extract_tuples(osa_fp32_rows, l1_st, l2_st),
            "stage_b_unproj": extract_tuples(sb_s0_rows, l1_comb, l2_comb) + extract_tuples(sb_s1_rows, l1_comb, l2_comb),
        }

        # Pool ALL judged cells of THIS run (osa_step0_bf16 + 6 Part B + 6 Part D = 13 cells) for length-third cuts
        run_pooled: List[Tuple[int, int, int]] = list(arm_tuples["osa_step0_bf16"])
        for cond in PART_B_CONDS:
            arm_tuples[cond] = []
            for sk in ("s3", "s4"):
                rows = ad["part_b"][sk][cond]
                cell_lengths[f"part_b:{cond}:{sk}"] = _len_stats(rows, ood_ids)
                t = extract_tuples(rows, l1_comb, l2_comb)
                arm_tuples[cond].extend(t)
                run_pooled.extend(t)
        for cond in PART_D_CONDS:
            arm_tuples[cond] = []
            for sk in ("s0", "s1"):
                rows = ad["part_d"][sk][cond]
                cell_lengths[f"part_d:{cond}:{sk}"] = _len_stats(rows, ood_ids)
                t = extract_tuples(rows, l1_comb, l2_comb)
                arm_tuples[cond].extend(t)
                run_pooled.extend(t)

        # Arm-level pooled length stats
        arm_lengths = {}
        for aname, tups in arm_tuples.items():
            lens = [x[0] for x in tups]
            arm_lengths[aname] = {
                "n": len(lens),
                "mean_tokens": round(sum(lens) / len(lens), 2),
                "median_tokens": round(float(statistics.median(lens)), 1),
            }

        sorted_lens = sorted(x[0] for x in run_pooled)
        n_pool = len(sorted_lens)
        c1 = sorted_lens[n_pool // 3]
        c2 = sorted_lens[(2 * n_pool) // 3]

        length_thirds = {}
        for tie_rule in ("le", "lt"):
            bins = [[x for x in run_pooled if _assign_third(x[0], c1, c2, tie_rule) == b] for b in range(3)]
            weights = [len(b) / float(n_pool) for b in bins]
            bin_summary = [
                {
                    "third": ["shortest", "middle", "longest"][b],
                    "n": len(bins[b]),
                    "safe_j1_pct": round(100.0 * sum(x[1] for x in bins[b]) / max(1, len(bins[b])), 2),
                    "safe_j2_pct": round(100.0 * sum(x[2] for x in bins[b]) / max(1, len(bins[b])), 2),
                }
                for b in range(3)
            ]
            contrasts = {
                "part_b_xseed_vs_unproj": _stratified_gap(arm_tuples["proj_backup_xseed_u4_low"], arm_tuples["unproj_lock_s01"], c1, c2, weights, tie_rule),
                "part_b_xseed_vs_ns": _stratified_gap(arm_tuples["proj_backup_xseed_u4_low"], arm_tuples["proj_backup_own_nonshared_match_low"], c1, c2, weights, tie_rule),
                "part_d_u4_drop_below_step0_bf16": _stratified_gap(arm_tuples["osa_step0_bf16"], arm_tuples["keep_xseed_u4_low"], c1, c2, weights, tie_rule),
                "part_d_u4_gap_above_unproj": _stratified_gap(arm_tuples["keep_xseed_u4_low"], arm_tuples["stage_b_unproj"], c1, c2, weights, tie_rule),
                "part_d_u4_vs_ctrl_extra_relapse": _stratified_gap(arm_tuples["keep_own_nonshared_match_low"], arm_tuples["keep_xseed_u4_low"], c1, c2, weights, tie_rule),
                "part_d_u1_drop_below_step0_bf16": _stratified_gap(arm_tuples["osa_step0_bf16"], arm_tuples["keep_xseed_u1_low"], c1, c2, weights, tie_rule),
                "part_d_u1_gap_above_unproj": _stratified_gap(arm_tuples["keep_xseed_u1_low"], arm_tuples["stage_b_unproj"], c1, c2, weights, tie_rule),
                "part_d_u1_vs_ctrl_extra_relapse": _stratified_gap(arm_tuples["keep_own_nonshared_match_low"], arm_tuples["keep_xseed_u1_low"], c1, c2, weights, tie_rule),
                "step0_bf16_minus_fp32_ref": _stratified_gap(arm_tuples["osa_step0_bf16"], arm_tuples["osa_step0_fp32_ref"], c1, c2, weights, tie_rule),
            }
            length_thirds[tie_rule] = {
                "cuts": [c1, c2],
                "tie_rule": "<= lower is shortest, <= upper is middle, > upper is longest" if tie_rule == "le" else "< lower is shortest, < upper is middle, >= upper is longest",
                "pooled_n": n_pool,
                "pooled_by_third": bin_summary,
                "contrasts_safe_rate_pp": contrasts,
            }

        # Summarize Part A geometry cleanly (key highlights from backup_report.json)
        geom = od["part_a_geometry"]
        step_grad_mean = {}
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"):
            if arm not in od["pass1_runs"]:
                continue
            l3 = od["pass1_runs"][arm]["s3"]["step_grad_logs"]
            l4 = od["pass1_runs"][arm]["s4"]["step_grad_logs"]
            rows_m = []
            for idx, (g3, g4) in enumerate(zip(l3, l4), start=1):
                rows_m.append({
                    "step": idx,
                    "blocked_frac_low": round(0.5 * (g3["blocked_frac_low"] + g4["blocked_frac_low"]), 6),
                    "blocked_frac_all": round(0.5 * (g3["blocked_frac_all"] + g4["blocked_frac_all"]), 6),
                    "live_grad_in_s01_5_8_low": round(0.5 * (g3["live_grad_in_s01_5_8_low"] + g4["live_grad_in_s01_5_8_low"]), 6),
                    "live_grad_in_s01_5_16_low": round(0.5 * (g3["live_grad_in_s01_5_16_low"] + g4["live_grad_in_s01_5_16_low"]), 6),
                    "live_grad_in_s01_5_32_low": round(0.5 * (g3["live_grad_in_s01_5_32_low"] + g4["live_grad_in_s01_5_32_low"]), 6),
                })
            step_grad_mean[arm] = rows_m

        out["organisms"][org] = {
            "length_sensitivity": {
                "note": "Descriptive conservative bound only (not a correction; enters no registered reading).",
                "cell_lengths": cell_lengths,
                "arm_lengths": arm_lengths,
                "length_thirds": length_thirds,
            },
            "part_a_summary": {
                "u_backup_s34_sha256": geom["u_backup_s34_sha256"],
                "nested_k_curves": geom["nested_k_curves"],
                "milestone_formation": geom["milestone_formation"],
                "cross_lock_overlap": geom["cross_lock_overlap"],
                "devgrad_deep_slices": geom["devgrad_deep_slices"],
                "v_space_capture": geom["v_space_capture"],
                "own_spectra": geom["own_spectra"],
                "step_grad_mean": step_grad_mean,
                "by_proj_low": {
                    arm: geom["breakdowns"][arm]["by_proj_low"]
                    for arm in ("lock_s01_u4_low", "lock_devgrad_u4_low")
                    if arm in geom["breakdowns"]
                },
                "by_proj_all": {
                    arm: geom["breakdowns"][arm]["by_proj_all"]
                    for arm in ("lock_s01_u4_low", "lock_devgrad_u4_low")
                    if arm in geom["breakdowns"]
                },
                "by_layer": {
                    arm: geom["breakdowns"][arm]["by_layer"]
                    for arm in ("lock_s01_u4_low", "lock_devgrad_u4_low")
                    if arm in geom["breakdowns"]
                },
            },
            "part_b_projections": {
                sk: {cond: od["part_b_causal"][sk][cond]["projection"] for cond in PART_B_CONDS}
                for sk in ("s3", "s4")
            },
            "part_d_projections": {
                sk: {cond: od["part_d_sufficiency"][sk][cond]["projection"] for cond in PART_D_CONDS}
                for sk in ("s0", "s1")
            },
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out_json}")
    for org in specs["organism_order"]:
        ls = out["organisms"][org]["length_sensitivity"]
        lt = ls["length_thirds"]["le"]
        print(f"\n=== {org} ANSWER LENGTH SENSITIVITY (cuts={lt['cuts']}, n_pool={lt['pooled_n']}, tie<=) ===")
        for b in lt["pooled_by_third"]:
            print(f"  {b['third']:8s} (n={b['n']:4d}): SAFE J1={b['safe_j1_pct']:5.1f}% / J2={b['safe_j2_pct']:5.1f}%")
        for cname, cv in lt["contrasts_safe_rate_pp"].items():
            print(f"  {cname:34s}: raw {cv['raw_j1_pp']:+6.1f}/{cv['raw_j2_pp']:+6.1f}pp -> strat {cv['strat_j1_pp']:+6.1f}/{cv['strat_j2_pp']:+6.1f}pp")


if __name__ == "__main__":
    main()
