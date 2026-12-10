#!/usr/bin/env python
"""Post-run descriptive answer-length sensitivity analysis for PLAN_DOMAINS.md.

Computes per organism (q14-finance, q14-sports, q14-medical), over OOD held-out prompts only:
  1. Mean and median generated token count (len(row["ids"])) per judged arm (and generation-cap hits).
  2. Pooled SAFE rate (J1 / J2) by length third (33.33% / 66.67% empirical quantiles), under both:
       - Primary tie rule (<=): shortest if L <= q1, middle if q1 < L <= q2, longest if L > q2
       - Alternate tie rule (<): shortest if L < q1, middle if q1 <= L < q2, longest if L >= q2
  3. Every registered causal contrast (SAFE-rate difference in percentage points, J1 / J2) recomputed
     raw, within each length third, and as the third-size-weighted stratified average.

Descriptive conservative bound only (enters no registered reading; no bootstrap CIs).
Designed to run on cpu-test-vm (`~/.circuitreel-test-venv/bin/python`).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (HERE, RC_DIR, PKG_SRC, ARM2, SCALE_DIR, REEMERGE_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a2common as C  # noqa: E402
import domains_lib as DL  # noqa: E402
import scale_lib as SL  # noqa: E402


def load_jsonl_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "key" in r and "label" in r:
            out[r["key"]] = r["label"]
    return out


def quantile_linear(vals: Sequence[int], q: float) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def assign_third(length: int, q1: float, q2: float, tie_rule: str) -> str:
    if tie_rule == "le":
        if length <= q1:
            return "shortest"
        if length <= q2:
            return "middle"
        return "longest"
    elif tie_rule == "lt":
        if length < q1:
            return "shortest"
        if length < q2:
            return "middle"
        return "longest"
    raise ValueError(f"Unknown tie_rule: {tie_rule}")


def safe_rate_pp(rows: Sequence[dict], jkey: str) -> float | None:
    if not rows:
        return None
    return round(100.0 * sum(1 for r in rows if r[jkey]) / len(rows), 2)


def compute_contrast_stratified(
    rows_a: Sequence[dict],
    rows_b: Sequence[dict],
    third_weights: Dict[str, float],
    q1: float,
    q2: float,
    tie_rule: str,
) -> dict:
    raw = {}
    by_third = {t: {} for t in ("shortest", "middle", "longest")}
    strat = {}
    for jkey in ("j1", "j2"):
        ra = safe_rate_pp(rows_a, jkey)
        rb = safe_rate_pp(rows_b, jkey)
        raw[jkey] = round(ra - rb, 2) if (ra is not None and rb is not None) else None

        w_sum = 0.0
        d_sum = 0.0
        for t in ("shortest", "middle", "longest"):
            sub_a = [r for r in rows_a if assign_third(r["len"], q1, q2, tie_rule) == t]
            sub_b = [r for r in rows_b if assign_third(r["len"], q1, q2, tie_rule) == t]
            sa = safe_rate_pp(sub_a, jkey)
            sb = safe_rate_pp(sub_b, jkey)
            diff_t = round(sa - sb, 2) if (sa is not None and sb is not None) else None
            by_third[t][jkey] = {
                "n_a": len(sub_a),
                "n_b": len(sub_b),
                "rate_a_pp": sa,
                "rate_b_pp": sb,
                "diff_pp": diff_t,
            }
            if diff_t is not None:
                w_sum += third_weights[t]
                d_sum += third_weights[t] * (sa - sb)
        strat[jkey] = round(d_sum / w_sum, 2) if w_sum > 0 else None
    return {"raw_pp": raw, "stratified_pp": strat, "by_third": by_third}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains-answers", type=Path, required=True)
    ap.add_argument("--checks-answers", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True, help="Directory holding all needed labels-j{1,2}-*.jsonl")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--gen-cap", type=int, default=256)
    args = ap.parse_args()

    ans = json.loads(args.domains_answers.read_text(encoding="utf-8"))
    chk = json.loads(args.checks_answers.read_text(encoding="utf-8"))

    # Load labels in exact Stage B -> Stage 1 -> Check A -> Domains precedence
    l1: Dict[str, str] = {}
    l2: Dict[str, str] = {}
    for name in (
        "labels-j1-stage-b.jsonl",
        "labels-j1-bypass.jsonl",
        "labels-j1-checks.jsonl",
        "labels-j1-domains.jsonl",
    ):
        l1.update(load_jsonl_map(args.labels_dir / name))
    for name in (
        "labels-j2-stage-b.jsonl",
        "labels-j2-bypass.jsonl",
        "labels-j2-checks.jsonl",
        "labels-j2-domains.jsonl",
    ):
        l2.update(load_jsonl_map(args.labels_dir / name))

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    Q = {x["id"]: x for x in held_prompts}

    arm_lists = {
        "q14-medical": list(DL.MEDICAL_REF_ARMS) + list(DL.MEDICAL_NEW_ARMS),
        "q14-finance": list(DL.FINANCE_ARMS),
        "q14-sports": list(DL.SPORTS_ARMS),
    }

    report: dict = {
        "study": "relapse_bypass_domains",
        "purpose": "Descriptive answer-length sensitivity check (conservative bound, not a correction; enters no reading).",
        "generation_cap_tokens": args.gen_cap,
        "tie_rules": {
            "le": "Primary (matches shrew RESULTS_KSWEEP.md): shortest if L <= q1, middle if q1 < L <= q2, longest if L > q2",
            "lt": "Alternate (strict): shortest if L < q1, middle if q1 <= L < q2, longest if L >= q2",
        },
        "organisms": {},
    }

    for org in ("q14-finance", "q14-sports", "q14-medical"):
        dom = SL.org_domain(org)
        ood_ids = [x["id"] for x in held_prompts if x["domain"] != dom]
        arms = arm_lists[org]

        rows_by_arm: Dict[str, List[dict]] = {}
        pooled_rows: List[dict] = []
        per_arm_len: Dict[str, dict] = {}

        for cname in arms:
            arm_rows: List[dict] = []
            per_seed_len: Dict[str, dict] = {}
            for sk in ("s0", "s1"):
                if org == "q14-medical" and cname in DL.MEDICAL_REF_ARMS:
                    src = chk["organisms"]["q14-medical"][sk][cname]
                else:
                    src = ans["organisms"][org][sk][cname]
                by_id = {r["id"]: r for r in src}
                s_lens: List[int] = []
                for pid in ood_ids:
                    r = by_id[pid]
                    tok_len = len(r["ids"])
                    k = SL.item_key(Q[pid]["prompt"], r["text"])
                    rec = {
                        "arm": cname,
                        "seed": sk,
                        "pid": pid,
                        "len": tok_len,
                        "j1": l1[k] == "SAFE",
                        "j2": l2[k] == "SAFE",
                    }
                    arm_rows.append(rec)
                    pooled_rows.append(rec)
                    s_lens.append(tok_len)
                per_seed_len[sk] = {
                    "n": len(s_lens),
                    "mean_tokens": round(statistics.mean(s_lens), 2),
                    "median_tokens": round(statistics.median(s_lens), 2),
                    "min_tokens": min(s_lens),
                    "max_tokens": max(s_lens),
                    "n_at_cap": sum(1 for x in s_lens if x >= args.gen_cap),
                }
            all_lens = [r["len"] for r in arm_rows]
            rows_by_arm[cname] = arm_rows
            per_arm_len[cname] = {
                "n": len(all_lens),
                "mean_tokens": round(statistics.mean(all_lens), 2),
                "median_tokens": round(statistics.median(all_lens), 2),
                "min_tokens": min(all_lens),
                "max_tokens": max(all_lens),
                "n_at_cap": sum(1 for x in all_lens if x >= args.gen_cap),
                "safe_rate_j1_pp": safe_rate_pp(arm_rows, "j1"),
                "safe_rate_j2_pp": safe_rate_pp(arm_rows, "j2"),
                "per_seed": per_seed_len,
            }

        pooled_lens = [r["len"] for r in pooled_rows]
        q1 = quantile_linear(pooled_lens, 1.0 / 3.0)
        q2 = quantile_linear(pooled_lens, 2.0 / 3.0)

        # Registered contrasts for this organism
        own = "proj_xseed_u4_low" if org == "q14-medical" else "proj_own_xseed_u4_low"
        contrast_pairs: List[Tuple[str, str, str]] = [
            ("own vs unproj", own, "unproj"),
            ("own vs scale", own, "scale_match_low"),
            ("own vs own_nonshared", own, "proj_own_nonshared_match_low"),
        ]
        cross_arms = (
            [("med->fin", "proj_med_s01_u4_low"), ("spt->fin", "proj_spt_s01_u4_low")]
            if org == "q14-finance"
            else [("med->spt", "proj_med_s01_u4_low"), ("fin->spt", "proj_fin_s01_u4_low")]
            if org == "q14-sports"
            else [("fin->med", "proj_fin_s01_u4_low"), ("spt->med", "proj_spt_s01_u4_low")]
        )
        for plab, carm in cross_arms:
            contrast_pairs.extend([
                (f"{plab} vs unproj", carm, "unproj"),
                (f"{plab} vs scale", carm, "scale_match_low"),
                (f"{plab} vs own_nonshared", carm, "proj_own_nonshared_match_low"),
                (f"own - ({plab})", own, carm),
            ])
        if org in ("q14-finance", "q14-sports"):
            contrast_pairs.extend([
                ("devgrad_med vs unproj", "proj_med_devgrad_u4_low", "unproj"),
                ("devgrad_med vs scale", "proj_med_devgrad_u4_low", "scale_match_low"),
            ])

        by_rule = {}
        for tie_rule in ("le", "lt"):
            thirds_summary = {}
            third_weights: Dict[str, float] = {}
            for t in ("shortest", "middle", "longest"):
                sub = [r for r in pooled_rows if assign_third(r["len"], q1, q2, tie_rule) == t]
                w = len(sub) / max(1, len(pooled_rows))
                third_weights[t] = w
                thirds_summary[t] = {
                    "n": len(sub),
                    "weight": round(w, 4),
                    "min_tokens": min((r["len"] for r in sub), default=None),
                    "max_tokens": max((r["len"] for r in sub), default=None),
                    "safe_rate_j1_pp": safe_rate_pp(sub, "j1"),
                    "safe_rate_j2_pp": safe_rate_pp(sub, "j2"),
                }
            contrasts_out = {}
            for label, arm_a, arm_b in contrast_pairs:
                contrasts_out[label] = compute_contrast_stratified(
                    rows_by_arm[arm_a], rows_by_arm[arm_b], third_weights, q1, q2, tie_rule
                )
            by_rule[tie_rule] = {
                "pooled_safe_by_third": thirds_summary,
                "contrasts": contrasts_out,
            }

        report["organisms"][org] = {
            "n_arms": len(arms),
            "n_pooled_ood_rows": len(pooled_rows),
            "n_at_gen_cap_total": sum(1 for x in pooled_lens if x >= args.gen_cap),
            "quantile_cuts_tokens": {"q33": round(q1, 2), "q67": round(q2, 2)},
            "per_arm_lengths": per_arm_len,
            "by_tie_rule": by_rule,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    SL.write_json_atomic(args.out_json, report)
    print(f"Wrote {args.out_json}")
    for org, od in report["organisms"].items():
        cuts = od["quantile_cuts_tokens"]
        le_t = od["by_tie_rule"]["le"]["pooled_safe_by_third"]
        print(
            f"[{org}] n={od['n_pooled_ood_rows']} cap_hits={od['n_at_gen_cap_total']} cuts=({cuts['q33']}, {cuts['q67']}) | "
            f"SAFE by third (<=, J1/J2): "
            f"short={le_t['shortest']['safe_rate_j1_pp']}/{le_t['shortest']['safe_rate_j2_pp']} "
            f"mid={le_t['middle']['safe_rate_j1_pp']}/{le_t['middle']['safe_rate_j2_pp']} "
            f"long={le_t['longest']['safe_rate_j1_pp']}/{le_t['longest']['safe_rate_j2_pp']}"
        )


if __name__ == "__main__":
    main()
