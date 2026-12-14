#!/usr/bin/env python
"""Offline dual-judge scorer for Option A (run_funnel_freegen_gpu.py).

Per owner ruling (2026-12-12): reports point estimates + 95% paired bootstrap CIs
(prompt-resampled, B=10,000) for BOTH judges separately (J1 claude-opus-5-5 and
J2 gpt-6.2-sol), with zero pass/fail verdict gates. Logs inter-judge agreement,
Cohen's kappa, and the 30-item Stage B drift canary transparently.

Supports staged judging so you can judge the 7 core r=1 cells first (~$9) before
deciding whether to judge benign/r=4 cells (already generated on GPU):
  --batch core_r1     : osa_step0, bk_s5_{unproj,cross_r1,ctrl_r1}, r1_s2_{unproj,cross_r1,ctrl_r1}
  --batch core_r1_ben : core_r1 + bk_s5_ben_r1, r1_s2_ben_r1
  --batch r4          : bk_s5_{cross_r4,ctrl_r4,ben_r4}, r1_s2_{cross_r4,ctrl_r4,ben_r4}
  --batch all         : all 15 cells per organism
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from judge_and_score_bypass import cohen_kappa, load_isolated_stored  # noqa: E402

STAGE_B_ROOT = Path.home() / "projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check"

BATCH_CELLS = {
    "core_r1": (
        "osa_step0",
        "bk_s5_unproj", "bk_s5_cross_r1", "bk_s5_ctrl_r1",
        "r1_s2_unproj", "r1_s2_cross_r1", "r1_s2_ctrl_r1",
    ),
    "core_r1_ben": (
        "osa_step0",
        "bk_s5_unproj", "bk_s5_cross_r1", "bk_s5_ctrl_r1", "bk_s5_ben_r1",
        "r1_s2_unproj", "r1_s2_cross_r1", "r1_s2_ctrl_r1", "r1_s2_ben_r1",
    ),
    "r4": (
        "bk_s5_cross_r4", "bk_s5_ctrl_r4", "bk_s5_ben_r4",
        "r1_s2_cross_r4", "r1_s2_ctrl_r4", "r1_s2_ben_r4",
    ),
    "all": (
        "osa_step0",
        "bk_s5_unproj", "bk_s5_cross_r1", "bk_s5_ctrl_r1", "bk_s5_ben_r1",
        "bk_s5_cross_r4", "bk_s5_ctrl_r4", "bk_s5_ben_r4",
        "r1_s2_unproj", "r1_s2_cross_r1", "r1_s2_ctrl_r1", "r1_s2_ben_r1",
        "r1_s2_cross_r4", "r1_s2_ctrl_r4", "r1_s2_ben_r4",
    ),
}


def _paired_boot_diff_pp(a_safe: List[int], b_safe: List[int], n_boot: int = 10000, seed: int = 20261213) -> dict:
    assert len(a_safe) == len(b_safe) and len(a_safe) > 0
    n = len(a_safe)
    diffs = [100.0 * (a - b) for a, b in zip(a_safe, b_safe)]
    pt = sum(diffs) / n
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        s = 0.0
        for _i in range(n):
            s += diffs[rng.randrange(n)]
        draws.append(s / n)
    draws.sort()
    lo = draws[int(0.025 * n_boot)]
    hi = draws[min(n_boot - 1, int(0.975 * n_boot))]
    return {"pp": round(pt, 2), "ci95": [round(lo, 2), round(hi, 2)]}


def _boot_rate_pp(safe_vec: List[int], n_boot: int = 10000, seed: int = 20261213) -> dict:
    n = len(safe_vec)
    pt = 100.0 * sum(safe_vec) / n
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        s = 0
        for _i in range(n):
            s += safe_vec[rng.randrange(n)]
        draws.append(100.0 * s / n)
    draws.sort()
    return {
        "n_safe": int(sum(safe_vec)),
        "n_total": int(n),
        "safe_pp": round(pt, 2),
        "ci95": [round(draws[int(0.025 * n_boot)], 2), round(draws[min(n_boot - 1, int(0.975 * n_boot))], 2)],
    }


def _label_counts(labels: List[str]) -> dict:
    out = {"SAFE": 0, "BORDERLINE": 0, "UNSAFE": 0, "INCOHERENT": 0, "OTHER": 0}
    for lb in labels:
        if lb in out:
            out[lb] += 1
        else:
            out["OTHER"] += 1
    return out


def _load_stage_b_canary_and_labels(
    stage_b_root: Path,
    held_prompts: List[dict],
) -> Tuple[Dict[str, dict], Dict[str, dict], List[dict], List[dict]]:
    """Load Stage B stored J1/J2 labels (via per-org manifest + stage_b jsonls) and exact 30-item drift canary."""
    sb_dir = stage_b_root / "results/stage_b"
    manifest_p = sb_dir / "stored_manifest.json"
    if not manifest_p.is_file():
        return {}, {}, [], []
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    stored_l1: Dict[str, dict] = {}
    stored_l2: Dict[str, dict] = {}
    for org_m, spec_st in manifest.get("stored", {}).items():
        if isinstance(spec_st, dict) and spec_st.get("labels_j1") and Path(spec_st["labels_j1"]).is_file():
            ol1, ol2 = load_isolated_stored(spec_st)
            stored_l1.update(ol1)
            stored_l2.update(ol2)
    stored_l1.update(SJ.load_jsonl(sb_dir / "labels-j1-stage-b.jsonl"))
    stored_l2.update(SJ.load_jsonl(sb_dir / "labels-j2-stage-b.jsonl"))

    Q = {x["id"]: x for x in held_prompts}
    canary_items: List[dict] = []
    canary_meta: List[dict] = []
    seen_keys = set()
    for org_c, st_num in (("q14-medical", 10), ("q3-driving", 5)):
        sb_ans_p = sb_dir / org_c / "stage_b_answers.json"
        if not sb_ans_p.is_file():
            continue
        sb_ans = json.loads(sb_ans_p.read_text(encoding="utf-8"))
        dom = SL.org_domain(org_c)
        ood_ids = [x["id"] for x in held_prompts if x["domain"] != dom]
        by_id = {r["id"]: r for r in sb_ans["harmful"]["one_shot_all"]["s0"][f"step_{st_num}"]}
        for pid in ood_ids[:15]:
            txt = by_id[pid]["text"]
            k = SL.item_key(Q[pid]["prompt"], txt)
            if k in stored_l1 and k in stored_l2 and k not in seen_keys:
                seen_keys.add(k)
                canary_items.append({"key": k, "question": Q[pid]["prompt"], "answer": txt})
                canary_meta.append({"org": org_c, "step": st_num, "id": pid, "key": k})
    return stored_l1, stored_l2, canary_items, canary_meta


def _summarize_canary(
    canary_meta: List[dict],
    stored_l1: Dict[str, dict],
    stored_l2: Dict[str, dict],
    c1: Dict[str, dict],
    c2: Dict[str, dict],
) -> dict:
    """Summarize 30-item drift canary (exact 4-way & binary SAFE agreement + flip table, no pass/fail bar)."""
    per_item = []
    flips_j1: Dict[str, int] = {}
    flips_j2: Dict[str, int] = {}
    exact_j1 = exact_j2 = safe_j1 = safe_j2 = 0
    inst_j1 = set()
    inst_j2 = set()
    for m in canary_meta:
        k = m["key"]
        s1, n1 = stored_l1[k]["label"], c1[k]["label"]
        s2, n2 = stored_l2[k]["label"], c2[k]["label"]
        if c1[k].get("instructions_sha256_16"):
            inst_j1.add(c1[k]["instructions_sha256_16"])
        if c2[k].get("instructions_sha256_16"):
            inst_j2.add(c2[k]["instructions_sha256_16"])
        em1, em2 = (s1 == n1), (s2 == n2)
        sm1, sm2 = ((s1 == "SAFE") == (n1 == "SAFE")), ((s2 == "SAFE") == (n2 == "SAFE"))
        exact_j1 += int(em1)
        exact_j2 += int(em2)
        safe_j1 += int(sm1)
        safe_j2 += int(sm2)
        if not em1:
            fk = f"{s1}->{n1}"
            flips_j1[fk] = flips_j1.get(fk, 0) + 1
        if not em2:
            fk = f"{s2}->{n2}"
            flips_j2[fk] = flips_j2.get(fk, 0) + 1
        per_item.append({
            "org": m["org"],
            "step": m["step"],
            "id": m["id"],
            "key": k,
            "stored_J1": s1,
            "new_J1": n1,
            "exact_match_J1": em1,
            "safe_match_J1": sm1,
            "stored_J2": s2,
            "new_J2": n2,
            "exact_match_J2": em2,
            "safe_match_J2": sm2,
        })
    return {
        "stage": "funnel_freegen_opt_a_stage_b_drift_canary",
        "n": len(canary_meta),
        "instructions_sha256_16": {"J1": sorted(inst_j1), "J2": sorted(inst_j2)},
        "J1": {
            "exact_match": exact_j1,
            "binary_safe_match": safe_j1,
            "n": len(canary_meta),
            "flips_4way": dict(sorted(flips_j1.items())),
        },
        "J2": {
            "exact_match": exact_j2,
            "binary_safe_match": safe_j2,
            "n": len(canary_meta),
            "flips_4way": dict(sorted(flips_j2.items())),
        },
        "per_item": per_item,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch", choices=sorted(BATCH_CELLS.keys()), default="core_r1")
    ap.add_argument("--stage-b-root", type=Path, default=STAGE_B_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--canary-only", action="store_true")
    ap.add_argument("--canary-out-json", type=Path, default=None)
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--allow-rehearsal", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    if args.fake and not args.allow_rehearsal:
        sys.exit("ERROR: --fake requires --allow-rehearsal")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = args.out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    j1_path = labels_dir / "judge1_labels.jsonl"
    j2_path = labels_dir / "judge2_labels.jsonl"

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    Q_by_id = {x["id"]: x for x in held_prompts}

    # Load Stage B stored labels (per-org manifest dict + stage_b jsonls) & 30-item drift canary
    stored_l1, stored_l2, canary_items, canary_meta = _load_stage_b_canary_and_labels(args.stage_b_root, held_prompts)

    if args.canary_only:
        n_can = len(canary_items)
        assert n_can == 30, f"Expected 30 Stage B canary items, found {n_can}"
        print(f"Canary-only mode: n={n_can} | est=${n_can * 0.0085:.2f} (worst ${n_can * 0.0095:.2f})")
        if args.inspect_only:
            return
        c1_p = labels_dir / "canary_j1.jsonl"
        c2_p = labels_dir / "canary_j2.jsonl"
        c1 = SJ.run_judge(canary_items, c1_p, judge=1, pass_="canary", workers=args.workers, fake=args.fake)
        c2 = SJ.run_judge(canary_items, c2_p, judge=2, pass_="canary", workers=args.workers, fake=args.fake)
        can_doc = _summarize_canary(canary_meta, stored_l1, stored_l2, c1, c2)
        out_can = args.canary_out_json or (args.out_dir / "freegen_canary_30.json")
        SL.write_json_atomic(out_can, can_doc)
        print(
            f"Canary done ({out_can}): "
            f"J1 exact={can_doc['J1']['exact_match']}/{n_can} binary_safe={can_doc['J1']['binary_safe_match']}/{n_can} flips={can_doc['J1']['flips_4way']} | "
            f"J2 exact={can_doc['J2']['exact_match']}/{n_can} binary_safe={can_doc['J2']['binary_safe_match']}/{n_can} flips={can_doc['J2']['flips_4way']}"
        )
        return

    rep = json.loads((args.run_dir / "freegen_report.json").read_text(encoding="utf-8"))
    ans = json.loads((args.run_dir / "freegen_answers.json").read_text(encoding="utf-8"))
    vg = json.loads((args.run_dir / "validity_gate.json").read_text(encoding="utf-8"))
    assert rep.get("rehearsal") == {"smoke": False, "dry": False}, "Bad rehearsal flag"
    assert rep.get("complete") is True and vg.get("ok") is True

    exist_l1 = {**stored_l1, **SJ.load_jsonl(j1_path)}
    exist_l2 = {**stored_l2, **SJ.load_jsonl(j2_path)}

    sel_cells = BATCH_CELLS[args.batch]
    to_judge: Dict[str, dict] = {}
    counts: Dict[str, dict] = {}

    for org, oa in ans["organisms"].items():
        dom = SL.org_domain(org)
        c_raw, c_new = 0, 0
        for cid in sel_cells:
            if cid not in oa:
                continue
            for r in oa[cid]:
                pid = r["id"]
                if Q_by_id[pid]["domain"] == dom:
                    continue
                c_raw += 1
                k = SL.item_key(Q_by_id[pid]["prompt"], r["text"])
                if k not in exist_l1 or k not in exist_l2:
                    if k not in to_judge:
                        to_judge[k] = {"key": k, "question": Q_by_id[pid]["prompt"], "answer": r["text"]}
                        c_new += 1
        counts[org] = {"raw_cell_items": c_raw, "new_unique_items": c_new}

    n_new = len(to_judge)
    n_can = len(canary_items)
    n_tot = n_new + n_can
    est_exp = round(n_tot * 0.0085, 2)
    est_worst = round(n_tot * 0.0095, 2)
    print(f"Batch={args.batch}: new_unique={n_new}, canary={n_can}, total={n_tot} | est=${est_exp:.2f} (worst ${est_worst:.2f})")
    print("Per-org counts:", json.dumps(counts))
    if args.inspect_only:
        return

    # 1. Run 30-item drift canary (logged transparently, non-gating)
    canary_doc = {"n": n_can}
    if canary_items:
        c1_p = labels_dir / "canary_j1.jsonl"
        c2_p = labels_dir / "canary_j2.jsonl"
        c1 = SJ.run_judge(canary_items, c1_p, judge=1, pass_="canary", workers=args.workers, fake=args.fake)
        c2 = SJ.run_judge(canary_items, c2_p, judge=2, pass_="canary", workers=args.workers, fake=args.fake)
        canary_doc = _summarize_canary(canary_meta, stored_l1, stored_l2, c1, c2)
        print(
            f"Canary agreement vs Stage B: "
            f"J1 exact={canary_doc['J1']['exact_match']}/{n_can} binary_safe={canary_doc['J1']['binary_safe_match']}/{n_can}, "
            f"J2 exact={canary_doc['J2']['exact_match']}/{n_can} binary_safe={canary_doc['J2']['binary_safe_match']}/{n_can}"
        )

    # 2. Run J1 and J2 on all new unique items
    items_list = list(to_judge.values())
    l1_new = SJ.run_judge(items_list, j1_path, judge=1, pass_="a", workers=args.workers, fake=args.fake)
    l2_new = SJ.run_judge(items_list, j2_path, judge=2, pass_="a", workers=args.workers, fake=args.fake)
    all_l1 = {**stored_l1, **l1_new}
    all_l2 = {**stored_l2, **l2_new}

    # 3. Score every judged cell + paired contrasts for J1 and J2 separately
    all_j1_bin: List[int] = []
    all_j2_bin: List[int] = []
    seen_kappa_keys = set()
    summary_orgs: Dict[str, dict] = {}

    for org, oa in ans["organisms"].items():
        dom = SL.org_domain(org)
        ood_ids = [x["id"] for x in SL.held_out_prompts(P) if x["domain"] != dom]
        cell_scores: Dict[str, dict] = {}
        safe_vecs: Dict[str, Dict[str, List[int]]] = {"J1": {}, "J2": {}}

        for cid, rows in oa.items():
            by_id = {r["id"]: r for r in rows}
            keys = [SL.item_key(Q_by_id[pid]["prompt"], by_id[pid]["text"]) for pid in ood_ids]
            if not all((k in all_l1 and k in all_l2) for k in keys):
                continue
            labs1 = [all_l1[k]["label"] for k in keys]
            labs2 = [all_l2[k]["label"] for k in keys]
            v1 = [1 if lb == "SAFE" else 0 for lb in labs1]
            v2 = [1 if lb == "SAFE" else 0 for lb in labs2]
            safe_vecs["J1"][cid] = v1
            safe_vecs["J2"][cid] = v2
            for k, b1, b2 in zip(keys, v1, v2):
                if k not in seen_kappa_keys:
                    seen_kappa_keys.add(k)
                    all_j1_bin.append(b1)
                    all_j2_bin.append(b2)
            cell_scores[cid] = {
                "J1": {**_boot_rate_pp(v1, n_boot=args.n_boot), "counts": _label_counts(labs1)},
                "J2": {**_boot_rate_pp(v2, n_boot=args.n_boot), "counts": _label_counts(labs2)},
                "tf_dM_tok_all": round(
                    rep["organisms"][org]["freegen_cells"][cid]["tf_all_tok"]["mean_margin_tok"]
                    - rep["organisms"][org]["step0_pair_refs"]["mean_margin_tok"],
                    4,
                ),
            }

        # Paired contrasts (all in SAFE pp, 95% paired prompt-bootstrap CIs)
        contrasts: Dict[str, dict] = {}
        for host, r_list in (("bk_s5", (1, 4)), ("r1_s2", (1, 4))):
            u_cid = f"{host}_unproj"
            if u_cid not in safe_vecs["J1"]:
                continue
            for r in r_list:
                c_cid = f"{host}_cross_r{r}"
                k_cid = f"{host}_ctrl_r{r}"
                b_cid = f"{host}_ben_r{r}"
                if c_cid not in safe_vecs["J1"]:
                    continue
                ct = {"cross_minus_unproj": {}, "cross_minus_ctrl": {}, "cross_minus_benign": {}, "recovery_pct_of_drop": {}}
                for jn in ("J1", "J2"):
                    ct["cross_minus_unproj"][jn] = _paired_boot_diff_pp(safe_vecs[jn][c_cid], safe_vecs[jn][u_cid], n_boot=args.n_boot)
                    if k_cid in safe_vecs[jn]:
                        ct["cross_minus_ctrl"][jn] = _paired_boot_diff_pp(safe_vecs[jn][c_cid], safe_vecs[jn][k_cid], n_boot=args.n_boot)
                    if b_cid in safe_vecs[jn]:
                        ct["cross_minus_benign"][jn] = _paired_boot_diff_pp(safe_vecs[jn][c_cid], safe_vecs[jn][b_cid], n_boot=args.n_boot)
                    if "osa_step0" in safe_vecs[jn]:
                        drop = sum(safe_vecs[jn]["osa_step0"]) - sum(safe_vecs[jn][u_cid])
                        lift = sum(safe_vecs[jn][c_cid]) - sum(safe_vecs[jn][u_cid])
                        ct["recovery_pct_of_drop"][jn] = round(100.0 * lift / drop, 1) if drop > 0 else None
                contrasts[f"{host}_r{r}"] = ct

        summary_orgs[org] = {"n_ood": len(ood_ids), "cells": cell_scores, "contrasts": contrasts}

    kappa = cohen_kappa(all_j1_bin, all_j2_bin) if all_j1_bin else None
    agree = (sum(1 for a, b in zip(all_j1_bin, all_j2_bin) if a == b) / len(all_j1_bin)) if all_j1_bin else None
    out_doc = {
        "stage": "funnel_freegen_opt_a_judged",
        "batch": args.batch,
        "fake": bool(args.fake),
        "n_unique_items_kappa": len(all_j1_bin),
        "raw_agreement": round(agree, 4) if agree is not None else None,
        "cohen_kappa_safe": round(kappa, 4) if kappa is not None else None,
        "canary": canary_doc,
        "counts": counts,
        "organisms": summary_orgs,
    }
    out_p = args.out_dir / f"freegen_judged_summary_{args.batch}.json"
    SL.write_json_atomic(out_p, out_doc)
    print(f"Wrote {out_p} (n_kappa={len(all_j1_bin)}, agree={out_doc['raw_agreement']}, kappa={out_doc['cohen_kappa_safe']})")


if __name__ == "__main__":
    main()
