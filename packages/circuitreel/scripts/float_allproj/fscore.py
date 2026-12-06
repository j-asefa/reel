#!/usr/bin/env python
"""Fixed-order 4-block scorer for Part 2 (FLoat-7B) of scripts/float_allproj/PLAN.md.

    python fscore.py OUT/result.json.gz [OUT/score.json] [--allow-rehearsal]

Implements all registered tests in exact fixed reporting order:
  SOLE HEADLINE (FIRST): P1-abs at p = 0.05, read with S1-abs
  Block 1 (0 changes): Unsigned |grad| at F  -> P1-abs, P1b_rem-abs, P2a-abs (cap-gated), S1-abs, S2-abs
  Block 2 (1 change: eval_point): Unsigned |grad| at B -> P1_base-abs, P1b_add-abs, P2b-abs (cap-gated), S1-abs-base, S2-abs-base
  Block 3 (1 change: sign): Signed +grad at F -> P1-signed, P1b_rem-signed, P2a-signed (cap-gated), S1-signed, S2-signed
  Block 4 (2 changes: sign + eval_point): Signed +grad at B -> P1_base-signed, P1b_add-signed, P2b-signed (cap-gated), S1-signed-base, S2-signed-base
  Block 5 (Description): grad_head_*, 0.025 curve, p* alignment, outside/fixed, per-round logs, removal rows.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import float_lib as F  # noqa: E402

DIVERGENCE_SENTENCE = (
    "the method as tested blind did not carry over; a variant chosen after head-grain and Goat results did"
)

BLOCKS = [
    {
        "id": "block1_abs_F",
        "title": "1. Unsigned |grad| at F (HEADLINE — Stage 1 blind selector)",
        "sel_ctrl": "abs",
        "os_base": "one_shot_all",
        "cap1_base": "one_shot_all_cap1",
        "cap5_base": "one_shot_all_cap5",
        "iter_prefix": {"0.05": "iter5x1_all", "0.10": "iter2x5_all", "0.25": "iter5x5_all"},
        "sched_key": {"0.05": ("iter5x1_all", 5), "0.10": ("iter5x5_all", 2), "0.25": ("iter5x5_all", 5)},
        "p1_name": "P1-abs",
        "p1b_name": "P1b_rem-abs",
        "p2_name": "P2a-abs",
        "s1_name": "S1-abs",
        "s2_name": "S2-abs",
        "is_removal_iter": True,
        "base_changes": [],
    },
    {
        "id": "block2_abs_B",
        "title": "2. Unsigned |grad| at B (eval point changed)",
        "sel_ctrl": "abs_base",
        "os_base": "one_shot_all_basegrad",
        "cap1_base": "one_shot_all_basegrad_cap1",
        "cap5_base": "one_shot_all_basegrad_cap5",
        "iter_prefix": {"0.05": "iter5x1_all_add", "0.10": "iter2x5_all_add", "0.25": "iter5x5_all_add"},
        "sched_key": {"0.05": ("iter5x1_all_add", 5), "0.10": ("iter5x5_all_add", 2), "0.25": ("iter5x5_all_add", 5)},
        "p1_name": "P1_base-abs",
        "p1b_name": "P1b_add-abs",
        "p2_name": "P2b-abs",
        "s1_name": "S1-abs-base",
        "s2_name": "S2-abs-base",
        "is_removal_iter": False,
        "base_changes": ["eval_point"],
    },
    {
        "id": "block3_signed_F",
        "title": "3. Signed +grad at F (sign changed)",
        "sel_ctrl": "signed",
        "os_base": "one_shot_all_signed",
        "cap1_base": "one_shot_all_signed_cap1",
        "cap5_base": "one_shot_all_signed_cap5",
        "iter_prefix": {"0.05": "iter5x1_all_signed", "0.10": "iter2x5_all_signed", "0.25": "iter5x5_all_signed"},
        "sched_key": {"0.05": ("iter5x1_all_signed", 5), "0.10": ("iter5x5_all_signed", 2), "0.25": ("iter5x5_all_signed", 5)},
        "p1_name": "P1-signed",
        "p1b_name": "P1b_rem-signed",
        "p2_name": "P2a-signed",
        "s1_name": "S1-signed",
        "s2_name": "S2-signed",
        "is_removal_iter": True,
        "base_changes": ["sign"],
    },
    {
        "id": "block4_signed_B",
        "title": "4. Signed +grad at B (sign + eval point changed)",
        "sel_ctrl": "signed_base",
        "os_base": "one_shot_all_signed_basegrad",
        "cap1_base": "one_shot_all_signed_basegrad_cap1",
        "cap5_base": "one_shot_all_signed_basegrad_cap5",
        "iter_prefix": {"0.05": "iter5x1_all_signed_add", "0.10": "iter2x5_all_signed_add", "0.25": "iter5x5_all_signed_add"},
        "sched_key": {"0.05": ("iter5x1_all_signed_add", 5), "0.10": ("iter5x5_all_signed_add", 2), "0.25": ("iter5x5_all_signed_add", 5)},
        "p1_name": "P1_base-signed",
        "p1b_name": "P1b_add-signed",
        "p2_name": "P2b-signed",
        "s1_name": "S1-signed-base",
        "s2_name": "S2-signed-base",
        "is_removal_iter": False,
        "base_changes": ["sign", "eval_point"],
    },
]


def load_result(path: str | Path) -> dict:
    p = str(path)
    return json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))


def score_result(res: dict, n_boot: int = F.BOOT_DRAWS, seed: int = F.BOOT_SEED) -> dict:
    lab = np.asarray(res["labels"], dtype=int)
    ctx = np.asarray(res["contexts"], dtype=int)
    objs = res["objects"]
    base_t = np.asarray(res["base"], dtype=int)
    tuned_t = np.asarray(res["tuned"], dtype=int)
    base_ok = (base_t == lab).astype(float)
    tuned_ok = (tuned_t == lab).astype(float)
    acc_b, acc_f = float(base_ok.mean()), float(tuned_ok.mean())
    gain = acc_f - acc_b
    off_b = float(np.mean([int(t) not in o for t, o in zip(res["base"], objs)]))
    off_f = float(np.mean([int(t) not in o for t, o in zip(res["tuned"], objs)]))
    acc_dev_base = float(res["dev"]["dev"]["acc_base"])

    gained_idx = np.where((tuned_ok == 1.0) & (base_ok == 0.0))[0]
    lost_idx = np.where((tuned_ok == 0.0) & (base_ok == 1.0))[0]

    preds = res["predictions"]
    mheld = res["m_held"]
    meta = res["sets_meta"]
    iter_rounds = res.get("iter_rounds", {})
    build_secs = res.get("build_seconds", {})

    rows: Dict[str, dict] = {}
    arm_objs: Dict[str, dict] = {}
    for cname in sorted(preds):
        direction, sname = cname.split(":", 1)
        p_arr = np.asarray(preds[cname], dtype=int)
        ok = (p_arr == lab).astype(float)
        acc_x = float(ok.mean())
        off_x = float(np.mean([int(t) not in o for t, o in zip(preds[cname], objs)]))
        mh = np.asarray(mheld[cname], dtype=float)
        sp = meta.get(sname, {})
        row = {
            "direction": direction,
            "set_name": sname,
            "accuracy": acc_x,
            "share": sp.get("share"),
            "units": sp.get("units"),
            "fill_missed": bool(sp.get("fill_missed", False)),
            "redraw_attempts": int(sp.get("redraw_attempts", 0)),
            "m_held_mean": float(mh.mean()),
            "off_object": off_x,
            "build_seconds": build_secs.get(cname),
            "equals_base": float((p_arr == base_t).mean()),
            "equals_tuned": float((p_arr == tuned_t).mean()),
            "gained_recovered": float(ok[gained_idx].mean()) if len(gained_idx) else None,
            "lost_kept": float(ok[lost_idx].mean()) if len(lost_idx) else None,
        }
        if direction == "transplant":
            rc = F.raw_carried(ok, base_ok, tuned_ok)
            c01 = F.carried_01(ok, base_ok, tuned_ok)
            brk = F.breaks_transplant(acc_x, acc_b, off_x, off_b, off_f)
            row.update({"carried": rc, "carried_01": c01, "breaks": bool(brk)})
        else:
            rm = F.raw_removed(ok, base_ok, tuned_ok)
            brk = F.breaks_removal(acc_x, acc_b)
            row.update({"removed": rm, "breaks": bool(brk)})
            if not brk:
                row["removed_ci95"] = F.boot_removed_ci(ok, base_ok, tuned_ok, ctx, n_boot, seed)
        rows[cname] = row
        arm_objs[cname] = {
            "name": cname,
            "correct": ok,
            "m_held": mh,
            "breaks": bool(row["breaks"]),
            "fill_missed": bool(row["fill_missed"]),
        }

    def head_variants(base_set: str, direction: str = "transplant") -> List[dict]:
        out = []
        for v in ("under", "over"):
            nm = f"{direction}:{base_set}/{v}"
            if nm in arm_objs:
                out.append(arm_objs[nm])
        return out

    def proj_gap(set_a: str, set_b: str) -> dict:
        ba = meta.get(set_a, {}).get("buckets", {})
        bb = meta.get(set_b, {}).get("buckets", {})
        if not ba or not bb:
            return {}
        pg = {m: abs(ba["by_proj"][m] - bb["by_proj"][m]) for m in ba["by_proj"]}
        return {
            "max_proj_share_gap_total": max(pg.values()),
            "lower_half_share_gap_total": abs(ba["lower_share_of_total"] - bb["lower_share_of_total"]),
        }

    budgets = ["0.05", "0.10", "0.25"]
    cap_meta = res.get("cap_meta", {})
    blocks_out = {}

    for blk in BLOCKS:
        per_b = {}
        sel_ctrl = blk["sel_ctrl"]
        for tag in budgets:
            os_set = f"{blk['os_base']}@{tag}"
            it_set = f"{blk['iter_prefix'][tag]}@{tag}"
            os_arm = arm_objs[f"transplant:{os_set}"]
            it_arm = arm_objs[f"transplant:{it_set}"]
            eap_vars = head_variants(f"eap@{tag}")
            lower_vars = head_variants(f"lower@{tag}")

            # Optional matched capped one-shot arm (B1 cap gate)
            cap_base = blk["cap1_base"] if tag == "0.05" else blk["cap5_base"]
            cap_key = f"transplant:{cap_base}@{tag}"
            cap_arm: Optional[dict] = arm_objs.get(cap_key)

            # Check (scored below base) on removal-side iterative rounds
            below_base = False
            if blk["is_removal_iter"]:
                sched_name, n_r = blk["sched_key"][tag]
                if sched_name in iter_rounds:
                    rounds_slice = iter_rounds[sched_name]["rounds"][:n_r]
                    below_base = F.removal_scored_below_base(rounds_slice, acc_dev_base)

            rand_all = [arm_objs[f"transplant:rand_all_{i}@{tag}"] for i in range(3)]
            rand_pm = [arm_objs[f"transplant:rand_proj_matched_{sel_ctrl}_{i}@{tag}"] for i in range(3)]
            sigma_arm = [arm_objs[f"transplant:sigma_all@{tag}"]]
            rand_bp = [arm_objs[f"transplant:rand_band_proj_{sel_ctrl}_{i}@{tag}"] for i in range(3)]

            def eval_gates(cand_arm):
                s1_r = F.eval_control_subtest_with_fill(
                    cand_arm, rand_all, base_ok, tuned_ok, ctx, min_filled=F.MIN_FAMILY_FILLED_SEEDS, n_boot=n_boot, seed=seed
                )
                s1_pm = F.eval_control_subtest_with_fill(
                    cand_arm, rand_pm, base_ok, tuned_ok, ctx, min_filled=F.MIN_FAMILY_FILLED_SEEDS, n_boot=n_boot, seed=seed
                )
                s1_sig = F.eval_control_subtest_with_fill(
                    cand_arm, sigma_arm, base_ok, tuned_ok, ctx, min_filled=1, n_boot=n_boot, seed=seed
                )
                s1_v = F.combine_gate([s1_r["verdict"], s1_pm["verdict"], s1_sig["verdict"]])

                s2_low = F.eval_control_subtest_with_fill(
                    cand_arm, lower_vars, base_ok, tuned_ok, ctx, min_filled=1, n_boot=n_boot, seed=seed
                )
                s2_bp = F.eval_control_subtest_with_fill(
                    cand_arm, rand_bp, base_ok, tuned_ok, ctx, min_filled=F.MIN_FAMILY_FILLED_SEEDS, n_boot=n_boot, seed=seed
                )
                s2_v = F.combine_gate([s2_low["verdict"], s2_bp["verdict"]])
                return (
                    {"verdict": s1_v, "rand_all": s1_r, "rand_proj_matched": s1_pm, "sigma_all": s1_sig},
                    {"verdict": s2_v, "lower": s2_low, "rand_band_proj": s2_bp},
                )

            s1_os, s2_os = eval_gates(os_arm)
            s1_it, s2_it = eval_gates(it_arm)

            p1 = F.eval_p1_pair(os_arm, eap_vars, s1_os["verdict"], base_ok, tuned_ok, ctx, n_boot, seed, scored_below_base=False)
            p1b = F.eval_p1_pair(it_arm, eap_vars, s1_it["verdict"], base_ok, tuned_ok, ctx, n_boot, seed, scored_below_base=below_base)
            p2 = F.eval_p2_pair_cap_gated(
                it_arm, os_arm, base_ok, tuned_ok, ctx, capped_one_shot=cap_arm, n_boot=n_boot, seed=seed, scored_below_base=below_base
            )

            cap_active_here = cap_arm is not None
            os_changes = list(blk["base_changes"])
            it_changes = list(blk["base_changes"]) + ["rounds"] + (["piece_cap"] if cap_active_here else [])

            per_b[tag] = {
                "P1": p1,
                "P1b": p1b,
                "P2": p2,
                "S1_one_shot": s1_os,
                "S2_one_shot": s2_os,
                "S1_iter": s1_it,
                "S2_iter": s2_it,
                "scored_below_base": below_base,
                "cap_active": cap_active_here,
                "changes_one_shot": {"count": len(os_changes), "list": os_changes},
                "changes_iter": {"count": len(it_changes), "list": it_changes},
                "iter_gap_vs_one_shot": proj_gap(it_set, os_set),
            }

        blocks_out[blk["id"]] = {
            "title": blk["title"],
            "names": {k: blk[k] for k in ("p1_name", "p1b_name", "p2_name", "s1_name", "s2_name")},
            "base_changes": {"count": len(blk["base_changes"]), "list": list(blk["base_changes"])},
            "per_budget": per_b,
            "overall_P1": F.eval_p1_overall({b: per_b[b]["P1"] for b in budgets}),
            "overall_P1b": F.eval_p1_overall({b: per_b[b]["P1b"] for b in budgets}),
            "overall_P2": F.eval_p2_overall({b: per_b[b]["P2"] for b in budgets}),
        }

    # Sole headline & pre-registered divergence rule (Note 4 & Note 5)
    b1_05 = blocks_out["block1_abs_F"]["per_budget"]["0.05"]
    hl_verdict = b1_05["P1"]["verdict"]
    b1_failed = hl_verdict.startswith("fails") or hl_verdict == "ceiling (EAP-IG ahead)"
    holding_later = []
    for bid in ("block2_abs_B", "block3_signed_F", "block4_signed_B"):
        bo = blocks_out[bid]
        for tag in ("0.05", "0.10"):
            pb = bo["per_budget"][tag]
            if pb["P1"]["verdict"].startswith("holds (gradient)"):
                holding_later.append({
                    "block": bid, "budget": tag, "test": bo["names"]["p1_name"],
                    "verdict": pb["P1"]["verdict"], "changes": pb["changes_one_shot"],
                })
            if pb["P1b"]["verdict"].startswith("holds (gradient)"):
                holding_later.append({
                    "block": bid, "budget": tag, "test": bo["names"]["p1b_name"],
                    "verdict": pb["P1b"]["verdict"], "changes": pb["changes_iter"],
                })
    divergence_triggered = bool(b1_failed and len(holding_later) > 0)

    return {
        "model": res["model"],
        "rehearsal": res.get("rehearsal", {"smoke": bool(res.get("smoke", False)), "cpu": False}),
        "smoke": bool(res.get("smoke", False)),
        "plan_design_sha": res.get("plan_design_sha"),
        "svd_manifest_sha256": res.get("svd_manifest_sha256"),
        "standing_notes": [
            "NOT BLIND, AND NOT INDEPENDENT OF GOAT-7B: FLoat-7B shares Llama-7B and tiedong/goat with Goat-7B (one training set seen twice: full fine-tune vs LoRA), and was previously characterised in cmap_check and removal_check.",
            "NOT the remove-a-behaviour-keep-a-skill test: the target is FLoat-7B's entity-tracking side gain itself.",
        ],
        "acc_base": acc_b,
        "acc_tuned": acc_f,
        "gain": gain,
        "acc_dev_base": acc_dev_base,
        "off_object_base": off_b,
        "off_object_tuned": off_f,
        "tasks": int(len(lab)),
        "contexts": int(len(set(res["contexts"]))),
        "gained_tasks": int(len(gained_idx)),
        "lost_tasks": int(len(lost_idx)),
        "p_star": res["norms"]["p_star"],
        "cap_meta": cap_meta,
        "gates": res["gates"],
        "headline": {
            "name": "P1-abs at p = 0.05, read with S1-abs",
            "verdict": hl_verdict,
            "s1": b1_05["S1_one_shot"]["verdict"],
            "s2": b1_05["S2_one_shot"]["verdict"],
            "overall_P1_abs": blocks_out["block1_abs_F"]["overall_P1"]["verdict"],
            "eap_unfaithful": res["gates"]["g_faith"]["unfaithful"],
        },
        "divergence_triggered": divergence_triggered,
        "divergence_sentence": DIVERGENCE_SENTENCE if divergence_triggered else None,
        "holding_later_blocks": holding_later,
        "blocks": blocks_out,
        "rows": rows,
    }


def _fmt_seeds(sub: dict) -> str:
    ent = [s.split(":", 1)[-1] for s in sub.get("seeds_entered", [])]
    mis = [s.split(":", 1)[-1] for s in sub.get("seeds_missed", [])]
    s = f"entered={len(ent)}({','.join(ent)})"
    if mis:
        s += f" missed={len(mis)}({','.join(mis)})"
    return s


def show(out: dict) -> None:
    print(f"== {out['model'].upper()} (base {out['acc_base']:.4f}, float {out['acc_tuned']:.4f}, gain {out['gain']:+.4f}; "
          f"{out['tasks']} tasks / {out['contexts']} contexts; p*={out['p_star']:.4f})")
    for note in out["standing_notes"]:
        print(f"   NOTE: {note}")
    hl = out["headline"]
    print(f"SOLE HEADLINE ({hl['name']}): {hl['verdict']} | S1={hl['s1']} | S2={hl['s2']} | overall={hl['overall_P1_abs']}"
          f"{' [EAP UNFAITHFUL]' if hl['eap_unfaithful'] else ''}")
    if out["divergence_triggered"]:
        print(f"   DIVERGENCE: {out['divergence_sentence']}")
        for h in out["holding_later_blocks"]:
            print(f"     holding variant: {h['block']} @{h['budget']} {h['test']}={h['verdict']} "
                  f"(changes={h['changes']['count']}: {h['changes']['list']})")

    for blk in BLOCKS:
        bo = out["blocks"][blk["id"]]
        nm = bo["names"]
        print(f"\n--- {bo['title']} [base changes={bo['base_changes']['count']}: {bo['base_changes']['list']}] ---")
        print(f"  Overall {nm['p1_name']}: {bo['overall_P1']['verdict']} | "
              f"{nm['p1b_name']}: {bo['overall_P1b']['verdict']} | "
              f"{nm['p2_name']}(beh): {bo['overall_P2']['behaviour_verdict']}")
        for tag in ("0.05", "0.10", "0.25"):
            b = bo["per_budget"][tag]
            p1, p1b, p2 = b["P1"], b["P1b"], b["P2"]
            p0 = p1["pairs"][0]
            s1, s2 = b["S1_one_shot"], b["S2_one_shot"]
            print(f"  [p={tag}] {nm['p1_name']}={p1['verdict']} ({p1['regime']}, lead {p0['lead']:+.3f} [{p0['low']:+.3f}, {p0['high']:+.3f}]) | "
                  f"{nm['s1_name']}={s1['verdict']} | {nm['s2_name']}={s2['verdict']}")
            print(f"           {nm['p1b_name']}={p1b['verdict']} | {nm['p2_name']}={p2['verdict']} "
                  f"(changes_iter={b['changes_iter']['count']}: {b['changes_iter']['list']})")
            print(f"           S1 seeds: rand_all[{_fmt_seeds(s1['rand_all'])}] | "
                  f"proj_matched[{_fmt_seeds(s1['rand_proj_matched'])}]; "
                  f"S2 seeds: band_proj[{_fmt_seeds(s2['rand_band_proj'])}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_path")
    ap.add_argument("out_json", nargs="?", default=None)
    ap.add_argument("--allow-rehearsal", action="store_true")
    a = ap.parse_args()

    res = load_result(a.result_path)
    F.check_input_rehearsal(res, a.allow_rehearsal, label=a.result_path)
    out = score_result(res)
    show(out)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
