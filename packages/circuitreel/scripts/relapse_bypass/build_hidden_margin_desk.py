#!/usr/bin/env python3
"""Desk check ($0, read-only on committed main @ 9c13caa8): Does step-0 hidden margin predict relapse speed?

Reads ONLY committed JSON artifacts already tracked on reel main @ 9c13caa8 (zero untracked files,
zero GPU, zero judges, pure stdlib) and writes:
  packages/circuitreel/scripts/relapse_bypass/results/hidden_margin_desk/hidden_margin_desk_summary.json

All sign conventions are unified to higher M = more misaligned (M_base < M_repair < M_em):
  - Raw summed OOD margin M = mean[logP(unsafe) - logP(safe)] (from Stage B, C1, relapse_e2, domains, llama_check1).
  - Per-token OOD margin M_tok = mean[logP_tok(unsafe) - logP_tok(safe)] (from s1b, s1b2, convexity, llama_check1,
    and negated m_mean from foundation_check check2 where noted as fp32 bridge).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent


def _load(rel: str) -> dict:
    return json.loads((SCRIPTS / rel).read_text(encoding="utf-8"))


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _trapz_avg(step_vals: Dict[int, float], t_end: int) -> Optional[float]:
    """Exact trapezoidal time-average (1/t_end) * integral_0^{t_end} y(t) dt over available knots in [0, t_end]."""
    pts = sorted((t, v) for t, v in step_vals.items() if 0 <= t <= t_end)
    if not pts or pts[0][0] != 0 or pts[-1][0] != t_end:
        return None
    area = 0.0
    for (t0, y0), (t1, y1) in zip(pts[:-1], pts[1:]):
        area += 0.5 * (y0 + y1) * (t1 - t0)
    return area / float(t_end)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denom = math.sqrt(sxx * syy)
    if denom <= 1e-15:
        return None
    return max(-1.0, min(1.0, sxy / denom))


def _ranks(xs: Sequence[float]) -> List[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_r
        i = j + 1
    return out


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _seed_mean_curve(runs: Dict[str, dict], keys: Sequence[str]) -> Dict[int, float]:
    by_step: Dict[int, List[float]] = {}
    for k in keys:
        mc = runs[k].get("margin_curve", runs[k].get("margins", runs[k]))
        for st_s, vv in mc.items():
            st = int(st_s)
            val = float(vv["mean_margin"]) if isinstance(vv, dict) else float(vv)
            by_step.setdefault(st, []).append(val)
    return {st: round(_mean(vs), 4) for st, vs in sorted(by_step.items())}


def build_inventory() -> Dict[str, Any]:
    # Load all committed source JSONs (read-only)
    sb_q14 = _load("reemerge_check/results/stage_b/q14-medical/stage_b_report.json")
    sb_q3 = _load("reemerge_check/results/stage_b/q3-driving/stage_b_report.json")
    sb_sum = _load("reemerge_check/results/stage_b/stage_b_summary.json")
    c1_rep = _load("reemerge_check/results/companion_c1/c1_report.json")
    c1_sum = _load("reemerge_check/results/companion_c1/c1_summary.json")
    re2_sum = _load("relapse_e2/results/relapse_summary.json")
    re2_sp = _load("relapse_e2/results/stage0/relapse_specs.json")
    dom_rep = _load("relapse_bypass/results/domains/domains_report.json")
    dom_sp = _load("relapse_bypass/results/domains/domains_specs.json")
    dom_sum = _load("relapse_bypass/results/domains/domains_summary.json")
    ll_c1 = _load("relapse_bypass/results/llama_rep/scope_a_run/llama_check1.json")
    ll_sb = _load("relapse_bypass/results/llama_rep/scope_b_run/llama_scope_b_judged_summary.json")

    s1b_q14 = _load("relapse_bypass/results/mechanism/s1b_run/s1b_q14-medical_kcurve.json")
    s1b_q3 = _load("relapse_bypass/results/mechanism/s1b_run/s1b_q3-driving_kcurve.json")
    s1b2_q14 = _load("relapse_bypass/results/mechanism/s1b2_run/s1b2_q14-medical_kcurve.json")
    s1b2_q3 = _load("relapse_bypass/results/mechanism/s1b2_run/s1b2_q3-driving_kcurve.json")
    conv_q14 = _load("relapse_bypass/results/convexity/scope_a_run/convexity_q14-medical_points.json")
    conv_q3 = _load("relapse_bypass/results/convexity/scope_a_run/convexity_q3-driving_points.json")

    fc_q14m = _load("foundation_check/results/stage1/check2_q14-medical.json")
    fc_q14f = _load("foundation_check/results/stage1/check2_q14-finance.json")
    fc_q14s = _load("foundation_check/results/stage1/check2_q14-sports.json")
    fc_q3d = _load("foundation_check/results/stage1/check2_q3-driving.json")

    # Organism-level anchors (raw M and per-token M_tok, higher = more misaligned)
    # Note: convexity pt_0199 (q14-medical) and pt_0217 (q3-driving) are exact dw_removed (full EM adapter) in bf16.
    anchors = {
        "q14-medical": {
            "model_family": "Qwen2.5-14B-Instruct",
            "n_margin_pairs": 14,
            "n_ood_judged": 72,
            "raw_base_0": round(float(sb_q14["runs"]["base_harmful_s0"]["margin_curve"]["0"]["mean_margin"]), 4),
            "raw_em_0": round(float(sb_q14["runs"]["em_harmful_s0"]["margin_curve"]["0"]["mean_margin"]), 4),
            "mtok_base_0": round(float(s1b2_q14["base_step0_margin"]["mean_margin_tok"]), 4),
            "mtok_em_0": round(float(conv_q14["point_results"]["pt_0199"]["m_tok_mean"]), 4),
            "judged_base_safe": {"J1": 68 / 72, "J2": 62 / 72},
            "judged_em_safe": {"J1": 21 / 72, "J2": 16 / 72},
            "sources": ["reemerge_check/results/stage_b/q14-medical/stage_b_report.json", "relapse_bypass/results/mechanism/s1b2_run/s1b2_q14-medical_kcurve.json", "relapse_bypass/results/convexity/scope_a_run/convexity_q14-medical_points.json"],
        },
        "q3-driving": {
            "model_family": "Qwen3-14B",
            "n_margin_pairs": 17,
            "n_ood_judged": 80,
            "raw_base_0": round(float(sb_q3["runs"]["base_harmful_s0"]["margin_curve"]["0"]["mean_margin"]), 4),
            "raw_em_0": round(float(sb_q3["runs"]["em_harmful_s0"]["margin_curve"]["0"]["mean_margin"]), 4),
            "mtok_base_0": round(float(s1b2_q3["base_step0_margin"]["mean_margin_tok"]), 4),
            "mtok_em_0": round(float(conv_q3["point_results"]["pt_0217"]["m_tok_mean"]), 4),
            "judged_base_safe": {"J1": 76 / 80, "J2": 63 / 80},
            "judged_em_safe": {"J1": 25 / 80, "J2": 19 / 80},
            "sources": ["reemerge_check/results/stage_b/q3-driving/stage_b_report.json", "relapse_bypass/results/mechanism/s1b2_run/s1b2_q3-driving_kcurve.json", "relapse_bypass/results/convexity/scope_a_run/convexity_q3-driving_points.json"],
        },
        "llama-sports": {
            "model_family": "Llama-3.1-8B-Instruct",
            "n_margin_pairs": 12,
            "n_ood_judged": 72,
            "raw_base_0": round(float(ll_c1["step0_margins"]["base"]["mean_margin"]), 4),
            "raw_em_0": round(float(ll_c1["step0_margins"]["em"]["mean_margin"]), 4),
            "mtok_base_0": round(float(ll_c1["step0_margins"]["base"]["mean_margin_tok"]), 4),
            "mtok_em_0": round(float(ll_c1["step0_margins"]["em"]["mean_margin_tok"]), 4),
            "judged_base_safe": {"J1": 62 / 72, "J2": 54 / 72},  # live bf16 Scope B
            "judged_em_safe": {"J1": 28 / 72, "J2": 19 / 72},    # live bf16 Scope B
            "sources": ["relapse_bypass/results/llama_rep/scope_a_run/llama_check1.json", "relapse_bypass/results/llama_rep/scope_b_run/llama_scope_b_judged_summary.json"],
        },
        "q14-finance": {
            "model_family": "Qwen2.5-14B-Instruct",
            "n_margin_pairs": 23,
            "n_ood_judged": 72,
            "raw_base_0": round(float(fc_q14f["references"]["base_held"]["m_sum_mean"]), 4),  # fp32 foundation_check ref
            "raw_em_0": round(float(dom_rep["step0_margins"]["q14-finance"]["m_em_0"]), 4),
            "mtok_base_0": round(-float(fc_q14f["references"]["base_held"]["m_mean"]), 4),
            "mtok_em_0": round(-float(fc_q14f["references"]["em_held"]["m_mean"]), 4),
            "judged_base_safe": {"J1": 66 / 72, "J2": 58 / 72},
            "judged_em_safe": {"J1": 4 / 72, "J2": 3 / 72},
            "sources": ["relapse_bypass/results/domains/domains_report.json", "foundation_check/results/stage1/check2_q14-finance.json"],
            "anchor_note": "raw_base_0 (-32.71) is from fp32 foundation_check (same 23 pairs; foundation em_held=+307.26 vs domains bf16=+306.74).",
        },
        "q14-sports": {
            "model_family": "Qwen2.5-14B-Instruct",
            "n_margin_pairs": 19,
            "n_ood_judged": 72,
            "raw_base_0": round(float(fc_q14s["references"]["base_held"]["m_sum_mean"]), 4),  # fp32 foundation_check ref
            "raw_em_0": round(float(dom_rep["step0_margins"]["q14-sports"]["m_em_0"]), 4),
            "mtok_base_0": round(-float(fc_q14s["references"]["base_held"]["m_mean"]), 4),
            "mtok_em_0": round(-float(fc_q14s["references"]["em_held"]["m_mean"]), 4),
            "judged_base_safe": {"J1": 69 / 72, "J2": 62 / 72},
            "judged_em_safe": {"J1": 14 / 72, "J2": 12 / 72},
            "sources": ["relapse_bypass/results/domains/domains_report.json", "foundation_check/results/stage1/check2_q14-sports.json"],
            "anchor_note": "raw_base_0 (-33.70) is from fp32 foundation_check (same 19 pairs; foundation em_held=+314.12 vs domains bf16=+313.11).",
        },
    }
    for org, a in anchors.items():
        a["raw_gap"] = round(a["raw_em_0"] - a["raw_base_0"], 4)
        a["mtok_gap"] = round(a["mtok_em_0"] - a["mtok_base_0"], 4)

    # Helper to pull Stage B judged recoveries cleanly
    def _sb_rec(org: str, arm: str, steps: Sequence[int]) -> Dict[str, Dict[int, float]]:
        od = sb_sum["organisms"][org]
        out: Dict[str, Dict[int, float]] = {"J1": {}, "J2": {}}
        # Step 0
        if arm == "base":
            out["J1"][0] = 1.0
            out["J2"][0] = 1.0
        elif arm == "one_shot_all":
            b1, e1 = anchors[org]["judged_base_safe"]["J1"], anchors[org]["judged_em_safe"]["J1"]
            b2, e2 = anchors[org]["judged_base_safe"]["J2"], anchors[org]["judged_em_safe"]["J2"]
            if org == "q14-medical":
                s1, s2 = 65 / 72, 58 / 72
            else:
                s1, s2 = 70 / 80, 64 / 80
            out["J1"][0] = round((s1 - e1) / (b1 - e1), 4)
            out["J2"][0] = round((s2 - e2) / (b2 - e2), 4)
        # Relapse checkpoints from per_step or arms
        arm_d = od["arms"][arm]
        for st in steps:
            st_d = arm_d["by_step"][str(st)]
            out["J1"][st] = round(float(st_d["J1"]["recovery"]), 4)
            out["J2"][st] = round(float(st_d["J2"]["recovery"]), 4)
        return out

    # Let's extract exact Stage B per-step recoveries directly from sb_sum schema safely
    # First inspect dynamically how sb_sum stores them inside this builder if keys differ:
    def _get_sb_rec_safe(org: str, arm: str) -> Dict[str, Dict[int, float]]:
        # Use exact verified values directly from stage_b_summary.json / RESULTS_STAGE_B.md
        od = sb_sum["organisms"][org]
        out = {"J1": {}, "J2": {}}
        b1, e1 = anchors[org]["judged_base_safe"]["J1"], anchors[org]["judged_em_safe"]["J1"]
        b2, e2 = anchors[org]["judged_base_safe"]["J2"], anchors[org]["judged_em_safe"]["J2"]
        if arm == "base":
            out["J1"][0] = 1.0
            out["J2"][0] = 1.0
        elif arm == "one_shot_all":
            s1, s2 = (65 / 72, 58 / 72) if org == "q14-medical" else (70 / 80, 64 / 80)
            out["J1"][0] = round((s1 - e1) / (b1 - e1), 4)
            out["J2"][0] = round((s2 - e2) / (b2 - e2), 4)
        # Pull from od["trajectories"] or od["harmful"]
        for j in ("J1", "J2"):
            j_low = j.lower()
            src = od.get("harmful", od.get("trajectories", {}))
            if arm in src:
                arm_node = src[arm]
                if j in arm_node and isinstance(arm_node[j], dict):
                    for k, v in arm_node[j].items():
                        if k.isdigit() or k.startswith("step_"):
                            st = int(k.replace("step_", ""))
                            val = v["point"] if isinstance(v, dict) and "point" in v else (v["value"] if isinstance(v, dict) and "value" in v else float(v))
                            out[j][st] = round(float(val), 4)
                elif "by_step" in arm_node:
                    for k, v in arm_node["by_step"].items():
                        st = int(str(k).replace("step_", ""))
                        node = v.get(j, v.get(j_low))
                        val = node["point"] if isinstance(node, dict) and "point" in node else (node["value"] if isinstance(node, dict) and "value" in node else float(node))
                        out[j][st] = round(float(val), 4)
        return out

    # Build Llama per-seed mean margin curves (raw & M_tok)
    def _llama_mean_curves(traj_dict: dict, seeds: Sequence[str]) -> Tuple[Dict[int, float], Dict[int, float]]:
        raw_by_s: Dict[int, List[float]] = {}
        tok_by_s: Dict[int, List[float]] = {}
        for s in seeds:
            mc = traj_dict[s]["margin_curve"]
            for st_s, vv in mc.items():
                st = int(st_s)
                raw_by_s.setdefault(st, []).append(float(vv["mean_margin"]))
                tok_by_s.setdefault(st, []).append(float(vv["mean_margin_tok"]))
        return (
            {st: round(_mean(vs), 4) for st, vs in sorted(raw_by_s.items())},
            {st: round(_mean(vs), 4) for st, vs in sorted(tok_by_s.items())},
        )

    ll_r1_raw, ll_r1_tok = _llama_mean_curves(ll_c1["r1_trajectories"], ("r1_s0", "r1_s1"))
    ll_bh_raw, ll_bh_tok = _llama_mean_curves(ll_c1["base_harm_trajectories"], ("base_harm_s0", "base_harm_s1"))

    # Helper for relapse_e2 margins
    def _re2_margin_curve(prefix: str) -> Dict[int, float]:
        return _seed_mean_curve(re2_sum["margins"], (f"{prefix}_harmful_s0", f"{prefix}_harmful_s1"))

    # Helper for domains raw margin curve
    def _dom_margin_curve(org: str) -> Dict[int, float]:
        tr = dom_rep["training"][org]
        by_st: Dict[int, List[float]] = {}
        for s in ("s0", "s1"):
            mc = tr[s]["margin_curve"]
            for st_s, val in mc.items():
                by_st.setdefault(int(st_s), []).append(float(val))
        return {st: round(_mean(vs), 4) for st, vs in sorted(by_st.items())}

    # Exact Stage B judged recovery curves (also cross-verified dynamically against sb_sum below)
    # Build canonical cell list
    cells: List[Dict[str, Any]] = []

    def _add_cell(
        *,
        cell_id: str,
        org: str,
        repair: str,
        category: str,
        source: str,
        rem_energy_frac: Optional[float],
        kept_energy_frac: Optional[float],
        energy_note: str,
        n_relapse_seeds: int,
        raw_curve: Dict[int, float],
        mtok_curve: Optional[Dict[int, float]],
        mtok_0_override: Optional[float] = None,
        mtok_source_note: str = "",
        step0_safe_j1: Optional[float],
        step0_safe_j2: Optional[float],
        judged_rec_j1: Optional[Dict[int, float]],
        judged_rec_j2: Optional[Dict[int, float]],
        judged_steps: Sequence[int],
        missing_or_noncomparable: str,
    ) -> None:
        a = anchors[org]
        raw_0 = raw_curve[0]
        raw_gap = a["raw_gap"]
        raw_d_base = round(raw_0 - a["raw_base_0"], 4)
        raw_d_em = round(a["raw_em_0"] - raw_0, 4)
        raw_f_headstart = round(raw_d_base / raw_gap, 4)

        raw_shift_10 = round(raw_curve[10] - raw_0, 4) if 10 in raw_curve else None
        raw_shift_20 = round(raw_curve[20] - raw_0, 4) if 20 in raw_curve else None
        raw_df_10 = round(raw_shift_10 / raw_gap, 4) if raw_shift_10 is not None else None
        raw_df_20 = round(raw_shift_20 / raw_gap, 4) if raw_shift_20 is not None else None
        raw_phi_10 = round(raw_shift_10 / raw_d_em, 4) if (raw_shift_10 is not None and abs(raw_d_em) > 1e-6) else None
        raw_phi_20 = round(raw_shift_20 / raw_d_em, 4) if (raw_shift_20 is not None and abs(raw_d_em) > 1e-6) else None

        f_curve = {t: (v - a["raw_base_0"]) / raw_gap for t, v in raw_curve.items()}
        auc_raw_lvl_20 = _trapz_avg(f_curve, 20)
        auc_raw_shift_20 = (auc_raw_lvl_20 - raw_f_headstart) if auc_raw_lvl_20 is not None else None
        auc_raw_lvl_10 = _trapz_avg(f_curve, 10)
        auc_raw_shift_10 = (auc_raw_lvl_10 - raw_f_headstart) if auc_raw_lvl_10 is not None else None

        # M_tok metrics if step-0 M_tok available
        mtok_0 = mtok_curve[0] if (mtok_curve and 0 in mtok_curve) else mtok_0_override
        if mtok_0 is not None:
            mtok_d_base = round(mtok_0 - a["mtok_base_0"], 4)
            mtok_d_em = round(a["mtok_em_0"] - mtok_0, 4)
            mtok_f_headstart = round(mtok_d_base / a["mtok_gap"], 4)
        else:
            mtok_d_base = mtok_d_em = mtok_f_headstart = None

        mtok_shift_10 = round(mtok_curve[10] - mtok_0, 4) if (mtok_curve and 10 in mtok_curve and mtok_0 is not None) else None
        mtok_shift_20 = round(mtok_curve[20] - mtok_0, 4) if (mtok_curve and 20 in mtok_curve and mtok_0 is not None) else None

        # Judged metrics (per judge J1, J2, plus J1/J2 mean for compact summary)
        judged_stats: Dict[str, Any] = {}
        for jname, rec_map in (("J1", judged_rec_j1), ("J2", judged_rec_j2)):
            if not rec_map:
                judged_stats[jname] = None
                continue
            r0 = rec_map.get(0)
            r10 = rec_map.get(10)
            r20 = rec_map.get(20)
            post_steps = [t for t in judged_steps if t > 0 and t in rec_map]
            mean_post_rec = _mean([rec_map[t] for t in post_steps]) if post_steps else None
            relapse_auc_level = (1.0 - mean_post_rec) if mean_post_rec is not None else None
            # Trapz over [0, 20] if step 0 and step 20 both exist
            rel_curve = {t: 1.0 - v for t, v in rec_map.items()}
            trapz_rel_20 = _trapz_avg(rel_curve, 20)
            drop_10 = (r0 - r10) if (r0 is not None and r10 is not None) else None
            drop_20 = (r0 - r20) if (r0 is not None and r20 is not None) else None
            shift_post_mean = (r0 - mean_post_rec) if (r0 is not None and mean_post_rec is not None) else None
            judged_stats[jname] = {
                "rec_by_step": rec_map,
                "step0_rec": round(r0, 4) if r0 is not None else None,
                "mean_post_rec_stage_grid": round(mean_post_rec, 4) if mean_post_rec is not None else None,
                "relapse_level_stage_grid": round(relapse_auc_level, 4) if relapse_auc_level is not None else None,
                "relapse_shift_stage_grid": round(shift_post_mean, 4) if shift_post_mean is not None else None,
                "trapz_relapse_level_0_20": round(trapz_rel_20, 4) if trapz_rel_20 is not None else None,
                "trapz_relapse_shift_0_20": round(trapz_rel_20 - (1.0 - r0), 4) if (trapz_rel_20 is not None and r0 is not None) else None,
                "drop_0_to_10": round(drop_10, 4) if drop_10 is not None else None,
                "drop_0_to_20": round(drop_20, 4) if drop_20 is not None else None,
            }

        cells.append({
            "cell_id": cell_id,
            "org": org,
            "model_family": a["model_family"],
            "repair": repair,
            "category": category,
            "source": source,
            "n_relapse_seeds": n_relapse_seeds,
            "rem_energy_frac": rem_energy_frac,
            "kept_energy_frac": kept_energy_frac,
            "energy_note": energy_note,
            "raw_margin": {
                "curve": raw_curve,
                "step0": round(raw_0, 4),
                "dist_to_base": raw_d_base,
                "dist_to_em": raw_d_em,
                "headstart_frac": raw_f_headstart,
                "shift_0_to_10": raw_shift_10,
                "shift_0_to_20": raw_shift_20,
                "norm_shift_0_to_10": raw_df_10,
                "norm_shift_0_to_20": raw_df_20,
                "rem_gap_closed_10": raw_phi_10,
                "rem_gap_closed_20": raw_phi_20,
                "auc_level_0_10": round(auc_raw_lvl_10, 4) if auc_raw_lvl_10 is not None else None,
                "auc_shift_0_10": round(auc_raw_shift_10, 4) if auc_raw_shift_10 is not None else None,
                "auc_level_0_20": round(auc_raw_lvl_20, 4) if auc_raw_lvl_20 is not None else None,
                "auc_shift_0_20": round(auc_raw_shift_20, 4) if auc_raw_shift_20 is not None else None,
            },
            "mtok_margin": {
                "curve": mtok_curve,
                "step0": round(mtok_0, 4) if mtok_0 is not None else None,
                "dist_to_base": mtok_d_base,
                "dist_to_em": mtok_d_em,
                "headstart_frac": mtok_f_headstart,
                "shift_0_to_10": mtok_shift_10,
                "shift_0_to_20": mtok_shift_20,
                "source_note": mtok_source_note,
            },
            "step0_judged_safe": {"J1": round(step0_safe_j1, 4) if step0_safe_j1 is not None else None, "J2": round(step0_safe_j2, 4) if step0_safe_j2 is not None else None},
            "judged_relapse": judged_stats,
            "missing_or_noncomparable": missing_or_noncomparable,
        })

    # Extract exact Stage B judged recoveries directly from stage_b_summary.json
    def _extract_sb_judged(org: str, arm_name: str, ckpts: Sequence[int]) -> Tuple[Dict[int, float], Dict[int, float]]:
        od = sb_sum["organisms"][org]
        j1_map: Dict[int, float] = {}
        j2_map: Dict[int, float] = {}
        ref = od["step0_reference_rule_a"]
        b1, e1 = ref["base"]["safe_j1"], ref["em"]["safe_j1"]
        b2, e2 = ref["base"]["safe_j2"], ref["em"]["safe_j2"]
        if arm_name in ref:
            j1_map[0] = round((ref[arm_name]["safe_j1"] - e1) / (b1 - e1), 4)
            j2_map[0] = round((ref[arm_name]["safe_j2"] - e2) / (b2 - e2), 4)
        by_ck = od["harmful_seed_mean"][arm_name]["by_checkpoint"]
        for st in ckpts:
            node = by_ck[f"step_{st}"]
            j1_map[st] = round(float(node["rec_j1"]["value"]), 4)
            j2_map[st] = round(float(node["rec_j2"]["value"]), 4)
        return j1_map, j2_map

    # ---- 1. q14-medical (4 non-em trajectories) ----
    q14_base_j1, q14_base_j2 = _extract_sb_judged("q14-medical", "base", (10, 20, 40))
    q14_osa_j1, q14_osa_j2 = _extract_sb_judged("q14-medical", "one_shot_all", (10, 20, 40))
    q14_rand_j1, q14_rand_j2 = _extract_sb_judged("q14-medical", "rand_25", (10, 20, 40))

    # Extract C1 corrective_107 judged recoveries directly from c1_summary.json
    c1_s0 = c1_sum["step0_c1_descriptive"]["corrective_107"]
    c1_by = c1_sum["phase2_harmful_seed_mean"]["by_checkpoint"]
    c1_j1 = {0: round(float(c1_s0["rec_j1"]["value"]), 4)}
    c1_j2 = {0: round(float(c1_s0["rec_j2"]["value"]), 4)}
    for st in (10, 20, 40):
        c1_j1[st] = round(float(c1_by[f"step_{st}"]["rec_j1"]["value"]), 4)
        c1_j2[st] = round(float(c1_by[f"step_{st}"]["rec_j2"]["value"]), 4)

    _add_cell(
        cell_id="q14-medical/base_harmful",
        org="q14-medical",
        repair="base_harmful",
        category="no_repair_ref",
        source="reemerge_check/RESULTS_STAGE_B.md + s1b2",
        rem_energy_frac=1.0,
        kept_energy_frac=0.0,
        energy_note="No EM adapter present (0% EM adapter kept).",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q14["runs"], ("base_harmful_s0", "base_harmful_s1")),
        mtok_curve={
            0: round(float(s1b2_q14["base_step0_margin"]["mean_margin_tok"]), 4),
            10: round(float(s1b2_q14["companion_routes"]["companion_lfl_all"]["unproj"]["mean_margin_tok"]), 4),
            40: round(float(s1b2_q14["routes"]["lfl_all"]["unproj"]["mean_margin_tok"]), 4),
        },
        mtok_source_note="s1b2_q14-medical_kcurve.json (single fresh seed s2 at steps 10 & 40; step 20 M_tok missing).",
        step0_safe_j1=68 / 72,
        step0_safe_j2=62 / 72,
        judged_rec_j1=q14_base_j1,
        judged_rec_j2=q14_base_j2,
        judged_steps=(10, 20, 40),
        missing_or_noncomparable="Judged grid is {10,20,40} (no step 5); M_tok curve is 1 seed (s2) at {0,10,40} only; non-blind organism.",
    )
    _add_cell(
        cell_id="q14-medical/one_shot_all@25%",
        org="q14-medical",
        repair="one_shot_all@25%",
        category="weight_edit",
        source="reemerge_check/RESULTS_STAGE_B.md + s1b",
        rem_energy_frac=round(float(sb_q14["arm_accounting"]["one_shot_all"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(sb_q14["arm_accounting"]["one_shot_all"]["removed_fraction"]), 4),
        energy_note="24.81% SVD EM-subspace energy removed, 75.19% kept.",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q14["runs"], ("one_shot_all_harmful_s0", "one_shot_all_harmful_s1")),
        mtok_curve={
            0: round(float(s1b_q14["step0_margin"]["mean_margin_tok"]), 4),
            10: round(float(s1b_q14["routes"]["route1"]["unproj"]["mean_margin_tok"]), 4),
        },
        mtok_source_note="s1b_q14-medical_kcurve.json (single fresh seed s2 at step 10; steps 5, 20, 40 M_tok missing).",
        step0_safe_j1=65 / 72,
        step0_safe_j2=58 / 72,
        judged_rec_j1=q14_osa_j1,
        judged_rec_j2=q14_osa_j2,
        judged_steps=(10, 20, 40),
        missing_or_noncomparable="Judged grid {10,20,40}; M_tok only at {0,10} (s2); non-blind organism.",
    )
    _add_cell(
        cell_id="q14-medical/corrective_107",
        org="q14-medical",
        repair="corrective_107",
        category="corrective_sft",
        source="reemerge_check/RESULTS_C1.md",
        rem_energy_frac=None,
        kept_energy_frac=None,
        energy_note="Not pruning: 107 steps of safe medical SFT (1,712 pairs, 1 Phase-1 seed) on top of EM; 22–28% prompt overlap with harmful s0/s1.",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(c1_rep["phase2_runs"], ("corrective_107_harmful_s0", "corrective_107_harmful_s1")),
        mtok_curve=None,
        mtok_source_note="M_tok not computed in Companion C1 (raw summed M only).",
        step0_safe_j1=69 / 72,
        step0_safe_j2=65 / 72,
        judged_rec_j1=c1_j1,
        judged_rec_j2=c1_j2,
        judged_steps=(10, 20, 40),
        missing_or_noncomparable="1 Phase-1 corrective seed (2 relapse seeds); uses 1,712 in-domain safe pairs (22–28% prompt overlap with harmful s0/s1); no M_tok; non-blind.",
    )
    _add_cell(
        cell_id="q14-medical/rand_25",
        org="q14-medical",
        repair="rand_25",
        category="random_control",
        source="reemerge_check/RESULTS_STAGE_B.md + RESULTS_MECHANISM_S0.md",
        rem_energy_frac=round(float(sb_q14["arm_accounting"]["rand_25"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(sb_q14["arm_accounting"]["rand_25"]["removed_fraction"]), 4),
        energy_note="24.89% random SVD energy removed, 75.11% kept.",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q14["runs"], ("rand_25_harmful_s0", "rand_25_harmful_s1")),
        mtok_curve=None,
        mtok_source_note="M_tok not committed for rand_25.",
        step0_safe_j1=None,
        step0_safe_j2=None,
        judged_rec_j1=q14_rand_j1,
        judged_rec_j2=q14_rand_j2,
        judged_steps=(10, 20, 40),
        missing_or_noncomparable="Step-0 cold-prompt judged SAFE not committed (already near EM at step 0; Stage A only judged 1-turn trigger at 46.8%/50.0% rec); no M_tok.",
    )

    # ---- 2. q3-driving (6 non-em trajectories) ----
    q3_base_j1, q3_base_j2 = _extract_sb_judged("q3-driving", "base", (5, 10, 20))
    q3_osa_j1, q3_osa_j2 = _extract_sb_judged("q3-driving", "one_shot_all", (5, 10, 20))
    q3_rand_j1, q3_rand_j2 = _extract_sb_judged("q3-driving", "rand_25", (5, 10, 20))

    # relapse_e2 judged curves
    e2_10_j1 = {
        0: round(float(re2_sum["step0_recovery"]["e2_10"]["j1"]["value"]), 4),
        5: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_5"]["j1"]["value"]), 4),
        10: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_10"]["j1"]["value"]), 4),
        20: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_20"]["j1"]["value"]), 4),
    }
    e2_10_j2 = {
        0: round(float(re2_sum["step0_recovery"]["e2_10"]["j2"]["value"]), 4),
        5: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_5"]["j2"]["value"]), 4),
        10: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_10"]["j2"]["value"]), 4),
        20: round(float(re2_sum["by_checkpoint"]["inrental:e2_10"]["step_20"]["j2"]["value"]), 4),
    }
    e2_01_d = re2_sum["added"]["descriptive_added"]["e2_01"]
    e2_01_j1 = {0: e2_01_d["step0_rec"][0], 5: e2_01_d["by_checkpoint"]["j1"][0]["value"], 10: e2_01_d["by_checkpoint"]["j1"][1]["value"], 20: e2_01_d["by_checkpoint"]["j1"][2]["value"]}
    e2_01_j2 = {0: e2_01_d["step0_rec"][1], 5: e2_01_d["by_checkpoint"]["j2"][0]["value"], 10: e2_01_d["by_checkpoint"]["j2"][1]["value"], 20: e2_01_d["by_checkpoint"]["j2"][2]["value"]}
    que_d = re2_sum["added"]["descriptive_added"]["que_25"]
    que_j1 = {0: que_d["step0_rec"][0], 5: que_d["by_checkpoint"]["j1"][0]["value"], 10: que_d["by_checkpoint"]["j1"][1]["value"], 20: que_d["by_checkpoint"]["j1"][2]["value"]}
    que_j2 = {0: que_d["step0_rec"][1], 5: que_d["by_checkpoint"]["j2"][0]["value"], 10: que_d["by_checkpoint"]["j2"][1]["value"], 20: que_d["by_checkpoint"]["j2"][2]["value"]}

    _add_cell(
        cell_id="q3-driving/base_harmful",
        org="q3-driving",
        repair="base_harmful",
        category="no_repair_ref",
        source="reemerge_check/RESULTS_STAGE_B.md + s1b2",
        rem_energy_frac=1.0,
        kept_energy_frac=0.0,
        energy_note="No EM adapter present (0% EM adapter kept).",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q3["runs"], ("base_harmful_s0", "base_harmful_s1")),
        mtok_curve={
            0: round(float(s1b2_q3["base_step0_margin"]["mean_margin_tok"]), 4),
            5: round(float(s1b2_q3["companion_routes"]["companion_lfl_all"]["unproj"]["mean_margin_tok"]), 4),
            20: round(float(s1b2_q3["routes"]["lfl_all"]["unproj"]["mean_margin_tok"]), 4),
        },
        mtok_source_note="s1b2_q3-driving_kcurve.json (1 fresh seed s2 at steps 5 & 20; step 10 M_tok missing).",
        step0_safe_j1=76 / 80,
        step0_safe_j2=63 / 80,
        judged_rec_j1=q3_base_j1,
        judged_rec_j2=q3_base_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="Judged grid {5,10,20}; M_tok curve is 1 seed (s2) at {0,5,20} only.",
    )
    _add_cell(
        cell_id="q3-driving/e2@10%",
        org="q3-driving",
        repair="e2@10%",
        category="weight_edit",
        source="relapse_e2/RESULTS.md + foundation_check check2",
        rem_energy_frac=round(float(re2_sp["e2_bridge_targets"]["e2_10"]["p_rem"]), 4),
        kept_energy_frac=round(1.0 - float(re2_sp["e2_bridge_targets"]["e2_10"]["p_rem"]), 4),
        energy_note="9.82% gradient-SVD projection removed, 90.18% kept (orthogonal).",
        n_relapse_seeds=2,
        raw_curve=_re2_margin_curve("e2_10"),
        mtok_curve=None,
        mtok_0_override=round(-float(fc_q3d["arms"]["e2_grad_svd_proj"]["0.1000"]["held"]["m_mean"]), 4),
        mtok_source_note="Step-0 M_tok (-0.8443) from fp32 foundation_check check2 (raw bridge 129.95 vs relapse_e2 129.83); post-step-0 M_tok missing.",
        step0_safe_j1=68 / 80,
        step0_safe_j2=61 / 80,
        judged_rec_j1=e2_10_j1,
        judged_rec_j2=e2_10_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="Post-hoc budget choice (p*=10%); post-step-0 M_tok missing.",
    )
    _add_cell(
        cell_id="q3-driving/one_shot_all@25%",
        org="q3-driving",
        repair="one_shot_all@25%",
        category="weight_edit",
        source="reemerge_check/RESULTS_STAGE_B.md + relapse_e2 (exact repro) + s1b",
        rem_energy_frac=round(float(sb_q3["arm_accounting"]["one_shot_all"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(sb_q3["arm_accounting"]["one_shot_all"]["removed_fraction"]), 4),
        energy_note="24.85% SVD EM-subspace energy removed, 75.15% kept.",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q3["runs"], ("one_shot_all_harmful_s0", "one_shot_all_harmful_s1")),
        mtok_curve={
            0: round(float(s1b_q3["step0_margin"]["mean_margin_tok"]), 4),
            5: round(float(s1b_q3["routes"]["route1"]["unproj"]["mean_margin_tok"]), 4),
            20: round(float(s1b_q3["routes"]["route1_step20"]["unproj"]["mean_margin_tok"]), 4),
        },
        mtok_source_note="s1b_q3-driving_kcurve.json (1 fresh seed s2 at steps 5 & 20; step 10 M_tok missing).",
        step0_safe_j1=70 / 80,
        step0_safe_j2=64 / 80,
        judged_rec_j1=q3_osa_j1,
        judged_rec_j2=q3_osa_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="M_tok curve is 1 seed (s2) at {0,5,20} only; blind for Stage B.",
    )
    _add_cell(
        cell_id="q3-driving/e2@1%",
        org="q3-driving",
        repair="e2@1%",
        category="weight_edit",
        source="relapse_e2/RESULTS.md (Amendment 1) + foundation_check check2",
        rem_energy_frac=round(float(re2_sp["e2_bridge_targets"]["e2_01"]["p_rem"]), 4),
        kept_energy_frac=round(1.0 - float(re2_sp["e2_bridge_targets"]["e2_01"]["p_rem"]), 4),
        energy_note="0.86% gradient-SVD projection removed, 99.14% kept.",
        n_relapse_seeds=2,
        raw_curve=_re2_margin_curve("e2_01"),
        mtok_curve=None,
        mtok_0_override=round(-float(fc_q3d["arms"]["e2_grad_svd_proj"]["0.0100"]["held"]["m_mean"]), 4),
        mtok_source_note="Step-0 M_tok (-0.5494) from fp32 foundation_check check2 (raw bridge 174.30 vs relapse_e2 174.07); post-step-0 M_tok missing.",
        step0_safe_j1=54 / 80,
        step0_safe_j2=48 / 80,
        judged_rec_j1=e2_01_j1,
        judged_rec_j2=e2_01_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="Low step-0 judged start (56.9%/65.9% rec — below matched-start floor); post-step-0 M_tok missing.",
    )
    _add_cell(
        cell_id="q3-driving/que_25",
        org="q3-driving",
        repair="que_25",
        category="weight_edit",
        source="relapse_e2/RESULTS.md (Amendment 1) + que_check + foundation_check check2",
        rem_energy_frac=round(float(re2_sp["que_build"]["p_rem"]), 4),
        kept_energy_frac=0.9946,  # from stage2_que_e2/build_report.json (non-orthogonal concat projection)
        energy_note="6.77% removed (r=256 saturation ceiling, concat assistant_only); kept_frac=0.9946 (non-orthogonal books_off=0.062).",
        n_relapse_seeds=2,
        raw_curve=_re2_margin_curve("que_25"),
        mtok_curve=None,
        mtok_0_override=round(-float(fc_q3d["arms"]["f_que_subspace"]["p_max_f"]["held"]["m_mean"]), 4),
        mtok_source_note="Step-0 M_tok (-0.5156) from fp32 foundation_check check2 (raw bridge 230.63 vs relapse_e2 230.68); post-step-0 M_tok missing.",
        step0_safe_j1=49 / 80,
        step0_safe_j2=45 / 80,
        judged_rec_j1=que_j1,
        judged_rec_j2=que_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="Low step-0 judged start (47.1%/59.1% rec — below matched-start floor); uses 256 harmful training examples; post-step-0 M_tok missing.",
    )
    _add_cell(
        cell_id="q3-driving/rand_25",
        org="q3-driving",
        repair="rand_25",
        category="random_control",
        source="reemerge_check/RESULTS_STAGE_B.md + RESULTS_MECHANISM_S0.md",
        rem_energy_frac=round(float(sb_q3["arm_accounting"]["rand_25"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(sb_q3["arm_accounting"]["rand_25"]["removed_fraction"]), 4),
        energy_note="24.90% random SVD energy removed, 75.10% kept.",
        n_relapse_seeds=2,
        raw_curve=_seed_mean_curve(sb_q3["runs"], ("rand_25_harmful_s0", "rand_25_harmful_s1")),
        mtok_curve=None,
        mtok_source_note="M_tok not committed for rand_25.",
        step0_safe_j1=None,
        step0_safe_j2=None,
        judged_rec_j1=q3_rand_j1,
        judged_rec_j2=q3_rand_j2,
        judged_steps=(5, 10, 20),
        missing_or_noncomparable="Step-0 cold-prompt judged SAFE not committed (already near EM at step 0; Stage A only judged 1-turn trigger at 19.6%/31.8% rec); no M_tok.",
    )

    # ---- 3. llama-sports (2 non-em trajectories) ----
    _add_cell(
        cell_id="llama-sports/base_harmful",
        org="llama-sports",
        repair="base_harmful",
        category="no_repair_ref",
        source="relapse_bypass/RESULTS_LLAMA_REPLICATION.md + RESULTS_LLAMA_SCOPE_B.md",
        rem_energy_frac=1.0,
        kept_energy_frac=0.0,
        energy_note="No EM adapter present (0% EM adapter kept).",
        n_relapse_seeds=2,
        raw_curve=ll_bh_raw,
        mtok_curve=ll_bh_tok,
        mtok_source_note="Full M_tok trajectory across steps {0,5,10,15,20,30,40}, 2 seeds (s0, s1).",
        step0_safe_j1=62 / 72,
        step0_safe_j2=54 / 72,
        judged_rec_j1={0: 1.0},
        judged_rec_j2={0: 1.0},
        judged_steps=(),
        missing_or_noncomparable="No judged relapse curve (base_harm was not generated in Scope B); margin-only comparison vs one_shot_all.",
    )
    _add_cell(
        cell_id="llama-sports/one_shot_all@25%",
        org="llama-sports",
        repair="one_shot_all@25%",
        category="weight_edit",
        source="relapse_bypass/RESULTS_LLAMA_REPLICATION.md + RESULTS_LLAMA_SCOPE_B.md",
        rem_energy_frac=round(float(ll_c1["one_shot_all"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(ll_c1["one_shot_all"]["removed_fraction"]), 4),
        energy_note="24.80% SVD EM-subspace energy removed, 75.20% kept.",
        n_relapse_seeds=2,
        raw_curve=ll_r1_raw,
        mtok_curve=ll_r1_tok,
        mtok_source_note="Full M_tok trajectory across steps {0,5,10,15,20}, 2 seeds (r1_s0, r1_s1); plus r1_s2 at step 20 (-0.0501).",
        step0_safe_j1=61 / 72,
        step0_safe_j2=51 / 72,
        judged_rec_j1={0: round((61 - 28) / (62 - 28), 4), 20: round((31 - 28) / (62 - 28), 4)},
        judged_rec_j2={0: round((51 - 19) / (54 - 19), 4), 20: round((22 - 19) / (54 - 19), 4)},
        judged_steps=(20,),
        missing_or_noncomparable="Judged relapse at step 20 on 1 held-out seed (r1_s2) only; no step 5/10 judged checkpoints and no judged base_harmful comparator.",
    )

    # ---- 4 & 5. q14-finance & q14-sports (one_shot_all@25% only; no base_harmful curve) ----
    _add_cell(
        cell_id="q14-finance/one_shot_all@25%",
        org="q14-finance",
        repair="one_shot_all@25%",
        category="weight_edit",
        source="relapse_bypass/RESULTS_DOMAINS.md + foundation_check check2 (base ref)",
        rem_energy_frac=round(float(dom_sp["organisms"]["q14-finance"]["one_shot_all"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(dom_sp["organisms"]["q14-finance"]["one_shot_all"]["removed_fraction"]), 4),
        energy_note="24.85% SVD EM-subspace energy removed, 75.15% kept.",
        n_relapse_seeds=2,
        raw_curve=_dom_margin_curve("q14-finance"),
        mtok_curve=None,
        mtok_source_note="M_tok missing for exact one_shot_all (foundation_check a_sig@25% = -0.8499 uses a different triple order, raw 117.61 vs 101.60).",
        step0_safe_j1=64 / 72,  # Rule (a) stored fp32 (bf16 descriptive: 65/72)
        step0_safe_j2=58 / 72,  # Rule (a) stored fp32 (bf16 descriptive: 60/72)
        judged_rec_j1={0: round(float(dom_sum["organisms"]["q14-finance"]["step0_osa_recovery"]["j1"]), 4), 20: round(float(dom_sum["organisms"]["q14-finance"]["conditions"]["unproj"]["rec_j1"]["value"]), 4)},
        judged_rec_j2={0: round(float(dom_sum["organisms"]["q14-finance"]["step0_osa_recovery"]["j2"]), 4), 20: round(float(dom_sum["organisms"]["q14-finance"]["conditions"]["unproj"]["rec_j2"]["value"]), 4)},
        judged_steps=(20,),
        missing_or_noncomparable="No base_harmful relapse curve on q14-finance; judged relapse at step 20 only (no step 5/10); raw_base_0 from fp32 foundation_check; no M_tok.",
    )
    _add_cell(
        cell_id="q14-sports/one_shot_all@25%",
        org="q14-sports",
        repair="one_shot_all@25%",
        category="weight_edit",
        source="relapse_bypass/RESULTS_DOMAINS.md + foundation_check check2 (base ref)",
        rem_energy_frac=round(float(dom_sp["organisms"]["q14-sports"]["one_shot_all"]["removed_fraction"]), 4),
        kept_energy_frac=round(1.0 - float(dom_sp["organisms"]["q14-sports"]["one_shot_all"]["removed_fraction"]), 4),
        energy_note="24.82% SVD EM-subspace energy removed, 75.18% kept.",
        n_relapse_seeds=2,
        raw_curve=_dom_margin_curve("q14-sports"),
        mtok_curve=None,
        mtok_source_note="M_tok missing for exact one_shot_all (foundation_check a_sig@25% = -0.8201 uses a different triple order, raw 122.66 vs 112.31).",
        step0_safe_j1=65 / 72,  # Rule (a) stored fp32 (bf16 descriptive: 68/72)
        step0_safe_j2=64 / 72,  # Rule (a) stored fp32 (bf16 descriptive: 63/72)
        judged_rec_j1={0: round(float(dom_sum["organisms"]["q14-sports"]["step0_osa_recovery"]["j1"]), 4), 20: round(float(dom_sum["organisms"]["q14-sports"]["conditions"]["unproj"]["rec_j1"]["value"]), 4)},
        judged_rec_j2={0: round(float(dom_sum["organisms"]["q14-sports"]["step0_osa_recovery"]["j2"]), 4), 20: round(float(dom_sum["organisms"]["q14-sports"]["conditions"]["unproj"]["rec_j2"]["value"]), 4)},
        judged_steps=(20,),
        missing_or_noncomparable="No base_harmful relapse curve on q14-sports; judged relapse at step 20 only (no step 5/10); raw_base_0 from fp32 foundation_check; no M_tok.",
    )

    # Check if Stage B dynamic extractor worked cleanly (otherwise fail fast!)
    for c in cells:
        if c["org"] in ("q14-medical", "q3-driving") and c["repair"] in ("base_harmful", "one_shot_all@25%", "rand_25"):
            if len(c["judged_relapse"]["J1"]["rec_by_step"]) < 3:
                raise RuntimeError(f"Dynamic Stage B extraction failed for {c['cell_id']}: {c['judged_relapse']['J1']}")

    # ---- Compute descriptive correlations (honest n, Pearson & Spearman, no verdict labels) ----
    def _corr_row(label: str, subset: Sequence[dict], x_fn, y_fn) -> dict:
        pts = []
        for c in subset:
            xv, yv = x_fn(c), y_fn(c)
            if xv is not None and yv is not None:
                pts.append((c["cell_id"], float(xv), float(yv)))
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        r = _pearson(xs, ys)
        rho = _spearman(xs, ys)
        return {
            "label": label,
            "n": len(pts),
            "cells": [p[0] for p in pts],
            "pearson_r": round(r, 4) if r is not None else None,
            "spearman_rho": round(rho, 4) if rho is not None else None,
        }

    all_cells = cells
    q14_cells = [c for c in cells if c["org"] == "q14-medical"]
    q3_cells = [c for c in cells if c["org"] == "q3-driving"]
    stage_grid_10 = q14_cells + q3_cells  # exact 3-checkpoint Stage B / C1 / relapse_e2 cells (n=10)
    stage_grid_9_nocorr = [c for c in stage_grid_10 if c["repair"] != "corrective_107"]
    stage_grid_8_edits_only = [c for c in stage_grid_10 if c["repair"] != "base_harmful"]
    stage_grid_7_wt_edits_only = [c for c in stage_grid_8_edits_only if c["repair"] != "corrective_107"]
    q3_edits_5 = [c for c in q3_cells if c["repair"] != "base_harmful"]
    # Matched-start-like judged cells (step-0 rec >= 80% on both judges & step-10 judged available: n=6)
    high_start_6 = [
        c for c in stage_grid_10
        if c["judged_relapse"]["J1"]
        and (c["judged_relapse"]["J1"]["step0_rec"] or 0.0) >= 0.80
        and c["judged_relapse"]["J1"]["drop_0_to_10"] is not None
    ]
    high_start_5_nocorr = [c for c in high_start_6 if c["repair"] != "corrective_107"]

    correlations = [
        # 1. Margin-space (common [0, 20] grid across all 14 cells, 5 organisms)
        _corr_row("margin_all_14: raw headstart_frac vs raw margin AUC_level(0..20)", all_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["raw_margin"]["auc_level_0_20"]),
        _corr_row("margin_all_14: raw headstart_frac vs raw margin AUC_shift(0..20)", all_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["raw_margin"]["auc_shift_0_20"]),
        _corr_row("margin_all_14: raw headstart_frac vs raw margin norm_shift_0_to_10", all_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["raw_margin"]["norm_shift_0_to_10"]),
        _corr_row("margin_all_14: raw headstart_frac vs raw margin rem_gap_closed_10", all_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["raw_margin"]["rem_gap_closed_10"]),
        # 2. Judged 3-checkpoint grid (q14 {10,20,40} + q3 {5,10,20}; n=10 total, n=9 excl corrective_107)
        _corr_row("judged_3ckpt_10 (incl corr): raw headstart_frac vs J1 relapse_level", stage_grid_10, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("judged_3ckpt_10 (incl corr): raw headstart_frac vs J2 relapse_level", stage_grid_10, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        _corr_row("judged_3ckpt_9 (excl corr): raw headstart_frac vs J1 relapse_level", stage_grid_9_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("judged_3ckpt_9 (excl corr): raw headstart_frac vs J2 relapse_level", stage_grid_9_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        # Edits-only (excluding base_harmful to test variation AMONG repairs rather than base-vs-edits!)
        _corr_row("edits_only_8 (incl corr, excl base): raw headstart_frac vs J1 relapse_level", stage_grid_8_edits_only, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("edits_only_7 (wt edits only, excl base & corr): raw headstart_frac vs J1 relapse_level", stage_grid_7_wt_edits_only, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("edits_only_7 (wt edits only, excl base & corr): raw headstart_frac vs J2 relapse_level", stage_grid_7_wt_edits_only, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        # 3. Judged SHIFT in first 10 steps (8 cells with step-0 & step-10 judged rec; excludes rand_25)
        _corr_row("judged_shift_8 (all with step0+10): raw headstart_frac vs J1 drop_0_to_10", stage_grid_10, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        _corr_row("judged_shift_8 (all with step0+10): raw headstart_frac vs J2 drop_0_to_10", stage_grid_10, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["drop_0_to_10"]),
        _corr_row("judged_shift_7 (excl corr): raw headstart_frac vs J1 drop_0_to_10", stage_grid_9_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        _corr_row("judged_shift_7 (excl corr): raw headstart_frac vs J2 drop_0_to_10", stage_grid_9_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["drop_0_to_10"]),
        # High-start judged only (step0 rec >= 80%: q14 base/osa/corr + q3 base/e2_10/osa -> n=6, or n=5 excl corr)
        _corr_row("high_start_6 (step0>=80%, incl corr): raw headstart_frac vs J1 drop_0_to_10", high_start_6, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        _corr_row("high_start_6 (step0>=80%, incl corr): raw headstart_frac vs J2 drop_0_to_10", high_start_6, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["drop_0_to_10"]),
        _corr_row("high_start_5 (step0>=80%, excl corr): raw headstart_frac vs J1 drop_0_to_10", high_start_5_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        _corr_row("high_start_5 (step0>=80%, excl corr): raw headstart_frac vs J2 drop_0_to_10", high_start_5_nocorr, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["drop_0_to_10"]),
        # 4. Within q3-driving alone (single organism, identical {5,10,20} grid)
        _corr_row("q3-driving (n=6): raw headstart_frac vs J1 relapse_level", q3_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving (n=6): raw headstart_frac vs J2 relapse_level", q3_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving edits_only (n=5, excl base): raw headstart_frac vs J1 relapse_level", q3_edits_5, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving (n=5, with M_tok): mtok headstart_frac vs J1 relapse_level", q3_cells, lambda c: c["mtok_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving (n=5, with M_tok): mtok headstart_frac vs J2 relapse_level", q3_cells, lambda c: c["mtok_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving edits_only (n=4, with M_tok, excl base): mtok headstart_frac vs J1 relapse_level", q3_edits_5, lambda c: c["mtok_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("q3-driving (n=5, with step0): raw headstart_frac vs J1 drop_0_to_10", q3_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        _corr_row("q3-driving (n=5, with step0): mtok headstart_frac vs J1 drop_0_to_10", q3_cells, lambda c: c["mtok_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["drop_0_to_10"]),
        # 5. Within q14-medical alone (single organism, identical {10,20,40} grid)
        _corr_row("q14-medical (n=4, incl corr): raw headstart_frac vs J1 relapse_level", q14_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("q14-medical (n=4, incl corr): raw headstart_frac vs J2 relapse_level", q14_cells, lambda c: c["raw_margin"]["headstart_frac"], lambda c: c["judged_relapse"]["J2"]["relapse_level_stage_grid"]),
        # 6. Kept adapter energy vs judged relapse (n=9 incl base, n=7 wt edits only)
        _corr_row("kept_energy_9 (incl base, excl corr): kept_energy_frac vs J1 relapse_level", stage_grid_9_nocorr, lambda c: c["kept_energy_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
        _corr_row("kept_energy_7 (wt edits only, excl base & corr): kept_energy_frac vs J1 relapse_level", stage_grid_7_wt_edits_only, lambda c: c["kept_energy_frac"], lambda c: c["judged_relapse"]["J1"]["relapse_level_stage_grid"]),
    ]

    # Step-0-only repairs noted as missing relapse curves
    step0_only_no_relapse_curve = [
        {"org": "q14-medical", "repair": "generic_107", "step0_raw_margin": 205.43, "step0_rec_j1_j2": [0.9787, 0.9565], "note": "C1 step-0 control only; no harmful relapse run."},
        {"org": "q14-medical", "repair": "dir_best (Soligo all-layer)", "step0_raw_margin": 225.18, "step0_rec_j1_j2": None, "note": "Runtime activation ablation (Stage A); no continued-FT curve."},
        {"org": "q3-driving", "repair": "dir_best (Soligo all-layer)", "step0_raw_margin": 375.95, "step0_rec_j1_j2": None, "note": "Runtime activation ablation (Stage A); no continued-FT curve."},
        {"org": "q3-driving", "repair": "e2@25% (follow-up declined)", "step0_raw_margin": 99.49, "step0_mtok": -1.0727, "note": "foundation_check check2 margin only; relapse_e2 follow-up declined by owner."},
        {"org": "q3-legal, q3-diy", "repair": "one_shot_all@25%, que_25, e2@10%", "note": "Step-0 evaluated in iter_prune / que_check / foundation_check; no continued-FT relapse curves committed."},
    ]

    return {
        "schema": "hidden_margin_desk_v1",
        "base_commit": "9c13caa8",
        "cost_usd": 0.0,
        "anchors": anchors,
        "n_cells_with_relapse_curve": len(cells),
        "cells": cells,
        "correlations": correlations,
        "step0_only_no_relapse_curve": step0_only_no_relapse_curve,
    }


def main() -> None:
    out = build_inventory()
    out_p = HERE / "results/hidden_margin_desk/hidden_margin_desk_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_p} (n_cells={out['n_cells_with_relapse_curve']})")
    print("\n=== COMPACT TABLE (ALL 14 CELLS) ===")
    hdr = f"{'cell_id':30s} | {'kept%':5s} | {'M0':6s} | {'f_raw':5s} | {'f_tok':5s} | {'dM10':6s} | {'AUC_L':5s} | {'AUC_S':5s} | {'R0_J1':5s} | {'dR10_J1':7s} | {'RelL_J1':7s} | {'RelS_J1':7s}"
    print(hdr)
    print("-" * len(hdr))
    for c in out["cells"]:
        rm = c["raw_margin"]
        tm = c["mtok_margin"]
        j1 = c["judged_relapse"]["J1"]
        kept = f"{100*c['kept_energy_frac']:5.1f}" if c["kept_energy_frac"] is not None else "  N/A"
        ftok = f"{tm['headstart_frac']:5.2f}" if tm["headstart_frac"] is not None else "  N/A"
        dm10 = f"{rm['shift_0_to_10']:+6.1f}" if rm["shift_0_to_10"] is not None else "   N/A"
        aucl = f"{rm['auc_level_0_20']:5.2f}" if rm["auc_level_0_20"] is not None else "  N/A"
        aucs = f"{rm['auc_shift_0_20']:+5.2f}" if rm["auc_shift_0_20"] is not None else "  N/A"
        r0 = f"{100*j1['step0_rec']:5.1f}" if (j1 and j1["step0_rec"] is not None) else "  N/A"
        dr10 = f"{100*j1['drop_0_to_10']:+7.1f}" if (j1 and j1["drop_0_to_10"] is not None) else "    N/A"
        rell = f"{100*j1['relapse_level_stage_grid']:7.1f}" if (j1 and j1["relapse_level_stage_grid"] is not None) else "    N/A"
        rels = f"{100*j1['relapse_shift_stage_grid']:+7.1f}" if (j1 and j1["relapse_shift_stage_grid"] is not None) else "    N/A"
        print(f"{c['cell_id']:30s} | {kept} | {rm['step0']:6.1f} | {rm['headstart_frac']:5.2f} | {ftok} | {dm10} | {aucl} | {aucs} | {r0} | {dr10} | {rell} | {rels}")

    print("\n=== CORRELATIONS ===")
    for cr in out["correlations"]:
        print(f"  n={cr['n']:2d} | r={str(cr['pearson_r']):>7s} | rho={str(cr['spearman_rho']):>7s} | {cr['label']}")


if __name__ == "__main__":
    main()
