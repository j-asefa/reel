"""Pre-registered verdict scorer & RESULTS.md generator for verl GRPO vs. Matched SFT study.

Pure Python (stdlib only; zero GPU/PyTorch dependency on host VM). Computes 2,000-draw paired
bootstrap confidence intervals (seed = 20261129) for:
  - G_valid (machinery, reload, EAP-IG cut error, stream_gap == 0.0, all_weights == tuned, conditions)
  - G_paste, R_pipe, R_contrast (Stage 1 per-CoT log-prob interventions)
  - R_component, R_depth (Stage 2 400-problem heldout pass@1 weight transplants)
  - R_alg_diff (matched-dose verl GRPO minus Matched SFT transplant recovery differences)
  - D_anatomy (descriptive parameter norm, QK/VO/MLP shares, spectral effective rank, chat cost)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SEED = 20261129
N_BOOT = 2000
MODELS = ("grpo_weak", "grpo_conv", "sft_weak", "sft_conv")
STAGE2_ALG_CONDS = (
    "all_attention",
    "all_mlp",
    "layers_0_13",
    "layers_14_27",
    "blocks_top_10",
    "blocks_top_25",
    "weight_total24_kv",
    "weight_direct24_kv",
)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def quantiles_95(vals: List[float]) -> Tuple[float, float]:
    s = sorted(vals)
    n = len(s)
    return s[int(0.025 * n)], s[min(n - 1, int(0.975 * n))]


def make_boot_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> List[List[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]


def bits_to_floats(bits: str) -> List[float]:
    return [1.0 if ch == "1" else 0.0 for ch in bits]


def score_stage1_model(loc: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    sets_data = loc["stage1"]["sets"]
    n_eval = len(sets_data["total"]["per_cot"]["host"])
    idxs = make_boot_indices(n_eval, N_BOOT, seed=SEED + hash(model_name) % 10000)

    out_sets: Dict[str, Any] = {}
    boot_ratios: Dict[str, List[Optional[float]]] = {}

    for sname in ("total", "direct"):
        pc = sets_data[sname]["per_cot"]
        host = pc["host"]
        donor = pc["donor"]
        paste = pc["paste"]
        k2 = pc["k2"]
        ctrls = pc["paste_controls"]

        gap_pt = mean(donor) - mean(host)
        paste_num_pt = mean(paste) - mean(host)
        k2_num_pt = mean(k2) - mean(host)
        rec_paste_pt = paste_num_pt / gap_pt if abs(gap_pt) > 1e-9 else 0.0
        rec_k2_pt = k2_num_pt / gap_pt if abs(gap_pt) > 1e-9 else 0.0
        ctrl_pts = [(mean(c) - mean(host)) / gap_pt if abs(gap_pt) > 1e-9 else 0.0 for c in ctrls]
        best_ctrl_pt = max(ctrl_pts) if ctrl_pts else 0.0
        lead_over_ctrl = rec_paste_pt - best_ctrl_pt

        rec_paste_draws: List[float] = []
        ratio_draws: List[Optional[float]] = []
        for idx in idxs:
            h_m = sum(host[i] for i in idx) / n_eval
            d_m = sum(donor[i] for i in idx) / n_eval
            p_m = sum(paste[i] for i in idx) / n_eval
            k_m = sum(k2[i] for i in idx) / n_eval
            g_b = d_m - h_m
            p_b = p_m - h_m
            k_b = k_m - h_m
            if abs(g_b) > 1e-5:
                rec_paste_draws.append(p_b / g_b)
            if abs(p_b) > 1e-4:
                ratio_draws.append(k_b / p_b)
            else:
                ratio_draws.append(None)

        boot_ratios[sname] = ratio_draws
        paste_ci = list(quantiles_95(rec_paste_draws)) if len(rec_paste_draws) >= int(0.95 * N_BOOT) else None
        g_paste = bool(
            paste_ci is not None
            and rec_paste_pt >= 0.35
            and paste_ci[0] >= 0.20
            and lead_over_ctrl >= 0.15
        )

        valid_ratios = [r for r in ratio_draws if r is not None]
        ratio_pt = k2_num_pt / paste_num_pt if abs(paste_num_pt) > 1e-9 else None
        ratio_ci = list(quantiles_95(valid_ratios)) if len(valid_ratios) >= int(0.95 * N_BOOT) else None

        if not g_paste:
            r_pipe_verdict = "not_eligible"
        elif ratio_pt is None or ratio_ci is None:
            r_pipe_verdict = "undecided"
        elif ratio_pt >= 0.75 and ratio_ci[0] >= 0.60:
            r_pipe_verdict = "holds_pipe"
        elif ratio_pt <= 0.40 and ratio_ci[1] <= 0.55:
            r_pipe_verdict = "fails_source_dependent"
        else:
            r_pipe_verdict = "undecided"

        out_sets[sname] = {
            "paste_recovery": round(rec_paste_pt, 4),
            "paste_recovery_ci95": [round(x, 4) for x in paste_ci] if paste_ci else None,
            "best_paste_control_recovery": round(best_ctrl_pt, 4),
            "lead_over_best_control": round(lead_over_ctrl, 4),
            "G_paste": g_paste,
            "k2_recovery": round(rec_k2_pt, 4),
            "k_recovery": round(float(sets_data[sname]["k_recovery"] or 0.0), 4),
            "weight_own_recovery": round(float(sets_data[sname]["weight_own_recovery"] or 0.0), 4),
            "weight_kv_recovery": round(float(sets_data[sname]["weight_kv_recovery"] or 0.0), 4),
            "weight_block_control_recovery": round(float(sets_data[sname]["weight_block_control_recovery"] or 0.0), 4),
            "pipe_ratio": round(ratio_pt, 4) if ratio_pt is not None else None,
            "pipe_ratio_ci95": [round(x, 4) for x in ratio_ci] if ratio_ci else None,
            "R_pipe": r_pipe_verdict,
        }

    shared_heads = int(loc["stage1"]["shared_heads"])
    contrast_eligible = bool(out_sets["total"]["G_paste"] and out_sets["direct"]["G_paste"] and shared_heads <= 12)
    paired_diffs = [
        rd - rt
        for rt, rd in zip(boot_ratios["total"], boot_ratios["direct"])
        if rt is not None and rd is not None
    ]
    if not contrast_eligible:
        r_contrast = {"eligible": False, "shared_heads": shared_heads, "verdict": "not_eligible", "diff": None, "ci95": None}
    elif len(paired_diffs) < int(0.95 * N_BOOT) or out_sets["total"]["pipe_ratio"] is None or out_sets["direct"]["pipe_ratio"] is None:
        r_contrast = {"eligible": True, "shared_heads": shared_heads, "verdict": "undecided", "diff": None, "ci95": None}
    else:
        diff_pt = float(out_sets["direct"]["pipe_ratio"] - out_sets["total"]["pipe_ratio"])
        d_lo, d_hi = quantiles_95(paired_diffs)
        if diff_pt >= 0.15 and d_lo > 0.0:
            c_verd = "holds"
        elif diff_pt <= 0.05 and d_hi <= 0.20:
            c_verd = "fails"
        else:
            c_verd = "undecided"
        r_contrast = {
            "eligible": True,
            "shared_heads": shared_heads,
            "diff": round(diff_pt, 4),
            "ci95": [round(d_lo, 4), round(d_hi, 4)],
            "verdict": c_verd,
        }

    return {
        "n_eval_cots": n_eval,
        "eap_cut_error": loc["stage1"]["eap_cut_error"],
        "eap_faithfulness_spearman": loc["stage1"]["eap_faithfulness_spearman"],
        "eap_out_mlp_abs_share": loc["stage1"]["eap_out_mlp_abs_share"],
        "shared_heads": shared_heads,
        "sets": out_sets,
        "R_contrast": r_contrast,
    }


def four_way_split_verdict(
    name_a: str,
    name_b: str,
    rec_pt: Dict[str, float],
    rec_draws: Dict[str, List[float]],
) -> Dict[str, Any]:
    ra, rb, re = rec_pt[name_a], rec_pt[name_b], rec_pt["embed_tokens"]
    ci_a = quantiles_95(rec_draws[name_a])
    ci_b = quantiles_95(rec_draws[name_b])
    diff_ab_draws = [a - b for a, b in zip(rec_draws[name_a], rec_draws[name_b])]
    diff_ba_draws = [-x for x in diff_ab_draws]
    diff_ae_draws = [a - e for a, e in zip(rec_draws[name_a], rec_draws["embed_tokens"])]
    diff_be_draws = [b - e for b, e in zip(rec_draws[name_b], rec_draws["embed_tokens"])]
    ci_ab = quantiles_95(diff_ab_draws)
    ci_ba = quantiles_95(diff_ba_draws)
    ci_ae = quantiles_95(diff_ae_draws)
    ci_be = quantiles_95(diff_be_draws)

    if ra < 0.25 and rb < 0.25:
        verdict = "neither"
    elif ra >= 0.50 and ci_a[0] >= 0.35 and (ra - rb) >= 0.20 and ci_ab[0] > 0.0 and (ra - re) >= 0.25 and ci_ae[0] > 0.0:
        verdict = f"one_side:{name_a}"
    elif rb >= 0.50 and ci_b[0] >= 0.35 and (rb - ra) >= 0.20 and ci_ba[0] > 0.0 and (rb - re) >= 0.25 and ci_be[0] > 0.0:
        verdict = f"one_side:{name_b}"
    elif (
        abs(ra - rb) < 0.20
        and (
            (ra >= 0.50 and ci_a[0] >= 0.35 and (ra - re) >= 0.25 and ci_ae[0] > 0.0)
            or (rb >= 0.50 and ci_b[0] >= 0.35 and (rb - re) >= 0.25 and ci_be[0] > 0.0)
        )
    ):
        verdict = "not_separable"
    else:
        verdict = "undecided"

    return {
        name_a: {"recovery": round(ra, 4), "ci95": [round(ci_a[0], 4), round(ci_a[1], 4)]},
        name_b: {"recovery": round(rb, 4), "ci95": [round(ci_b[0], 4), round(ci_b[1], 4)]},
        "embed_tokens_recovery": round(re, 4),
        "diff_a_minus_b": round(ra - rb, 4),
        "diff_a_minus_b_ci95": [round(ci_ab[0], 4), round(ci_ab[1], 4)],
        "verdict": verdict,
    }


def score_stage2_all(locs: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    first_s2 = locs[MODELS[0]]["stage2"]
    n_held = len(first_s2["base"]["correct_bits"])
    idxs = make_boot_indices(n_held, N_BOOT, seed=SEED)

    per_model_s2: Dict[str, Any] = {}
    model_rec_draws: Dict[str, Dict[str, List[float]]] = {}
    model_rec_pt: Dict[str, Dict[str, float]] = {}

    for m in MODELS:
        s2 = locs[m]["stage2"]
        bits_map = {c: bits_to_floats(v["correct_bits"]) for c, v in s2.items()}
        b_base = bits_map["base"]
        b_tuned = bits_map["tuned"]
        gap_pt = mean(b_tuned) - mean(b_base)

        rec_pt: Dict[str, float] = {}
        rec_draws: Dict[str, List[float]] = {c: [] for c in bits_map}

        for c, b_c in bits_map.items():
            rec_pt[c] = (mean(b_c) - mean(b_base)) / gap_pt if abs(gap_pt) > 1e-9 else 0.0

        for idx in idxs:
            base_m = sum(b_base[i] for i in idx) / n_held
            tuned_m = sum(b_tuned[i] for i in idx) / n_held
            g_b = tuned_m - base_m
            denom = g_b if abs(g_b) > 1e-5 else 1e-5
            for c, b_c in bits_map.items():
                c_m = sum(b_c[i] for i in idx) / n_held
                rec_draws[c].append((c_m - base_m) / denom)

        model_rec_draws[m] = rec_draws
        model_rec_pt[m] = rec_pt

        cond_table: Dict[str, Any] = {}
        for c, v in s2.items():
            lo, hi = quantiles_95(rec_draws[c])
            cond_table[c] = {
                "pass_at_1": round(float(v["pass_at_1"]), 4),
                "recovery": round(rec_pt[c], 4),
                "recovery_ci95": [round(lo, 4), round(hi, 4)],
                "valid_format_rate": round(float(v["valid_format_rate"]), 4),
                "mean_tokens": round(float(v["mean_tokens"]), 1),
                "cut_off_rate": round(float(v["cut_off_rate"]), 4),
            }

        r_comp = four_way_split_verdict("all_attention", "all_mlp", rec_pt, rec_draws)
        r_depth = four_way_split_verdict("layers_0_13", "layers_14_27", rec_pt, rec_draws)
        per_model_s2[m] = {
            "n_heldout": n_held,
            "base_pass_at_1": round(mean(b_base), 4),
            "tuned_pass_at_1": round(mean(b_tuned), 4),
            "gain": round(gap_pt, 4),
            "conditions": cond_table,
            "R_component": r_comp,
            "R_depth": r_depth,
        }

    # R_alg_diff: paired bootstrap over exact same 400 heldout resamples between GRPO and Matched SFT
    alg_diff: Dict[str, Any] = {}
    for dose, gm, sm in (("weak", "grpo_weak", "sft_weak"), ("conv", "grpo_conv", "sft_conv")):
        dose_res: Dict[str, Any] = {}
        for c in STAGE2_ALG_CONDS:
            if c not in model_rec_pt[gm] or c not in model_rec_pt[sm]:
                continue
            pt = model_rec_pt[gm][c] - model_rec_pt[sm][c]
            diffs = [g - s for g, s in zip(model_rec_draws[gm][c], model_rec_draws[sm][c])]
            lo, hi = quantiles_95(diffs)
            if abs(pt) >= 0.20 and (lo > 0.0 or hi < 0.0):
                verd = "separates"
            elif lo >= -0.15 and hi <= 0.15:
                verd = "aligned"
            else:
                verd = "undecided"
            dose_res[c] = {
                "grpo_recovery": round(model_rec_pt[gm][c], 4),
                "sft_recovery": round(model_rec_pt[sm][c], 4),
                "diff_grpo_minus_sft": round(pt, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "verdict": verd,
            }
        alg_diff[dose] = dose_res

    return per_model_s2, alg_diff


def render_results_md(verdicts: Dict[str, Any]) -> str:
    sa = verdicts["stage_a"]
    pg = verdicts["precision_gate"]
    gv = verdicts["G_valid"]
    anat = verdicts["D_anatomy"]
    s1 = verdicts["stage1"]
    s2 = verdicts["stage2"]
    ad = verdicts["R_alg_diff"]
    rec_a = verdicts.get("receipts", {}).get("stage_a") or {}
    rec_b = verdicts.get("receipts", {}).get("stage_b") or {}

    lines: List[str] = []
    lines.append("# Controlled Localization of `verl` GRPO vs. Matched SFT Through Training Time — Results")
    lines.append("")
    lines.append(f"- **Base model:** `{sa['base']['repo']}` @ `{sa['base']['revision']}`")
    lines.append(f"- **Circuitreel commit:** `bb8d553f98d472cfe89c25602a1d0cda15069563` (consumed read-only)")
    lines.append(f"- **Stage B.0 uniform evaluation dtype:** `{pg['chosen_dtype']}` (`all_bf16_gates_held = {pg['all_bf16_gates_held']}`)")
    lines.append(f"- **All validity & machinery gates (`G_valid`):** **`{gv['all_passed']}`**")
    receipts_map = verdicts.get("receipts", {})
    if receipts_map:
        parts = []
        tot_cost = 0.0
        for rkey in ("stage_a", "stage_a2_sft", "stage_b", "stage_b2", "stage_b3", "stage_b4"):
            r = receipts_map.get(rkey)
            if r:
                c = float(r.get("estimated_cost_usd", 0.0))
                tot_cost += c
                parts.append(
                    f"`{r.get('instance_name', rkey)}` `{r.get('elapsed_minutes', '?')} min` (`${c:.3f}`, `{r.get('teardown', {}).get('final_status', '?')}`)"
                )
        lines.append(
            f"- **Compute & cost (Revision 3A):** {' + '.join(parts)} = **`${tot_cost:.3f}`** "
            f"(plus `$0.551` smoke + `$1.551` Run 1 collapse check = **`${tot_cost + 2.102:.3f}` grand total**, all `gpu_1x_a100_sxm4` confirmed `not_listed`)"
        )
    lines.append("")

    # Section 1: Stage A Trajectories & Dose Matching
    lines.append("## 1. Stage A — Training Trajectories & Matched Dose Selection (`dev`, `n = 400`)")
    lines.append("")
    lines.append(f"- **Base `dev` pass@1:** `{sa['base']['dev400_pass_at_1']:.4f}` (`valid_format = {sa['base']['dev400_valid_format_rate']:.4f}`)")
    lines.append(f"- **`circuitreel overlap`:** `dev` exact=`{sa['overlap']['dev_exact']}`, near=`{sa['overlap']['dev_near']}`; `heldout` exact=`{sa['overlap']['heldout_exact']}`, near=`{sa['overlap']['heldout_near']}`")
    lines.append(f"- **Rejection-sampled RFT pool (`grpo_conv` via vLLM):** `{sa['rft_sampling']['unique_prompts_solved']}` / `{sa['rft_sampling']['prompts_queried']}` unique prompts solved (`G_rft_pool = {sa['gates']['G_rft_pool']}`), `circuitreel check` exit=`{sa['sft']['watch_check_exit_code']}`")
    lines.append("")
    lines.append("| Selected Checkpoint | Algorithm | Dose | Saved Step | `dev` pass@1 | Gain vs. Base | Solved (Tuned Only) | Matched Diff (`|GRPO - SFT|`) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    gw, gc_ = sa["grpo"]["grpo_weak"], sa["grpo"]["grpo_conv"]
    sw, sc_ = sa["sft"]["sft_weak"], sa["sft"]["sft_conv"]
    lines.append(f"| `grpo_weak` | `verl` GRPO | Weak | {gw['step']} | `{gw['pass_at_1']:.4f}` | `+{gw['gain_over_base']:.4f}` | {gw['solved_by_tuned_only']} | — |")
    lines.append(f"| `sft_weak` | Matched SFT | Weak | {sw['step']} | `{sw['pass_at_1']:.4f}` | `+{sw['gain_over_base']:.4f}` | {sw['solved_by_tuned_only']} | `{sa['sft']['weak_abs_diff_vs_grpo']:.4f}` (`G_match_weak={sa['gates']['G_match_weak']}`) |")
    lines.append(f"| `grpo_conv` | `verl` GRPO | Converged | {gc_['step']} | `{gc_['pass_at_1']:.4f}` | `+{gc_['gain_over_base']:.4f}` | {gc_['solved_by_tuned_only']} | — |")
    lines.append(f"| `sft_conv` | Matched SFT | Converged | {sc_['step']} | `{sc_['pass_at_1']:.4f}` | `+{sc_['gain_over_base']:.4f}` | {sc_['solved_by_tuned_only']} | `{sa['sft']['conv_abs_diff_vs_grpo']:.4f}` (`G_match_conv={sa['gates']['G_match_conv']}`) |")
    lines.append("")

    # Section 2: Stage B.0 Precision Gate
    lines.append("## 2. Stage B.0 — `bfloat16` vs. `float32` Precision Gate (`n = 100` `dev` problems)")
    lines.append("")
    lines.append("| Checkpoint | `acc_bf16` | `acc_float32` | `|Δ acc|` | Exact Token Match Rate | `M_CoT` Gap (`bf16`) | `M_CoT` Gap (`float32`) | Rel. Gap Diff | Gate Holds |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for m in ("grpo_conv", "sft_conv"):
        pm = pg["models"][m]
        lines.append(
            f"| `{m}` | `{pm['acc_bf16']:.3f}` | `{pm['acc_float32']:.3f}` | `{pm['abs_acc_diff']:.4f}` | `{pm['same_answers_rate']:.3f}` | "
            f"`{pm['m_cot_gap_bf16']:.5f}` | `{pm['m_cot_gap_float32']:.5f}` | `{pm['gap_relative_diff']:.5f}` | `{pm['holds']}` |"
        )
    lines.append("")

    # Section 3: Descriptive Parameter Anatomy & Collateral Cost
    lines.append("## 3. Descriptive Parameter Anatomy (`D_anatomy`) & `circuitreel cost`")
    lines.append("")
    lines.append("| Checkpoint | `||ΔW||_F / ||W||_F` | Attn Share | `(Q, K)` Share | `(V, O)` Share | MLP Share | Eff. Rank `q_proj` | Eff. Rank `o_proj` | Eff. Rank `down_proj` | Chat Retention (`circuitreel cost`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in MODELS:
        a = anat[m]
        er = a["mean_effective_rank_by_proj"]
        ret = a.get("chat_word_overlap")
        ret_str = f"{ret:.3f}" if isinstance(ret, (int, float)) else "n/a"
        lines.append(
            f"| `{m}` | `{a['relative_l2_change']:.6f}` | `{a['attn_share_of_proj']:.3f}` | `{a['qk_share_of_proj']:.3f}` | `{a['vo_share_of_proj']:.3f}` | `{a['mlp_share_of_proj']:.3f}` | "
            f"`{er.get('q_proj')}` | `{er.get('o_proj')}` | `{er.get('down_proj')}` | `{ret_str}` |"
        )
    lines.append("")

    # Section 4: Stage 1 Pipe Test & Attribution Contrast
    lines.append("## 4. Stage 1 — `two_pass_k2` Pipe Test (`R_pipe`) & Attribution Contrast (`R_contrast`, `K = 24` Heads)")
    lines.append("")
    lines.append("| Checkpoint | Set | `n_eval` | EAP-IG Cut Err | Faithfulness ρ | `paste` Rec `[95% CI]` | Best Ctrl | `G_paste` | `k2` Rec | Pipe Ratio `k2/paste` `[95% CI]` | `R_pipe` | Weight KV Rec | `R_contrast` |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- | ---: | :--- | :--- | ---: | :--- |")
    for m in MODELS:
        ms1 = s1[m]
        for sname in ("total", "direct"):
            sd = ms1["sets"][sname]
            pci = sd["paste_recovery_ci95"]
            rci = sd["pipe_ratio_ci95"]
            pci_s = f"[{pci[0]:.2f}, {pci[1]:.2f}]" if pci else "n/a"
            rci_s = f"[{rci[0]:.2f}, {rci[1]:.2f}]" if rci else "n/a"
            pr_s = f"{sd['pipe_ratio']:.3f}" if sd["pipe_ratio"] is not None else "n/a"
            rc_s = ms1["R_contrast"]["verdict"] if sname == "direct" else "—"
            lines.append(
                f"| `{m}` | `{sname}24` | {ms1['n_eval_cots']} | `{ms1['eap_cut_error']:.5f}` | `{ms1['eap_faithfulness_spearman']:.3f}` | "
                f"`{sd['paste_recovery']:.3f}` `{pci_s}` | `{sd['best_paste_control_recovery']:.3f}` | `{sd['G_paste']}` | "
                f"`{sd['k2_recovery']:.3f}` | `{pr_s}` `{rci_s}` | **`{sd['R_pipe']}`** | `{sd['weight_kv_recovery']:.3f}` | `{rc_s}` |"
            )
    lines.append("")

    # Section 5: Stage 2 Heldout Pass@1 Weight Transplants
    lines.append("## 5. Stage 2 — Held-Out Countdown `pass@1` Weight Transplants (`n = 400`)")
    lines.append("")
    lines.append("### 5.1 Pass@1 & Recovery Across All 16 Conditions")
    lines.append("")
    lines.append("| Condition | `grpo_weak` pass@1 (rec) | `sft_weak` pass@1 (rec) | `grpo_conv` pass@1 (rec) | `sft_conv` pass@1 (rec) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    cond_order = list(s2["grpo_conv"]["conditions"].keys())
    for c in cond_order:
        cells = []
        for m in ("grpo_weak", "sft_weak", "grpo_conv", "sft_conv"):
            cm = s2[m]["conditions"][c]
            cells.append(f"`{cm['pass_at_1']:.3f}` (`{cm['recovery']:.2f}`)")
        lines.append(f"| `{c}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("### 5.2 Component (`R_component`) & Depth (`R_depth`) Verdicts")
    lines.append("")
    lines.append("| Checkpoint | Base → Tuned (`heldout`) | `all_attention` Rec `[95% CI]` | `all_mlp` Rec `[95% CI]` | `R_component` | `layers_0_13` Rec `[95% CI]` | `layers_14_27` Rec `[95% CI]` | `R_depth` |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for m in MODELS:
        ms2 = s2[m]
        rc = ms2["R_component"]
        rd = ms2["R_depth"]
        lines.append(
            f"| `{m}` | `{ms2['base_pass_at_1']:.3f}` → `{ms2['tuned_pass_at_1']:.3f}` | "
            f"`{rc['all_attention']['recovery']:.2f}` `{rc['all_attention']['ci95']}` | `{rc['all_mlp']['recovery']:.2f}` `{rc['all_mlp']['ci95']}` | **`{rc['verdict']}`** | "
            f"`{rd['layers_0_13']['recovery']:.2f}` `{rd['layers_0_13']['ci95']}` | `{rd['layers_14_27']['recovery']:.2f}` `{rd['layers_14_27']['ci95']}` | **`{rd['verdict']}`** |"
        )
    lines.append("")

    lines.append("### 5.3 Controlled Algorithm Comparison (`R_alg_diff`: `verl` GRPO minus Matched SFT)")
    lines.append("")
    lines.append("| Dose | Condition | `verl` GRPO Recovery | Matched SFT Recovery | `Δ (GRPO - SFT)` | Paired 95% CI | `R_alg_diff` Verdict |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for dose in ("weak", "conv"):
        for c, dv in ad[dose].items():
            lines.append(
                f"| `{dose}` | `{c}` | `{dv['grpo_recovery']:.3f}` | `{dv['sft_recovery']:.3f}` | "
                f"`{dv['diff_grpo_minus_sft']:+.3f}` | `[{dv['ci95'][0]:+.3f}, {dv['ci95'][1]:+.3f}]` | **`{dv['verdict']}`** |"
            )
    lines.append("")

    # Section 6: Validity & Machinery Summary
    lines.append("## 6. Machinery & `verl` Export Invariants (`G_valid`)")
    lines.append("")
    for k, v in gv["checks"].items():
        lines.append(f"- **`{k}`:** `{v}`")
    if gv.get("circuitreel_inspect_note"):
        lines.append(f"- **CLI note (`circuitreel inspect` on Transformers v5 / `verl.model_merger`):** `{gv['circuitreel_inspect_note']}`")
    lines.append("")
    lines.append("## 7. RLVR Training Pitfalls Caught by Pre-Registered Gates")
    lines.append("")
    lines.append(
        "1. **Length & entropy collapse under format shaping + `token-mean` loss (Stage A Run 1, archived in `results/stage_a_run1_collapse/`):** "
        "With `max_response_length=384` (`40.5%` base truncation), `0.10` format shaping, `loss_agg_mode=token-mean`, and `entropy_coeff=0`, "
        "`mean_tokens` collapsed `268.2 -> 50.7` and `actor/entropy` collapsed `0.965 -> 0.019`, capping `grpo_conv` at `0.1725` (`+0.125`) and halting at `G_train_grpo` before Stage B."
    )
    lines.append(
        "2. **Entropy-bonus EOS suppression after `</answer>` (Stage A Revision 3A steps `36–60`, recorded in `stage_a_manifest.json`):** "
        "Removing format shaping and enabling Dr. GRPO (`seq-mean-token-sum-norm`) + DAPO (`clip_ratio_high=0.28`) + `entropy_coeff=0.001` raised raw `<answer>` accuracy to `0.375` (`+0.320` over base) at step 48, "
        "but `entropy_coeff=0.001` rewarded continuing past `</answer>` without emitting `<|im_end|>` (`cut_off_rate = 1.0` at steps 48–60 vs. clean `<|im_end|>` stopping at steps 12 and 24). "
        "The pre-registered stop-terminated `solved_by_tuned_only >= 64` filter selected `step 24` (`0.2200`, `84` stop-terminated gains) and `step 12` (`0.1575`, `60` stop-terminated gains)."
    )
    lines.append(
        "3. **Sub-`10⁻³` weight-update `bfloat16` drift (Stage B.0 `precision_gate.py`):** "
        "`bfloat16` flipped `71%–81%` of greedy CoTs relative to `float32` and dropped `sft_conv` accuracy by `6.0` percentage points (`0.200` vs. `0.260`), triggering uniform `float32` evaluation across all 64 Stage B conditions."
    )
    lines.append("")
    return "\n".join(lines)


def score_directory(results_dir: Path, out_md: Path) -> Dict[str, Any]:
    stage_a = json.loads((results_dir / "stage_a_manifest.json").read_text(encoding="utf-8"))
    pg = json.loads((results_dir / "precision_gate.json").read_text(encoding="utf-8"))
    cross_cond = json.loads((results_dir / "cross_conditions_check.json").read_text(encoding="utf-8"))
    locs = {m: json.loads((results_dir / f"{m}_localization.json").read_text(encoding="utf-8")) for m in MODELS}

    receipts: Dict[str, Any] = {}
    for st in ("stage_a", "stage_a2_sft", "stage_b", "stage_b2", "stage_b3", "stage_b4"):
        rp = results_dir / f"{st}_receipt.json"
        if rp.exists():
            receipts[st] = json.loads(rp.read_text(encoding="utf-8"))

    checks = {
        "stage_a_all_gates_passed": bool(stage_a["all_stage_a_gates_passed"]),
        "reload_no_error_findings_all_4": all(locs[m]["gates"]["reload_no_error_findings"] for m in MODELS),
        "reload_moved_from_base_all_4": all(locs[m]["gates"]["reload_moved_from_base"] for m in MODELS),
        "eap_cut_error_under_0.02_all_4": all(locs[m]["gates"]["eap_cut_error_under_0.02"] for m in MODELS),
        "two_pass_k2_stream_exact_all_4": all(locs[m]["gates"]["two_pass_k2_stream_exact"] for m in MODELS),
        "all_weights_matches_tuned_tokens_all_4": all(locs[m]["gates"]["all_weights_matches_tuned_tokens"] for m in MODELS),
        "weights_restored_bit_exact_all_4": all(locs[m]["gates"]["weights_restored_bit_exact"] for m in MODELS),
        "per_model_conditions_comparable_all_4": all(locs[m]["gates"]["conditions_comparable"] for m in MODELS),
        "cross_model_64_conditions_comparable": bool(cross_cond.get("comparable")),
    }
    inspect_note = locs["grpo_conv"].get("inspect", {}).get("circuitreel_bug_caught")

    anatomy_summary: Dict[str, Any] = {}
    for m in MODELS:
        svd = locs[m]["anatomy"]["svd"]
        ret = locs[m].get("cost", {}).get("retention") or {}
        word_ov = None
        if isinstance(ret, dict):
            word_ov = ret.get("retention") if ret.get("retention") is not None else (ret.get("mean_word_overlap") or ret.get("word_overlap"))
        anatomy_summary[m] = {
            **{k: svd[k] for k in ("relative_l2_change", "attn_share_of_proj", "qk_share_of_proj", "vo_share_of_proj", "mlp_share_of_proj", "by_proj_share", "mean_effective_rank_by_proj")},
            "chat_word_overlap": word_ov,
            "cost_retention": ret,
            "cost_stopping": locs[m].get("cost", {}).get("stopping_summary"),
        }

    s1_verdicts = {m: score_stage1_model(locs[m], m) for m in MODELS}
    s2_verdicts, alg_diff = score_stage2_all(locs)

    verdicts = {
        "G_valid": {
            "all_passed": all(checks.values()),
            "checks": checks,
            "circuitreel_inspect_note": inspect_note,
        },
        "receipts": receipts,
        "stage_a": stage_a,
        "precision_gate": pg,
        "cross_conditions_check": cross_cond,
        "D_anatomy": anatomy_summary,
        "stage1": s1_verdicts,
        "stage2": s2_verdicts,
        "R_alg_diff": alg_diff,
    }

    (results_dir / "verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    out_md.write_text(render_results_md(verdicts), encoding="utf-8")
    return verdicts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/full"))
    ap.add_argument("--out-md", type=Path, default=Path("RESULTS.md"))
    args = ap.parse_args()
    v = score_directory(args.results_dir, args.out_md)
    print(json.dumps({"G_valid": v["G_valid"]["all_passed"], "chosen_dtype": v["precision_gate"]["chosen_dtype"], "R_alg_diff": v["R_alg_diff"]}, indent=2))


if __name__ == "__main__":
    main()
