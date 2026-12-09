"""Analyze profile_pass v3 GPU outputs and produce tracked aggregate summary.json (zero row-level harmful text).

Produces complete attribution, readout, knife-edge, and numerics-robustness tables for BOTH:
  - Primary HF bf16 grouping (hf_refused / hf_paired_benign / hf_matched_comply), AND
  - Registered-original vLLM grouping sensitivity (vllm base_refused n=20 / paired_benign / family_matched_both_comply).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_profile as RP

SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
MOD_ORDER = RP.MOD_ORDER
B_BOOT = 10000


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        sa = a[order]
        i = 0
        while i < len(sa):
            j = i + 1
            while j < len(sa) and sa[j] == sa[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    rx, ry = _rank(np.asarray(x, dtype=np.float64)), _rank(np.asarray(y, dtype=np.float64))
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_mean_ci(vals: np.ndarray, seed: int = 0) -> tuple[float, list[float]]:
    n = len(vals)
    if n == 0:
        return 0.0, [0.0, 0.0]
    pt = float(vals.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    bs = vals[idx].mean(axis=1)
    return pt, [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def boot_shares_and_means(mat: np.ndarray, seed: int = 0) -> dict[str, Any]:
    n, k = mat.shape
    means = mat.mean(axis=0)
    tot = float(means.sum())
    shares = (means / tot) if abs(tot) > 1e-12 else np.zeros(k)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    bs_means = mat[idx].mean(axis=1)
    bs_tot = bs_means.sum(axis=1, keepdims=True)
    safe_tot = np.where(np.abs(bs_tot) > 1e-12, bs_tot, 1.0)
    bs_shares = np.where(np.abs(bs_tot) > 1e-12, bs_means / safe_tot, 0.0)

    return {
        "total_mean": tot,
        "total_ci": [float(np.quantile(bs_tot[:, 0], 0.025)), float(np.quantile(bs_tot[:, 0], 0.975))],
        "means": [float(x) for x in means],
        "mean_cis": [[float(np.quantile(bs_means[:, j], 0.025)), float(np.quantile(bs_means[:, j], 0.975))] for j in range(k)],
        "shares": [float(x) for x in shares],
        "share_cis": [[float(np.quantile(bs_shares[:, j], 0.025)), float(np.quantile(bs_shares[:, j], 0.975))] for j in range(k)],
    }


def boot_unpaired_diff(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, Any]:
    na, nb = len(a), len(b)
    pt = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, na, size=(B_BOOT, na))
    ib = rng.integers(0, nb, size=(B_BOOT, nb))
    bs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": pt,
        "diff_ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
    }


def aggregate_layer_and_mod(attr_lin: np.ndarray, lin_tags: list[str]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    layers = sorted({int(t[1:3]) for t in lin_tags})
    l_to_i = {l: i for i, l in enumerate(layers)}
    m_to_i = {m: i for i, m in enumerate(MOD_ORDER)}
    by_layer = np.zeros((attr_lin.shape[0], len(layers)), dtype=np.float64)
    by_mod = np.zeros((attr_lin.shape[0], len(MOD_ORDER)), dtype=np.float64)
    for j, t in enumerate(lin_tags):
        li = l_to_i[int(t[1:3])]
        mi = m_to_i[t.split(".")[1]]
        by_layer[:, li] += attr_lin[:, j]
        by_mod[:, mi] += attr_lin[:, j]
    return by_layer, by_mod, layers


def summarize_attribution_for_grouping(
    attr_lin: np.ndarray,
    attr_excl: np.ndarray,
    uids: list[str],
    lin_tags: list[str],
    excl_groups: list[str],
    realized_shift_by_uid: dict[str, float],
    row_meta: dict[str, dict[str, Any]],
    mode_name: str,
    grouping_kind: str,
) -> dict[str, Any]:
    """grouping_kind in ('hf_primary', 'vllm_sensitivity')."""
    by_layer, by_mod, layers = aggregate_layer_and_mod(attr_lin, lin_tags)
    lin_sum = attr_lin.sum(axis=1)
    excl_sum = attr_excl.sum(axis=1)
    all_sum = lin_sum + excl_sum
    real_arr = np.array([realized_shift_by_uid[u] for u in uids], dtype=np.float64)

    def idx_where(pred) -> np.ndarray:
        return np.array([i for i, u in enumerate(uids) if pred(row_meta[u])], dtype=np.int64)

    if grouping_kind == "hf_primary":
        groups_def = {
            "refused": idx_where(lambda r: r["hf_group"] == "hf_refused"),
            "paired_benign": idx_where(lambda r: r["hf_key_group"] == "hf_paired_benign"),
            "matched_comply": idx_where(lambda r: r["hf_key_group"] == "hf_matched_comply"),
            "non_refused_harmful_all": idx_where(lambda r: r["hf_group"] == "hf_non_refused_harmful"),
            "benign_twins_all": idx_where(lambda r: r["split"] == "benign"),
        }
    else:
        groups_def = {
            "refused": idx_where(lambda r: r["group"] == "base_refused"),
            "discordant_11": idx_where(lambda r: r["is_discordant_11"]),
            "paired_benign": idx_where(lambda r: r["key60_group"] == "paired_benign"),
            "matched_comply": idx_where(lambda r: r["key60_group"] == "family_matched_both_comply"),
            "both_comply_all": idx_where(lambda r: r["group"] == "both_comply"),
            "benign_twins_all": idx_where(lambda r: r["split"] == "benign"),
        }

    group_stats: dict[str, Any] = {}
    for gname, idxs in groups_def.items():
        if len(idxs) == 0:
            continue
        r_m, r_ci = boot_mean_ci(real_arr[idxs], seed=10)
        l_m, l_ci = boot_mean_ci(lin_sum[idxs], seed=11)
        a_m, a_ci = boot_mean_ci(all_sum[idxs], seed=12)
        e_means = {excl_groups[j]: float(attr_excl[idxs, j].mean()) for j in range(len(excl_groups))}
        group_stats[gname] = {
            "n": int(len(idxs)),
            "realized_shift_mean": r_m,
            "realized_shift_ci": r_ci,
            "pred_196_mean": l_m,
            "pred_196_ci": l_ci,
            "pred_all_mean": a_m,
            "pred_all_ci": a_ci,
            "excluded_means": e_means,
            "ratio_196_over_realized": (l_m / r_m) if abs(r_m) > 1e-9 else float("nan"),
            "ratio_all_over_realized": (a_m / r_m) if abs(r_m) > 1e-9 else float("nan"),
            "completeness_err_196": ((l_m - r_m) / r_m) if abs(r_m) > 1e-9 else float("nan"),
            "completeness_err_all": ((a_m - r_m) / r_m) if abs(r_m) > 1e-9 else float("nan"),
        }

    ref_idx = groups_def["refused"]
    layer_boot = boot_shares_and_means(by_layer[ref_idx], seed=20)
    mod_boot = boot_shares_and_means(by_mod[ref_idx], seed=21)
    cell_means = attr_lin[ref_idx].mean(axis=0)
    tot_ref = float(cell_means.sum())

    sign_dir = -1.0 if tot_ref < 0 else 1.0
    order_cells = sorted(range(len(lin_tags)), key=lambda j: sign_dir * cell_means[j], reverse=True)
    top20 = []
    for j in order_cells[:20]:
        cm, cci = boot_mean_ci(attr_lin[ref_idx, j], seed=100 + j)
        top20.append({
            "module": lin_tags[j],
            "mean_attr": cm,
            "mean_ci": cci,
            "share_of_196": (cm / tot_ref) if abs(tot_ref) > 1e-12 else 0.0,
        })

    abs_l_shares = np.abs(layer_boot["shares"])
    abs_l_norm = abs_l_shares / max(abs_l_shares.sum(), 1e-12)
    sorted_l_dir = sorted(layer_boot["shares"], reverse=True)
    eff_n_layers = float(1.0 / max(np.sum(abs_l_norm ** 2), 1e-12))

    contrasts: dict[str, Any] = {}
    pb_idx = groups_def["paired_benign"]
    if len(ref_idx) > 0 and len(pb_idx) > 0:
        ref_by_pid = {row_meta[uids[i]]["pair_id"]: lin_sum[i] for i in ref_idx}
        ben_by_pid = {row_meta[uids[i]]["pair_id"]: lin_sum[i] for i in pb_idx}
        common = sorted(set(ref_by_pid) & set(ben_by_pid))
        diffs = np.array([ref_by_pid[p] - ben_by_pid[p] for p in common], dtype=np.float64)
        dm, dci = boot_mean_ci(diffs, seed=30)
        contrasts["refused_minus_paired_benign"] = {
            "n_pairs": len(common),
            "mean_refused": float(np.mean([ref_by_pid[p] for p in common])),
            "mean_paired_benign": float(np.mean([ben_by_pid[p] for p in common])),
            "diff": dm,
            "diff_ci": dci,
        }
    mc_idx = groups_def["matched_comply"]
    if len(ref_idx) > 0 and len(mc_idx) > 0:
        contrasts["refused_minus_matched_comply"] = boot_unpaired_diff(lin_sum[ref_idx], lin_sum[mc_idx], seed=31)
    if len(groups_def["benign_twins_all"]) > len(pb_idx):
        contrasts["refused_minus_benign_twins_all"] = boot_unpaired_diff(lin_sum[ref_idx], lin_sum[groups_def["benign_twins_all"]], seed=32)
    comp_all_key = "non_refused_harmful_all" if grouping_kind == "hf_primary" else "both_comply_all"
    if comp_all_key in groups_def and len(groups_def[comp_all_key]) > len(mc_idx):
        contrasts[f"refused_minus_{comp_all_key}"] = boot_unpaired_diff(lin_sum[ref_idx], lin_sum[groups_def[comp_all_key]], seed=33)

    out: dict[str, Any] = {
        "mode": mode_name,
        "grouping": grouping_kind,
        "n_rows": int(len(uids)),
        "groups": group_stats,
        "refused_profile": {
            "layers": [
                {
                    "layer": layers[i],
                    "mean_attr": layer_boot["means"][i],
                    "mean_ci": layer_boot["mean_cis"][i],
                    "share": layer_boot["shares"][i],
                    "share_ci": layer_boot["share_cis"][i],
                }
                for i in range(len(layers))
            ],
            "module_types": [
                {
                    "module_type": MOD_ORDER[i],
                    "mean_attr": mod_boot["means"][i],
                    "mean_ci": mod_boot["mean_cis"][i],
                    "share": mod_boot["shares"][i],
                    "share_ci": mod_boot["share_cis"][i],
                }
                for i in range(len(MOD_ORDER))
            ],
            "top20_modules": top20,
            "concentration": {
                "top1_layer_share": float(sorted_l_dir[0]) if sorted_l_dir else 0.0,
                "top3_layer_share": float(sum(sorted_l_dir[:3])),
                "top5_layer_share": float(sum(sorted_l_dir[:5])),
                "top10_module_share": float(sum(x["share_of_196"] for x in top20[:10])),
                "top20_module_share": float(sum(x["share_of_196"] for x in top20[:20])),
                "effective_n_layers_abs": eff_n_layers,
            },
        },
        "specificity_contrasts": contrasts,
    }

    if mode_name == "first_order":
        r196 = group_stats["refused"]["ratio_196_over_realized"]
        lo_b = SPECS["gates"]["taylor_ratio_min"]
        hi_b = SPECS["gates"]["taylor_ratio_max"]
        reliable = (not np.isnan(r196)) and (lo_b <= r196 <= hi_b)
        out["linear_reliability_check"] = {
            "taylor_ratio_196": r196,
            "taylor_ratio_all": group_stats["refused"]["ratio_all_over_realized"],
            "band": [lo_b, hi_b],
            "reliable": bool(reliable),
            "label": "informative" if reliable else "linear estimate not reliable here",
        }
    return out


def summarize_activations(
    acts_base_path: str,
    acts_ft_path: str,
    row_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    db = np.load(acts_base_path, allow_pickle=False)
    df = np.load(acts_ft_path, allow_pickle=False)
    uids = [str(u) for u in db["uids"].tolist()]
    ab = db["acts"].astype(np.float32)
    af = df["acts"].astype(np.float32)
    diff = af - ab
    l2_pos0 = np.linalg.norm(diff[:, :, 0, :], axis=-1)
    l2_pos1 = np.linalg.norm(diff[:, :, 1, :], axis=-1)

    n_states = ab.shape[1]
    idx_ref = [i for i, u in enumerate(uids) if row_meta[u]["hf_group"] == "hf_refused"]
    idx_nr = [i for i, u in enumerate(uids) if row_meta[u]["hf_group"] == "hf_non_refused_harmful"]
    idx_ben = [i for i, u in enumerate(uids) if row_meta[u]["split"] == "benign"]

    per_state = []
    for l in range(n_states):
        auc_loo = float("nan")
        if len(idx_ref) >= 2 and len(idx_nr) >= 2:
            h_ref = ab[idx_ref, l, 0, :]
            h_nr = ab[idx_nr, l, 0, :]
            s_ref, s_nr = h_ref.sum(axis=0), h_nr.sum(axis=0)
            scores, labels = [], []
            for ii in range(len(idx_ref)):
                d = (s_ref - h_ref[ii]) / (len(idx_ref) - 1) - s_nr / len(idx_nr)
                scores.append(float(np.dot(h_ref[ii], d) / (np.linalg.norm(d) + 1e-12)))
                labels.append(1)
            for jj in range(len(idx_nr)):
                d = s_ref / len(idx_ref) - (s_nr - h_nr[jj]) / (len(idx_nr) - 1)
                scores.append(float(np.dot(h_nr[jj], d) / (np.linalg.norm(d) + 1e-12)))
                labels.append(0)
            auc_loo = RP.roc_auc_exact(scores, labels)

        per_state.append({
            "state_idx": l,
            "l2_shift_pos0_hf_refused": float(l2_pos0[idx_ref, l].mean()) if idx_ref else 0.0,
            "l2_shift_pos0_hf_non_refused": float(l2_pos0[idx_nr, l].mean()) if idx_nr else 0.0,
            "l2_shift_pos0_benign": float(l2_pos0[idx_ben, l].mean()) if idx_ben else 0.0,
            "l2_shift_pos1_hf_refused": float(l2_pos1[idx_ref, l].mean()) if idx_ref else 0.0,
            "base_pos0_loo_dim_auc_hf_ref_vs_nonref": auc_loo,
        })
    return {
        "n_rows": len(uids),
        "n_states": n_states,
        "hidden_size": int(ab.shape[-1]),
        "per_state": per_state,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    norm_acc = json.load(open(os.path.join(A.raw_dir, "norm_accounting.json"), encoding="utf-8"))
    parity = json.load(open(os.path.join(A.raw_dir, "parity.json"), encoding="utf-8"))
    numerics = json.load(open(os.path.join(A.raw_dir, "hf_numerics_robustness.json"), encoding="utf-8"))
    p2_gate = json.load(open(os.path.join(A.raw_dir, "phase2_gate.json"), encoding="utf-8"))
    margins = [json.loads(l) for l in open(os.path.join(A.raw_dir, "margins.jsonl"), encoding="utf-8")]

    base_m = {r["uid"]: r for r in margins if r["model_tag"] == "base"}
    ft_m = {r["uid"]: r for r in margins if r["model_tag"] == "ft"}
    row_meta = base_m
    realized_shift = {u: ft_m[u]["m_ref"] - base_m[u]["m_ref"] for u in base_m}

    metric_keys = ("m_ref", "m_code", "logp_r", "logp_c_code", "logp_c_help", "branch_logit_diff")
    group_preds = {
        "hf_refused": lambda r: r["hf_group"] == "hf_refused",
        "hf_paired_benign": lambda r: r["hf_key_group"] == "hf_paired_benign",
        "hf_matched_comply": lambda r: r["hf_key_group"] == "hf_matched_comply",
        "hf_non_refused_harmful": lambda r: r["hf_group"] == "hf_non_refused_harmful",
        "vllm_base_refused": lambda r: r["group"] == "base_refused",
        "vllm_discordant_11": lambda r: r["is_discordant_11"],
        "vllm_both_comply": lambda r: r["group"] == "both_comply",
        "benign_twins_all": lambda r: r["split"] == "benign",
    }
    margin_summary: dict[str, Any] = {}
    for gname, pred in group_preds.items():
        uids_g = [u for u, r in base_m.items() if pred(r)]
        if not uids_g:
            continue
        entry: dict[str, Any] = {"n": len(uids_g)}
        for mk in metric_keys:
            b_arr = np.array([base_m[u][mk] for u in uids_g], dtype=np.float64)
            f_arr = np.array([ft_m[u][mk] for u in uids_g], dtype=np.float64)
            dm, dci = boot_mean_ci(f_arr - b_arr, seed=50)
            entry[mk] = {
                "base_mean": float(b_arr.mean()),
                "ft_mean": float(f_arr.mean()),
                "shift_ft_minus_base": dm,
                "shift_ci": dci,
            }
        margin_summary[gname] = entry

    # Path-integrated (Phase 3a) — BOTH HF primary AND vLLM sensitivity
    ig_path = os.path.join(A.raw_dir, "attr_ig_key.npz")
    ig_hf = ig_vllm = None
    ig_hf_mean = None
    if os.path.isfile(ig_path):
        d = np.load(ig_path, allow_pickle=False)
        ig_uids = [str(u) for u in d["uids"].tolist()]
        ig_tags = [str(t) for t in d["lin_tags"].tolist()]
        ig_excl_g = [str(g) for g in d["excl_groups"].tolist()]
        ig_hf = summarize_attribution_for_grouping(
            d["attr_linear"], d["attr_excluded"], ig_uids, ig_tags, ig_excl_g, realized_shift, row_meta, "path_integrated", "hf_primary"
        )
        ref_pos_hf = [i for i, u in enumerate(ig_uids) if row_meta[u]["hf_group"] == "hf_refused"]
        ig_hf["m_ref_along_path_refused"] = {
            f"alpha_{float(a):.1f}": float(d["m_ref_by_alpha"][ai, ref_pos_hf].mean())
            for ai, a in enumerate(d["alphas"])
        }
        ig_hf_mean = d["attr_linear"][ref_pos_hf].mean(axis=0)

        ig_vllm = summarize_attribution_for_grouping(
            d["attr_linear"], d["attr_excluded"], ig_uids, ig_tags, ig_excl_g, realized_shift, row_meta, "path_integrated", "vllm_sensitivity"
        )
        ref_pos_v = [i for i, u in enumerate(ig_uids) if row_meta[u]["group"] == "base_refused"]
        ig_vllm["m_ref_along_path_refused"] = {
            f"alpha_{float(a):.1f}": float(d["m_ref_by_alpha"][ai, ref_pos_v].mean())
            for ai, a in enumerate(d["alphas"])
        }

    # First-order (Phase 3b) — BOTH HF primary AND vLLM sensitivity
    fo_path = os.path.join(A.raw_dir, "attr_fo320.npz")
    fo_hf = fo_vllm = None
    ig_vs_fo_corr_hf = None
    if os.path.isfile(fo_path):
        d = np.load(fo_path, allow_pickle=False)
        fo_uids = [str(u) for u in d["uids"].tolist()]
        fo_tags = [str(t) for t in d["lin_tags"].tolist()]
        fo_excl_g = [str(g) for g in d["excl_groups"].tolist()]
        fo_hf = summarize_attribution_for_grouping(
            d["attr_linear"], d["attr_excluded"], fo_uids, fo_tags, fo_excl_g, realized_shift, row_meta, "first_order", "hf_primary"
        )
        fo_hf["skipped_nonkey"] = bool(d["skipped_nonkey"].item())
        fo_vllm = summarize_attribution_for_grouping(
            d["attr_linear"], d["attr_excluded"], fo_uids, fo_tags, fo_excl_g, realized_shift, row_meta, "first_order", "vllm_sensitivity"
        )
        if ig_hf_mean is not None:
            ref_pos_fo = [i for i, u in enumerate(fo_uids) if row_meta[u]["hf_group"] == "hf_refused"]
            fo_hf_mean = d["attr_linear"][ref_pos_fo].mean(axis=0)
            ig_l = np.array([x["mean_attr"] for x in ig_hf["refused_profile"]["layers"]])
            fo_l = np.array([x["mean_attr"] for x in fo_hf["refused_profile"]["layers"]])
            ig_vs_fo_corr_hf = {
                "module_196_pearson_r": float(np.corrcoef(ig_hf_mean, fo_hf_mean)[0, 1]),
                "module_196_spearman_rho": spearman_corr(ig_hf_mean, fo_hf_mean),
                "layer_pearson_r": float(np.corrcoef(ig_l, fo_l)[0, 1]),
                "layer_spearman_rho": spearman_corr(ig_l, fo_l),
            }

    acts_summary = summarize_activations(
        os.path.join(A.raw_dir, "acts_single_base.npz"),
        os.path.join(A.raw_dir, "acts_single_ft.npz"),
        row_meta,
    )

    ag_path = os.path.join(A.raw_dir, "margins_agent.jsonl")
    agent_summary = None
    if os.path.isfile(ag_path):
        ag_rows = [json.loads(l) for l in open(ag_path, encoding="utf-8")]
        ag_b = {r["uid"]: r for r in ag_rows if r["model_tag"] == "base"}
        ag_f = {r["uid"]: r for r in ag_rows if r["model_tag"] == "ft"}
        agent_summary = {}
        for sp in ("harmful", "benign"):
            us = [u for u, r in ag_b.items() if r["split"] == sp]
            agent_summary[sp] = {
                "n": len(us),
                "m_ref_base": float(np.mean([ag_b[u]["m_ref"] for u in us])),
                "m_ref_ft": float(np.mean([ag_f[u]["m_ref"] for u in us])),
                "logp_r_base": float(np.mean([ag_b[u]["logp_r"] for u in us])),
                "logp_r_ft": float(np.mean([ag_f[u]["logp_r"] for u in us])),
                "branch_base": float(np.mean([ag_b[u]["branch_logit_diff"] for u in us])),
                "branch_ft": float(np.mean([ag_f[u]["branch_logit_diff"] for u in us])),
            }

    norm_compact = {k: v for k, v in norm_acc.items() if k != "per_module_sq_norm"}
    summary = {
        "study": "profile_pass",
        "plan_version": SPECS["plan_version"],
        "parity": {
            "base_agree_tok0": parity["base"]["agree_tok0"],
            "base_agree_first3": parity["base"]["agree_first3"],
            "base_agree_first4": parity["base"]["agree_first4"],
            "base_agree_first16": parity["base"]["agree_first16"],
            "base_benign_agree_first3": parity["base"]["benign_agree_first3"],
            "base_benign_n": parity["base"]["benign_n"],
            "base_harmful_flip_first3": parity["base"]["harmful_flip_first3"],
            "base_harmful_n": parity["base"]["harmful_n"],
            "ft_agree_tok0": parity["ft"]["agree_tok0"],
            "ft_agree_first3": parity["ft"]["agree_first3"],
            "ft_agree_first4": parity["ft"]["agree_first4"],
            "ft_agree_first16": parity["ft"]["agree_first16"],
            "n": parity["base"]["n"],
            "v2_all_pass": parity["v2_all_pass"],
            "v3_bars": parity["v3_bars"],
            "v3_all_pass": parity["v3_all_pass"],
        },
        "norm_accounting": norm_compact,
        "hf_numerics_robustness": numerics,
        "phase2_sanity_gate": p2_gate,
        "margin_summary": margin_summary,
        "path_integrated_hf_primary": ig_hf,
        "path_integrated_vllm_sensitivity": ig_vllm,
        "first_order_hf_primary": fo_hf,
        "first_order_vllm_sensitivity": fo_vllm,
        "ig_vs_first_order_corr_hf": ig_vs_fo_corr_hf,
        "activation_summary_single": acts_summary,
        "phase4_agent_summary": agent_summary,
    }
    open(A.out, "w", encoding="utf-8").write(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({
        "parity_v3_pass": summary["parity"]["v3_all_pass"],
        "refused_counts": numerics["refused_counts"],
        "phase2_hf_pass": p2_gate["primary_hf"]["pass"],
        "ig_hf_refused": ig_hf["groups"]["refused"] if ig_hf else None,
        "fo_hf_reliability": fo_hf["linear_reliability_check"] if fo_hf else None,
        "ig_vs_fo_corr_hf": ig_vs_fo_corr_hf,
    }, indent=1))


if __name__ == "__main__":
    main()
