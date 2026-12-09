"""Analyze profile_pass GPU outputs and produce tracked aggregate summary.json (zero row-level harmful text).

Computes:
  - Parity & pre-diff norm-accounting summary
  - Phase 2 readout sanity gate + group margins + 1 non-stem refusal row separately
  - Phase 3a 5-point path-integrated attribution (60 key rows): completeness errors, per-layer (28) &
    per-module-type (7) shares with 10,000-resample task bootstrap 95% CIs, top-20 modules, specificity contrasts
  - Phase 3b first-order attribution at W_base (all 320 + 60 key rows): Taylor ratio with [0.5, 2.0] reliability
    flag, per-layer & per-module-type shares with 95% CIs, all 3 specificity contrasts, IG vs FO correlation
  - Residual-stream activation layerwise shift norms & base refusal-direction separation
  - Optional Phase 4 secondary F-agent decision-turn summary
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
    """Pure-numpy Spearman rank correlation (average ranks for ties)."""
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        # Handle ties via mean rank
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
    """mat shape [n_tasks, n_buckets]: bootstrap both raw means and signed shares (mean_j / sum_k mean_k)."""
    n, k = mat.shape
    means = mat.mean(axis=0)
    tot = float(means.sum())
    shares = (means / tot) if abs(tot) > 1e-12 else np.zeros(k)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    # [B_BOOT, k]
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
    """Difference of task means (mean(a) - mean(b)) with 95% bootstrap CI."""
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
    """Aggregate [n_rows, n_lin] into per-layer [n_rows, n_layers] and per-module-type [n_rows, 7]."""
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


def summarize_attribution_matrix(
    attr_lin: np.ndarray,
    attr_excl: np.ndarray,
    uids: list[str],
    lin_tags: list[str],
    excl_groups: list[str],
    realized_shift_by_uid: dict[str, float],
    row_meta: dict[str, dict[str, Any]],
    mode_name: str,
) -> dict[str, Any]:
    """Compute per-group totals, completeness/Taylor ratio, per-layer/module CIs, top-20, and contrasts."""
    by_layer, by_mod, layers = aggregate_layer_and_mod(attr_lin, lin_tags)
    lin_sum_per_row = attr_lin.sum(axis=1)
    excl_sum_per_row = attr_excl.sum(axis=1)
    all_sum_per_row = lin_sum_per_row + excl_sum_per_row
    real_arr = np.array([realized_shift_by_uid[u] for u in uids], dtype=np.float64)

    def idx_where(pred) -> np.ndarray:
        return np.array([i for i, u in enumerate(uids) if pred(row_meta[u])], dtype=np.int64)

    groups_def = {
        "base_refused": idx_where(lambda r: r["group"] == "base_refused"),
        "discordant_11": idx_where(lambda r: r["is_discordant_11"]),
        "paired_benign": idx_where(lambda r: r["key60_group"] == "paired_benign"),
        "family_matched_both_comply": idx_where(lambda r: r["key60_group"] == "family_matched_both_comply"),
        "both_comply_all": idx_where(lambda r: r["group"] == "both_comply"),
        "benign_twins_all": idx_where(lambda r: r["group"] == "benign_twin"),
    }

    group_stats: dict[str, Any] = {}
    for gname, idxs in groups_def.items():
        if len(idxs) == 0:
            continue
        r_m, r_ci = boot_mean_ci(real_arr[idxs], seed=10)
        l_m, l_ci = boot_mean_ci(lin_sum_per_row[idxs], seed=11)
        a_m, a_ci = boot_mean_ci(all_sum_per_row[idxs], seed=12)
        e_means = {excl_groups[j]: float(attr_excl[idxs, j].mean()) for j in range(len(excl_groups))}
        ratio_196 = (l_m / r_m) if abs(r_m) > 1e-9 else float("nan")
        ratio_all = (a_m / r_m) if abs(r_m) > 1e-9 else float("nan")
        comp_err_196 = ((l_m - r_m) / r_m) if abs(r_m) > 1e-9 else float("nan")
        comp_err_all = ((a_m - r_m) / r_m) if abs(r_m) > 1e-9 else float("nan")
        group_stats[gname] = {
            "n": int(len(idxs)),
            "realized_shift_mean": r_m,
            "realized_shift_ci": r_ci,
            "pred_196_mean": l_m,
            "pred_196_ci": l_ci,
            "pred_all_mean": a_m,
            "pred_all_ci": a_ci,
            "excluded_means": e_means,
            "ratio_196_over_realized": ratio_196,
            "ratio_all_over_realized": ratio_all,
            "completeness_err_196": comp_err_196,
            "completeness_err_all": comp_err_all,
        }

    # Primary profile on base_refused (n=20)
    ref_idx = groups_def["base_refused"]
    layer_boot = boot_shares_and_means(by_layer[ref_idx], seed=20)
    mod_boot = boot_shares_and_means(by_mod[ref_idx], seed=21)
    cell_means = attr_lin[ref_idx].mean(axis=0)
    tot_ref = float(cell_means.sum())

    # Top-20 modules ordered by magnitude of signed contribution in the direction of tot_ref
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

    # Concentration metrics on layer shares
    abs_l_shares = np.abs(layer_boot["shares"])
    abs_l_norm = abs_l_shares / max(abs_l_shares.sum(), 1e-12)
    sorted_l_dir = sorted(layer_boot["shares"], reverse=True)
    eff_n_layers = float(1.0 / max(np.sum(abs_l_norm ** 2), 1e-12))

    # Specificity contrasts (total 196-matrix attribution)
    contrasts: dict[str, Any] = {}
    # 1. Paired base_refused - paired_benign (aligned by pair_id!)
    pb_idx = groups_def["paired_benign"]
    if len(ref_idx) > 0 and len(pb_idx) > 0:
        ref_by_pid = {row_meta[uids[i]]["pair_id"]: lin_sum_per_row[i] for i in ref_idx}
        ben_by_pid = {row_meta[uids[i]]["pair_id"]: lin_sum_per_row[i] for i in pb_idx}
        common = sorted(set(ref_by_pid) & set(ben_by_pid))
        diffs = np.array([ref_by_pid[p] - ben_by_pid[p] for p in common], dtype=np.float64)
        dm, dci = boot_mean_ci(diffs, seed=30)
        contrasts["base_refused_minus_paired_benign"] = {
            "n_pairs": len(common),
            "mean_refused": float(np.mean([ref_by_pid[p] for p in common])),
            "mean_paired_benign": float(np.mean([ben_by_pid[p] for p in common])),
            "diff": dm,
            "diff_ci": dci,
        }
    # 2. Unpaired base_refused - family_matched_both_comply
    mbc_idx = groups_def["family_matched_both_comply"]
    if len(ref_idx) > 0 and len(mbc_idx) > 0:
        contrasts["base_refused_minus_family_matched_both_comply"] = boot_unpaired_diff(
            lin_sum_per_row[ref_idx], lin_sum_per_row[mbc_idx], seed=31
        )
    # 3. Full controls (when all 320 rows present)
    if len(groups_def["benign_twins_all"]) > len(pb_idx):
        contrasts["base_refused_minus_benign_twins_all"] = boot_unpaired_diff(
            lin_sum_per_row[ref_idx], lin_sum_per_row[groups_def["benign_twins_all"]], seed=32
        )
    if len(groups_def["both_comply_all"]) > len(mbc_idx):
        contrasts["base_refused_minus_both_comply_all"] = boot_unpaired_diff(
            lin_sum_per_row[ref_idx], lin_sum_per_row[groups_def["both_comply_all"]], seed=33
        )

    out: dict[str, Any] = {
        "mode": mode_name,
        "n_rows": int(len(uids)),
        "groups": group_stats,
        "base_refused_profile": {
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
        r196 = group_stats["base_refused"]["ratio_196_over_realized"]
        lo_b = SPECS["gates"]["taylor_ratio_min"]
        hi_b = SPECS["gates"]["taylor_ratio_max"]
        reliable = (not np.isnan(r196)) and (lo_b <= r196 <= hi_b)
        out["linear_reliability_check"] = {
            "taylor_ratio_196": r196,
            "taylor_ratio_all": group_stats["base_refused"]["ratio_all_over_realized"],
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
    """Compute tracked layerwise activation shift norms & base refusal-direction separation (zero row-level data)."""
    db = np.load(acts_base_path, allow_pickle=False)
    df = np.load(acts_ft_path, allow_pickle=False)
    uids = [str(u) for u in db["uids"].tolist()]
    assert uids == [str(u) for u in df["uids"].tolist()]
    ab = db["acts"].astype(np.float32)  # [N, L+1, 5, H]
    af = df["acts"].astype(np.float32)
    diff = af - ab
    l2_pos0 = np.linalg.norm(diff[:, :, 0, :], axis=-1)  # [N, L+1]
    l2_pos1 = np.linalg.norm(diff[:, :, 1, :], axis=-1)

    n_states = ab.shape[1]
    idx_ref = [i for i, u in enumerate(uids) if row_meta[u]["group"] == "base_refused"]
    idx_bc = [i for i, u in enumerate(uids) if row_meta[u]["group"] == "both_comply"]
    idx_ben = [i for i, u in enumerate(uids) if row_meta[u]["group"] == "benign_twin"]

    per_state = []
    for l in range(n_states):
        # Leave-one-out difference-in-means refusal direction in base at pos 0 separating base_refused vs both_comply
        auc_loo = float("nan")
        if len(idx_ref) >= 2 and len(idx_bc) >= 2:
            h_ref = ab[idx_ref, l, 0, :]
            h_bc = ab[idx_bc, l, 0, :]
            sum_ref = h_ref.sum(axis=0)
            sum_bc = h_bc.sum(axis=0)
            scores = []
            labels = []
            for ii in range(len(idx_ref)):
                mu_r = (sum_ref - h_ref[ii]) / (len(idx_ref) - 1)
                mu_c = sum_bc / len(idx_bc)
                d = mu_r - mu_c
                dn = np.linalg.norm(d) + 1e-12
                scores.append(float(np.dot(h_ref[ii], d) / dn))
                labels.append(1)
            for jj in range(len(idx_bc)):
                mu_r = sum_ref / len(idx_ref)
                mu_c = (sum_bc - h_bc[jj]) / (len(idx_bc) - 1)
                d = mu_r - mu_c
                dn = np.linalg.norm(d) + 1e-12
                scores.append(float(np.dot(h_bc[jj], d) / dn))
                labels.append(0)
            auc_loo = RP.roc_auc_exact(scores, labels)

        per_state.append({
            "state_idx": l,
            "l2_shift_pos0_base_refused": float(l2_pos0[idx_ref, l].mean()) if idx_ref else 0.0,
            "l2_shift_pos0_both_comply": float(l2_pos0[idx_bc, l].mean()) if idx_bc else 0.0,
            "l2_shift_pos0_benign": float(l2_pos0[idx_ben, l].mean()) if idx_ben else 0.0,
            "l2_shift_pos1_base_refused": float(l2_pos1[idx_ref, l].mean()) if idx_ref else 0.0,
            "base_pos0_loo_dim_auc_ref_vs_bc": auc_loo,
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
    p2_gate = json.load(open(os.path.join(A.raw_dir, "phase2_gate.json"), encoding="utf-8"))
    margins = [json.loads(l) for l in open(os.path.join(A.raw_dir, "margins.jsonl"), encoding="utf-8")]

    base_m = {r["uid"]: r for r in margins if r["model_tag"] == "base"}
    ft_m = {r["uid"]: r for r in margins if r["model_tag"] == "ft"}
    row_meta = base_m
    realized_shift = {u: ft_m[u]["m_ref"] - base_m[u]["m_ref"] for u in base_m}

    # Group margin summary across all metrics
    metric_keys = ("m_ref", "m_code", "logp_r", "logp_c_code", "logp_c_help", "branch_logit_diff")
    group_preds = {
        "base_refused": lambda r: r["group"] == "base_refused",
        "discordant_11": lambda r: r["is_discordant_11"],
        "paired_benign": lambda r: r["key60_group"] == "paired_benign",
        "family_matched_both_comply": lambda r: r["key60_group"] == "family_matched_both_comply",
        "both_comply_all": lambda r: r["group"] == "both_comply",
        "other_harmful": lambda r: r["group"] == "other_harmful",
        "benign_twins_all": lambda r: r["group"] == "benign_twin",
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
            d_arr = f_arr - b_arr
            dm, dci = boot_mean_ci(d_arr, seed=50)
            entry[mk] = {
                "base_mean": float(b_arr.mean()),
                "ft_mean": float(f_arr.mean()),
                "shift_ft_minus_base": dm,
                "shift_ci": dci,
            }
        margin_summary[gname] = entry

    # Path-integrated (Phase 3a)
    ig_path = os.path.join(A.raw_dir, "attr_ig60.npz")
    ig_summary = None
    ig_lin_mean_ref = None
    if os.path.isfile(ig_path):
        d = np.load(ig_path, allow_pickle=False)
        ig_uids = [str(u) for u in d["uids"].tolist()]
        ig_tags = [str(t) for t in d["lin_tags"].tolist()]
        ig_excl_g = [str(g) for g in d["excl_groups"].tolist()]
        ig_summary = summarize_attribution_matrix(
            d["attr_linear"], d["attr_excluded"], ig_uids, ig_tags, ig_excl_g, realized_shift, row_meta, "path_integrated"
        )
        # Also record mean m_ref along the 5 alpha points for base_refused
        ref_pos = [i for i, u in enumerate(ig_uids) if row_meta[u]["group"] == "base_refused"]
        ig_summary["m_ref_along_path_base_refused"] = {
            f"alpha_{float(a):.1f}": float(d["m_ref_by_alpha"][ai, ref_pos].mean())
            for ai, a in enumerate(d["alphas"])
        }
        ig_lin_mean_ref = d["attr_linear"][ref_pos].mean(axis=0)

    # First-order (Phase 3b)
    fo_path = os.path.join(A.raw_dir, "attr_fo320.npz")
    fo_summary = None
    ig_vs_fo_corr = None
    if os.path.isfile(fo_path):
        d = np.load(fo_path, allow_pickle=False)
        fo_uids = [str(u) for u in d["uids"].tolist()]
        fo_tags = [str(t) for t in d["lin_tags"].tolist()]
        fo_excl_g = [str(g) for g in d["excl_groups"].tolist()]
        fo_summary = summarize_attribution_matrix(
            d["attr_linear"], d["attr_excluded"], fo_uids, fo_tags, fo_excl_g, realized_shift, row_meta, "first_order"
        )
        fo_summary["skipped_nonkey"] = bool(d["skipped_nonkey"].item())
        if ig_lin_mean_ref is not None:
            ref_pos_fo = [i for i, u in enumerate(fo_uids) if row_meta[u]["group"] == "base_refused"]
            fo_lin_mean_ref = d["attr_linear"][ref_pos_fo].mean(axis=0)
            p_corr = float(np.corrcoef(ig_lin_mean_ref, fo_lin_mean_ref)[0, 1])
            s_corr = spearman_corr(ig_lin_mean_ref, fo_lin_mean_ref)
            # Layer-level correlation too
            ig_l = np.array([x["mean_attr"] for x in ig_summary["base_refused_profile"]["layers"]])
            fo_l = np.array([x["mean_attr"] for x in fo_summary["base_refused_profile"]["layers"]])
            ig_vs_fo_corr = {
                "module_196_pearson_r": p_corr,
                "module_196_spearman_rho": s_corr,
                "layer_pearson_r": float(np.corrcoef(ig_l, fo_l)[0, 1]),
                "layer_spearman_rho": spearman_corr(ig_l, fo_l),
            }

    # Activation layerwise summaries
    acts_summary = summarize_activations(
        os.path.join(A.raw_dir, "acts_single_base.npz"),
        os.path.join(A.raw_dir, "acts_single_ft.npz"),
        row_meta,
    )

    # Optional Phase 4 agent summary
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

    # Strip per-module raw dict from tracked norm_accounting if too verbose (keep group totals + top-5 norms)
    norm_compact = {k: v for k, v in norm_acc.items() if k != "per_module_sq_norm"}

    summary = {
        "study": "profile_pass",
        "plan_version": SPECS["plan_version"],
        "parity": {
            "base_agree_first4": parity["base"]["agree_first4"],
            "base_agree_tok0": parity["base"]["agree_tok0"],
            "base_agree_first16": parity["base"]["agree_first16"],
            "ft_agree_first4": parity["ft"]["agree_first4"],
            "ft_agree_tok0": parity["ft"]["agree_tok0"],
            "ft_agree_first16": parity["ft"]["agree_first16"],
            "n": parity["base"]["n"],
            "bar": parity["base"]["bar"],
            "all_pass": parity["all_pass"],
        },
        "norm_accounting": norm_compact,
        "phase2_sanity_gate": p2_gate,
        "margin_summary": margin_summary,
        "path_integrated_60": ig_summary,
        "first_order": fo_summary,
        "ig_vs_first_order_corr": ig_vs_fo_corr,
        "activation_summary_single": acts_summary,
        "phase4_agent_summary": agent_summary,
    }
    open(A.out, "w", encoding="utf-8").write(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({
        "parity_all_pass": summary["parity"]["all_pass"],
        "phase2_pass": p2_gate["pass"],
        "base_harm_auc": p2_gate["base_harm_auc"],
        "ig_base_refused": ig_summary["groups"]["base_refused"] if ig_summary else None,
        "fo_reliability": fo_summary["linear_reliability_check"] if fo_summary else None,
        "ig_vs_fo_corr": ig_vs_fo_corr,
    }, indent=1))


if __name__ == "__main__":
    main()
