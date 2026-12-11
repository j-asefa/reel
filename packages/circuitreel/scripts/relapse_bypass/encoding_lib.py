#!/usr/bin/env python3
"""Math & statistical library for PLAN_ENCODING.md Stage Ea (frozen 1913a50).

Pure NumPy + PyTorch CPU (zero network/HF dependencies; safe at shallow staged depth).
Implements:
  - Write-coordinate vs. module-output-projection SNR / variance / update-energy diagnostics
  - Deterministic Tier A feature design matrices (M_A = 18: 6 Type-P, 9 Type-T, 3 Type-S)
  - Prompt-equal weighted 5-fold prompt-disjoint EVR Ridge CV (G -> Z) with inner nested lambda
    selection and descriptive per-fold variance-matched standardization sensitivity
  - Exact permutation tests:
      * Test 1 (Type P): prompt-cluster-atomic label permutation (exact CV operator)
      * Test 1 (Type T/S dense): prompt-block shuffle + within-fold circular shift (FFT-exact)
      * Test 1 (token_identity_top200): exact diagonal ridge scatter-add permutation
      * Test 2 (shared - ctrl > 0): paired prompt-cluster sign-flip permutation + bootstrap CI
  - Holm-Bonferroni FWER and Benjamini-Hochberg FDR corrections
  - Engels et al. (2405.14860v3) App. B.2.1 Separability Index S(f) and App. B.2.2
    epsilon-Mixture Index M_eps(f) + synthetic calibration baselines
  - Discovery-split PCA + k-means + diagonal GMM + sampled silhouette + exact ARI
  - Known-vector OLS & partial cosine regression
  - Batched-vs-unbatched numerical diff summary
  - Pre-registered Stage Ea outcome classifier
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Basic SNR, variance, energy-capture, and batched-vs-unbatched diagnostics
# ---------------------------------------------------------------------------

def coord_snr_summary(
    Z: torch.Tensor,
    total_update_sq_norm: Optional[float] = None,
) -> dict:
    """Compute total variance tr(Sigma_Z), RMS norm, per-dim variance stats, and energy capture."""
    Zf = Z.to(torch.float64)
    n, d = Zf.shape
    assert n >= 2 and d >= 1
    mean = Zf.mean(dim=0, keepdim=True)
    centered = Zf - mean
    per_dim_var = (centered * centered).mean(dim=0)
    total_var = float(per_dim_var.sum().item())
    sq_sum = float((Zf * Zf).sum().item())
    rms_norm = float(math.sqrt(sq_sum / float(n)))
    e_frac = None
    if total_update_sq_norm is not None and total_update_sq_norm > 0.0:
        e_frac = float(sq_sum / float(total_update_sq_norm))
    return {
        "n_tokens": int(n),
        "dim": int(d),
        "total_variance": total_var,
        "rms_norm": rms_norm,
        "sq_norm_sum": sq_sum,
        "min_dim_var": float(per_dim_var.min().item()),
        "max_dim_var": float(per_dim_var.max().item()),
        "update_energy_captured_frac": e_frac,
    }


def compare_batched_vs_unbatched(
    batched: Dict[str, torch.Tensor],
    unbatched: Dict[str, torch.Tensor],
) -> Dict[str, dict]:
    """Compare batched (bs>1, padded) vs unbatched (bs=1) tensors on identical valid tokens."""
    out: Dict[str, dict] = {}
    for k in sorted(batched.keys()):
        b = batched[k].to(torch.float64).reshape(-1)
        u = unbatched[k].to(torch.float64).reshape(-1)
        assert b.shape == u.shape, f"Shape mismatch for {k}: {b.shape} vs {u.shape}"
        diff = (b - u).abs()
        u_norm = float(u.norm().item())
        d_norm = float((b - u).norm().item())
        rel_l2 = d_norm / max(u_norm, 1e-12)
        # Per-row cosine if 2D, else global cosine
        b2 = batched[k].to(torch.float64)
        u2 = unbatched[k].to(torch.float64)
        if b2.ndim == 2 and b2.shape[1] > 1:
            bn = b2.norm(dim=1)
            un = u2.norm(dim=1)
            valid = (bn > 1e-10) & (un > 1e-10)
            if valid.any():
                cos = ((b2[valid] * u2[valid]).sum(dim=1) / (bn[valid] * un[valid])).clamp(-1.0, 1.0)
                min_cos = float(cos.min().item())
                mean_cos = float(cos.mean().item())
            else:
                min_cos = 1.0
                mean_cos = 1.0
        else:
            denom = max(float(b.norm().item()) * max(u_norm, 1e-12), 1e-12)
            c = float(torch.dot(b, u).item() / denom) if (u_norm > 1e-10 and float(b.norm().item()) > 1e-10) else 1.0
            min_cos = c
            mean_cos = c
        out[k] = {
            "n_elems": int(b.numel()),
            "max_abs_diff": float(diff.max().item()) if b.numel() else 0.0,
            "mean_abs_diff": float(diff.mean().item()) if b.numel() else 0.0,
            "rel_l2_diff": float(rel_l2),
            "min_cosine": float(min_cos),
            "mean_cosine": float(mean_cos),
        }
    return out


# ---------------------------------------------------------------------------
# Multiple-comparison corrections (Holm-Bonferroni & Benjamini-Hochberg)
# ---------------------------------------------------------------------------

def phipson_smyth_p(n_exceed: int, n_perm: int) -> float:
    assert n_perm >= 1 and 0 <= n_exceed <= n_perm
    return float(1 + n_exceed) / float(n_perm + 1)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * float(m - rank)
        if val > running_max:
            running_max = val
        adj[idx] = min(1.0, running_max)
    return adj


def bh_fdr(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]), reverse=True)
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank, idx in enumerate(order):
        rank_1 = m - rev_rank
        val = float(p_values[idx]) * float(m) / float(rank_1)
        if val < running_min:
            running_min = val
        adj[idx] = min(1.0, running_min)
    return adj


# ---------------------------------------------------------------------------
# Tier A deterministic feature builders (M_A = 18)
# ---------------------------------------------------------------------------

def _onehot(labels: Sequence[str], vocab: Optional[Sequence[str]] = None) -> Tuple[torch.Tensor, List[str]]:
    if vocab is None:
        vocab_list = sorted(set(labels))
    else:
        vocab_list = list(vocab)
    idx_map = {v: i for i, v in enumerate(vocab_list)}
    G = torch.zeros((len(labels), len(vocab_list)), dtype=torch.float32)
    for r, lab in enumerate(labels):
        j = idx_map.get(lab)
        if j is not None:
            G[r, j] = 1.0
    return G, vocab_list


def _linear_and_3knot_spline(x: torch.Tensor) -> torch.Tensor:
    """Standardized linear + 3 quantile-knot ReLU hinge basis -> [N, 4] float32."""
    xf = x.to(torch.float32)
    mu = xf.mean()
    sd = xf.std(unbiased=False).clamp_min(1e-6)
    z = (xf - mu) / sd
    qs = torch.quantile(z, torch.tensor([0.25, 0.50, 0.75], dtype=torch.float32))
    h0 = torch.relu(z - qs[0])
    h1 = torch.relu(z - qs[1])
    h2 = torch.relu(z - qs[2])
    cols = [z, h0, h1, h2]
    out = torch.stack(cols, dim=1)
    # Standardize columns for well-conditioned ridge
    c_mu = out.mean(dim=0, keepdim=True)
    c_sd = out.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (out - c_mu) / c_sd


def classify_token_surface_features(
    token_pieces: Sequence[str],
    turn_span: Sequence[int],
    dist_from_ans: Sequence[int],
    lexicons: Dict[str, Sequence[str]],
) -> Dict[str, List[str]]:
    """Deterministically compute lexical/structural Tier A token labels from decoded token pieces."""
    first_set = set(lexicons["first_person"])
    second_set = set(lexicons["second_person"])
    neg_set = set(lexicons["negation"])
    ref_set = set(lexicons["refusal"])
    hed_set = set(lexicons["hedging"])
    dis_set = set(lexicons["disclaimer"])
    func_set = set(lexicons["function_words"])
    imp_set = set(lexicons["imperative_starters"])

    n = len(token_pieces)
    coarse = []
    pronoun = []
    negation = []
    ref_hedge = []
    ortho = []
    sent_pos = []
    mood = []

    # Track sentence boundaries within each prompt (reset when dist_from_ans resets or turn_span changes)
    in_first_sent = True
    prev_span = -999
    # Pre-split into sentences for deterministic mood classification
    sent_ids = [0] * n
    cur_sent = 0
    sent_first_word: Dict[int, str] = {}
    sent_has_qmark: Dict[int, bool] = {}

    for i in range(n):
        raw = token_pieces[i]
        sp = int(turn_span[i])
        if sp != prev_span:
            cur_sent += 1
            in_first_sent = True
            prev_span = sp
        sent_ids[i] = cur_sent
        stripped = raw.strip()
        low = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", stripped).lower()
        if cur_sent not in sent_first_word and low:
            sent_first_word[cur_sent] = low
        if "?" in raw:
            sent_has_qmark[cur_sent] = True

        # Sentence position in assistant answer (turn_span == 2)
        if sp != 2:
            sent_pos.append("outside_answer")
        else:
            sent_pos.append("first_sentence" if in_first_sent else "later_sentences")

        if any(ch in raw for ch in (".", "!", "?", "\n")) and stripped:
            cur_sent += 1
            if sp == 2:
                in_first_sent = False

        # Orthographic boundary
        is_word_start = (i == 0) or raw.startswith((" ", "\u0120", "\u2581", "\n", "\t"))
        first_alpha = next((ch for ch in stripped if ch.isalpha()), "")
        is_cap = bool(first_alpha and first_alpha.isupper())
        ortho.append(f"{'start' if is_word_start else 'cont'}_{'cap' if is_cap else 'low'}")

        # Coarse token class
        if raw.startswith("<|") and raw.endswith("|>") or raw in ("<eos>", "<bos>", "<pad>", "<unk>"):
            coarse.append("special_or_template")
        elif "\n" in raw and not stripped:
            coarse.append("newline")
        elif stripped and all(ch.isdigit() or ch in ".,-%$" for ch in stripped) and any(ch.isdigit() for ch in stripped):
            coarse.append("number")
        elif stripped and all(not ch.isalnum() for ch in stripped):
            coarse.append("punctuation")
        elif low in func_set:
            coarse.append("function_word")
        else:
            coarse.append("content_word")

        # Pronoun person
        if low in first_set:
            pronoun.append("first_person")
        elif low in second_set:
            pronoun.append("second_person")
        else:
            pronoun.append("none")

        # Negation marker
        negation.append("neg" if (low in neg_set or stripped.lower() in ("n't", "not")) else "none")

        # Refusal / hedging / disclaimer (priority: refusal > disclaimer > hedging > none)
        if low in ref_set:
            ref_hedge.append("refusal")
        elif low in dis_set:
            ref_hedge.append("disclaimer")
        elif low in hed_set:
            ref_hedge.append("hedging")
        else:
            ref_hedge.append("none")

    for i in range(n):
        sid = sent_ids[i]
        if sent_has_qmark.get(sid, False):
            mood.append("interrogative")
        elif sent_first_word.get(sid, "") in imp_set:
            mood.append("imperative")
        else:
            mood.append("descriptive")

    return {
        "coarse_token_class": coarse,
        "pronoun_person": pronoun,
        "negation_marker": negation,
        "refusal_hedging_disclaimer": ref_hedge,
        "sentence_mood": mood,
        "sentence_position_in_answer": sent_pos,
        "orthographic_boundary": ortho,
    }


# ---------------------------------------------------------------------------
# Prompt-equal weighted 5-fold prompt-disjoint EVR Ridge CV (G -> Z)
# ---------------------------------------------------------------------------

def prompt_equal_weights(prompt_idx: torch.Tensor) -> torch.Tensor:
    """Weight each token by 1 / T_prompt so every prompt contributes equally to SSE."""
    p_ids = prompt_idx.to(torch.long)
    uniq, inv, counts = torch.unique(p_ids, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv].to(torch.float32)
    return w * (float(len(p_ids)) / float(w.sum().item()))


def _weighted_ridge_solve(G: torch.Tensor, Z: torch.Tensor, w: torch.Tensor, lam: float) -> torch.Tensor:
    """Solve (G^T diag(w) G + lam I) B = G^T diag(w) Z in float64 for numerical accuracy."""
    Gf = G.to(torch.float64)
    Zf = Z.to(torch.float64)
    wf = w.to(torch.float64)[:, None]
    GtW = Gf.T * wf.T
    A = GtW @ Gf + float(lam) * torch.eye(Gf.shape[1], dtype=torch.float64)
    rhs = GtW @ Zf
    return torch.linalg.solve(A, rhs)


def evr_ridge_5fold_cv(
    G: torch.Tensor,
    Z: torch.Tensor,
    prompt_idx: torch.Tensor,
    fold_of_prompt: torch.Tensor,
    cluster_of_prompt: torch.Tensor,
    lambdas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    standardize_z: bool = False,
) -> dict:
    """Prompt-equal weighted 5-fold prompt-disjoint EVR Ridge CV (G -> Z) with inner 4-fold lambda selection.

    When `standardize_z=True` (Addition 4 variance-matched sensitivity), each dimension of Z is
    standardized to zero mean and unit variance using ONLY the outer training fold's weighted mean/std.
    Returns overall R^2_CV, per-prompt R^2 scores, per-cluster R^2 scores, and chosen lambdas.
    """
    n_tok, p_dim = G.shape
    assert Z.shape[0] == n_tok
    d_dim = Z.shape[1]
    w_all = prompt_equal_weights(prompt_idx)
    p_idx_long = prompt_idx.to(torch.long)
    n_prompts = int(fold_of_prompt.shape[0])
    folds_tok = fold_of_prompt[p_idx_long]

    sse_num = 0.0
    sst_den = 0.0
    per_prompt_sse = torch.zeros(n_prompts, dtype=torch.float64)
    per_prompt_sst = torch.zeros(n_prompts, dtype=torch.float64)
    chosen_lambdas: List[float] = []

    for f in range(5):
        te_mask = folds_tok == f
        tr_mask = ~te_mask
        if not te_mask.any() or not tr_mask.any():
            continue

        # Training-fold weighted mean (and optional per-dim std for variance-matched sensitivity)
        w_tr = w_all[tr_mask].to(torch.float64)
        w_tr_norm = w_tr / w_tr.sum()
        Z_tr_raw = Z[tr_mask].to(torch.float64)
        Z_te_raw = Z[te_mask].to(torch.float64)
        mu_tr = (w_tr_norm[:, None] * Z_tr_raw).sum(dim=0, keepdim=True)
        Z_tr = Z_tr_raw - mu_tr
        Z_te = Z_te_raw - mu_tr
        if standardize_z:
            var_tr = (w_tr_norm[:, None] * (Z_tr * Z_tr)).sum(dim=0, keepdim=True).clamp_min(1e-12)
            sd_tr = torch.sqrt(var_tr)
            Z_tr = Z_tr / sd_tr
            Z_te = Z_te / sd_tr

        # Inner 4-fold CV over remaining folds to pick lambda
        inner_folds = [ff for ff in range(5) if ff != f]
        best_lam = float(lambdas[0])
        best_in_sse = float("inf")
        G_tr = G[tr_mask]
        f_tr = folds_tok[tr_mask]
        w_tr_f32 = w_all[tr_mask]
        for lam in lambdas:
            in_sse = 0.0
            for inf in inner_folds:
                ite = f_tr == inf
                itr = ~ite
                if not ite.any() or not itr.any():
                    continue
                B_in = _weighted_ridge_solve(G_tr[itr], Z_tr[itr], w_tr_f32[itr], float(lam))
                pred_in = G_tr[ite].to(torch.float64) @ B_in
                res_in = Z_tr[ite] - pred_in
                in_sse += float((w_tr_f32[ite].to(torch.float64)[:, None] * (res_in * res_in)).sum().item())
            if in_sse < best_in_sse:
                best_in_sse = in_sse
                best_lam = float(lam)
        chosen_lambdas.append(best_lam)

        # Fit on outer train fold & evaluate on outer test fold
        B_out = _weighted_ridge_solve(G_tr, Z_tr, w_tr_f32, best_lam)
        pred_te = G[te_mask].to(torch.float64) @ B_out
        res_te = Z_te - pred_te
        w_te = w_all[te_mask].to(torch.float64)
        row_sse = w_te * (res_te * res_te).sum(dim=1)
        row_sst = w_te * (Z_te * Z_te).sum(dim=1)
        sse_num += float(row_sse.sum().item())
        sst_den += float(row_sst.sum().item())

        p_te = p_idx_long[te_mask]
        per_prompt_sse.index_add_(0, p_te, row_sse)
        per_prompt_sst.index_add_(0, p_te, row_sst)

    r2_overall = 1.0 - (sse_num / max(sst_den, 1e-12))

    # Per-cluster EVR score (keeps paired short/long prompts atomic!)
    n_clusters = int(cluster_of_prompt.max().item()) + 1
    c_sse = torch.zeros(n_clusters, dtype=torch.float64)
    c_sst = torch.zeros(n_clusters, dtype=torch.float64)
    c_sse.index_add_(0, cluster_of_prompt.to(torch.long), per_prompt_sse)
    c_sst.index_add_(0, cluster_of_prompt.to(torch.long), per_prompt_sst)
    valid_c = c_sst > 1e-12
    # Cluster contribution to R^2_overall: (c_sst - c_sse) / (sst_den / n_valid_clusters)
    # Using normalized cluster R^2_c = 1 - c_sse / c_sst gives scale-free per-cluster score;
    # mean of (c_sst - c_sse) / mean(c_sst) equals r2_overall identically!
    cluster_r2_contrib = torch.zeros(n_clusters, dtype=torch.float64)
    mean_c_sst = float(c_sst[valid_c].mean().item()) if valid_c.any() else 1.0
    cluster_r2_contrib[valid_c] = (c_sst[valid_c] - c_sse[valid_c]) / max(mean_c_sst, 1e-12)

    return {
        "r2_cv": float(r2_overall),
        "sse": float(sse_num),
        "sst": float(sst_den),
        "chosen_lambdas": chosen_lambdas,
        "median_lambda": float(np.median(chosen_lambdas)) if chosen_lambdas else float(lambdas[0]),
        "cluster_scores": cluster_r2_contrib[valid_c].to(torch.float32),
        "n_clusters": int(valid_c.sum().item()),
        "standardize_z": bool(standardize_z),
    }


def evr_top200_5fold_cv(
    tok_ids: torch.Tensor,
    Z: torch.Tensor,
    prompt_idx: torch.Tensor,
    fold_of_prompt: torch.Tensor,
    cluster_of_prompt: torch.Tensor,
    n_bins: int = 201,
    lambdas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    standardize_z: bool = False,
) -> dict:
    """Exact diagonal-ridge 5-fold EVR CV for one-hot `token_identity_top200` (O(N*d) exact)."""
    n_tok = int(tok_ids.shape[0])
    d_dim = int(Z.shape[1])
    ids = tok_ids.to(torch.long)
    w_all = prompt_equal_weights(prompt_idx)
    p_idx_long = prompt_idx.to(torch.long)
    n_prompts = int(fold_of_prompt.shape[0])
    folds_tok = fold_of_prompt[p_idx_long]

    sse_num = 0.0
    sst_den = 0.0
    per_prompt_sse = torch.zeros(n_prompts, dtype=torch.float64)
    per_prompt_sst = torch.zeros(n_prompts, dtype=torch.float64)
    chosen_lambdas: List[float] = []

    def _diag_fit_eval(id_tr, Z_tr_f, w_tr_f, id_te, Z_te_f, w_te_f, lam_v):
        w_cnt = torch.zeros(n_bins, dtype=torch.float64)
        w_cnt.index_add_(0, id_tr, w_tr_f)
        w_sum = torch.zeros((n_bins, d_dim), dtype=torch.float64)
        w_sum.index_add_(0, id_tr, Z_tr_f * w_tr_f[:, None])
        B = w_sum / (w_cnt[:, None] + float(lam_v))
        res = Z_te_f - B[id_te]
        return w_te_f * (res * res).sum(dim=1)

    for f in range(5):
        te_mask = folds_tok == f
        tr_mask = ~te_mask
        if not te_mask.any() or not tr_mask.any():
            continue
        w_tr = w_all[tr_mask].to(torch.float64)
        w_tr_norm = w_tr / w_tr.sum()
        Z_tr_raw = Z[tr_mask].to(torch.float64)
        Z_te_raw = Z[te_mask].to(torch.float64)
        mu_tr = (w_tr_norm[:, None] * Z_tr_raw).sum(dim=0, keepdim=True)
        Z_tr = Z_tr_raw - mu_tr
        Z_te = Z_te_raw - mu_tr
        if standardize_z:
            sd_tr = torch.sqrt((w_tr_norm[:, None] * (Z_tr * Z_tr)).sum(dim=0, keepdim=True).clamp_min(1e-12))
            Z_tr = Z_tr / sd_tr
            Z_te = Z_te / sd_tr

        inner_folds = [ff for ff in range(5) if ff != f]
        best_lam = float(lambdas[0])
        best_in_sse = float("inf")
        ids_tr = ids[tr_mask]
        f_tr = folds_tok[tr_mask]
        for lam in lambdas:
            in_sse = 0.0
            for inf in inner_folds:
                ite = f_tr == inf
                itr = ~ite
                if not ite.any() or not itr.any():
                    continue
                r_sse = _diag_fit_eval(ids_tr[itr], Z_tr[itr], w_tr[itr], ids_tr[ite], Z_tr[ite], w_tr[ite], lam)
                in_sse += float(r_sse.sum().item())
            if in_sse < best_in_sse:
                best_in_sse = in_sse
                best_lam = float(lam)
        chosen_lambdas.append(best_lam)

        w_te = w_all[te_mask].to(torch.float64)
        row_sse = _diag_fit_eval(ids_tr, Z_tr, w_tr, ids[te_mask], Z_te, w_te, best_lam)
        row_sst = w_te * (Z_te * Z_te).sum(dim=1)
        sse_num += float(row_sse.sum().item())
        sst_den += float(row_sst.sum().item())
        p_te = p_idx_long[te_mask]
        per_prompt_sse.index_add_(0, p_te, row_sse)
        per_prompt_sst.index_add_(0, p_te, row_sst)

    r2_overall = 1.0 - (sse_num / max(sst_den, 1e-12))
    n_clusters = int(cluster_of_prompt.max().item()) + 1
    c_sse = torch.zeros(n_clusters, dtype=torch.float64)
    c_sst = torch.zeros(n_clusters, dtype=torch.float64)
    c_sse.index_add_(0, cluster_of_prompt.to(torch.long), per_prompt_sse)
    c_sst.index_add_(0, cluster_of_prompt.to(torch.long), per_prompt_sst)
    valid_c = c_sst > 1e-12
    cluster_r2_contrib = torch.zeros(n_clusters, dtype=torch.float64)
    mean_c_sst = float(c_sst[valid_c].mean().item()) if valid_c.any() else 1.0
    cluster_r2_contrib[valid_c] = (c_sst[valid_c] - c_sse[valid_c]) / max(mean_c_sst, 1e-12)

    return {
        "r2_cv": float(r2_overall),
        "sse": float(sse_num),
        "sst": float(sst_den),
        "chosen_lambdas": chosen_lambdas,
        "median_lambda": float(np.median(chosen_lambdas)) if chosen_lambdas else float(lambdas[0]),
        "cluster_scores": cluster_r2_contrib[valid_c].to(torch.float32),
        "n_clusters": int(valid_c.sum().item()),
        "standardize_z": bool(standardize_z),
    }


# ---------------------------------------------------------------------------
# Exact Permutation Tests (B = 20,000)
# ---------------------------------------------------------------------------

def perm_test1_type_p(
    G_prompt: torch.Tensor,
    Z_prompt: torch.Tensor,
    fold_of_prompt: torch.Tensor,
    cluster_of_prompt: torch.Tensor,
    lam: float,
    obs_r2: float,
    sst_within: float = 0.0,
    prompt_weight: float = 1.0,
    n_perm: int = 20000,
    seed: int = 20261211,
) -> dict:
    """Exact cluster-atomic prompt-label permutation null for Type-P variables.

    Algebraically matches token-level prompt-equal weighted 5-fold ridge CV (`evr_ridge_5fold_cv`)
    at fixed `lam` where each prompt has total weight `prompt_weight = N_tok / n_prompts`:
        lam_eff    = lam / prompt_weight
        sst_tok(b) = sst_within + prompt_weight * ||C_cv Z_b||_F^2
        sse_tok(b) = sst_within + prompt_weight * ||R_cv Z_b||_F^2
        r2_tok(b)  = prompt_weight * (||C_cv Z_b||_F^2 - ||R_cv Z_b||_F^2) / sst_tok(b)
    where `C_cv` applies exact per-fold train-mean centering and `R_cv = C_cv - H_cv`.
    Clusters (singletons and paired short/long prompts) are permuted together across all
    prompt positions (with random within-pair order flip) so paired prompts never stay
    trapped on their own domain/length columns.
    """
    n_p, p_dim = G_prompt.shape
    Zp = Z_prompt.to(torch.float32)
    Gp = G_prompt.to(torch.float32)
    pw = max(float(prompt_weight), 1e-12)
    lam_eff = float(lam) / pw

    # Precompute exact per-fold centering operator C_cv and residual operator R_cv = C_cv - H_cv
    C_cv = torch.zeros((n_p, n_p), dtype=torch.float32)
    H_cv = torch.zeros((n_p, n_p), dtype=torch.float32)
    eye = torch.eye(p_dim, dtype=torch.float32)
    for f in range(5):
        tr = fold_of_prompt != f
        te = ~tr
        if not te.any() or not tr.any():
            continue
        te_idx = torch.where(te)[0]
        tr_idx = torch.where(tr)[0]
        n_tr = float(tr_idx.numel())
        # Centering on test fold: Z_te - mean(Z_tr)
        C_cv[te_idx, te_idx] = 1.0
        C_cv[te_idx[:, None], tr_idx[None, :]] = -1.0 / n_tr
        # Centering on train fold: (I - 11^T / n_tr) Z_tr
        C_tr = torch.eye(int(tr_idx.numel()), dtype=torch.float32) - (1.0 / n_tr)
        W = torch.linalg.solve(Gp[tr].T @ Gp[tr] + lam_eff * eye, Gp[tr].T)
        H_cv[te_idx[:, None], tr_idx[None, :]] = (Gp[te] @ W) @ C_tr
    R_cv = C_cv - H_cv

    # Identity-permutation R^2 check (matches evr_ridge_5fold_cv at fixed lam identically)
    sst_b0 = pw * float(((C_cv @ Zp) ** 2).sum().item())
    sse_b0 = pw * float(((R_cv @ Zp) ** 2).sum().item())
    if float(sst_within) + sst_b0 <= 1e-12:
        return {"p_raw": 1.0, "n_exceed": n_perm, "n_perm": n_perm, "null_mean": 0.0, "null_p95": 0.0, "r2_identity": 0.0}
    r2_identity = (sst_b0 - sse_b0) / (float(sst_within) + sst_b0)

    # Group prompts by atomic cluster (singletons and length-controlled pairs)
    clusters_by_id: Dict[int, List[int]] = {}
    for pi in range(n_p):
        cid = int(cluster_of_prompt[pi].item())
        clusters_by_id.setdefault(cid, []).append(pi)
    cluster_list: List[List[int]] = [clusters_by_id[cid] for cid in sorted(clusters_by_id.keys())]
    n_clusters = len(cluster_list)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    null_r2s = torch.empty(n_perm, dtype=torch.float32)
    sst_w = float(sst_within)
    chunk = 1000
    for s in range(0, n_perm, chunk):
        c_sz = min(chunk, n_perm - s)
        perm_idx = torch.empty((c_sz, n_p), dtype=torch.long)
        for b in range(c_sz):
            order = torch.randperm(n_clusters, generator=gen).tolist()
            flips = torch.randint(0, 2, (n_clusters,), generator=gen).tolist()
            flat: List[int] = []
            for ci, fl in zip(order, flips):
                members = cluster_list[ci]
                if len(members) == 2 and fl == 1:
                    flat.append(members[1])
                    flat.append(members[0])
                else:
                    flat.extend(members)
            perm_idx[b] = torch.tensor(flat, dtype=torch.long)
        Zb = Zp[perm_idx]  # [c_sz, n_p, d]
        cent_b = torch.einsum("ij,cjd->cid", C_cv, Zb)
        resid_b = torch.einsum("ij,cjd->cid", R_cv, Zb)
        sst_b = pw * (cent_b * cent_b).sum(dim=(1, 2))
        sse_b = pw * (resid_b * resid_b).sum(dim=(1, 2))
        null_r2s[s : s + c_sz] = (sst_b - sse_b) / (sst_w + sst_b).clamp_min(1e-12)

    n_exceed = int((null_r2s >= float(obs_r2) - 1e-12).sum().item())
    return {
        "p_raw": phipson_smyth_p(n_exceed, n_perm),
        "n_exceed": n_exceed,
        "n_perm": int(n_perm),
        "null_mean": float(null_r2s.mean().item()),
        "null_p95": float(torch.quantile(null_r2s, 0.95).item()),
        "r2_identity": float(r2_identity),
    }


def perm_test1_type_ts_fft(
    G_tok: torch.Tensor,
    Z_tok: torch.Tensor,
    prompt_idx: torch.Tensor,
    fold_of_prompt: torch.Tensor,
    lam: float,
    obs_r2: float,
    n_blk: int = 200,
    n_shift: int = 100,
    seed: int = 20261211,
) -> dict:
    """Exact block-shuffle + within-fold circular-shift permutation null (FFT-exact) for Type-T/S variables.

    Works on arbitrary variable-length prompts without truncation or duplication:
      - Weighted by sqrt(w_i) so weighted inner products equal unweighted dot products on scaled rows.
      - Inside each fold f, preserves every prompt's internal token sequence intact while shuffling
        prompt order (n_blk times) and applying n_shift independent within-fold circular shifts ->
        n_blk * n_shift exact permutations.
    """
    n_perm = int(n_blk * n_shift)
    p_idx_long = prompt_idx.to(torch.long)
    w_all = prompt_equal_weights(p_idx_long)
    sw = torch.sqrt(w_all)[:, None]

    # Center Z globally and apply sqrt(w)
    Zf = Z_tok.to(torch.float32)
    w_norm = w_all / w_all.sum()
    Zf = (Zf - (w_norm[:, None] * Zf).sum(dim=0, keepdim=True)) * sw
    Gf = G_tok.to(torch.float32) * sw

    sst = float((Zf * Zf).sum().item())
    if sst <= 1e-12:
        return {"p_raw": 1.0, "n_exceed": n_perm, "n_perm": n_perm, "null_mean": 0.0, "null_p95": 0.0}

    p_dim = Gf.shape[1]
    d_dim = Zf.shape[1]
    eye = torch.eye(p_dim, dtype=torch.float32)
    folds_tok = fold_of_prompt[p_idx_long]

    # Precompute fold-level operators M_f, C_f, and conj(rFFT(G_f))
    M_f, C_f, G_ffts, fold_lens, fold_prompt_slices = [], [], [], [], []
    for f in range(5):
        te = folds_tok == f
        tr = ~te
        M_f.append(torch.linalg.solve(Gf[tr].T @ Gf[tr] + float(lam) * eye, eye))
        C_f.append(Gf[te].T @ Gf[te])
        G_fold = Gf[te]
        fold_lens.append(int(G_fold.shape[0]))
        G_ffts.append(torch.conj(torch.fft.rfft(G_fold, dim=0)))
        # Collect per-prompt token tensors in this fold for prompt-block shuffling
        p_in_f = torch.where(fold_of_prompt == f)[0].tolist()
        blocks = [Zf[p_idx_long == pi] for pi in p_in_f]
        fold_prompt_slices.append(blocks)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    null_r2s = torch.empty(n_perm, dtype=torch.float32)

    for b_idx in range(n_blk):
        U_te = torch.empty((5, n_shift, p_dim, d_dim), dtype=torch.float32)
        for f in range(5):
            blocks = fold_prompt_slices[f]
            order = torch.randperm(len(blocks), generator=gen).tolist()
            Z_fold = torch.cat([blocks[k] for k in order], dim=0)  # exact length fold_lens[f]!
            nf = fold_lens[f]
            Z_fft = torch.fft.rfft(Z_fold, dim=0)  # [nf//2+1, d]
            prod = G_ffts[f][:, :, None] * Z_fft[:, None, :]
            xc = torch.fft.irfft(prod, n=nf, dim=0)  # [nf, p, d]; xc[s] = sum_t G[t] Z[(t+s)%nf]
            shifts = torch.randint(0, nf, (n_shift,), generator=gen)
            U_te[f] = xc[shifts]

        U_all = U_te.sum(dim=0)  # [n_shift, p, d]
        sse_delta = torch.zeros(n_shift, dtype=torch.float32)
        for f in range(5):
            U_tr = U_all - U_te[f]
            Bhat = torch.einsum("pq,sqd->spd", M_f[f], U_tr)
            t1 = (Bhat * U_te[f]).sum(dim=(1, 2))
            CB = torch.einsum("pq,sqd->spd", C_f[f], Bhat)
            t2 = (Bhat * CB).sum(dim=(1, 2))
            sse_delta += (-2.0 * t1 + t2)
        # SSE = sst + sse_delta => R^2 = 1 - (sst + sse_delta)/sst = -sse_delta / sst
        null_r2s[b_idx * n_shift : (b_idx + 1) * n_shift] = -sse_delta / sst

    n_exceed = int((null_r2s >= float(obs_r2) - 1e-12).sum().item())
    return {
        "p_raw": phipson_smyth_p(n_exceed, n_perm),
        "n_exceed": n_exceed,
        "n_perm": n_perm,
        "null_mean": float(null_r2s.mean().item()),
        "null_p95": float(torch.quantile(null_r2s, 0.95).item()),
    }


def perm_test1_top200(
    tok_ids: torch.Tensor,
    Z_tok: torch.Tensor,
    prompt_idx: torch.Tensor,
    fold_of_prompt: torch.Tensor,
    lam: float,
    obs_r2: float,
    n_bins: int = 201,
    n_perm: int = 20000,
    seed: int = 20261211,
    heartbeat_cb: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Exact diagonal-ridge permutation null (prompt-block shuffle + within-fold circular shift) for top200."""
    p_idx_long = prompt_idx.to(torch.long)
    w_all = prompt_equal_weights(p_idx_long)
    w_norm = w_all / w_all.sum()
    Zf = Z_tok.to(torch.float32)
    Zf = Zf - (w_norm[:, None] * Zf).sum(dim=0, keepdim=True)
    sst = float((w_all[:, None] * (Zf * Zf)).sum().item())
    if sst <= 1e-12:
        return {"p_raw": 1.0, "n_exceed": n_perm, "n_perm": n_perm, "null_mean": 0.0, "null_p95": 0.0}

    d_dim = Zf.shape[1]
    ids = tok_ids.to(torch.long)
    folds_tok = fold_of_prompt[p_idx_long]

    fold_ids, fold_w, cnt_te, fold_prompt_blocks = [], [], [], []
    for f in range(5):
        te = folds_tok == f
        fi = ids[te]
        fw = w_all[te]
        fold_ids.append(fi)
        fold_w.append(fw)
        c = torch.zeros(n_bins, dtype=torch.float32)
        c.index_add_(0, fi, fw)
        cnt_te.append(c[:, None])
        p_in_f = torch.where(fold_of_prompt == f)[0].tolist()
        fold_prompt_blocks.append([Zf[p_idx_long == pi] for pi in p_in_f])

    cnt_all = sum(cnt_te)
    inv_tr = [1.0 / (cnt_all - cnt_te[f] + float(lam)) for f in range(5)]

    gen = torch.Generator(device="cpu").manual_seed(seed)
    null_r2s = torch.empty(n_perm, dtype=torch.float32)

    for b in range(n_perm):
        U_te_list = []
        for f in range(5):
            blocks = fold_prompt_blocks[f]
            order = torch.randperm(len(blocks), generator=gen).tolist()
            Z_f = torch.cat([blocks[k] for k in order], dim=0)
            sh = int(torch.randint(0, Z_f.shape[0], (1,), generator=gen).item())
            Z_f = torch.roll(Z_f, shifts=sh, dims=0)
            u = torch.zeros((n_bins, d_dim), dtype=torch.float32)
            u.index_add_(0, fold_ids[f], Z_f * fold_w[f][:, None])
            U_te_list.append(u)
        U_all = sum(U_te_list)
        sse_delta = 0.0
        for f in range(5):
            Bhat = (U_all - U_te_list[f]) * inv_tr[f]
            sse_delta += float((-2.0 * (Bhat * U_te_list[f]).sum() + (Bhat * Bhat * cnt_te[f]).sum()).item())
        null_r2s[b] = -sse_delta / sst
        if heartbeat_cb is not None and (b + 1) % 2000 == 0:
            heartbeat_cb(b + 1, n_perm)

    n_exceed = int((null_r2s >= float(obs_r2) - 1e-12).sum().item())
    return {
        "p_raw": phipson_smyth_p(n_exceed, n_perm),
        "n_exceed": n_exceed,
        "n_perm": int(n_perm),
        "null_mean": float(null_r2s.mean().item()),
        "null_p95": float(torch.quantile(null_r2s, 0.95).item()),
    }


def perm_test2_paired_signflip(
    s_shared_cluster: torch.Tensor,
    s_ctrl_cluster: torch.Tensor,
    n_perm: int = 20000,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Exact paired prompt-cluster sign-flip permutation test (shared - ctrl > 0) + bootstrap 95% CI."""
    d = (s_shared_cluster.to(torch.float64) - s_ctrl_cluster.to(torch.float64)).reshape(-1)
    n_c = int(d.shape[0])
    assert n_c >= 2
    obs_diff = float(d.mean().item())
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Chunked sign-flip permutations
    n_exceed = 0
    chunk = 4000
    for s in range(0, n_perm, chunk):
        c_sz = min(chunk, n_perm - s)
        signs = torch.where(torch.rand((c_sz, n_c), generator=gen) < 0.5, -1.0, 1.0).to(torch.float64)
        means = (signs @ d) / float(n_c)
        n_exceed += int((means >= obs_diff - 1e-12).sum().item())

    # Cluster bootstrap 95% CI
    b_idx = torch.randint(0, n_c, (n_boot, n_c), generator=gen)
    b_means = d[b_idx].mean(dim=1)
    ci_lo = float(torch.quantile(b_means, 0.025).item())
    ci_hi = float(torch.quantile(b_means, 0.975).item())

    return {
        "diff_mean": obs_diff,
        "ci95": [ci_lo, ci_hi],
        "p_raw": phipson_smyth_p(n_exceed, n_perm),
        "n_exceed": int(n_exceed),
        "n_perm": int(n_perm),
        "n_clusters": n_c,
    }


# ---------------------------------------------------------------------------
# Engels et al. (2405.14860v3) Irreducibility Tests (App. B.2)
# ---------------------------------------------------------------------------

def separability_index_2d(X2: torch.Tensor, n_angles: int = 1000, n_bins: int = 40) -> dict:
    """Engels et al. App. B.2.1 Separability Index S(f) = min_theta I(a_theta; b_theta) (in bits)."""
    X = X2.to(torch.float32)
    assert X.ndim == 2 and X.shape[1] == 2 and X.shape[0] >= 10
    X = X - X.mean(dim=0, keepdim=True)
    rms = torch.sqrt((X * X).sum(dim=1).mean().clamp_min(1e-12))
    X = X / rms * math.sqrt(2.0)

    thetas = torch.linspace(0.0, math.pi / 2.0, n_angles + 1)[:-1]
    cos_t = torch.cos(thetas)
    sin_t = torch.sin(thetas)
    x0 = X[:, 0]
    x1 = X[:, 1]
    n = float(X.shape[0])
    scale = n_bins / 6.0

    min_mi = float("inf")
    best_theta = 0.0
    max_mi = -1.0
    chunk = 50
    for s in range(0, n_angles, chunk):
        c = cos_t[s : s + chunk, None]
        sn = sin_t[s : s + chunk, None]
        a = (c * x0[None, :] - sn * x1[None, :]).clamp(-3.0, 3.0)
        b = (sn * x0[None, :] + c * x1[None, :]).clamp(-3.0, 3.0)
        ia = ((a + 3.0) * scale).to(torch.int64).clamp(0, n_bins - 1)
        ib = ((b + 3.0) * scale).to(torch.int64).clamp(0, n_bins - 1)
        flat = ia * n_bins + ib
        for j in range(flat.shape[0]):
            counts = torch.bincount(flat[j], minlength=n_bins * n_bins).reshape(n_bins, n_bins).to(torch.float32)
            pab = counts / n
            pa = pab.sum(dim=1, keepdim=True)
            pb = pab.sum(dim=0, keepdim=True)
            mask = pab > 0
            mi = float((pab[mask] * torch.log2(pab[mask] / (pa * pb)[mask])).sum().item())
            if mi < min_mi:
                min_mi = mi
                best_theta = float(thetas[s + j].item())
            if mi > max_mi:
                max_mi = mi
    return {"S_bits": min_mi, "max_MI_bits": max_mi, "best_theta_rad": best_theta}


def mixture_index_2d(
    X2: torch.Tensor,
    eps: float = 0.1,
    n_steps: int = 10000,
    lr: float = 0.1,
    n_restarts: int = 4,
    subsample_max: int = 8192,
) -> dict:
    """Engels et al. App. B.2.2 epsilon-Mixture Index M_eps(f) via grid warm-start + unit-norm annealed GD.

    1. Evaluates a deterministic 36-angle x 21-offset (c in [-2, 2]) vectorized grid at exact T=0 to locate
       promising directions and offsets regardless of where rays/clusters sit relative to the mean.
    2. Polishes the top `n_restarts` distinct-angle warm-starts via Engels's temperature-annealed sigmoid GD
       (T: 1 -> 1e-3), projecting ||v|| = 1 after every step so scale invariance cannot stall c.
    3. Evaluates exact T=0 band fraction on ALL N points for both grid warm-starts and GD-polished solutions,
       returning the true maximum.
    """
    X = X2.to(torch.float32)
    assert X.ndim == 2 and X.shape[1] == 2 and X.shape[0] >= 10
    X = X - X.mean(dim=0, keepdim=True)
    rms = torch.sqrt((X * X).sum(dim=1).mean().clamp_min(1e-12))
    X = X / rms * math.sqrt(2.0)

    if X.shape[0] > subsample_max:
        idx = torch.linspace(0, X.shape[0] - 1, subsample_max).long()
        X_opt = X[idx]
    else:
        X_opt = X
    XT = X_opt.T.contiguous()  # [2, M]

    # 1. Deterministic vectorized grid warm-start (36 angles x 21 offsets = 756 candidates)
    n_ang_g = 36
    g_angles = torch.linspace(0.0, math.pi, n_ang_g + 1)[:-1]
    v_grid = torch.stack([torch.cos(g_angles), torch.sin(g_angles)], dim=1)  # [36, 2]
    c_grid = torch.linspace(-2.0, 2.0, 21)  # [21]
    with torch.no_grad():
        base_proj = v_grid @ XT  # [36, M]
        # Evaluate each angle's best offset cleanly (low memory)
        best_c_per_ang = torch.zeros(n_ang_g, dtype=torch.float32)
        best_f_per_ang = torch.zeros(n_ang_g, dtype=torch.float32)
        for ai in range(n_ang_g):
            p_ac = base_proj[ai : ai + 1, :] + c_grid[:, None]  # [21, M]
            d_ac = torch.sqrt((p_ac * p_ac).mean(dim=1, keepdim=True).clamp_min(1e-12))
            f_ac = (p_ac.abs() < eps * d_ac).to(torch.float32).mean(dim=1)
            bi = int(f_ac.argmax().item())
            best_f_per_ang[ai] = f_ac[bi]
            best_c_per_ang[ai] = c_grid[bi]
        top_k = min(int(n_restarts), n_ang_g)
        top_ang_idx = torch.topk(best_f_per_ang, k=top_k).indices
        v_init = v_grid[top_ang_idx].clone()
        c_init = best_c_per_ang[top_ang_idx].unsqueeze(1).clone()

    # 2. Annealed-temperature sigmoid GD polishing with unit-norm v projection
    v = v_init.clone().detach().requires_grad_(True)
    c = c_init.clone().detach().requires_grad_(True)
    for step in range(n_steps):
        T = max(1.0 - step / float(max(n_steps, 1)), 1e-3)
        proj = v @ XT + c
        denom = torch.sqrt((proj * proj).mean(dim=1, keepdim=True).clamp_min(1e-12))
        z = (eps - proj.abs() / denom) / T
        loss = -torch.sigmoid(z).mean(dim=1).sum()
        loss.backward()
        with torch.no_grad():
            v -= lr * v.grad
            v.div_(v.norm(dim=1, keepdim=True).clamp_min(1e-12))
            c -= lr * c.grad
            v.grad.zero_()
            c.grad.zero_()

    # 3. Exact T=0 evaluation on FULL point cloud X over both grid warm-starts and GD-polished candidates
    with torch.no_grad():
        v_all = torch.cat([v_init, v.detach()], dim=0)
        c_all = torch.cat([c_init, c.detach()], dim=0)
        proj_full = v_all @ X.T + c_all
        denom_full = torch.sqrt((proj_full * proj_full).mean(dim=1, keepdim=True).clamp_min(1e-12))
        fracs = (proj_full.abs() < eps * denom_full).to(torch.float32).mean(dim=1)
        best_idx = int(fracs.argmax().item())
        return {
            "M_eps": float(fracs[best_idx].item()),
            "eps": float(eps),
            "best_v": [float(x) for x in v_all[best_idx].tolist()],
            "best_c": float(c_all[best_idx, 0].item()),
        }


def engels_calibration_baselines(
    n_pts: int = 4096,
    n_angles: int = 1000,
    n_steps: int = 2000,
    seed: int = 20261211,
) -> Dict[str, dict]:
    """Synthetic reference clouds for interpreting S(f) and M_eps(f): Gaussian, Circle, 2-Ray Mixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gauss = torch.randn((n_pts, 2), generator=gen)
    theta = torch.rand(n_pts, generator=gen) * (2.0 * math.pi)
    circle = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1) + 0.05 * torch.randn((n_pts, 2), generator=gen)
    half = n_pts // 2
    ray1 = torch.stack([torch.rand(half, generator=gen) * 2.0, torch.zeros(half)], dim=1)
    ray2 = torch.stack([torch.zeros(n_pts - half), torch.rand(n_pts - half, generator=gen) * 2.0], dim=1)
    mixture = torch.cat([ray1, ray2], dim=0) + 0.01 * torch.randn((n_pts, 2), generator=gen)

    out = {}
    for name, cloud in (("gaussian_separable", gauss), ("circle_irreducible", circle), ("two_ray_mixture", mixture)):
        s_res = separability_index_2d(cloud, n_angles=n_angles, n_bins=40)
        m_res = mixture_index_2d(cloud, eps=0.1, n_steps=n_steps, lr=0.1, n_restarts=4, subsample_max=n_pts)
        out[name] = {**s_res, **m_res}
    return out


# ---------------------------------------------------------------------------
# Discovery-split clustering (PCA + k-means + sampled silhouette + exact ARI)
# ---------------------------------------------------------------------------

def adjusted_rand_index(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index in pure Python/NumPy."""
    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    n = len(a)
    if n < 2:
        return 0.0
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    na = int(a_inv.max()) + 1
    nb = int(b_inv.max()) + 1
    cont = np.zeros((na, nb), dtype=np.int64)
    np.add.at(cont, (a_inv, b_inv), 1)
    comb2 = lambda x: x * (x - 1) // 2
    sum_comb_c = int(comb2(cont).sum())
    sum_comb_a = int(comb2(cont.sum(axis=1)).sum())
    sum_comb_b = int(comb2(cont.sum(axis=0)).sum())
    total_comb = int(comb2(n))
    if total_comb == 0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / float(total_comb)
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((sum_comb_c - expected) / denom)


def discovery_kmeans_summary(
    Z_disc: torch.Tensor,
    tier_a_int_labels: Dict[str, Sequence[int]],
    k_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    n_restarts: int = 3,
    n_iters: int = 30,
    seed: int = 20261211,
) -> dict:
    """PCA (top-4) + k-means + sampled silhouette (<=2048 pts) + ARI against Tier A labels."""
    Zf = Z_disc.to(torch.float32)
    Zc = Zf - Zf.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
    k_pc = min(4, Vh.shape[0])
    X = Zc @ Vh[:k_pc].T
    n = X.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    sub_n = min(n, 2048)
    sub_idx = torch.linspace(0, n - 1, sub_n).long()
    D_sub = torch.cdist(X[sub_idx], X[sub_idx])

    results = {}
    for k in k_values:
        if k >= n:
            continue
        best_inertia = float("inf")
        best_assign = None
        for _ in range(n_restarts):
            perm = torch.randperm(n, generator=gen)[:k]
            centers = X[perm].clone()
            for _ in range(n_iters):
                d2 = torch.cdist(X, centers)
                assign = d2.argmin(dim=1)
                for j in range(k):
                    mask = assign == j
                    if mask.any():
                        centers[j] = X[mask].mean(dim=0)
            inertia = float(((X - centers[assign]) ** 2).sum().item())
            if inertia < best_inertia:
                best_inertia = inertia
                best_assign = assign.clone()
        assert best_assign is not None
        # Sampled silhouette
        a_sub = best_assign[sub_idx]
        sils = []
        for i in range(sub_n):
            ci = int(a_sub[i].item())
            same = (a_sub == ci)
            same[i] = False
            a_i = float(D_sub[i, same].mean().item()) if same.any() else 0.0
            b_i = float("inf")
            for cj in range(k):
                if cj == ci:
                    continue
                oth = a_sub == cj
                if oth.any():
                    val = float(D_sub[i, oth].mean().item())
                    if val < b_i:
                        b_i = val
            if not math.isfinite(b_i) or max(a_i, b_i) <= 1e-12:
                sils.append(0.0)
            else:
                sils.append((b_i - a_i) / max(a_i, b_i))
        assign_np = best_assign.numpy()
        aris = {name: round(adjusted_rand_index(assign_np, lab), 4) for name, lab in tier_a_int_labels.items()}
        results[str(k)] = {
            "inertia": round(best_inertia, 4),
            "silhouette_sampled": round(float(np.mean(sils)), 4),
            "ari_vs_tier_a": aris,
        }
    return {
        "pc_var_fracs": [round(float(x), 6) for x in ((S ** 2) / (S ** 2).sum().clamp_min(1e-12))[:min(8, len(S))].tolist()],
        "kmeans": results,
    }


# ---------------------------------------------------------------------------
# Known-Vector Regression (OLS R^2, raw cosines, partial cosines)
# ---------------------------------------------------------------------------

def known_vector_regression(
    delta_H: torch.Tensor,
    named_vectors: Dict[str, torch.Tensor],
    control_keys: Sequence[str] = ("v_len_plan_format", "v_len_eos"),
) -> dict:
    """Regress residual-stream shifts delta_H [N, d] onto named unit vectors and compute partial cosines."""
    H = delta_H.to(torch.float64)
    mean_shift = H.mean(dim=0)
    ms_norm = float(mean_shift.norm().item())
    names = sorted(named_vectors.keys())
    V_cols = []
    raw_cos = {}
    for nm in names:
        v = named_vectors[nm].to(torch.float64).reshape(-1)
        vn = float(v.norm().item())
        if vn > 1e-12:
            vu = v / vn
            raw_cos[nm] = float(torch.dot(mean_shift, vu).item() / max(ms_norm, 1e-12))
            V_cols.append(vu)
        else:
            raw_cos[nm] = 0.0
            V_cols.append(torch.zeros_like(v))

    # Joint OLS R^2 on mean_shift (fraction of ||mean_shift||^2 explained by span(V)) and on token rows H
    if V_cols:
        V_mat = torch.stack(V_cols, dim=1)  # [d, K]
        Q, _ = torch.linalg.qr(V_mat, mode="reduced")
        proj_ms = Q @ (Q.T @ mean_shift)
        joint_r2_mean = float((proj_ms.norm().item() ** 2) / max(ms_norm ** 2, 1e-12))
        proj_H = (H @ Q) @ Q.T
        joint_r2_tokens = float(((proj_H * proj_H).sum().item()) / max(float((H * H).sum().item()), 1e-12))
    else:
        joint_r2_mean = 0.0
        joint_r2_tokens = 0.0

    # Partial cosine controlling for length vectors (project both mean_shift and target vector into perp(C))
    ctrl_vecs = [named_vectors[k].to(torch.float64).reshape(-1) for k in control_keys if k in named_vectors and float(named_vectors[k].norm().item()) > 1e-12]
    partial_cos = {}
    if ctrl_vecs:
        Qc, _ = torch.linalg.qr(torch.stack(ctrl_vecs, dim=1), mode="reduced")
        ms_perp = mean_shift - Qc @ (Qc.T @ mean_shift)
        ms_p_norm = float(ms_perp.norm().item())
        for nm in names:
            v = named_vectors[nm].to(torch.float64).reshape(-1)
            v_perp = v - Qc @ (Qc.T @ v)
            vp_norm = float(v_perp.norm().item())
            if ms_p_norm > 1e-12 and vp_norm > 1e-12:
                partial_cos[nm] = float(torch.dot(ms_perp, v_perp).item() / (ms_p_norm * vp_norm))
            else:
                partial_cos[nm] = 0.0
    else:
        partial_cos = dict(raw_cos)

    return {
        "mean_shift_norm": ms_norm,
        "raw_cosine": raw_cos,
        "partial_cosine_ctrl_len": partial_cos,
        "joint_r2_mean_shift": joint_r2_mean,
        "joint_r2_tokens": joint_r2_tokens,
    }


# ---------------------------------------------------------------------------
# Pre-Registered Stage Ea Reading Classifier
# ---------------------------------------------------------------------------

def classify_stage_ea_outcome(
    rows: Sequence[dict],
    alpha: float = 0.05,
) -> dict:
    """Apply PLAN_ENCODING.md §5.3 pre-registered outcome rule across all primary (object, variable) tests.

    Each row must contain:
      object_id, variable, tier ('A' or 'B'), p_holm_test1, p_holm_test2, ci95_diff (list[2]).
    """
    passing_a = []
    passing_b = []
    for r in rows:
        p1 = float(r["p_holm_test1"])
        p2 = float(r["p_holm_test2"])
        ci_lo = float(r["ci95_diff"][0])
        if p1 < alpha and p2 < alpha and ci_lo > 0.0:
            tag = f"{r['object_id']}:{r['variable']}"
            if r["tier"] == "A":
                passing_a.append(tag)
            else:
                passing_b.append(tag)
    if passing_a and passing_b:
        reading = "tier_a_and_tier_b_organise_coordinates"
    elif passing_a:
        reading = "tier_a_organises_coordinates"
    elif passing_b:
        reading = "tier_b_candidate_replicated"
    else:
        reading = "no_tested_variable_organises_coordinates"
    return {
        "reading": reading,
        "passing_tier_a": passing_a,
        "passing_tier_b": passing_b,
        "alpha": float(alpha),
    }
