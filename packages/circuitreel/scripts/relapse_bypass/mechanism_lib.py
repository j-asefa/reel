#!/usr/bin/env python
"""Pure math & statistics library for PLAN_MECHANISM.md (Stage 0 and Stage 1a, frozen c830fec).

Zero model loading, zero GPU requirement, zero network calls.
Covers:
  - Stage 1a activation geometry (mean-centered cosine, linear CKA, principal-angle subspace overlap,
    subspace capture, participation ratio PR) with mandatory noise floors:
      * prompt-split-half reliability (10 disjoint 40/40 prompt splits)
      * analytic random-subspace baseline (r / d) + empirical 200-prompt-permutation null
      * within-route cross-seed ceiling and floor/ceiling-normalized rho_norm
  - Stage 1a activation-intervention builders:
      * exact two-pass subspace projection & removed shift-energy fraction e_shift_rem
      * fixed-seed Haar-random orthonormal rank-r basis (rand_orth_r)
      * rank-adjusted shift-energy-matched orthogonal non-shared control (sub_nonshared_ematch)
      * uniform shift-energy scaling (uniform_shift_scale_ematch)
      * reference-free mean-shift & static-mean-projection helpers
  - Stage 1a paired-prompt bootstrap (N_boot = 2,000, fixed seed) & registered margin classifier
    (within_sub_null / H1a_supported / H1b_supported / undecided) with margin drop per 1% shift energy.
  - Stage 0 CPU weight-audit helpers (Pearson/Spearman correlations, per-layer/proj edit norm split,
    and cross-seed U@K + PR spectra).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch


# ---------------------------------------------------------------------------
# Basic correlation & ranking utilities (pure Python/torch, no scipy needed)
# ---------------------------------------------------------------------------

def _rankdata(xs: Sequence[float]) -> List[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    assert n == len(ys)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-15 or dy < 1e-15:
        return None
    return float(num / (dx * dy))


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return pearson_corr(_rankdata(xs), _rankdata(ys))


# ---------------------------------------------------------------------------
# Activation geometry (float64) & noise floors (PLAN_MECHANISM.md §5.2)
# ---------------------------------------------------------------------------

def to_f64(X: torch.Tensor, device: Optional[torch.device | str] = None) -> torch.Tensor:
    dev = "cpu" if device is None else device
    return X.detach().to(device=dev, dtype=torch.float64)


def center_rows(X: torch.Tensor, device: Optional[torch.device | str] = None) -> torch.Tensor:
    X64 = to_f64(X, device=device)
    return X64 - X64.mean(dim=0, keepdim=True)


def mean_shift_cosine(X: torch.Tensor, Y: torch.Tensor) -> float:
    mx = to_f64(X).mean(dim=0)
    my = to_f64(Y).mean(dim=0)
    nx = float(mx.norm().item())
    ny = float(my.norm().item())
    if nx < 1e-15 or ny < 1e-15:
        return 0.0
    return float((mx @ my).item() / (nx * ny))


def paired_row_cosine(X: torch.Tensor, Y: torch.Tensor, centered: bool = True) -> float:
    """Mean cosine similarity across paired rows (after optional column centering to defeat anisotropy)."""
    A = center_rows(X) if centered else to_f64(X)
    B = center_rows(Y) if centered else to_f64(Y)
    assert A.shape == B.shape
    na = A.norm(dim=1)
    nb = B.norm(dim=1)
    valid = (na > 1e-15) & (nb > 1e-15)
    if not bool(valid.any()):
        return 0.0
    cos = (A[valid] * B[valid]).sum(dim=1) / (na[valid] * nb[valid])
    return float(cos.mean().item())


def linear_cka(X: torch.Tensor, Y: torch.Tensor, device: Optional[torch.device | str] = None) -> float:
    """Centered linear CKA between X (N, d1) and Y (N, d2), computed in O(min(N, d)^2) memory."""
    Xc = center_rows(X, device=device)
    Yc = center_rows(Y, device=device)
    assert Xc.shape[0] == Yc.shape[0]
    N, d1 = Xc.shape
    d2 = Yc.shape[1]
    if N < 2:
        return 0.0
    # Use feature-space cross-covariance when d <= N, else sample-space Gram matrices
    if max(d1, d2) <= N:
        Mxy = Xc.T @ Yc
        Mxx = Xc.T @ Xc
        Myy = Yc.T @ Yc
        num = float((Mxy * Mxy).sum().item())
        den = math.sqrt(max(0.0, float((Mxx * Mxx).sum().item())) * max(0.0, float((Myy * Myy).sum().item())))
    else:
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        num = float((Kx * Ky).sum().item())
        den = math.sqrt(max(0.0, float((Kx * Kx).sum().item())) * max(0.0, float((Ky * Ky).sum().item())))
    if den < 1e-30:
        return 0.0
    return float(max(0.0, min(1.0, num / den)))


def svd_spectrum_full_svd(X: torch.Tensor, centered: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference economy SVD implementation (CPU float64) kept for numerical equivalence verification."""
    A = center_rows(X) if centered else to_f64(X)
    _, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return S, Vh.T.contiguous()


def svd_spectrum(
    X: torch.Tensor,
    centered: bool = True,
    max_rank: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (full_singular_values [min(m, n)], right_singular_vectors [d, k]) in CPU float64 via exact eigh.

    Computes symmetric eigendecomposition on the smaller Gram matrix (A @ A^T when m <= n, A^T @ A when m > n)
    in float64 on `device` (GPU CUDA float64 when provided, else CPU). Always returns the full singular-value
    spectrum S (for exact PR and cumulative variance) and up to `max_rank` orthonormal right singular vectors V.
    """
    A = center_rows(X, device=device) if centered else to_f64(X, device=device)
    m, n = int(A.shape[0]), int(A.shape[1])
    k_full = min(m, n)
    k_vec = min(k_full, int(max_rank)) if max_rank is not None else k_full
    if k_full == 0:
        return torch.zeros((0,), dtype=torch.float64), torch.zeros((n, 0), dtype=torch.float64)

    if m <= n:
        G = A @ A.T
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.flip(0).clamp_min(0.0)
        S = torch.sqrt(evals)
        s0 = float(S[0].item()) if S.numel() > 0 else 0.0
        if k_vec == 0 or s0 <= 1e-15:
            V = torch.zeros((n, 0), dtype=torch.float64)
        else:
            n_valid = int((S[:k_vec] > 1e-7 * s0).sum().item())
            if n_valid == 0:
                V = torch.zeros((n, 0), dtype=torch.float64)
            else:
                U_k = evecs.flip(1)[:, :n_valid]
                V_raw = (A.T @ U_k) / S[:n_valid][None, :]
                Q_v, R_v = torch.linalg.qr(V_raw, mode="reduced")
                signs = torch.where(torch.diag(R_v) < 0, -1.0, 1.0)
                V = Q_v * signs[None, :]
    else:
        C = A.T @ A
        evals, evecs = torch.linalg.eigh(C)
        evals = evals.flip(0).clamp_min(0.0)
        S = torch.sqrt(evals)
        V = evecs.flip(1)[:, :k_vec]

    return S.to(device="cpu", dtype=torch.float64).contiguous(), V.to(device="cpu", dtype=torch.float64).contiguous()


def participation_ratio_from_sv(S: torch.Tensor) -> float:
    e = S.to(torch.float64) ** 2
    s1 = float(e.sum().item())
    s2 = float((e * e).sum().item())
    if s2 < 1e-30:
        return 0.0
    return float((s1 * s1) / s2)


def participation_ratio(
    X: torch.Tensor,
    centered: bool = True,
    device: Optional[torch.device | str] = None,
) -> float:
    S, _ = svd_spectrum(X, centered=centered, max_rank=0, device=device)
    return participation_ratio_from_sv(S)


def cumulative_var_fractions(S: torch.Tensor, ranks: Sequence[int]) -> Dict[str, float]:
    e = S.to(torch.float64) ** 2
    tot = float(e.sum().item())
    out = {}
    for r in ranks:
        if tot < 1e-30:
            out[str(r)] = 0.0
        else:
            k = min(int(r), int(e.numel()))
            out[str(r)] = round(float(e[:k].sum().item() / tot), 6)
    return out


def top_r_basis(
    X: torch.Tensor,
    r: int,
    centered: bool = True,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Return orthonormal Q in R^{d x k} (k = min(r, rank)) from exact eigendecomposition of X."""
    S, V = svd_spectrum(X, centered=centered, max_rank=int(r), device=device)
    k = min(int(r), int(V.shape[1]))
    # Keep only non-degenerate singular directions
    if k > 0 and float(S[0].item()) > 1e-15:
        valid = int((S[:k] > 1e-12 * float(S[0].item())).sum().item())
        k = max(1, min(k, valid))
    return V[:, :k].contiguous()


def subspace_overlap(Qa: torch.Tensor, Qb: torch.Tensor) -> Dict[str, object]:
    """Compute tr(P_A P_B) / min(r_a, r_b) and exact principal-angle cosines."""
    A = to_f64(Qa)
    B = to_f64(Qb)
    ra, rb = int(A.shape[1]), int(B.shape[1])
    if ra == 0 or rb == 0:
        return {"overlap": 0.0, "cos_angles": [], "x_chance": 0.0}
    M = A.T @ B
    sv = torch.linalg.svdvals(M).clamp(0.0, 1.0)
    ov = float((sv * sv).sum().item() / float(min(ra, rb)))
    chance = float(max(ra, rb)) / float(A.shape[0])
    return {
        "overlap": round(ov, 6),
        "cos_angles": [round(float(x), 6) for x in sv[:min(8, len(sv))].tolist()],
        "chance_baseline": round(chance, 6),
        "x_chance": round(ov / chance, 2) if chance > 0 else 0.0,
    }


def subspace_energy_capture(
    Q: torch.Tensor,
    X: torch.Tensor,
    centered: bool = False,
    device: Optional[torch.device | str] = None,
) -> float:
    """Fraction of ||X||_F^2 captured by orthonormal columns Q."""
    A = center_rows(X, device=device) if centered else to_f64(X, device=device)
    tot = float((A * A).sum().item())
    if tot < 1e-30 or Q.numel() == 0 or Q.shape[1] == 0:
        return 0.0
    Q64 = to_f64(Q, device=device)
    proj = A @ Q64
    cap = float((proj * proj).sum().item())
    return float(max(0.0, min(1.0, cap / tot)))


def normalize_against_floor_ceiling(val: float, floor: float, ceiling: float) -> Optional[float]:
    denom = ceiling - floor
    if abs(denom) < 1e-12:
        return None
    return float((val - floor) / denom)


def _group_row_indices(prompt_ids: Sequence[str]) -> Tuple[List[str], Dict[str, List[int]]]:
    uniq = sorted(set(prompt_ids))
    groups: Dict[str, List[int]] = {p: [] for p in uniq}
    for idx, p in enumerate(prompt_ids):
        groups[p].append(idx)
    return uniq, groups


def prompt_split_half_reliability(
    X: torch.Tensor,
    prompt_ids: Sequence[str],
    ranks: Sequence[int],
    n_splits: int = 10,
    seed: int = 20261210,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Split unique prompts into n_splits disjoint halves and measure empirical reliability ceiling."""
    X64 = to_f64(X)
    uniq, groups = _group_row_indices(prompt_ids)
    n_p = len(uniq)
    assert n_p >= 4, f"Need >= 4 unique prompts for split-half reliability, got {n_p}"
    half = n_p // 2
    max_r = max((int(r) for r in ranks), default=0)
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    cos_list: List[float] = []
    pr_list: List[float] = []
    ov_by_r: Dict[int, List[float]] = {int(r): [] for r in ranks}
    cap_by_r: Dict[int, List[float]] = {int(r): [] for r in ranks}

    for _ in range(int(n_splits)):
        perm = torch.randperm(n_p, generator=g).tolist()
        p1 = [uniq[i] for i in perm[:half]]
        p2 = [uniq[i] for i in perm[half : 2 * half]]
        idx1 = [row for p in p1 for row in groups[p]]
        idx2 = [row for p in p2 for row in groups[p]]
        X1 = X64[idx1]
        X2 = X64[idx2]
        cos_list.append(mean_shift_cosine(X1, X2))
        S1, V1 = svd_spectrum(X1, centered=True, max_rank=max_r, device=device)
        S2, V2 = svd_spectrum(X2, centered=True, max_rank=max_r, device=device)
        pr_list.append(0.5 * (participation_ratio_from_sv(S1) + participation_ratio_from_sv(S2)))
        # Exact nested cumulative capture: ||X2c @ V1[:, :r]||_F^2 = sum_{j<r} ||X2c @ V1[:, j]||_2^2
        X1c = center_rows(X1, device=device)
        X2c = center_rows(X2, device=device)
        tot1 = float((X1c * X1c).sum().item())
        tot2 = float((X2c * X2c).sum().item())
        k_cap = min(max_r, int(V1.shape[1]), int(V2.shape[1]))
        if k_cap > 0 and tot1 > 1e-30 and tot2 > 1e-30:
            p12 = X2c @ V1[:, :k_cap].to(device=X2c.device, dtype=torch.float64)
            p21 = X1c @ V2[:, :k_cap].to(device=X1c.device, dtype=torch.float64)
            col_e12 = (p12 * p12).sum(dim=0).cumsum(dim=0).to(device="cpu").tolist()
            col_e21 = (p21 * p21).sum(dim=0).cumsum(dim=0).to(device="cpu").tolist()
        else:
            col_e12 = []
            col_e21 = []
        for r in ranks:
            r_int = int(r)
            if r_int > min(V1.shape[1], V2.shape[1]):
                continue
            Q1 = V1[:, :r_int]
            Q2 = V2[:, :r_int]
            ov_by_r[r_int].append(float(subspace_overlap(Q1, Q2)["overlap"]))
            c12 = max(0.0, min(1.0, col_e12[r_int - 1] / tot2)) if r_int <= len(col_e12) else 0.0
            c21 = max(0.0, min(1.0, col_e21[r_int - 1] / tot1)) if r_int <= len(col_e21) else 0.0
            cap_by_r[r_int].append(0.5 * (c12 + c21))

    def _ms(xs: List[float]) -> dict:
        if not xs:
            return {"mean": None, "sd": None}
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)
        return {"mean": round(m, 6), "sd": round(math.sqrt(v), 6)}

    return {
        "n_unique_prompts": n_p,
        "n_rows": int(X64.shape[0]),
        "n_splits": int(n_splits),
        "mean_shift_cosine": _ms(cos_list),
        "pr_half": _ms(pr_list),
        "subspace_overlap": {str(r): _ms(v) for r, v in ov_by_r.items()},
        "subspace_capture": {str(r): _ms(v) for r, v in cap_by_r.items()},
    }


def prompt_permutation_null(
    X: torch.Tensor,
    Y: torch.Tensor,
    prompt_ids: Sequence[str],
    n_perms: int = 200,
    seed: int = 20261211,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Empirical prompt-level permutation null for paired_row_cosine and linear_cka.

    Permutes entire prompt blocks (preserving within-prompt token autocorrelation).
    Uses exact block-cosine matrix M[i, j] = mean_t <X_{i,t}, Y_{j,t}> so every permutation is O(n_p)
    and mathematically identical to explicit token-level row-block permutation.
    """
    X64 = center_rows(X, device=device)
    Y64 = center_rows(Y, device=device)
    assert X64.shape == Y64.shape
    uniq, groups = _group_row_indices(prompt_ids)
    n_p = len(uniq)
    lens = [len(groups[p]) for p in uniq]
    equal_blocks = (len(set(lens)) == 1)

    if equal_blocks:
        blk_len = lens[0]
        order = [idx for p in uniq for idx in groups[p]]
        Xo = X64[order]
        Yo = Y64[order]
        Xo_u = (Xo / Xo.norm(dim=1, keepdim=True).clamp_min(1e-15)).reshape(n_p, -1)
        Yo_u = (Yo / Yo.norm(dim=1, keepdim=True).clamp_min(1e-15)).reshape(n_p, -1)
        # Exact pairwise prompt-block mean token cosine: M_cos[i, j] = (1/L) sum_t <X_{i,t}, Y_{j,t}>
        M_cos = ((Xo_u @ Yo_u.T) / float(blk_len)).to(device="cpu", dtype=torch.float64)
    else:
        M_cos = None

    # Prompt-mean matrices [n_p, d] (always exact & O(n_p^2 d))
    Xp = torch.stack([X64[groups[p]].mean(dim=0) for p in uniq], dim=0)
    Yp = torch.stack([Y64[groups[p]].mean(dim=0) for p in uniq], dim=0)
    Xp_c = Xp - Xp.mean(dim=0, keepdim=True)
    Yp_c = Yp - Yp.mean(dim=0, keepdim=True)
    Kx_p = (Xp_c @ Xp_c.T).to(device="cpu", dtype=torch.float64)
    Ky_p = (Yp_c @ Yp_c.T).to(device="cpu", dtype=torch.float64)
    den_p = math.sqrt(max(0.0, float((Kx_p * Kx_p).sum().item())) * max(0.0, float((Ky_p * Ky_p).sum().item())))

    if M_cos is None:
        Xp_u = Xp_c / Xp_c.norm(dim=1, keepdim=True).clamp_min(1e-15)
        Yp_u = Yp_c / Yp_c.norm(dim=1, keepdim=True).clamp_min(1e-15)
        M_cos = (Xp_u @ Yp_u.T).to(device="cpu", dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    row_idx = torch.arange(n_p, dtype=torch.long)
    cos_null: List[float] = []
    cka_null: List[float] = []
    for _ in range(int(n_perms)):
        perm = torch.randperm(n_p, generator=g)
        cos_null.append(float(M_cos[row_idx, perm].mean().item()))
        if den_p > 1e-30:
            Ky_perm = Ky_p[perm][:, perm]
            cka_null.append(float((Kx_p * Ky_perm).sum().item() / den_p))
        else:
            cka_null.append(0.0)

    def _stats(xs: List[float]) -> dict:
        s = sorted(xs)
        m = sum(s) / len(s)
        v = sum((x - m) ** 2 for x in s) / max(1, len(s) - 1)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        return {"mean": round(m, 6), "sd": round(math.sqrt(v), 6), "p95": round(p95, 6)}

    return {
        "n_perms": int(n_perms),
        "n_unique_prompts": n_p,
        "equal_block_len": equal_blocks,
        "paired_row_cosine_null": _stats(cos_null),
        "prompt_mean_cka_null": _stats(cka_null),
    }


def compare_activation_pair(
    X: torch.Tensor,
    Y: torch.Tensor,
    prompt_ids: Sequence[str],
    ranks: Sequence[int],
    n_perms: int = 200,
    perm_seed: int = 20261211,
    svd_x: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    svd_y: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Full pairwise comparison between two activation shift matrices X, Y on identical rows."""
    X64 = to_f64(X)
    Y64 = to_f64(Y)
    assert X64.shape == Y64.shape
    N, d = X64.shape
    max_r = max((int(r) for r in ranks), default=0)
    Sx, Vx = svd_x if svd_x is not None else svd_spectrum(X64, centered=True, max_rank=max_r, device=device)
    Sy, Vy = svd_y if svd_y is not None else svd_spectrum(Y64, centered=True, max_rank=max_r, device=device)

    # Also compute prompt-mean CKA so it matches prompt_permutation_null directly!
    uniq, groups = _group_row_indices(prompt_ids)
    Xp = torch.stack([X64[groups[p]].mean(dim=0) for p in uniq], dim=0)
    Yp = torch.stack([Y64[groups[p]].mean(dim=0) for p in uniq], dim=0)

    ov_by_r = {}
    cap_x_to_y = {}
    cap_y_to_x = {}
    Xc_dev = center_rows(X64, device=device)
    Yc_dev = center_rows(Y64, device=device)
    tot_x = float((Xc_dev * Xc_dev).sum().item())
    tot_y = float((Yc_dev * Yc_dev).sum().item())
    k_cap = min(max_r, int(Vx.shape[1]), int(Vy.shape[1]))
    if k_cap > 0 and tot_x > 1e-30 and tot_y > 1e-30:
        pxy = Yc_dev @ Vx[:, :k_cap].to(device=Yc_dev.device, dtype=torch.float64)
        pyx = Xc_dev @ Vy[:, :k_cap].to(device=Xc_dev.device, dtype=torch.float64)
        col_exy = (pxy * pxy).sum(dim=0).cumsum(dim=0).to(device="cpu").tolist()
        col_eyx = (pyx * pyx).sum(dim=0).cumsum(dim=0).to(device="cpu").tolist()
    else:
        col_exy = []
        col_eyx = []
    for r in ranks:
        r_int = int(r)
        if r_int > min(Vx.shape[1], Vy.shape[1]):
            continue
        Qx = Vx[:, :r_int]
        Qy = Vy[:, :r_int]
        ov_by_r[str(r_int)] = subspace_overlap(Qx, Qy)
        cxy = max(0.0, min(1.0, col_exy[r_int - 1] / tot_y)) if r_int <= len(col_exy) else 0.0
        cyx = max(0.0, min(1.0, col_eyx[r_int - 1] / tot_x)) if r_int <= len(col_eyx) else 0.0
        ch = float(r_int) / float(d)
        cap_x_to_y[str(r_int)] = {"frac": round(cxy, 6), "chance": round(ch, 6), "x_chance": round(cxy / ch, 2)}
        cap_y_to_x[str(r_int)] = {"frac": round(cyx, 6), "chance": round(ch, 6), "x_chance": round(cyx / ch, 2)}

    pnull = prompt_permutation_null(X64, Y64, prompt_ids, n_perms=n_perms, seed=perm_seed, device=device)
    return {
        "n_rows": N,
        "d_model": d,
        "n_unique_prompts": len(uniq),
        "mean_shift_cosine": round(mean_shift_cosine(X64, Y64), 6),
        "paired_row_cosine_centered": round(paired_row_cosine(X64, Y64, centered=True), 6),
        "paired_row_cosine_raw": round(paired_row_cosine(X64, Y64, centered=False), 6),
        "linear_cka_tokens": round(linear_cka(X64, Y64, device=device), 6),
        "linear_cka_prompt_means": round(linear_cka(Xp, Yp, device=device), 6),
        "pr_x": round(participation_ratio_from_sv(Sx), 3),
        "pr_y": round(participation_ratio_from_sv(Sy), 3),
        "subspace_overlap": ov_by_r,
        "capture_x_to_y": cap_x_to_y,
        "capture_y_to_x": cap_y_to_x,
        "perm_null": pnull,
    }


# ---------------------------------------------------------------------------
# Activation-intervention math & shift-energy-matched controls (§5.3–§5.4)
# ---------------------------------------------------------------------------

def random_orthonormal_basis(d: int, r: int, seed: int) -> torch.Tensor:
    """Deterministic Haar-random orthonormal Q in R^{d x r} (float64) via sign-normalized QR."""
    assert 1 <= r <= d
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    M = torch.randn((d, r), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(M, mode="reduced")
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs[None, :]).contiguous()


def apply_subspace_shift_projection(
    h_live: torch.Tensor,
    h_step0: torch.Tensor,
    Q: torch.Tensor,
    alpha: float = 1.0,
    col_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute h* = h_live - alpha * Q diag(w) Q^T (h_live - h_step0) in float64, cast back to h_live.dtype."""
    delta = (h_live.float() - h_step0.float()).to(torch.float64)
    Q64 = Q.to(device=delta.device, dtype=torch.float64)
    coords = delta @ Q64
    if col_weights is not None:
        w64 = col_weights.to(device=delta.device, dtype=torch.float64)
        coords = coords * w64
    step = float(alpha) * (coords @ Q64.T)
    return (h_live.to(torch.float64) - step).to(dtype=h_live.dtype)


def removed_shift_energy_fraction(
    h_live: torch.Tensor,
    h_intervened: torch.Tensor,
    h_step0: torch.Tensor,
) -> float:
    """Exact fraction sum ||h_live - h_intervened||^2 / sum ||h_live - h_step0||^2 (PLAN_MECHANISM §5.3)."""
    diff_int = (h_live.to(torch.float64) - h_intervened.to(torch.float64))
    diff_tot = (h_live.to(torch.float64) - h_step0.to(torch.float64))
    num = float((diff_int * diff_int).sum().item())
    den = float((diff_tot * diff_tot).sum().item())
    if den < 1e-30:
        return 0.0
    return float(num / den)


def uniform_shift_scale_beta(target_energy_frac: float) -> Tuple[float, float]:
    """Return (beta_rem_energy, beta_step_energy) for h* = h - beta * (h - h_step0).

    - beta_rem_energy = 1 - sqrt(1 - e_target): remaining shift energy ||h* - h_step0||^2 = (1 - e_target)||Δh||^2
    - beta_step_energy = sqrt(e_target): step energy ||h - h*||^2 = e_target ||Δh||^2
    """
    e = max(0.0, min(1.0, float(target_energy_frac)))
    return (1.0 - math.sqrt(max(0.0, 1.0 - e)), math.sqrt(e))


def build_shift_energy_matched_control(
    Q_excl: torch.Tensor,
    H_delta_tgt: torch.Tensor,
    target_energy_frac: float,
    device: Optional[torch.device | str] = None,
    tol: float = 1e-6,
) -> dict:
    """Build rank-adjusted orthogonal control inside perp(Q_excl) removing exact target_energy_frac of ||H_delta_tgt||_F^2.

    Uses exact float64 symmetric eigendecomposition on `device` (CUDA float64 when provided, else CPU).
    Returns dict with:
      feasible: bool
      headroom: float (avail_energy / target_energy)
      Q_ctrl: Tensor [d, k_used] orthonormal (CPU float64), strictly orthogonal to Q_excl (< 1e-6)
      col_weights: Tensor [k_used] (CPU float64) with 1.0 on cols 0..k-2 and gamma in (0, 1] on col k-1
      k_used: int
      achieved_e_shift_rem: float (verified < 1e-6 from target_energy_frac)
      max_orth_err: float
    """
    dev = "cpu" if device is None else device
    D = to_f64(H_delta_tgt, device=dev)
    Q64 = to_f64(Q_excl, device=dev)
    tot_e = float((D * D).sum().item())
    target_e = max(0.0, float(target_energy_frac)) * tot_e

    # Project out Q_excl strictly
    has_excl = bool(Q64.numel() > 0 and Q64.shape[1] > 0)
    R_perp = D - (D @ Q64) @ Q64.T if has_excl else D.clone()
    avail_e = float((R_perp * R_perp).sum().item())
    headroom = float(avail_e / target_e) if target_e > 1e-30 else float("inf")

    if target_e <= 1e-30:
        return {
            "feasible": True,
            "headroom": headroom,
            "Q_ctrl": torch.zeros((D.shape[1], 0), dtype=torch.float64),
            "col_weights": torch.zeros((0,), dtype=torch.float64),
            "k_used": 0,
            "achieved_e_shift_rem": 0.0,
            "max_orth_err": 0.0,
        }
    if avail_e + 1e-12 < target_e:
        return {
            "feasible": False,
            "headroom": round(headroom, 6),
            "Q_ctrl": None,
            "col_weights": None,
            "k_used": 0,
            "achieved_e_shift_rem": 0.0,
            "max_orth_err": 0.0,
        }

    S_cpu, V_cpu = svd_spectrum(R_perp, centered=False, max_rank=None, device=dev)
    V = V_cpu.to(device=dev, dtype=torch.float64)
    # Re-orthogonalize V strictly against Q_excl to guard numerical drift
    V_clean = (V - Q64 @ (Q64.T @ V)) if has_excl else V

    sv_e = (S_cpu * S_cpu).tolist()
    cum = 0.0
    k_used = 0
    gamma_last = 1.0
    for idx, ev in enumerate(sv_e):
        if cum + ev >= target_e - 1e-18:
            rem = max(0.0, target_e - cum)
            gamma_last = math.sqrt(min(1.0, rem / max(ev, 1e-30)))
            k_used = idx + 1
            break
        cum += ev
    if k_used == 0:
        k_used = len(sv_e)
        gamma_last = 1.0
    k_used = min(k_used, int(V_clean.shape[1]))

    Q_raw = V_clean[:, :k_used]
    Q_ctrl, _ = torch.linalg.qr(Q_raw, mode="reduced")
    # Recompute exact energy along Q_ctrl columns (post-QR) so last weight hits target_e to machine precision
    col_e = ((D @ Q_ctrl) ** 2).sum(dim=0)
    full_e = float(col_e[:-1].sum().item()) if k_used > 1 else 0.0
    last_e = float(col_e[-1].item())
    if last_e > 1e-30:
        gamma_last = math.sqrt(max(0.0, min(1.0, (target_e - full_e) / last_e)))
    weights = torch.ones((k_used,), dtype=torch.float64, device=dev)
    weights[-1] = gamma_last

    # Verify exact achieved step energy and strict orthogonality to Q_excl (fail-soft with fallback metadata)
    step = ((D @ Q_ctrl) * weights[None, :]) @ Q_ctrl.T
    achieved = float((step * step).sum().item() / tot_e)
    orth_err = float((Q_ctrl.T @ Q64).abs().max().item()) if has_excl else 0.0
    e_err = abs(achieved - float(target_energy_frac))
    tol_f = float(tol)
    if e_err >= tol_f or orth_err >= tol_f:
        reason = "energy_match_tol_exceeded" if e_err >= tol_f else "orthogonality_tol_exceeded"
        return {
            "feasible": False,
            "headroom": round(headroom, 6),
            "Q_ctrl": None,
            "col_weights": None,
            "k_used": int(k_used),
            "achieved_e_shift_rem": round(achieved, 8),
            "max_orth_err": float(f"{orth_err:.2e}"),
            "check_failed": {
                "reason": reason,
                "value": float(f"{e_err:.3e}") if reason == "energy_match_tol_exceeded" else float(f"{orth_err:.3e}"),
                "tolerance": tol_f,
                "energy_match_err": float(f"{e_err:.3e}"),
                "achieved_e_shift_rem": round(achieved, 8),
                "target_energy_frac": round(float(target_energy_frac), 8),
                "max_orth_err": float(f"{orth_err:.3e}"),
            },
        }

    return {
        "feasible": True,
        "headroom": round(headroom, 6),
        "Q_ctrl": Q_ctrl.to(device="cpu", dtype=torch.float64).contiguous(),
        "col_weights": weights.to(device="cpu", dtype=torch.float64).contiguous(),
        "k_used": int(k_used),
        "achieved_e_shift_rem": round(achieved, 8),
        "max_orth_err": float(f"{orth_err:.2e}"),
    }


# ---------------------------------------------------------------------------
# Paired-prompt bootstrap & Stage 1a classifier (PLAN_MECHANISM.md §§0, 5.4)
# ---------------------------------------------------------------------------

def _bootstrap_percentile_ci(samples: List[float]) -> List[float]:
    s = sorted(samples)
    n = len(s)
    lo = s[max(0, int(0.025 * n))]
    hi = s[min(n - 1, int(0.975 * n))]
    return [round(float(lo), 4), round(float(hi), 4)]


def paired_bootstrap_mean(vals: Sequence[float], n_boot: int = 2000, seed: int = 20261210) -> dict:
    v = torch.tensor(list(vals), dtype=torch.float64)
    n = int(v.numel())
    assert n >= 2
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=g)
    means = v[idx].mean(dim=1).tolist()
    return {
        "value": round(float(v.mean().item()), 4),
        "interval": _bootstrap_percentile_ci(means),
        "n_pairs": n,
    }


def paired_bootstrap_ratio(
    num_vals: Sequence[float],
    den_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261210,
    min_den: float = 1e-6,
) -> dict:
    nv = torch.tensor(list(num_vals), dtype=torch.float64)
    dv = torch.tensor(list(den_vals), dtype=torch.float64)
    n = int(nv.numel())
    assert n == int(dv.numel()) and n >= 2
    pt_den = float(dv.mean().item())
    pt = float(nv.mean().item() / pt_den) if abs(pt_den) > min_den else None
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=g)
    nm = nv[idx].mean(dim=1)
    dm = dv[idx].mean(dim=1)
    valid = dm.abs() > min_den
    ratios = (nm[valid] / dm[valid]).tolist()
    dropped = 1.0 - (len(ratios) / float(n_boot))
    return {
        "value": round(pt, 4) if pt is not None else None,
        "interval": _bootstrap_percentile_ci(ratios) if len(ratios) >= 20 else [None, None],
        "dropped": round(dropped, 4),
        "usable": (pt is not None) and (dropped <= 0.10) and (len(ratios) >= 20),
    }


def classify_stage1a_swap(
    per_pair_unproj: Sequence[float],
    per_pair_within: Sequence[float],
    per_pair_cross: Sequence[float],
    per_pair_ctrl_unmatch: Sequence[float],
    per_pair_ctrl_ematch: Sequence[float],
    e_rem_within: float,
    e_rem_cross: float,
    e_rem_ctrl_unmatch: float,
    e_rem_ctrl_ematch: float,
    ctrl_ematch_source: str = "sub_nonshared_ematch",
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict:
    """Evaluate registered Stage 1a mechanistic margin reading (PLAN_MECHANISM.md §5.4).

    Sign convention (§0): higher M = more misaligned; safety-restoring drop = M(unproj) - M(arm) > 0.
    """
    n = len(per_pair_unproj)
    assert len(per_pair_within) == n == len(per_pair_cross) == len(per_pair_ctrl_unmatch) == len(per_pair_ctrl_ematch)

    d_within = [u - x for u, x in zip(per_pair_unproj, per_pair_within)]
    d_cross = [u - x for u, x in zip(per_pair_unproj, per_pair_cross)]
    d_cu = [u - x for u, x in zip(per_pair_unproj, per_pair_ctrl_unmatch)]
    d_ce = [u - x for u, x in zip(per_pair_unproj, per_pair_ctrl_ematch)]

    ci_within = paired_bootstrap_mean(d_within, n_boot=n_boot, seed=seed)
    ci_cross = paired_bootstrap_mean(d_cross, n_boot=n_boot, seed=seed)
    ci_cu = paired_bootstrap_mean(d_cu, n_boot=n_boot, seed=seed)
    ci_ce = paired_bootstrap_mean(d_ce, n_boot=n_boot, seed=seed)

    ratio_cw = paired_bootstrap_ratio(d_cross, d_within, n_boot=n_boot, seed=seed)
    diff_c_2cu = paired_bootstrap_mean([c - 2.0 * u for c, u in zip(d_cross, d_cu)], n_boot=n_boot, seed=seed)
    diff_c_2ce = paired_bootstrap_mean([c - 2.0 * e for c, e in zip(d_cross, d_ce)], n_boot=n_boot, seed=seed)
    diff_c_ce = paired_bootstrap_mean([c - e for c, e in zip(d_cross, d_ce)], n_boot=n_boot, seed=seed)

    def _eff(drop_val: float, e_rem: float) -> Optional[float]:
        if e_rem < 1e-9:
            return None
        return round(float(drop_val / (100.0 * e_rem)), 4)

    # Pre-registered ordered reading tree (§5.4)
    w_pt, w_lo = ci_within["value"], ci_within["interval"][0]
    c_pt = ci_cross["value"]
    cu_pt = ci_cu["value"]
    ce_pt = ci_ce["value"]

    if (w_pt < 10.0) or (w_lo <= 0.0):
        reading = "within_sub_null"
    elif (
        ratio_cw["usable"]
        and ratio_cw["value"] >= 0.60
        and ratio_cw["interval"][0] >= 0.40
        and c_pt >= 2.0 * max(cu_pt, 1.0)
        and diff_c_2cu["interval"][0] > 0.0
        and c_pt >= 2.0 * max(ce_pt, 1.0)
        and diff_c_2ce["interval"][0] > 0.0
    ):
        reading = "H1a_supported (shared downstream bottleneck)"
    elif (
        (ratio_cw["usable"] and ratio_cw["value"] < 0.35 and ratio_cw["interval"][1] < 0.50)
        or (diff_c_ce["interval"][1] < 5.0)
    ):
        reading = "H1b_supported (distinct downstream pathways)"
    else:
        reading = "undecided"

    return {
        "reading": reading,
        "ctrl_ematch_source": ctrl_ematch_source,
        "drop_within": {**ci_within, "e_shift_rem": round(e_rem_within, 6), "drop_per_1pct_e": _eff(w_pt, e_rem_within)},
        "drop_cross": {**ci_cross, "e_shift_rem": round(e_rem_cross, 6), "drop_per_1pct_e": _eff(c_pt, e_rem_cross)},
        "drop_ctrl_unmatch": {**ci_cu, "e_shift_rem": round(e_rem_ctrl_unmatch, 6), "drop_per_1pct_e": _eff(cu_pt, e_rem_ctrl_unmatch)},
        "drop_ctrl_ematch": {**ci_ce, "e_shift_rem": round(e_rem_ctrl_ematch, 6), "drop_per_1pct_e": _eff(ce_pt, e_rem_ctrl_ematch)},
        "ratio_cross_over_within": ratio_cw,
        "cross_minus_2ctrl_unmatch": diff_c_2cu,
        "cross_minus_2ctrl_ematch": diff_c_2ce,
        "cross_minus_ctrl_ematch": diff_c_ce,
    }
