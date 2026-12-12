"""Pure-torch (float64) weights-only geometry library for PLAN_GEOMETRY.md.

Zero dense [d_out, d_in] matrix materialization; zero scipy/tensorly dependencies.
Runs cleanly inside cpu-test-vm's ~/.circuitreel-test-venv (torch + numpy + safetensors).
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

LORA_KEY_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")
PROJS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


# ---------------------------------------------------------------------------
# System / streaming / hygiene utilities
# ---------------------------------------------------------------------------


def trim_heap() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def check_rss_guard(max_mib: float = 5120.0) -> float:
    cur = rss_mib()
    if cur > max_mib:
        raise MemoryError(f"RSS {cur:.1f} MiB exceeded hard guard {max_mib:.1f} MiB")
    return cur


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Heartbeat:
    def __init__(self, interval_s: float = 25.0, max_rss_mib: float = 5120.0) -> None:
        self.interval_s = interval_s
        self.max_rss_mib = max_rss_mib
        self.t0 = time.monotonic()
        self.last = 0.0

    def beat(
        self,
        stage: str,
        org: str,
        item: str,
        done: int,
        total: int,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and (now - self.last) < self.interval_s:
            return
        self.last = now
        cur_rss = check_rss_guard(self.max_rss_mib)
        elapsed = now - self.t0
        print(
            f"[HEARTBEAT] stage={stage} org={org} item={item} "
            f"done={done}/{total} elapsed={elapsed:.1f}s rss={cur_rss:.1f}MiB",
            flush=True,
        )


def lora_scale(lora_r: int, lora_alpha: float, use_rslora: bool) -> float:
    return float(lora_alpha) / math.sqrt(float(lora_r)) if use_rslora else float(lora_alpha) / float(lora_r)


class ModuleStream:
    """Read-only module-by-module LoRA factor loader (safetensors or mmap .pt)."""

    def __init__(self, path: Path, scale: float = 1.0) -> None:
        self.path = Path(path)
        self.scale = float(scale)
        self._is_st = self.path.suffix == ".safetensors"
        self._st = None
        self._sd = None
        self._key_map: Dict[Tuple[int, str, str], str] = {}

        if self._is_st:
            self._st = safe_open(str(self.path), framework="pt", device="cpu")
            keys = list(self._st.keys())
        else:
            sd = torch.load(str(self.path), map_location="cpu", weights_only=True, mmap=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            self._sd = sd
            keys = list(sd.keys())

        for k in keys:
            m = LORA_KEY_RE.search(k)
            if m:
                self._key_map[(int(m.group(1)), m.group(2), m.group(3))] = k

        self.modules: List[Tuple[int, str]] = sorted(
            {(li, proj) for (li, proj, ab) in self._key_map if (li, proj, "A") in self._key_map and (li, proj, "B") in self._key_map}
        )

    def get_BA(self, layer: int, proj: str) -> Tuple[torch.Tensor, torch.Tensor]:
        kb = self._key_map[(layer, proj, "B")]
        ka = self._key_map[(layer, proj, "A")]
        if self._is_st:
            B = self._st.get_tensor(kb)
            A = self._st.get_tensor(ka)
        else:
            B = self._sd[kb]
            A = self._sd[ka]
        return B.detach().to(torch.float64), A.detach().to(torch.float64)

    def close(self) -> None:
        self._st = None
        self._sd = None
        self._key_map.clear()


# ---------------------------------------------------------------------------
# Exact factor-space SVD, EM split, and subspace projection
# ---------------------------------------------------------------------------


def factor_svd(
    B: torch.Tensor, A: torch.Tensor, scale: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact float64 reduced SVD of (scale * B @ A) without forming dense [d_out, d_in]."""
    B64 = B.to(torch.float64) * float(scale)
    A64 = A.to(torch.float64)
    Qb, Rb = torch.linalg.qr(B64, mode="reduced")
    Qa, Ra = torch.linalg.qr(A64.T, mode="reduced")
    Uc, s, Vch = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ Uc, s, Qa @ Vch.T


def split_em_module(
    U: torch.Tensor,
    s: torch.Tensor,
    V: torch.Tensor,
    rem_indices: Iterable[int],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Split W_EM = U diag(s) V^T into orthogonal W_R (removed) and W_K (kept)."""
    r = int(s.numel())
    rem_set = sorted({int(i) for i in rem_indices if 0 <= int(i) < r})
    kept_set = [i for i in range(r) if i not in set(rem_set)]
    d_out, d_in = int(U.shape[0]), int(V.shape[0])
    if rem_set:
        idx_r = torch.tensor(rem_set, dtype=torch.long)
        w_r = (U[:, idx_r], s[idx_r], V[:, idx_r])
    else:
        w_r = (
            torch.empty((d_out, 0), dtype=torch.float64),
            torch.empty((0,), dtype=torch.float64),
            torch.empty((d_in, 0), dtype=torch.float64),
        )
    if kept_set:
        idx_k = torch.tensor(kept_set, dtype=torch.long)
        w_k = (U[:, idx_k], s[idx_k], V[:, idx_k])
    else:
        w_k = (
            torch.empty((d_out, 0), dtype=torch.float64),
            torch.empty((0,), dtype=torch.float64),
            torch.empty((d_in, 0), dtype=torch.float64),
        )
    return w_r, w_k


def orthonormalize_cols(mats: Sequence[Optional[torch.Tensor]], eps: float = 1e-10) -> torch.Tensor:
    valid = [M.to(torch.float64) for M in mats if M is not None and M.numel() > 0 and M.shape[1] > 0]
    if not valid:
        return torch.empty((0, 0), dtype=torch.float64)
    cat = torch.cat(valid, dim=1)
    U, s, _ = torch.linalg.svd(cat, full_matrices=False)
    if s.numel() == 0:
        return torch.empty((cat.shape[0], 0), dtype=torch.float64)
    keep = s > (eps * max(float(s[0]), 1.0))
    return U[:, keep]


def project_out_left(
    U: torch.Tensor, s: torch.Tensor, V: torch.Tensor, Q_excl: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact factor-SVD of (I - Q_excl Q_excl^T) (U diag(s) V^T)."""
    if Q_excl is None or Q_excl.numel() == 0 or Q_excl.shape[1] == 0 or s.numel() == 0:
        return U, s, V
    Q64 = Q_excl.to(torch.float64)
    B_eff = (U - Q64 @ (Q64.T @ U)) * s.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, Vch = torch.linalg.svd(Rb, full_matrices=False)
    return Qb @ Uc, s_new, V @ Vch.T


def pooled_two_seed_basis_module(
    U0p: torch.Tensor,
    s0p: torch.Tensor,
    U1p: torch.Tensor,
    s1p: torch.Tensor,
    k: int = 16,
    Q_excl: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact symmetric pooled top-k basis U_pool from Frobenius-normalized (U0p, s0p) and (U1p, s1p).

    Matches checks_lib.build_pooled_s01_basis bit-exact in float64 (including sign canonicalization).
    """
    n0 = float(torch.linalg.norm(s0p.to(torch.float64)).item())
    n1 = float(torch.linalg.norm(s1p.to(torch.float64)).item())
    parts = []
    if n0 > 1e-15:
        parts.append(U0p.to(torch.float64) * (s0p.to(torch.float64) / n0).unsqueeze(0))
    if n1 > 1e-15:
        parts.append(U1p.to(torch.float64) * (s1p.to(torch.float64) / n1).unsqueeze(0))
    if not parts:
        return torch.empty((int(U0p.shape[0]), 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64)
    F = torch.cat(parts, dim=1)
    Qf, Rf = torch.linalg.qr(F, mode="reduced")
    Uc, sc, _ = torch.linalg.svd(Rf, full_matrices=False)
    U_full = Qf @ Uc
    kk = min(int(k), int(U_full.shape[1]))
    U_k = _canonicalize_signs(U_full[:, :kk])
    if Q_excl is not None and Q_excl.numel() > 0 and Q_excl.shape[1] > 0 and kk > 0:
        orth_err = float((Q_excl.to(torch.float64).T @ U_k).abs().max().item())
        assert orth_err < 1e-10, f"pooled basis not orthogonal to Q_excl: {orth_err}"
    return U_k, sc[:kk]


# ---------------------------------------------------------------------------
# Analysis 1: True dimension per module (RMT, empirical shuffled, cross-seed)
# ---------------------------------------------------------------------------


def spectral_metrics(s: torch.Tensor) -> dict:
    """Compute stable rank, PR, Roy-Vetterli erank, energy erank, and gap ratios."""
    s64 = s.to(torch.float64)
    s64 = s64[s64 > 0]
    r = int(s64.numel())
    if r == 0:
        return {
            "n_pos": 0,
            "energy": 0.0,
            "r_stable": 0.0,
            "pr": 0.0,
            "erank": 0.0,
            "erank_e": 0.0,
            "top1_share": 0.0,
            "top2_share": 0.0,
            "top4_share": 0.0,
            "top8_share": 0.0,
            "gap_1_2": None,
            "gap_2_3": None,
            "gap_4_5": None,
            "gap_8_9": None,
            "s_med_all": 0.0,
            "s_med_tail": 0.0,
            "sv": [],
        }
    s2 = s64 * s64
    energy = float(s2.sum().item())
    s1_sq = float(s2[0].item())
    r_stable = energy / max(s1_sq, 1e-300)
    q = s2 / max(energy, 1e-300)
    pr = 1.0 / max(float((q * q).sum().item()), 1e-300)
    p = s64 / max(float(s64.sum().item()), 1e-300)
    h_amp = -float((p * torch.log(p.clamp_min(1e-300))).sum().item())
    h_ene = -float((q * torch.log(q.clamp_min(1e-300))).sum().item())
    erank = math.exp(h_amp)
    erank_e = math.exp(h_ene)

    def _gap(i: int) -> Optional[float]:
        if r > i and float(s64[i].item()) > 1e-30:
            return float(s64[i - 1].item() / s64[i].item())
        return None

    tail = s64[r // 2 :] if r >= 4 else s64
    return {
        "n_pos": r,
        "energy": energy,
        "r_stable": r_stable,
        "pr": pr,
        "erank": erank,
        "erank_e": erank_e,
        "top1_share": float(q[: min(1, r)].sum().item()),
        "top2_share": float(q[: min(2, r)].sum().item()),
        "top4_share": float(q[: min(4, r)].sum().item()),
        "top8_share": float(q[: min(8, r)].sum().item()),
        "gap_1_2": _gap(1),
        "gap_2_3": _gap(2),
        "gap_4_5": _gap(4),
        "gap_8_9": _gap(8),
        "s_med_all": float(torch.median(s64).item()),
        "s_med_tail": float(torch.median(tail).item()),
        "sv": [float(x) for x in s64.tolist()],
    }


def mp_upper_and_gd_ratios(gamma: float, n_grid: int = 2000) -> dict:
    """Exact single-factor Marchenko-Pastur upper-to-median and Gavish-Donoho ratios for gamma = r / d."""
    g = float(gamma)
    assert 0.0 < g <= 1.0, f"gamma must be in (0, 1], got {g}"
    lam_minus = (1.0 - math.sqrt(g)) ** 2
    lam_plus = (1.0 + math.sqrt(g)) ** 2
    xs = np.linspace(lam_minus, lam_plus, n_grid, dtype=np.float64)
    # MP density f(x) = sqrt((lam_+ - x)(x - lam_-)) / (2 pi g x)
    rad = np.maximum((lam_plus - xs) * (xs - lam_minus), 0.0)
    pdf = np.sqrt(rad) / (2.0 * math.pi * g * np.maximum(xs, 1e-300))
    dx = xs[1] - xs[0]
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * dx)
    cdf = np.concatenate(([0.0], cdf / max(cdf[-1], 1e-300)))
    mu_med = float(np.interp(0.5, cdf, xs))
    mu_q25 = float(np.interp(0.25, cdf, xs))
    # Gavish-Donoho (2014) unknown-noise optimal hard threshold coefficient lambda_*(g)
    # Exact formula: sqrt(2(g+1) + 8g / ((g+1) + sqrt(g^2 + 14g + 1)))
    gd_edge = math.sqrt(2.0 * (g + 1.0) + 8.0 * g / ((g + 1.0) + math.sqrt(g * g + 14.0 * g + 1.0)))
    return {
        "gamma": g,
        "sigma_plus_over_med": math.sqrt(lam_plus / mu_med),
        "sigma_plus_over_tail_med": math.sqrt(lam_plus / mu_q25),
        "gd_over_med": gd_edge / math.sqrt(mu_med),
    }


def _bartlett_upper_tri(df: int, r: int, gen: torch.Generator) -> torch.Tensor:
    """Exact upper-triangular Cholesky factor R of Wishart W_r(df, I_r) via Bartlett's theorem.

    If Z in R^{df x r} has i.i.d. N(0, 1) entries, then Z = Q R with R ~ _bartlett_upper_tri(df, r).
    """
    assert df >= r, f"Bartlett requires df >= r, got df={df}, r={r}"
    R = torch.zeros((r, r), dtype=torch.float64)
    if r > 1:
        upper = torch.randn((r, r), generator=gen, dtype=torch.float64)
        R = torch.triu(upper, diagonal=1)
    # Exact chi_{df - i} diagonal entries via Gamma((df-i)/2, 1/2) using numpy PCG64 seeded from gen
    seed_int = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
    rng = np.random.default_rng(seed_int)
    dfs = np.array([df - i for i in range(r)], dtype=np.float64)
    diag = np.sqrt(rng.chisquare(dfs))
    R[torch.arange(r), torch.arange(r)] = torch.from_numpy(diag)
    return R


def product_wishart_null_stats(
    d_eff: int, r: int, d_in: int, n_draws: int = 200, seed: int = 20261211
) -> dict:
    """Exact finite-sample product-Wishart null ratios for Z_B Z_A (d_eff x r x d_in) via Bartlett."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    r_med_all = []
    r_med_tail = []
    eranks = []
    r_stables = []
    for _ in range(n_draws):
        Rb = _bartlett_upper_tri(d_eff, r, gen)
        Ra = _bartlett_upper_tri(d_in, r, gen)
        sv = torch.linalg.svdvals(Rb @ Ra.T)
        med_all = float(torch.median(sv).item())
        med_tail = float(torch.median(sv[r // 2 :]).item())
        r_med_all.append(float(sv[0].item()) / max(med_all, 1e-300))
        r_med_tail.append(float(sv[0].item()) / max(med_tail, 1e-300))
        sm = spectral_metrics(sv)
        eranks.append(sm["erank"])
        r_stables.append(sm["r_stable"])
    arr_all = np.array(r_med_all, dtype=np.float64)
    arr_tail = np.array(r_med_tail, dtype=np.float64)
    mp = mp_upper_and_gd_ratios(r / float(d_eff))
    return {
        "d_eff": int(d_eff),
        "r": int(r),
        "d_in": int(d_in),
        "n_draws": int(n_draws),
        "pw_q99_over_med_all": float(np.quantile(arr_all, 0.99)),
        "pw_q95_over_med_all": float(np.quantile(arr_all, 0.95)),
        "pw_q99_over_med_tail": float(np.quantile(arr_tail, 0.99)),
        "pw_q95_over_med_tail": float(np.quantile(arr_tail, 0.95)),
        "pw_mean_r_stable": float(np.mean(r_stables)),
        "pw_mean_erank": float(np.mean(eranks)),
        "mp_sigma_plus_over_med": mp["sigma_plus_over_med"],
        "mp_sigma_plus_over_tail_med": mp["sigma_plus_over_tail_med"],
        "gd_over_med": mp["gd_over_med"],
    }


def count_rmt_spikes(s: torch.Tensor, null_stats: dict) -> dict:
    """Count singular values above finite-sample product-Wishart and MP/GD edges."""
    s64 = s.to(torch.float64)
    s64 = s64[s64 > 0]
    r = int(s64.numel())
    if r == 0:
        return {
            "k_rmt_tail": 0,
            "k_rmt_med": 0,
            "k_mp_tail": 0,
            "k_gd_med": 0,
            "edge_pw_tail": 0.0,
            "edge_pw_med": 0.0,
        }
    med_all = float(torch.median(s64).item())
    med_tail = float(torch.median(s64[r // 2 :]).item()) if r >= 4 else med_all
    edge_pw_tail = med_tail * null_stats["pw_q99_over_med_tail"]
    edge_pw_med = med_all * null_stats["pw_q99_over_med_all"]
    edge_mp_tail = med_tail * null_stats["mp_sigma_plus_over_tail_med"]
    edge_gd_med = med_all * null_stats["gd_over_med"]
    return {
        "k_rmt_tail": int((s64 > edge_pw_tail).sum().item()),
        "k_rmt_med": int((s64 > edge_pw_med).sum().item()),
        "k_mp_tail": int((s64 > edge_mp_tail).sum().item()),
        "k_gd_med": int((s64 > edge_gd_med).sum().item()),
        "edge_pw_tail": edge_pw_tail,
        "edge_pw_med": edge_pw_med,
    }


def row_shuffled_factor_null(
    B: torch.Tensor,
    A: torch.Tensor,
    scale: float = 1.0,
    Q_excl: Optional[torch.Tensor] = None,
    n_draws: int = 30,
    seed: int = 20261211,
) -> dict:
    """Weights-only empirical shuffled-factor null: permute rows independently per column of B.

    Uses O(N) Fisher-Yates per-column permutation and exact Gram identity:
      ((I - Q Q^T) B_s)^T ((I - Q Q^T) B_s) = B_s^T B_s - (Q^T B_s)^T (Q^T B_s),
      sigma^2(B_s A) = eigvalsh(R_A @ G_B @ R_A^T).
    """
    B64 = (B.to(torch.float64) * float(scale)).contiguous()
    A64 = A.to(torch.float64)
    _, Ra = torch.linalg.qr(A64.T, mode="reduced")  # [r, r]
    Q64 = (
        Q_excl.to(torch.float64).contiguous()
        if (Q_excl is not None and Q_excl.numel() > 0 and Q_excl.shape[1] > 0)
        else None
    )
    B_np = B64.numpy()
    rng = np.random.default_rng(int(seed))
    top1s = []
    for _ in range(n_draws):
        Bs_np = rng.permuted(B_np, axis=0)
        Bs = torch.from_numpy(Bs_np)
        Gb = Bs.T @ Bs
        if Q64 is not None:
            QtB = Q64.T @ Bs
            Gb = Gb - QtB.T @ QtB
        # Exact squared singular values of ((I - Q Q^T) B_s) @ A
        M = Ra @ Gb @ Ra.T
        M = 0.5 * (M + M.T)
        ev_max = float(torch.linalg.eigvalsh(M)[-1].clamp_min(0.0).item())
        top1s.append(math.sqrt(ev_max))
    arr = np.array(top1s, dtype=np.float64)
    return {
        "n_draws": int(n_draws),
        "q99_sigma1": float(np.quantile(arr, 0.99)),
        "q95_sigma1": float(np.quantile(arr, 0.95)),
        "mean_sigma1": float(np.mean(arr)),
    }


def sample_haar_frame_inner_product(d_eff: int, k1: int, k2: int, gen: torch.Generator) -> torch.Tensor:
    """Exact distribution of Q1^T Q2 in R^{k1 x k2} for independent Haar frames in R^{d_eff}.

    Fix Q1 = [I_{k1}; 0] and draw Q2 = Z (Z^T Z)^{-1/2} where Z = [Z_top; Z_bot], Z_top in R^{k1 x k2},
    and Z_bot^T Z_bot ~ Wishart_{k2}(d_eff - k1, I_{k2}) via Bartlett's decomposition.
    """
    assert d_eff >= k1 + k2, f"Need d_eff >= k1 + k2, got {d_eff} < {k1}+{k2}"
    Z_top = torch.randn((k1, k2), generator=gen, dtype=torch.float64)
    R_bot = _bartlett_upper_tri(d_eff - k1, k2, gen)
    # Gram = Z_top^T Z_top + R_bot^T R_bot (exact Wishart_{k2}(d_eff, I))
    G = Z_top.T @ Z_top + R_bot.T @ R_bot
    evals, evecs = torch.linalg.eigh(G)
    inv_sqrt = evecs @ torch.diag(evals.clamp_min(1e-30).rsqrt()) @ evecs.T
    return Z_top @ inv_sqrt


def cross_seed_gram_spikes(
    U0: torch.Tensor,
    s0: torch.Tensor,
    U1: torch.Tensor,
    s1: torch.Tensor,
    d_eff: int,
    n_draws: int = 100,
    seed: int = 20261211,
) -> dict:
    """Cross-seed shared output spectrum of G_01 = diag(s0) (U0^T U1) diag(s1) vs exact Haar null."""
    r0, r1 = int(s0.numel()), int(s1.numel())
    if r0 == 0 or r1 == 0:
        return {"k_xseed": 0, "edge_q99": 0.0, "r_stable_g01": 0.0, "erank_g01": 0.0, "gamma_1_to_8": []}
    s0_64 = s0.to(torch.float64)
    s1_64 = s1.to(torch.float64)
    G01 = (s0_64.unsqueeze(1) * (U0.to(torch.float64).T @ U1.to(torch.float64))) * s1_64.unsqueeze(0)
    gam = torch.linalg.svdvals(G01)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    null_top1 = []
    for _ in range(n_draws):
        M_null = sample_haar_frame_inner_product(d_eff, r0, r1, gen)
        Gn = (s0_64.unsqueeze(1) * M_null) * s1_64.unsqueeze(0)
        null_top1.append(float(torch.linalg.svdvals(Gn)[0].item()))
    arr = np.array(null_top1, dtype=np.float64)
    q99 = float(np.quantile(arr, 0.99))
    q95 = float(np.quantile(arr, 0.95))
    sm = spectral_metrics(gam)
    return {
        "k_xseed": int((gam > q99).sum().item()),
        "k_xseed_q95": int((gam > q95).sum().item()),
        "edge_q99": q99,
        "edge_q95": q95,
        "r_stable_g01": sm["r_stable"],
        "pr_g01": sm["pr"],
        "erank_g01": sm["erank"],
        "erank_e_g01": sm["erank_e"],
        "gap_1_2": sm["gap_1_2"],
        "gap_4_5": sm["gap_4_5"],
        "gamma_1_to_8": [float(x) for x in gam[: min(8, gam.numel())].tolist()],
    }


# ---------------------------------------------------------------------------
# Analysis 2: Grassmannian principal angles, geodesic distance & Procrustes
# ---------------------------------------------------------------------------


def _canonicalize_signs(Q: torch.Tensor) -> torch.Tensor:
    """Fix arbitrary +/- SVD column sign using the largest-magnitude entry per column."""
    if Q.numel() == 0 or Q.shape[1] == 0:
        return Q
    idx = torch.argmax(Q.abs(), dim=0)
    vals = Q[idx, torch.arange(Q.shape[1])]
    signs = torch.where(vals >= 0, torch.ones_like(vals), -torch.ones_like(vals))
    return Q * signs.unsqueeze(0)


def _ortho_eigenangles(R: torch.Tensor) -> List[float]:
    """Return eigenangles in [0, pi] of an orthogonal matrix (one per conjugate pair / real eig)."""
    eigvals = torch.linalg.eigvals(R.to(torch.complex128))
    angles = torch.angle(eigvals).abs().to(torch.float64)
    return sorted([float(a) for a in angles.tolist()])


def principal_angles_and_procrustes(QA: torch.Tensor, QB: torch.Tensor) -> dict:
    """Exact dual cosine/sine Bjorck-Golub principal angles, geodesic distance, and Procrustes rotations.

    Supports both equal rank (kA == kB) and asymmetric subspace containment (kA <= kB).
    """
    A = _canonicalize_signs(QA.to(torch.float64))
    B = _canonicalize_signs(QB.to(torch.float64))
    kA, kB = int(A.shape[1]), int(B.shape[1])
    k = min(kA, kB)
    if k == 0:
        return {"k": 0, "kA": kA, "kB": kB}
    # Ensure first arg has the smaller rank for sine residual computation
    swapped = False
    if kA > kB:
        A, B = B, A
        kA, kB = kB, kA
        swapped = True

    M = A.T @ B  # [kA, kB]
    Um, c, Vmt = torch.linalg.svd(M, full_matrices=False)  # Um: [kA, kA], c: [kA], Vmt: [kA, kB]
    c_clamped = c.clamp(0.0, 1.0)
    thresh = 1.0 / math.sqrt(2.0)
    thetas = torch.empty(k, dtype=torch.float64)
    need_sine = bool((c_clamped > thresh).any().item())
    if need_sine:
        # Residual of smaller subspace A orthogonal to B: A - B @ (B^T A) = A - B @ M^T
        res = A - B @ M.T  # [d, kA]
        s_res = torch.linalg.svdvals(res).clamp(0.0, 1.0)
        s_res_asc = torch.flip(s_res, dims=[0])  # smallest sine corresponds to largest cosine
        for i in range(k):
            if float(c_clamped[i].item()) > thresh:
                thetas[i] = math.asin(float(s_res_asc[i].item()))
            else:
                thetas[i] = math.acos(float(c_clamped[i].item()))
    else:
        thetas = torch.acos(c_clamped)

    thetas, _ = torch.sort(thetas)
    d_gr = float(torch.linalg.norm(thetas).item())
    d_gr_max = (math.pi / 2.0) * math.sqrt(float(k))
    d_gr_norm = d_gr / d_gr_max
    cos_t = torch.cos(thetas)
    sim_proj = float((cos_t * cos_t).mean().item())
    mean_cos = float(cos_t.mean().item())
    d_proc = math.sqrt(max(0.0, 2.0 * float((1.0 - cos_t).sum().item())))

    out = {
        "k": k,
        "kA": kB if swapped else kA,
        "kB": kA if swapped else kB,
        "thetas_rad": [float(x) for x in thetas.tolist()],
        "thetas_deg": [float(math.degrees(x)) for x in thetas.tolist()],
        "theta_min_deg": float(math.degrees(float(thetas[0].item()))),
        "theta_max_deg": float(math.degrees(float(thetas[-1].item()))),
        "d_gr": d_gr,
        "d_gr_norm": d_gr_norm,
        "sim_proj": sim_proj,
        "mean_cos": mean_cos,
        "d_proc": d_proc,
    }

    if kA == kB:
        # Within-k Orthogonal & Special-Orthogonal Procrustes R* = argmin ||A R - B||_F
        R_star = Um @ Vmt  # [k, k]
        det_r = float(torch.linalg.det(R_star).item())
        Um_so = Um.clone()
        if det_r < 0.0:
            Um_so[:, -1] = -Um_so[:, -1]
        R_so = Um_so @ Vmt
        in_plane_deg = [math.degrees(a) for a in _ortho_eigenangles(R_so)]

        # Ambient minimal-geodesic rotation W_min in span(A, B) and ordered-frame W_ordered = W_min @ R_lift
        cat = torch.cat([A, B], dim=1)  # [d, 2k]
        Ue, se, _ = torch.linalg.svd(cat, full_matrices=False)
        keep = se > (1e-12 * max(float(se[0].item()), 1.0))
        E = Ue[:, keep]  # [d, m], m <= 2k
        m = int(E.shape[1])
        PA = E.T @ A  # [m, k]
        PB = E.T @ B  # [m, k]

        # Canonical Bjorck-Golub vectors in E-coordinates: u_i = PA @ Um[:, i], v_i = PB @ Vm[:, i]
        # W_min maps u_i -> v_i via 2D rotation by theta_i in span(u_i, w_i)
        Vm = Vmt.T
        U_can = PA @ Um  # [m, k]
        V_can = PB @ Vm  # [m, k]
        W_min = torch.eye(m, dtype=torch.float64)
        for i in range(k):
            th = float(thetas[i].item())
            if th < 1e-12:
                continue
            ui = U_can[:, i]
            vi = V_can[:, i]
            w_raw = vi - math.cos(th) * ui
            wn = float(torch.linalg.norm(w_raw).item())
            if wn < 1e-12:
                continue
            wi = w_raw / wn
            # Planar rotation in (ui, wi) plane:
            # u -> cos(th) u + sin(th) w,  w -> -sin(th) u + cos(th) w
            c_i, s_i = math.cos(th), math.sin(th)
            delta = (
                (c_i - 1.0) * (torch.outer(ui, ui) + torch.outer(wi, wi))
                + s_i * (torch.outer(wi, ui) - torch.outer(ui, wi))
            )
            W_min = W_min + delta

        R_lift = PA @ R_star @ PA.T + (torch.eye(m, dtype=torch.float64) - PA @ PA.T)
        W_ordered = W_min @ R_lift
        w_ord_deg = [math.degrees(a) for a in _ortho_eigenangles(W_ordered)]
        # Keep the top-k non-trivial rotation angles (pairing conjugate eigenvalues)
        out["procrustes_det_neg"] = det_r < 0.0
        out["in_plane_so_angles_deg"] = in_plane_deg
        out["ambient_ordered_angles_deg"] = w_ord_deg
        out["ambient_ordered_max_deg"] = max(w_ord_deg) if w_ord_deg else 0.0
        out["ambient_ordered_mean_deg"] = float(np.mean(w_ord_deg)) if w_ord_deg else 0.0

    return out


def haar_grassmann_null(d_eff: int, kA: int, kB: int, n_draws: int = 200, seed: int = 20261211) -> dict:
    """Exact Haar-random Grassmannian null for (kA, kB) subspaces in R^{d_eff}."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    k = min(kA, kB)
    d_gr_max = (math.pi / 2.0) * math.sqrt(float(k))
    d_grs, d_norms, sims, th_mins, th_maxs = [], [], [], [], []
    for _ in range(n_draws):
        M = sample_haar_frame_inner_product(d_eff, kA, kB, gen)
        c = torch.linalg.svdvals(M).clamp(0.0, 1.0)
        th = torch.sort(torch.acos(c)).values
        d_gr = float(torch.linalg.norm(th).item())
        d_grs.append(d_gr)
        d_norms.append(d_gr / d_gr_max)
        sims.append(float((c * c).mean().item()))
        th_mins.append(math.degrees(float(th[0].item())))
        th_maxs.append(math.degrees(float(th[-1].item())))
    return {
        "d_eff": int(d_eff),
        "kA": int(kA),
        "kB": int(kB),
        "n_draws": int(n_draws),
        "d_gr_mean": float(np.mean(d_grs)),
        "d_gr_norm_mean": float(np.mean(d_norms)),
        "d_gr_norm_q05": float(np.quantile(d_norms, 0.05)),
        "d_gr_norm_q01": float(np.quantile(d_norms, 0.01)),
        "sim_proj_mean": float(np.mean(sims)),
        "theta_min_mean_deg": float(np.mean(th_mins)),
        "theta_min_q05_deg": float(np.quantile(th_mins, 0.05)),
        "theta_max_mean_deg": float(np.mean(th_maxs)),
    }


# ---------------------------------------------------------------------------
# Analysis 3: Exact Factored 4-Way Tensor (HOSVD, Tucker HOOI, CP-ALS, Nulls)
# ---------------------------------------------------------------------------


@dataclass
class FactoredTensor4D:
    """4-way tensor T[l, m, :, :] = B[l][m] @ A[l][m] (exact rank-r slices, float64)."""

    L: int
    M: int
    d_out: int
    d_in: int
    B: List[List[torch.Tensor]]  # B[l][m]: [d_out, r_{l,m}]
    A: List[List[torch.Tensor]]  # A[l][m]: [r_{l,m}, d_in]

    def total_norm_sq(self) -> float:
        tot = 0.0
        for l in range(self.L):
            for m in range(self.M):
                b, a = self.B[l][m], self.A[l][m]
                if b.shape[1] == 0:
                    continue
                tot += float(((b.T @ b) * (a @ a.T)).sum().item())
        return max(tot, 0.0)

    def unit_normalized_copy(self) -> "FactoredTensor4D":
        B_new: List[List[torch.Tensor]] = []
        A_new: List[List[torch.Tensor]] = []
        for l in range(self.L):
            b_row, a_row = [], []
            for m in range(self.M):
                b, a = self.B[l][m], self.A[l][m]
                if b.shape[1] == 0:
                    b_row.append(b.clone())
                    a_row.append(a.clone())
                    continue
                n2 = float(((b.T @ b) * (a @ a.T)).sum().item())
                n = math.sqrt(max(n2, 0.0))
                if n > 1e-30:
                    b_row.append(b / n)
                else:
                    b_row.append(b.clone())
                a_row.append(a.clone())
            B_new.append(b_row)
            A_new.append(a_row)
        return FactoredTensor4D(self.L, self.M, self.d_out, self.d_in, B_new, A_new)

    def _mode_basis_matrix_free(
        self,
        is_out: bool,
        max_rank: int,
        n_power: int = 3,
        seed: int = 20261211,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast exact/randomized top-k Mode-3 (is_out=True) or Mode-4 (is_out=False) singular basis.

        Uses exact operator M_3(Q) = sum_{l,m} B_{l,m} (A_{l,m} A_{l,m}^T) (B_{l,m}^T Q) and
        M_4(Q) = sum_{l,m} A_{l,m}^T (B_{l,m}^T B_{l,m}) (A_{l,m} Q) with zero factor_svd calls.
        """
        d = self.d_out if is_out else self.d_in
        # Precompute small r x r Grams per slice
        grams = []
        n_cols = 0
        for l in range(self.L):
            for m in range(self.M):
                b, a = self.B[l][m], self.A[l][m]
                if b.shape[1] == 0:
                    continue
                n_cols += int(b.shape[1])
                if is_out:
                    grams.append((b, a @ a.T))
                else:
                    grams.append((a.T, b.T @ b))
        if n_cols == 0:
            return torch.empty((d, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64)

        k_keep = min(max_rank, d, n_cols)
        # Small exact path when d <= 256 (unit tests & tiny tensors)
        if d <= 256:
            M_full = torch.zeros((d, d), dtype=torch.float64)
            for F, G_small in grams:
                M_full.add_(F @ G_small @ F.T)
            M_full = 0.5 * (M_full + M_full.T)
            ev, U = torch.linalg.eigh(M_full)
            ev_desc = torch.flip(ev, dims=[0]).clamp_min(0.0)
            ev_desc = torch.where(ev_desc > 1e-14 * max(float(ev_desc[0].item()), 1e-30), ev_desc, torch.zeros_like(ev_desc))
            U_desc = torch.flip(U, dims=[1])
            return U_desc[:, :k_keep], torch.sqrt(ev_desc)

        # Matrix-free subspace iteration (exact to <1e-10 on top modes, <20 MB RAM)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        p = min(k_keep + 24, d, n_cols)
        Omega = torch.randn((d, p), generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(Omega, mode="reduced")
        for _ in range(n_power):
            Y = torch.zeros_like(Q)
            for F, G_small in grams:
                Y.add_(F @ (G_small @ (F.T @ Q)))
            Q, _ = torch.linalg.qr(Y, mode="reduced")
        # Rayleigh-Ritz on p x p projected Gram: H = Q^T M Q
        H = torch.zeros((Q.shape[1], Q.shape[1]), dtype=torch.float64)
        for F, G_small in grams:
            QtF = Q.T @ F
            H.add_(QtF @ G_small @ QtF.T)
        H = 0.5 * (H + H.T)
        ev, Uh = torch.linalg.eigh(H)
        ev_desc = torch.flip(ev, dims=[0]).clamp_min(0.0)
        ev_desc = torch.where(ev_desc > 1e-14 * max(float(ev_desc[0].item()), 1e-30), ev_desc, torch.zeros_like(ev_desc))
        Uh_desc = torch.flip(Uh, dims=[1])
        sv = torch.sqrt(ev_desc)
        U_top = Q @ Uh_desc[:, :k_keep]
        return U_top, sv

    def hosvd(self, max_out_rank: int = 32, max_in_rank: int = 32, n_power: int = 3) -> dict:
        """Fast matrix-free Mode-1, Mode-2, Mode-3, and Mode-4 HOSVD bases and spectra."""
        # Mode 1 Gram: [L, L]
        G1 = torch.zeros((self.L, self.L), dtype=torch.float64)
        for m in range(self.M):
            for l1 in range(self.L):
                b1, a1 = self.B[l1][m], self.A[l1][m]
                if b1.shape[1] == 0:
                    continue
                for l2 in range(l1, self.L):
                    b2, a2 = self.B[l2][m], self.A[l2][m]
                    if b2.shape[1] == 0:
                        continue
                    v = float(((b1.T @ b2) * (a1 @ a2.T)).sum().item())
                    G1[l1, l2] += v
                    if l2 != l1:
                        G1[l2, l1] += v
        ev1, U1 = torch.linalg.eigh(G1)
        ev1_desc = torch.flip(ev1, dims=[0]).clamp_min(0.0)
        ev1_desc = torch.where(ev1_desc > 1e-14 * max(float(ev1_desc[0].item()), 1e-30), ev1_desc, torch.zeros_like(ev1_desc))
        s1 = torch.sqrt(ev1_desc)
        U1 = torch.flip(U1, dims=[1])

        # Mode 2 Gram: [M, M]
        G2 = torch.zeros((self.M, self.M), dtype=torch.float64)
        for l in range(self.L):
            for m1 in range(self.M):
                b1, a1 = self.B[l][m1], self.A[l][m1]
                if b1.shape[1] == 0:
                    continue
                for m2 in range(m1, self.M):
                    b2, a2 = self.B[l][m2], self.A[l][m2]
                    if b2.shape[1] == 0:
                        continue
                    v = float(((b1.T @ b2) * (a1 @ a2.T)).sum().item())
                    G2[m1, m2] += v
                    if m2 != m1:
                        G2[m2, m1] += v
        ev2, U2 = torch.linalg.eigh(G2)
        ev2_desc = torch.flip(ev2, dims=[0]).clamp_min(0.0)
        ev2_desc = torch.where(ev2_desc > 1e-14 * max(float(ev2_desc[0].item()), 1e-30), ev2_desc, torch.zeros_like(ev2_desc))
        s2 = torch.sqrt(ev2_desc)
        U2 = torch.flip(U2, dims=[1])

        U3, s3 = self._mode_basis_matrix_free(is_out=True, max_rank=max_out_rank, n_power=n_power)
        U4, s4 = self._mode_basis_matrix_free(is_out=False, max_rank=max_in_rank, n_power=n_power)

        return {
            "U1": U1,
            "s1": s1,
            "U2": U2,
            "s2": s2,
            "U3": U3,
            "s3": s3,
            "U4": U4,
            "s4": s4,
            "mode_metrics": {
                "mode1_layer": spectral_metrics(s1),
                "mode2_proj": spectral_metrics(s2),
                "mode3_out": spectral_metrics(s3[: min(64, s3.numel())]),
                "mode4_in": spectral_metrics(s4[: min(64, s4.numel())]),
            },
        }

    def project_onto_tucker(
        self, U1: torch.Tensor, U2: torch.Tensor, U3: torch.Tensor, U4: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        """Compute core G = T x1 U1^T x2 U2^T x3 U3^T x4 U4^T and exact R^2 = ||G||_F^2 / ||T||_F^2."""
        norm_sq = self.total_norm_sq()
        if norm_sq <= 1e-30:
            return torch.zeros((U1.shape[1], U2.shape[1], U3.shape[1], U4.shape[1]), dtype=torch.float64), 0.0
        r3, r4 = int(U3.shape[1]), int(U4.shape[1])
        P = torch.zeros((self.L, self.M, r3, r4), dtype=torch.float64)
        for l in range(self.L):
            for m in range(self.M):
                b, a = self.B[l][m], self.A[l][m]
                if b.shape[1] == 0:
                    continue
                P[l, m] = (U3.T @ b) @ (a @ U4)
        G = torch.einsum("la,mb,lmij->abij", U1, U2, P)
        r2 = float((G * G).sum().item()) / norm_sq
        return G, min(max(r2, 0.0), 1.0)

    def fit_tucker_hooi(
        self,
        ranks: Tuple[int, int, int, int],
        hosvd_cache: Optional[dict] = None,
        max_iter: int = 20,
        tol: float = 1e-5,
    ) -> dict:
        """Exact factored Higher-Order Orthogonal Iteration (HOOI)."""
        r1 = min(int(ranks[0]), self.L)
        r2 = min(int(ranks[1]), self.M)
        r3 = min(int(ranks[2]), self.d_out)
        r4 = min(int(ranks[3]), self.d_in)
        norm_sq = self.total_norm_sq()
        if norm_sq <= 1e-30:
            return {"ranks": [r1, r2, r3, r4], "r2": 0.0, "iters": 0}

        if hosvd_cache is None:
            hosvd_cache = self.hosvd(max_out_rank=max(r3, 32), max_in_rank=max(r4, 32))
        U1 = hosvd_cache["U1"][:, :r1].clone()
        U2 = hosvd_cache["U2"][:, :r2].clone()
        U3 = hosvd_cache["U3"][:, : min(r3, hosvd_cache["U3"].shape[1])].clone()
        U4 = hosvd_cache["U4"][:, : min(r4, hosvd_cache["U4"].shape[1])].clone()
        r3_eff, r4_eff = int(U3.shape[1]), int(U4.shape[1])

        def _tall_top_left_vecs(W: torch.Tensor, k_req: int) -> torch.Tensor:
            """Fast exact top-k left singular vectors of tall W [d, c] (c << d) via Gram eigh + QR."""
            d_w, c_w = int(W.shape[0]), int(W.shape[1])
            if c_w >= d_w:
                U_f, _, _ = torch.linalg.svd(W, full_matrices=False)
                return U_f[:, :k_req]
            G_w = W.T @ W
            ev, evec = torch.linalg.eigh(G_w)
            idx = torch.argsort(ev, descending=True)[:k_req]
            ev_k = ev[idx].clamp_min(0.0)
            pos = ev_k > (1e-24 * max(float(ev_k[0].item()), 1e-30))
            if int(pos.sum().item()) < k_req:
                U_f, _, _ = torch.linalg.svd(W, full_matrices=False)
                return U_f[:, :k_req]
            U_raw = (W @ evec[:, idx]) / torch.sqrt(ev_k).unsqueeze(0)
            U_q, _ = torch.linalg.qr(U_raw, mode="reduced")
            return U_q

        _, prev_r2 = self.project_onto_tucker(U1, U2, U3, U4)
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            # Update U3: contract modes 1, 2, 4 -> W3 of shape [d_out, r1 * r2 * r4_eff]
            W3 = torch.zeros((self.d_out, r1 * r2 * r4_eff), dtype=torch.float64)
            for l in range(self.L):
                u1_l = U1[l]  # [r1]
                for m in range(self.M):
                    b, a = self.B[l][m], self.A[l][m]
                    if b.shape[1] == 0:
                        continue
                    coef = torch.outer(u1_l, U2[m]).reshape(r1 * r2)  # [r1*r2]
                    a4 = a @ U4  # [r, r4_eff]
                    # b @ (a4 ⊗ coef): shape [d_out, r1*r2*r4_eff] via single small matmul
                    rhs = (coef.unsqueeze(0).unsqueeze(2) * a4.unsqueeze(1)).reshape(b.shape[1], r1 * r2 * r4_eff)
                    W3.add_(b @ rhs)
            U3 = _tall_top_left_vecs(W3, r3_eff)
            del W3

            # Update U4: contract modes 1, 2, 3 -> W4 of shape [d_in, r1 * r2 * r3_eff]
            W4 = torch.zeros((self.d_in, r1 * r2 * r3_eff), dtype=torch.float64)
            for l in range(self.L):
                u1_l = U1[l]
                for m in range(self.M):
                    b, a = self.B[l][m], self.A[l][m]
                    if b.shape[1] == 0:
                        continue
                    coef = torch.outer(u1_l, U2[m]).reshape(r1 * r2)
                    b3 = b.T @ U3  # [r, r3_eff]
                    rhs = (coef.unsqueeze(0).unsqueeze(2) * b3.unsqueeze(1)).reshape(a.shape[0], r1 * r2 * r3_eff)
                    W4.add_(a.T @ rhs)
            U4 = _tall_top_left_vecs(W4, r4_eff)
            del W4

            # Compute small projected tensor P[l, m, i, j] = (U3^T B) (A U4)
            P = torch.zeros((self.L, self.M, r3_eff, r4_eff), dtype=torch.float64)
            for l in range(self.L):
                for m in range(self.M):
                    b, a = self.B[l][m], self.A[l][m]
                    if b.shape[1] == 0:
                        continue
                    P[l, m] = (U3.T @ b) @ (a @ U4)

            # Update U1: contract mode 2 with U2 -> [L, r2 * r3_eff * r4_eff]
            W1 = torch.einsum("mb,lmij->lbij", U2, P).reshape(self.L, -1)
            U1_new, _, _ = torch.linalg.svd(W1, full_matrices=False)
            U1 = U1_new[:, :r1]

            # Update U2: contract mode 1 with U1 -> [M, r1 * r3_eff * r4_eff]
            W2 = torch.einsum("la,lmij->maij", U1, P).reshape(self.M, -1)
            U2_new, _, _ = torch.linalg.svd(W2, full_matrices=False)
            U2 = U2_new[:, :r2]

            G = torch.einsum("la,mb,lmij->abij", U1, U2, P)
            cur_r2 = min(max(float((G * G).sum().item()) / norm_sq, 0.0), 1.0)
            if abs(cur_r2 - prev_r2) < tol:
                prev_r2 = cur_r2
                break
            prev_r2 = cur_r2

        return {
            "ranks": [r1, r2, r3_eff, r4_eff],
            "r2": prev_r2,
            "iters": iters,
            "U1": U1,
            "U2": U2,
            "U3": U3,
            "U4": U4,
        }

    def fit_cp_als(
        self,
        rank: int,
        n_restarts: int = 3,
        max_iter: int = 100,
        ridge: float = 1e-10,
        tol: float = 1e-5,
        seed: int = 20261211,
        hosvd_cache: Optional[dict] = None,
    ) -> dict:
        """Exact factored CP-ALS (zero dense tensor materialization)."""
        R = int(rank)
        norm_sq = self.total_norm_sq()
        if norm_sq <= 1e-30:
            return {"rank": R, "r2_best": 0.0, "r2_median": 0.0, "restarts": []}

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        best = None
        r2_list = []
        eye_R = torch.eye(R, dtype=torch.float64) * float(ridge)

        def _norm_cols(F: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            norms = torch.linalg.norm(F, dim=0).clamp_min(1e-30)
            return F / norms.unsqueeze(0), norms

        for rs in range(n_restarts):
            if rs == 0 and hosvd_cache is not None:
                def _pad_init(U: torch.Tensor, d: int) -> torch.Tensor:
                    k_av = min(R, int(U.shape[1]))
                    F = torch.randn((d, R), generator=gen, dtype=torch.float64)
                    if k_av > 0:
                        F[:, :k_av] = U[:, :k_av]
                    F, _ = _norm_cols(F)
                    return F

                F1 = _pad_init(hosvd_cache["U1"], self.L)
                F2 = _pad_init(hosvd_cache["U2"], self.M)
                F3 = _pad_init(hosvd_cache["U3"], self.d_out)
                F4 = _pad_init(hosvd_cache["U4"], self.d_in)
            else:
                F1, _ = _norm_cols(torch.randn((self.L, R), generator=gen, dtype=torch.float64))
                F2, _ = _norm_cols(torch.randn((self.M, R), generator=gen, dtype=torch.float64))
                F3, _ = _norm_cols(torch.randn((self.d_out, R), generator=gen, dtype=torch.float64))
                F4, _ = _norm_cols(torch.randn((self.d_in, R), generator=gen, dtype=torch.float64))

            lam = torch.ones(R, dtype=torch.float64)
            prev_r2 = -1.0
            iters = 0

            # Precompute slice projections; updated whenever F3 or F4 changes
            F3TB = [[self.B[l][m].T @ F3 for m in range(self.M)] for l in range(self.L)]  # [r, R]
            AF4 = [[self.A[l][m] @ F4 for m in range(self.M)] for l in range(self.L)]  # [r, R]

            for it in range(1, max_iter + 1):
                iters = it
                G1 = F1.T @ F1
                G2 = F2.T @ F2
                G3 = F3.T @ F3
                G4 = F4.T @ F4

                # Inner product table S[l, m, k] = dot(F3TB[l][m][:, k], AF4[l][m][:, k])
                S = torch.zeros((self.L, self.M, R), dtype=torch.float64)
                for l in range(self.L):
                    for m in range(self.M):
                        if F3TB[l][m].shape[0] > 0:
                            S[l, m] = (F3TB[l][m] * AF4[l][m]).sum(dim=0)

                # Mode 1
                M1 = torch.einsum("mk,lmk->lk", F2, S)  # [L, R]
                F1_new = torch.linalg.solve((G2 * G3 * G4 + eye_R), M1.T).T
                F1, lam = _norm_cols(F1_new)
                G1 = F1.T @ F1

                # Mode 2
                M2 = torch.einsum("lk,lmk->mk", F1, S)  # [M, R]
                F2_new = torch.linalg.solve((G1 * G3 * G4 + eye_R), M2.T).T
                F2, lam = _norm_cols(F2_new)
                G2 = F2.T @ F2

                # Mode 3
                M3 = torch.zeros((self.d_out, R), dtype=torch.float64)
                for l in range(self.L):
                    for m in range(self.M):
                        b = self.B[l][m]
                        if b.shape[1] == 0:
                            continue
                        w = F1[l] * F2[m]  # [R]
                        M3.add_(b @ (AF4[l][m] * w.unsqueeze(0)))
                F3_new = torch.linalg.solve((G1 * G2 * G4 + eye_R), M3.T).T
                F3, lam = _norm_cols(F3_new)
                G3 = F3.T @ F3
                F3TB = [[self.B[l][m].T @ F3 for m in range(self.M)] for l in range(self.L)]

                # Mode 4
                M4 = torch.zeros((self.d_in, R), dtype=torch.float64)
                for l in range(self.L):
                    for m in range(self.M):
                        a = self.A[l][m]
                        if a.shape[0] == 0:
                            continue
                        w = F1[l] * F2[m]
                        M4.add_(a.T @ (F3TB[l][m] * w.unsqueeze(0)))
                F4_new = torch.linalg.solve((G1 * G2 * G3 + eye_R), M4.T).T
                F4, lam = _norm_cols(F4_new)
                G4 = F4.T @ F4
                AF4 = [[self.A[l][m] @ F4 for m in range(self.M)] for l in range(self.L)]

                # Exact fit
                inner = 0.0
                for l in range(self.L):
                    for m in range(self.M):
                        if F3TB[l][m].shape[0] == 0:
                            continue
                        s_lm = (F3TB[l][m] * AF4[l][m]).sum(dim=0)
                        inner += float((lam * F1[l] * F2[m] * s_lm).sum().item())
                norm_hat_sq = float(((torch.outer(lam, lam)) * G1 * G2 * G3 * G4).sum().item())
                resid_sq = max(0.0, norm_sq - 2.0 * inner + norm_hat_sq)
                cur_r2 = max(0.0, 1.0 - resid_sq / norm_sq)
                if prev_r2 >= 0.0 and abs(cur_r2 - prev_r2) < tol:
                    prev_r2 = cur_r2
                    break
                prev_r2 = cur_r2

            # Sort components by descending |lam|
            order = torch.argsort(lam.abs(), descending=True)
            lam = lam[order]
            F1, F2, F3, F4 = F1[:, order], F2[:, order], F3[:, order], F4[:, order]
            r2_list.append(prev_r2)
            cand = {
                "r2": prev_r2,
                "iters": iters,
                "lam": lam,
                "F1": F1,
                "F2": F2,
                "F3": F3,
                "F4": F4,
            }
            if best is None or prev_r2 > best["r2"]:
                best = cand

        assert best is not None
        return {
            "rank": R,
            "r2_best": float(best["r2"]),
            "r2_median": float(np.median(r2_list)),
            "r2_all": [float(x) for x in r2_list],
            "iters_best": int(best["iters"]),
            "lam": [float(x) for x in best["lam"].tolist()],
            "F1": best["F1"],
            "F2": best["F2"],
            "F3": best["F3"],
            "F4": best["F4"],
        }


# ---------------------------------------------------------------------------
# Analysis 3 Nulls & Factor Congruence
# ---------------------------------------------------------------------------


def null3a_desync_layer_perm(tensor: FactoredTensor4D, seed: int) -> FactoredTensor4D:
    """Null 3A: independently permute layer index per projection type m (breaks Mode-1 x Mode-2 sync)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    perms = [torch.randperm(tensor.L, generator=gen).tolist() for _ in range(tensor.M)]
    B_new = [[tensor.B[perms[m][l]][m] for m in range(tensor.M)] for l in range(tensor.L)]
    A_new = [[tensor.A[perms[m][l]][m] for m in range(tensor.M)] for l in range(tensor.L)]
    return FactoredTensor4D(tensor.L, tensor.M, tensor.d_out, tensor.d_in, B_new, A_new)


def precompute_null3b_coords(tensor: FactoredTensor4D, rotate_input: bool = True, symmetric_out_in: bool = False) -> dict:
    """Precompute layer-local orthonormal coordinates (C_b, C_a) once across many Null 3B draws."""
    Cb_layers: List[Tuple[int, List[torch.Tensor]]] = []
    Ca_layers: List[Tuple[int, List[torch.Tensor]]] = []
    slice_ranks = [[int(tensor.B[l][m].shape[1]) for m in range(tensor.M)] for l in range(tensor.L)]
    slice_norms = [
        [
            math.sqrt(max(float(((tensor.B[l][m].T @ tensor.B[l][m]) * (tensor.A[l][m] @ tensor.A[l][m].T)).sum().item()), 0.0))
            if tensor.B[l][m].shape[1] > 0
            else 0.0
            for m in range(tensor.M)
        ]
        for l in range(tensor.L)
    ]
    for l in range(tensor.L):
        non_empty_b = [tensor.B[l][m] for m in range(tensor.M) if tensor.B[l][m].shape[1] > 0]
        if non_empty_b:
            Q_orig_b, _ = torch.linalg.qr(torch.cat(non_empty_b, dim=1), mode="reduced")
            p_b = int(Q_orig_b.shape[1])
            cb_row = [Q_orig_b.T @ tensor.B[l][m] if tensor.B[l][m].shape[1] > 0 else torch.empty((0, 0), dtype=torch.float64) for m in range(tensor.M)]
            Cb_layers.append((p_b, cb_row))
        else:
            Cb_layers.append((0, []))

        if (not symmetric_out_in) and rotate_input:
            non_empty_a = [tensor.A[l][m].T for m in range(tensor.M) if tensor.A[l][m].shape[0] > 0]
            if non_empty_a:
                Q_orig_a, _ = torch.linalg.qr(torch.cat(non_empty_a, dim=1), mode="reduced")
                p_a = int(Q_orig_a.shape[1])
                ca_row = [Q_orig_a.T @ tensor.A[l][m].T if tensor.A[l][m].shape[0] > 0 else torch.empty((0, 0), dtype=torch.float64) for m in range(tensor.M)]
                Ca_layers.append((p_a, ca_row))
            else:
                Ca_layers.append((0, []))
        else:
            Ca_layers.append((0, []))
    return {
        "L": tensor.L,
        "M": tensor.M,
        "d_out": tensor.d_out,
        "d_in": tensor.d_in,
        "slice_ranks": slice_ranks,
        "slice_norms": slice_norms,
        "Cb": Cb_layers,
        "Ca": Ca_layers,
    }


def null3b_per_layer_haar_rotation(
    tensor: Optional[FactoredTensor4D],
    seed: int,
    rotate_input: bool = True,
    symmetric_out_in: bool = False,
    precomp: Optional[dict] = None,
) -> FactoredTensor4D:
    """Null 3B: independent Haar orthogonal rotation Q_l (and R_l) per layer preserving exact slice spectra.

    Can run from `precomp` alone (tensor=None) so the original tensor can be freed first to halve peak RAM.
    """
    if precomp is None:
        assert tensor is not None
        precomp = precompute_null3b_coords(tensor, rotate_input=rotate_input, symmetric_out_in=symmetric_out_in)
    L, M, d_out, d_in = int(precomp["L"]), int(precomp["M"]), int(precomp["d_out"]), int(precomp["d_in"])
    slice_ranks = precomp["slice_ranks"]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    B_new: List[List[torch.Tensor]] = []
    A_new: List[List[torch.Tensor]] = []

    for l in range(L):
        p_b, cb_row = precomp["Cb"][l]
        if p_b > 0:
            Z_b = torch.randn((d_out, p_b), generator=gen, dtype=torch.float32)
            Q_f32, _ = torch.linalg.qr(Z_b, mode="reduced")
            Q_rand_b = Q_f32.to(torch.float64)
            L_w = torch.linalg.cholesky(Q_rand_b.T @ Q_rand_b)
            Q_rand_b = torch.linalg.solve_triangular(L_w, Q_rand_b.T, upper=False).T
            b_row = [Q_rand_b @ cb_row[m] if slice_ranks[l][m] > 0 else torch.empty((d_out, 0), dtype=torch.float64) for m in range(M)]
        else:
            b_row = [torch.empty((d_out, 0), dtype=torch.float64) for _ in range(M)]

        if symmetric_out_in:
            a_row = [b_row[m].T for m in range(M)]
        elif rotate_input:
            p_a, ca_row = precomp["Ca"][l]
            if p_a > 0:
                Z_a = torch.randn((d_in, p_a), generator=gen, dtype=torch.float32)
                Qa_f32, _ = torch.linalg.qr(Z_a, mode="reduced")
                Q_rand_a = Qa_f32.to(torch.float64)
                La_w = torch.linalg.cholesky(Q_rand_a.T @ Q_rand_a)
                Q_rand_a = torch.linalg.solve_triangular(La_w, Q_rand_a.T, upper=False).T
                a_row = [(Q_rand_a @ ca_row[m]).T if slice_ranks[l][m] > 0 else torch.empty((0, d_in), dtype=torch.float64) for m in range(M)]
            else:
                a_row = [torch.empty((0, d_in), dtype=torch.float64) for _ in range(M)]
        else:
            assert tensor is not None
            a_row = list(tensor.A[l])

        B_new.append(b_row)
        A_new.append(a_row)

    return FactoredTensor4D(L, M, d_out, d_in, B_new, A_new)


def null3c_matched_norm_random_lora(
    tensor: Optional[FactoredTensor4D],
    seed: int,
    symmetric_out_in: bool = False,
    precomp: Optional[dict] = None,
) -> FactoredTensor4D:
    """Null 3C: matched-norm random rank-r LoRA slices (can run from precomp alone with tensor=None)."""
    if precomp is not None:
        L, M, d_out, d_in = int(precomp["L"]), int(precomp["M"]), int(precomp["d_out"]), int(precomp["d_in"])
        slice_ranks = precomp["slice_ranks"]
        slice_norms = precomp["slice_norms"]
    else:
        assert tensor is not None
        L, M, d_out, d_in = tensor.L, tensor.M, tensor.d_out, tensor.d_in
        slice_ranks = [[int(tensor.B[l][m].shape[1]) for m in range(M)] for l in range(L)]
        slice_norms = [
            [
                math.sqrt(max(float(((tensor.B[l][m].T @ tensor.B[l][m]) * (tensor.A[l][m] @ tensor.A[l][m].T)).sum().item()), 0.0))
                if tensor.B[l][m].shape[1] > 0
                else 0.0
                for m in range(M)
            ]
            for l in range(L)
        ]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    B_new: List[List[torch.Tensor]] = []
    A_new: List[List[torch.Tensor]] = []
    for l in range(L):
        b_row, a_row = [], []
        for m in range(M):
            r = slice_ranks[l][m]
            if r == 0:
                b_row.append(torch.empty((d_out, 0), dtype=torch.float64))
                a_row.append(torch.empty((0, d_in), dtype=torch.float64))
                continue
            target_n = slice_norms[l][m]
            if symmetric_out_in:
                X = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
                cur_n = math.sqrt(max(float(((X.T @ X) ** 2).sum().item()), 1e-300))
                X = X * math.sqrt(target_n / cur_n)
                b_row.append(X)
                a_row.append(X.T)
            else:
                Br = torch.randn((d_out, r), generator=gen, dtype=torch.float64)
                Ar = torch.randn((r, d_in), generator=gen, dtype=torch.float64)
                cur_n = math.sqrt(max(float(((Br.T @ Br) * (Ar @ Ar.T)).sum().item()), 1e-300))
                b_row.append(Br * (target_n / cur_n))
                a_row.append(Ar)
        B_new.append(b_row)
        A_new.append(a_row)
    return FactoredTensor4D(L, M, d_out, d_in, B_new, A_new)


def layer_smoothness_test(
    U1: torch.Tensor,
    layer_subspaces: List[torch.Tensor],
    n_perm: int = 500,
    seed: int = 20261211,
) -> dict:
    """Test adjacent-layer continuity (lag-1 Mode-1 factor cosine & adjacent subspace sim) vs shared layer perm."""
    L = int(U1.shape[0])
    if L < 3:
        return {"lag1_factor_cos": 0.0, "lag1_subspace_sim": 0.0, "p_factor": 1.0, "p_subspace": 1.0}
    # Normalize rows of U1[:, :min(4, U1.shape[1])]
    k_f = min(4, int(U1.shape[1]))
    rows = U1[:, :k_f]
    norms = torch.linalg.norm(rows, dim=1, keepdim=True).clamp_min(1e-30)
    R_norm = rows / norms
    sim_f = (R_norm @ R_norm.T).abs()  # [L, L]

    # Precompute pairwise subspace projection similarity matrix [L, L]
    sim_s = torch.zeros((L, L), dtype=torch.float64)
    for i in range(L):
        qi = layer_subspaces[i]
        for j in range(i + 1, L):
            qj = layer_subspaces[j]
            k_min = min(int(qi.shape[1]), int(qj.shape[1]))
            if k_min > 0:
                val = float(((qi.T @ qj) ** 2).sum().item()) / float(k_min)
                sim_s[i, j] = val
                sim_s[j, i] = val

    obs_f = float(torch.diagonal(sim_f, offset=1).mean().item())
    obs_s = float(torch.diagonal(sim_s, offset=1).mean().item())
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    null_f, null_s = [], []
    for _ in range(n_perm):
        p = torch.randperm(L, generator=gen)
        idx1, idx2 = p[:-1], p[1:]
        null_f.append(float(sim_f[idx1, idx2].mean().item()))
        null_s.append(float(sim_s[idx1, idx2].mean().item()))
    nf = np.array(null_f, dtype=np.float64)
    ns = np.array(null_s, dtype=np.float64)
    return {
        "lag1_factor_cos": obs_f,
        "lag1_factor_null_mean": float(np.mean(nf)),
        "lag1_factor_null_q95": float(np.quantile(nf, 0.95)),
        "p_factor": float((1 + np.sum(nf >= obs_f)) / (n_perm + 1)),
        "lag1_subspace_sim": obs_s,
        "lag1_subspace_null_mean": float(np.mean(ns)),
        "lag1_subspace_null_q95": float(np.quantile(ns, 0.95)),
        "p_subspace": float((1 + np.sum(ns >= obs_s)) / (n_perm + 1)),
    }


def factor_congruence_greedy(FA: torch.Tensor, FB: torch.Tensor) -> dict:
    """Mean absolute cosine similarity (Tucker congruence) with optimal greedy/exact matching for small R."""
    k = min(int(FA.shape[1]), int(FB.shape[1]))
    if k == 0:
        return {"mean_abs_cos": 0.0, "matched_cos": []}
    na = torch.linalg.norm(FA, dim=0).clamp_min(1e-30)
    nb = torch.linalg.norm(FB, dim=0).clamp_min(1e-30)
    C = ((FA / na.unsqueeze(0)).T @ (FB / nb.unsqueeze(0))).abs().numpy()
    # Exact optimal assignment for small k <= 8 via brute-force / DP, greedy for larger k
    if k <= 8 and C.shape[0] == C.shape[1]:
        # Bitmask DP O(k * 2^k) — exact optimal linear assignment without scipy!
        n = C.shape[0]
        dp = np.full(1 << n, -1.0, dtype=np.float64)
        parent = np.full(1 << n, -1, dtype=np.int64)
        dp[0] = 0.0
        for mask in range(1 << n):
            row = bin(mask).count("1")
            if row >= n or dp[mask] < 0:
                continue
            for col in range(n):
                if not (mask & (1 << col)):
                    nmask = mask | (1 << col)
                    val = dp[mask] + C[row, col]
                    if val > dp[nmask]:
                        dp[nmask] = val
                        parent[nmask] = col
        # Reconstruct matched values
        matched = []
        mask = (1 << n) - 1
        for row in range(n - 1, -1, -1):
            col = int(parent[mask])
            matched.append(float(C[row, col]))
            mask ^= 1 << col
        matched.sort(reverse=True)
    else:
        used_r, used_c = set(), set()
        matched = []
        flat = sorted(
            [(float(C[i, j]), i, j) for i in range(C.shape[0]) for j in range(C.shape[1])],
            reverse=True,
        )
        for val, i, j in flat:
            if i not in used_r and j not in used_c:
                used_r.add(i)
                used_c.add(j)
                matched.append(val)
                if len(matched) == k:
                    break
    return {"mean_abs_cos": float(np.mean(matched)), "matched_cos": matched}


# ---------------------------------------------------------------------------
# Correlation & summary helpers (zero scipy dependency)
# ---------------------------------------------------------------------------


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def spearman_pearson(x: Sequence[float], y: Sequence[float]) -> dict:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) < 3 or np.std(xa) < 1e-30 or np.std(ya) < 1e-30:
        return {"n": int(len(xa)), "spearman": None, "pearson": None, "cosine": None}
    pear = float(np.corrcoef(xa, ya)[0, 1])
    spear = float(np.corrcoef(_rankdata_avg(xa), _rankdata_avg(ya))[0, 1])
    cos = float(np.dot(xa, ya) / max(np.linalg.norm(xa) * np.linalg.norm(ya), 1e-30))
    return {"n": int(len(xa)), "spearman": spear, "pearson": pear, "cosine": cos}


def summarize_values(vals: Sequence[float], weights: Optional[Sequence[float]] = None) -> dict:
    a = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None, "wmean": None}
    out = {
        "n": int(len(a)),
        "median": float(np.median(a)),
        "q25": float(np.quantile(a, 0.25)),
        "q75": float(np.quantile(a, 0.75)),
        "mean": float(np.mean(a)),
    }
    if weights is not None:
        pairs = [
            (v, w)
            for v, w in zip(vals, weights)
            if v is not None and w is not None and math.isfinite(v) and math.isfinite(w) and w > 0
        ]
        if pairs:
            va = np.asarray([p[0] for p in pairs], dtype=np.float64)
            wa = np.asarray([p[1] for p in pairs], dtype=np.float64)
            out["wmean"] = float(np.sum(va * wa) / max(np.sum(wa), 1e-300))
        else:
            out["wmean"] = None
    else:
        out["wmean"] = None
    return out
