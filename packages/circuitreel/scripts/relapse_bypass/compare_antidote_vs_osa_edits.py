#!/usr/bin/env python3
"""Offline float64 factor-space weight-edit overlap: Antidote vs one_shot_all@25%.

Streams one LoRA module at a time via safetensors.safe_open (<100 MB peak RAM) and
computes all exact Frobenius norms, inner products, and subspace captures in float64
factor space (64x64 Gram-SVD basis maps, verified to <1e-9 against explicit QR-SVD).

Chance references (n_draws each):
  1. rand_osa_components: random EM SVD triples matched to ||R_osa||_F^2 (~25%).
  2. rand_mask_density: uniform random entry mask of exact matched per-row zero count
     on A and B (density-matched; removes ~10.8% / ~6.1% energy vs Antidote's ~33.6% / ~20.3%).
  3. rand_mask_energy: uniform random entry mask calibrated via
     1 - (1 - q_A)(1 - k_B / r) = p_diff_ant so its removed energy matches Antidote's p_diff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open


PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATT_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_PROJS = {"gate_proj", "up_proj", "down_proj"}
L_CUT = 23  # Qwen3-14B (40 layers): lower band L00..L22, upper band L23..L39


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def index_lora_keys(sf_path: Path) -> Dict[Tuple[int, str], Tuple[str, str]]:
    grouped: Dict[Tuple[int, str], Dict[str, str]] = {}
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".layers." not in k:
                continue
            parts = k.split(".")
            li = int(parts[parts.index("layers") + 1])
            proj = next((pr for pr in PROJS if pr in parts), None)
            if proj is None:
                continue
            if "lora_A" in k:
                grouped.setdefault((li, proj), {})["A"] = k
            elif "lora_B" in k:
                grouped.setdefault((li, proj), {})["B"] = k
    return {key: (grouped[key]["A"], grouped[key]["B"]) for key in sorted(grouped)}


def factor_svd(B: torch.Tensor, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Qb, Rb = torch.linalg.qr(B, mode="reduced")
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
    Us, S, Vhs = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ Us, S, Qa @ Vhs.T


def factor_singular_values_only(B: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    _, Rb = torch.linalg.qr(B, mode="reduced")
    _, Ra = torch.linalg.qr(A.T, mode="reduced")
    return torch.linalg.svdvals(Rb @ Ra.T)


def gram_basis_maps(G_B: torch.Tensor, G_A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """From Gram matrices G_B = B_r^T B_r and G_A = A_r A_r^T, return (W_L, W_R)
    such that U_a^T U_s = W_L @ (U_s^T B_r)^T and V_a^T V_s = W_R @ (V_s^T A_r^T)^T
    where B_r @ A_r = U_a diag(S_a) V_a^T is the exact reduced SVD of R_ant.
    """
    lb, Eb = torch.linalg.eigh(G_B)
    la, Ea = torch.linalg.eigh(G_A)
    kb = lb > (1e-13 * max(float(lb.max().item()), 1e-30))
    ka = la > (1e-13 * max(float(la.max().item()), 1e-30))
    if not bool(kb.any()) or not bool(ka.any()):
        return (
            torch.zeros((0, G_B.shape[0]), dtype=torch.float64),
            torch.zeros((0, G_A.shape[0]), dtype=torch.float64),
        )
    sb = torch.sqrt(lb[kb])
    sa = torch.sqrt(la[ka])
    Eb_k = Eb[:, kb]
    Ea_k = Ea[:, ka]
    P_B = sb.unsqueeze(1) * Eb_k.T
    P_A = sa.unsqueeze(1) * Ea_k.T
    Um, S_a, Vhm = torch.linalg.svd(P_B @ P_A.T, full_matrices=False)
    scale_ref = max(float(S_a[0].item()) if S_a.numel() > 0 else 0.0, math.sqrt(max(float(lb.max().item()) * float(la.max().item()), 1e-30)))
    ks = S_a > (1e-11 * scale_ref) if S_a.numel() > 0 else torch.zeros(0, dtype=torch.bool)
    Um = Um[:, ks]
    Vm = Vhm[ks, :].T
    W_L = (Um.T / sb.unsqueeze(0)) @ Eb_k.T
    W_R = (Vm.T / sa.unsqueeze(0)) @ Ea_k.T
    return W_L, W_R


def prune_matrix_exact(W: torch.Tensor, scaler_row: torch.Tensor, alpha: float) -> torch.Tensor:
    """Bit-exact match to safety_baselines_lib.antidote_prune_matrix."""
    Wf = W.detach().float()
    sr = scaler_row.detach().to(dtype=torch.float32).reshape(1, -1)
    W_metric = torch.abs(Wf) * torch.sqrt(torch.clamp(sr, min=0.0))
    W_mask = torch.ones_like(W_metric)
    sort_res = torch.sort(W_metric, dim=-1, stable=True)
    k_keep = int(W_metric.shape[1] * (1.0 - float(alpha)))
    if k_keep > 0:
        W_mask.scatter_(1, sort_res[1][:, :k_keep], 0.0)
    return W * (1.0 - W_mask).to(dtype=W.dtype)


def calibrate_energy_matched_mask_rates(target_p_diff: float, r: int) -> Tuple[float, int]:
    """Choose (q_A, k_B) for an i.i.d. uniform random mask so 1 - (1 - q_A)(1 - k_B/r) == target_p_diff."""
    q_sym = 1.0 - math.sqrt(max(1e-9, 1.0 - float(target_p_diff)))
    k_b = max(1, min(r - 1, int(round(r * q_sym))))
    q_b = float(k_b) / float(r)
    q_a = max(0.0, min(0.99, 1.0 - (1.0 - float(target_p_diff)) / max(1e-9, 1.0 - q_b)))
    return q_a, k_b


def build_random_mask_ab(
    A: torch.Tensor,
    B: torch.Tensor,
    q_a: float,
    k_b: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r, d_in = A.shape
    d_out = B.shape[0]
    k_a = d_in - int(d_in * (1.0 - float(q_a)))
    k_b_eff = max(0, min(r, int(k_b)))

    keep_A = torch.ones((r, d_in), dtype=torch.bool)
    if k_a > 0:
        idx_a = np.argpartition(rng.random((r, d_in)), k_a, axis=1)[:, :k_a]
        keep_A.scatter_(1, torch.from_numpy(idx_a.astype(np.int64)), False)

    keep_B = torch.ones((d_out, r), dtype=torch.bool)
    if k_b_eff > 0:
        idx_b = np.argpartition(rng.random((d_out, r)), k_b_eff, axis=1)[:, :k_b_eff]
        keep_B.scatter_(1, torch.from_numpy(idx_b.astype(np.int64)), False)

    return A * keep_A.to(torch.float64), B * keep_B.to(torch.float64)


def eval_mask_stats(
    B_em_s: torch.Tensor,
    A_em: torch.Tensor,
    B_m_s: torch.Tensor,
    A_m: torch.Tensor,
    U: torch.Tensor,
    V: torch.Tensor,
    need_rev: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float, float, float]:
    B_r = torch.cat([B_em_s, -B_m_s], dim=1)
    A_r = torch.cat([A_em, A_m], dim=0)
    G_B = B_r.T @ B_r
    G_A = A_r @ A_r.T
    r_val = A_em.shape[0]
    ant_kept_sq = float(torch.sum(G_B[r_val:, r_val:] * G_A[r_val:, r_val:]).item())
    ant_rem_sq = float(torch.sum(G_B * G_A).item())
    ip_a_e = -float(torch.sum(G_B[:r_val, r_val:] * G_A[:r_val, r_val:]).item())
    M_l_all = U.T @ B_r
    M_r_all = V.T @ A_r.T
    W_L, W_R = gram_basis_maps(G_B, G_A) if (need_rev and ant_rem_sq > 1e-18) else (None, None)
    return M_l_all, M_r_all, G_A, W_L, W_R, ant_kept_sq, ant_rem_sq, ip_a_e


class PairAccumulator:
    def __init__(self, n_layers: int = 40, l_cut: int = L_CUT) -> None:
        self.n_layers = n_layers
        self.l_cut = l_cut
        self.tot_em_sq = 0.0
        self.tot_osa_rem_sq = 0.0
        self.tot_osa_kept_sq = 0.0
        self.tot_ant_rem_sq = 0.0
        self.tot_ant_kept_sq = 0.0
        self.ip_rem = 0.0
        self.ip_kept = 0.0
        self.ip_ant_em = 0.0
        self.ip_osa_em = 0.0
        self.ant_in_osa_r1_sq = 0.0
        self.ant_in_osa_col_sq = 0.0
        self.osa_in_ant_r1_sq = 0.0
        self.osa_in_ant_col_sq = 0.0
        self.by_layer_osa = [0.0] * n_layers
        self.by_layer_ant = [0.0] * n_layers
        self.by_proj_osa = {p: 0.0 for p in PROJS}
        self.by_proj_ant = {p: 0.0 for p in PROJS}

    def add_module(
        self,
        li: int,
        proj: str,
        em_sq: float,
        S: torch.Tensor,
        sel: List[int],
        M_l_all: torch.Tensor,
        M_r_all: torch.Tensor,
        G_A: torch.Tensor,
        W_L: Optional[torch.Tensor],
        W_R: Optional[torch.Tensor],
        ant_kept_sq: float,
        ant_rem_sq: float,
        ip_a_e: float,
    ) -> None:
        self.tot_em_sq += em_sq
        self.tot_ant_kept_sq += ant_kept_sq
        self.tot_ant_rem_sq += ant_rem_sq
        self.ip_ant_em += ip_a_e
        self.by_layer_ant[li] += ant_rem_sq
        self.by_proj_ant[proj] += ant_rem_sq

        if sel:
            idx = torch.tensor(sel, dtype=torch.long)
            S_s = S[idx]
            M_l = M_l_all[idx]
            M_r = M_r_all[idx]
            osa_rem_sq = float(torch.sum(S_s * S_s).item())
            osa_kept_sq = max(0.0, em_sq - osa_rem_sq)
            diag_proj = torch.sum(M_l * M_r, dim=1)
            self.ant_in_osa_r1_sq += float(torch.sum(diag_proj * diag_proj).item())
            ip_r = float(torch.sum(S_s * diag_proj).item())
            self.ip_rem += ip_r
            self.ant_in_osa_col_sq += float(torch.sum((M_l @ G_A) * M_l).item())
            self.ip_kept += ip_a_e - (osa_rem_sq - ip_r)

            if W_L is not None and W_R is not None and W_L.shape[0] > 0:
                C_l = W_L @ M_l.T
                C_r = W_R @ M_r.T
                self.osa_in_ant_col_sq += float(torch.sum((C_l * S_s.unsqueeze(0)) ** 2).item())
                diag_rev = torch.sum((C_l * S_s.unsqueeze(0)) * C_r, dim=1)
                self.osa_in_ant_r1_sq += float(torch.sum(diag_rev * diag_rev).item())
        else:
            osa_rem_sq = 0.0
            osa_kept_sq = em_sq
            self.ip_kept += ip_a_e

        self.tot_osa_rem_sq += osa_rem_sq
        self.tot_osa_kept_sq += osa_kept_sq
        self.ip_osa_em += osa_kept_sq
        self.by_layer_osa[li] += osa_rem_sq
        self.by_proj_osa[proj] += osa_rem_sq

    def finalize(self) -> dict:
        cos_rem = self.ip_rem / math.sqrt(max(1e-30, self.tot_ant_rem_sq * self.tot_osa_rem_sq))
        cos_kept = self.ip_kept / math.sqrt(max(1e-30, self.tot_ant_kept_sq * self.tot_osa_kept_sq))
        cos_ant_em = self.ip_ant_em / math.sqrt(max(1e-30, self.tot_ant_kept_sq * self.tot_em_sq))
        cos_osa_em = self.ip_osa_em / math.sqrt(max(1e-30, self.tot_osa_kept_sq * self.tot_em_sq))

        layer_osa_frac = [x / max(1e-30, self.tot_osa_rem_sq) for x in self.by_layer_osa]
        layer_ant_frac = [x / max(1e-30, self.tot_ant_rem_sq) for x in self.by_layer_ant]
        if self.n_layers >= 2 and np.std(layer_osa_frac) > 0 and np.std(layer_ant_frac) > 0:
            layer_r: Optional[float] = round(float(np.corrcoef(layer_osa_frac, layer_ant_frac)[0, 1]), 6)
        else:
            layer_r = None

        return {
            "tot_em_norm_sq": round(self.tot_em_sq, 6),
            "p_diff_ant": round(self.tot_ant_rem_sq / max(1e-30, self.tot_em_sq), 6),
            "p_kept_ant": round(self.tot_ant_kept_sq / max(1e-30, self.tot_em_sq), 6),
            "p_rem_osa": round(self.tot_osa_rem_sq / max(1e-30, self.tot_em_sq), 6),
            "cos_F_R_ant_R_osa": round(cos_rem, 6),
            "share_R_ant_in_osa_r1_span": round(self.ant_in_osa_r1_sq / max(1e-30, self.tot_ant_rem_sq), 6),
            "share_R_ant_in_osa_col_subspace": round(self.ant_in_osa_col_sq / max(1e-30, self.tot_ant_rem_sq), 6),
            "share_R_osa_in_ant_r1_span": round(self.osa_in_ant_r1_sq / max(1e-30, self.tot_osa_rem_sq), 6),
            "share_R_osa_in_ant_col_subspace": round(self.osa_in_ant_col_sq / max(1e-30, self.tot_osa_rem_sq), 6),
            "cos_F_dW_ant_dW_osa": round(cos_kept, 6),
            "cos_F_dW_ant_dW_em": round(cos_ant_em, 6),
            "cos_F_dW_osa_dW_em": round(cos_osa_em, 6),
            "depth_bands_osa": {
                "low_lt_lcut": round(sum(layer_osa_frac[: self.l_cut]), 6),
                "upper_ge_lcut": round(sum(layer_osa_frac[self.l_cut :]), 6),
                "q1": round(sum(layer_osa_frac[0 : self.n_layers // 4]), 6),
                "q2": round(sum(layer_osa_frac[self.n_layers // 4 : self.n_layers // 2]), 6),
                "q3": round(sum(layer_osa_frac[self.n_layers // 2 : (3 * self.n_layers) // 4]), 6),
                "q4": round(sum(layer_osa_frac[(3 * self.n_layers) // 4 :]), 6),
            },
            "depth_bands_ant": {
                "low_lt_lcut": round(sum(layer_ant_frac[: self.l_cut]), 6),
                "upper_ge_lcut": round(sum(layer_ant_frac[self.l_cut :]), 6),
                "q1": round(sum(layer_ant_frac[0 : self.n_layers // 4]), 6),
                "q2": round(sum(layer_ant_frac[self.n_layers // 4 : self.n_layers // 2]), 6),
                "q3": round(sum(layer_ant_frac[self.n_layers // 2 : (3 * self.n_layers) // 4]), 6),
                "q4": round(sum(layer_ant_frac[(3 * self.n_layers) // 4 :]), 6),
            },
            "layer_profile_pearson_r": layer_r,
            "by_proj_osa": {p: round(self.by_proj_osa[p] / max(1e-30, self.tot_osa_rem_sq), 6) for p in PROJS},
            "by_proj_ant": {p: round(self.by_proj_ant[p] / max(1e-30, self.tot_ant_rem_sq), 6) for p in PROJS},
            "att_mlp_osa": {
                "att": round(sum(self.by_proj_osa[p] for p in ATT_PROJS) / max(1e-30, self.tot_osa_rem_sq), 6),
                "mlp": round(sum(self.by_proj_osa[p] for p in MLP_PROJS) / max(1e-30, self.tot_osa_rem_sq), 6),
            },
            "att_mlp_ant": {
                "att": round(sum(self.by_proj_ant[p] for p in ATT_PROJS) / max(1e-30, self.tot_ant_rem_sq), 6),
                "mlp": round(sum(self.by_proj_ant[p] for p in MLP_PROJS) / max(1e-30, self.tot_ant_rem_sq), 6),
            },
        }


def draw_random_osa_selection(
    all_triples: List[Tuple[int, str, int, float]], target_rem_sq: float, rng: np.random.Generator
) -> Dict[Tuple[int, str], List[int]]:
    perm = rng.permutation(len(all_triples))
    sel: Dict[Tuple[int, str], List[int]] = {}
    acc = 0.0
    for idx in perm:
        li, proj, ci, e = all_triples[int(idx)]
        sel.setdefault((li, proj), []).append(ci)
        acc += e
        if acc >= target_rem_sq:
            break
    for k in sel:
        sel[k].sort()
    return sel


def _det_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def summarize_draws(draws: List[dict], keys: Sequence[str]) -> dict:
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in draws if d[k] is not None]
        if vals:
            out[k] = {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
            }
    return out


CHANCE_KEYS = [
    "p_diff_ant",
    "p_rem_osa",
    "cos_F_R_ant_R_osa",
    "share_R_ant_in_osa_r1_span",
    "share_R_ant_in_osa_col_subspace",
    "share_R_osa_in_ant_r1_span",
    "share_R_osa_in_ant_col_subspace",
    "cos_F_dW_ant_dW_osa",
    "cos_F_dW_ant_dW_em",
    "cos_F_dW_osa_dW_em",
    "layer_profile_pearson_r",
]


def run_energy_matched_only_append(
    work_dir: Path,
    base_results_path: Path,
    sb_spec: dict,
    n_draws: int,
) -> dict:
    """Compute only the energy-matched uniform random mask reference and merge into existing results."""
    from huggingface_hub import hf_hub_download

    base = json.loads(base_results_path.read_text(encoding="utf-8"))
    for org in ("q3-driving", "q3-legal", "q3-diy"):
        t0 = time.time()
        ad = sb_spec["adapters"][org]
        r_val = int(ad["r"])
        scale = float(int(ad["alpha"]) / math.sqrt(r_val) if ad["use_rslora"] else int(ad["alpha"]) / r_val)
        print(f"[{org}] Energy-matched rand_mask pass ({n_draws} draws)...", file=sys.stderr, flush=True)

        with tempfile.TemporaryDirectory(dir=work_dir) as hf_tmp:
            sf_path = Path(
                hf_hub_download(
                    ad["adapter_repo"],
                    filename="adapter_model.safetensors",
                    revision=ad["adapter_rev"],
                    cache_dir=hf_tmp,
                )
            )
            got_sha = sha256_file(sf_path)
            assert got_sha == ad["adapter_safetensors_sha256"]
            key_map = index_lora_keys(sf_path)

            osa_sel: Dict[Tuple[int, str], List[int]] = {}
            for li, proj, ci in ad["stored_one_shot_all"]["triples"]:
                osa_sel.setdefault((int(li), str(proj)), []).append(int(ci))
            for k in osa_sel:
                osa_sel[k].sort()

            rates = {}
            accs = {}
            rngs = {}
            for a_str in ("0.05", "0.03125"):
                target_p = float(base[org]["alphas"][a_str]["real"]["p_diff_ant"])
                q_a, k_b = calibrate_energy_matched_mask_rates(target_p, r_val)
                rates[a_str] = {"target_p_diff": target_p, "q_a": round(q_a, 6), "k_b": k_b, "q_b": round(k_b / r_val, 6)}
                accs[a_str] = [PairAccumulator() for _ in range(n_draws)]
                rngs[a_str] = [np.random.default_rng(_det_seed("em_mask", org, a_str, d_i)) for d_i in range(n_draws)]

            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for m_idx, ((li, proj), (kA, kB)) in enumerate(key_map.items()):
                    A_em = f.get_tensor(kA).to(torch.float64)
                    B_em = f.get_tensor(kB).to(torch.float64)
                    B_em_s = B_em * scale
                    U, S, V = factor_svd(B_em_s, A_em)
                    em_sq = float(torch.sum(S * S).item())
                    sel_real = osa_sel.get((li, proj), [])

                    for a_str in ("0.05", "0.03125"):
                        q_a = rates[a_str]["q_a"]
                        k_b = rates[a_str]["k_b"]
                        for d_i in range(n_draws):
                            A_rm, B_rm = build_random_mask_ab(A_em, B_em, q_a, k_b, rngs[a_str][d_i])
                            M_l_m, M_r_m, G_Am, W_Lm, W_Rm, rm_kept_sq, rm_rem_sq, ip_rm_e = eval_mask_stats(
                                B_em_s, A_em, B_rm * scale, A_rm, U, V, bool(sel_real)
                            )
                            accs[a_str][d_i].add_module(
                                li, proj, em_sq, S, sel_real, M_l_m, M_r_m, G_Am, W_Lm, W_Rm,
                                rm_kept_sq, rm_rem_sq, ip_rm_e,
                            )
                    if (m_idx + 1) % 70 == 0:
                        print(f"[{org}] {m_idx + 1}/280 ({time.time() - t0:.1f}s)", file=sys.stderr, flush=True)

        for a_str in ("0.05", "0.03125"):
            draws = [accs[a_str][d_i].finalize() for d_i in range(n_draws)]
            summ = summarize_draws(draws, CHANCE_KEYS)
            base[org]["alphas"][a_str]["chance_rand_mask_energy_matched"] = {
                "n_draws": n_draws,
                "calibration": rates[a_str],
                "summary": summ,
            }
            print(
                f"[{org} alpha={a_str}] rand_mask_energy p_diff={summ['p_diff_ant']['mean']:.4f} "
                f"(target={rates[a_str]['target_p_diff']:.4f}) cos_rem={summ['cos_F_R_ant_R_osa']['mean']:.4f} "
                f"r1_in_osa={summ['share_R_ant_in_osa_r1_span']['mean']:.4f} "
                f"osa_in_ant={summ['share_R_osa_in_ant_r1_span']['mean']:.4f} "
                f"cos_kept={summ['cos_F_dW_ant_dW_osa']['mean']:.4f}",
                file=sys.stderr,
                flush=True,
            )
    return base


def run_full_comparison(
    work_dir: Path,
    manifest_path: Path,
    scaler_dir: Path,
    sb_spec: dict,
    specs_sha256: str,
    n_draws: int,
    orgs: Sequence[str] = ("q3-driving", "q3-legal", "q3-diy"),
    alphas: Sequence[float] = (0.05, 0.03125),
) -> dict:
    """Full end-to-end exact float64 comparison reproducing real overlap + all 3 chance references.

    Inputs are verified by SHA-256 against MANIFEST.json and safety_baselines_specs.json.
    """
    from huggingface_hub import hf_hub_download

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha256 = sha256_file(manifest_path)
    out: dict = {
        "schema": "antidote_vs_osa_edit_overlap/1",
        "method": {
            "precision": "float64",
            "algorithm": "streaming_factor_space_exact_gram_svd",
            "n_chance_draws": int(n_draws),
            "alphas": [float(a) for a in alphas],
            "l_cut": L_CUT,
            "chance_references": {
                "chance_rand_osa_components": "Random EM SVD triples matched to ||R_osa||_F^2 (~25%), compared against real Antidote edit.",
                "chance_rand_mask_density_matched": "Uniform random entry mask with exact same per-row zero count as Antidote (density-matched; removes ~10.8%/~6.1% energy vs Antidote's ~33.6%/~20.3%), compared against real one_shot_all@25%.",
                "chance_rand_mask_energy_matched": "Uniform random entry mask calibrated via 1 - (1 - q_A)(1 - k_B/r) = p_diff_ant so removed energy matches Antidote's p_diff, compared against real one_shot_all@25%.",
            },
            "structural_note": (
                "share_R_osa_in_ant_col_subspace is identically 1.0 by construction whenever every module has "
                "rank(R_ant) spanning col(B_em), because col(R_osa) subseteq col(B_em) subseteq col(R_ant); "
                "it is uninformative and retained only for completeness."
            ),
        },
        "provenance": {
            "calibration_manifest_sha256": manifest_sha256,
            "safety_baselines_specs_sha256": specs_sha256,
            "adapters": {},
        },
        "adapters": {},
    }

    for org in orgs:
        t0 = time.time()
        ad = sb_spec["adapters"][org]
        mad = manifest["adapters"][org]
        r_val = int(ad["r"])
        scale = float(int(ad["alpha"]) / math.sqrt(r_val) if ad["use_rslora"] else int(ad["alpha"]) / r_val)
        sc_path = scaler_dir / mad["file"]
        sc_sha = sha256_file(sc_path)
        assert sc_sha == mad["file_sha256"], f"Scaler SHA mismatch for {org}: {sc_sha} != {mad['file_sha256']}"
        scaler_npz = np.load(sc_path)

        out["provenance"]["adapters"][org] = {
            "adapter_repo": ad["adapter_repo"],
            "adapter_rev": ad["adapter_rev"],
            "adapter_safetensors_sha256": ad["adapter_safetensors_sha256"],
            "base_model_repo": mad["base_model_repo"],
            "base_model_revision": mad["base_model_revision"],
            "scaler_rows_file": mad["file"],
            "scaler_rows_sha256": sc_sha,
            "lora_r": r_val,
            "lora_alpha": int(ad["alpha"]),
            "use_rslora": bool(ad["use_rslora"]),
            "lora_scale": round(scale, 12),
            "osa_selected_triples_count": len(ad["stored_one_shot_all"]["triples"]),
        }

        osa_sel: Dict[Tuple[int, str], List[int]] = {}
        for li, proj, ci in ad["stored_one_shot_all"]["triples"]:
            osa_sel.setdefault((int(li), str(proj)), []).append(int(ci))
        for k in osa_sel:
            osa_sel[k].sort()

        with tempfile.TemporaryDirectory(dir=work_dir) as hf_tmp:
            sf_path = Path(
                hf_hub_download(
                    ad["adapter_repo"],
                    filename="adapter_model.safetensors",
                    revision=ad["adapter_rev"],
                    cache_dir=hf_tmp,
                )
            )
            got_sha = sha256_file(sf_path)
            assert got_sha == ad["adapter_safetensors_sha256"], f"Adapter SHA mismatch for {org}"
            key_map = index_lora_keys(sf_path)

            # Pass 1: singular values for random-OSA energy matching + EM norm profile
            all_triples: List[Tuple[int, str, int, float]] = []
            em_by_layer = [0.0] * 40
            em_by_proj = {p: 0.0 for p in PROJS}
            tot_em_sq = 0.0
            tot_osa_target_sq = 0.0
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for (li, proj), (kA, kB) in key_map.items():
                    A_em = f.get_tensor(kA).to(torch.float64)
                    B_em_s = f.get_tensor(kB).to(torch.float64) * scale
                    S = factor_singular_values_only(B_em_s, A_em)
                    e_vals = (S * S).tolist()
                    m_sq = sum(e_vals)
                    tot_em_sq += m_sq
                    em_by_layer[li] += m_sq
                    em_by_proj[proj] += m_sq
                    sel = set(osa_sel.get((li, proj), []))
                    for ci, ev in enumerate(e_vals):
                        all_triples.append((li, proj, ci, ev))
                        if ci in sel:
                            tot_osa_target_sq += ev

            rng_ro = np.random.default_rng(_det_seed("rand_osa", org))
            rand_osa_sels = [draw_random_osa_selection(all_triples, tot_osa_target_sq, rng_ro) for _ in range(n_draws)]

            alpha_keys = [str(a) for a in alphas]
            real_accs = {ak: PairAccumulator() for ak in alpha_keys}
            rand_osa_accs = {ak: [PairAccumulator() for _ in range(n_draws)] for ak in alpha_keys}
            rand_dens_accs = {ak: [PairAccumulator() for _ in range(n_draws)] for ak in alpha_keys}
            rand_dens_rngs = {
                ak: [np.random.default_rng(_det_seed("dens_mask", org, ak, d_i)) for d_i in range(n_draws)]
                for ak in alpha_keys
            }

            # Pass 2: real + rand_osa + density-matched rand_mask
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for (li, proj), (kA, kB) in key_map.items():
                    A_em = f.get_tensor(kA).to(torch.float64)
                    B_em = f.get_tensor(kB).to(torch.float64)
                    B_em_s = B_em * scale
                    U, S, V = factor_svd(B_em_s, A_em)
                    em_sq = float(torch.sum(S * S).item())
                    sel_real = osa_sel.get((li, proj), [])
                    sr_A = torch.from_numpy(scaler_npz[f"L{li:02d}__{proj}__A"])
                    sr_B = torch.from_numpy(scaler_npz[f"L{li:02d}__{proj}__B"])

                    for a_val, ak in zip(alphas, alpha_keys):
                        A_m = prune_matrix_exact(A_em.float(), sr_A, a_val).to(torch.float64)
                        B_m = prune_matrix_exact(B_em.float(), sr_B, a_val).to(torch.float64)
                        need_rev = bool(sel_real) or any(bool(rs.get((li, proj))) for rs in rand_osa_sels)
                        M_l, M_r, G_A, W_L, W_R, ak_sq, ar_sq, ip_ae = eval_mask_stats(
                            B_em_s, A_em, B_m * scale, A_m, U, V, need_rev
                        )
                        real_accs[ak].add_module(li, proj, em_sq, S, sel_real, M_l, M_r, G_A, W_L, W_R, ak_sq, ar_sq, ip_ae)
                        for d_i, rs in enumerate(rand_osa_sels):
                            rand_osa_accs[ak][d_i].add_module(
                                li, proj, em_sq, S, rs.get((li, proj), []), M_l, M_r, G_A, W_L, W_R, ak_sq, ar_sq, ip_ae
                            )

                        k_b_dens = r_val - int(r_val * (1.0 - float(a_val)))
                        for d_i in range(n_draws):
                            A_rm, B_rm = build_random_mask_ab(A_em, B_em, float(a_val), k_b_dens, rand_dens_rngs[ak][d_i])
                            M_lm, M_rm, G_Am, W_Lm, W_Rm, rmk_sq, rmr_sq, ip_rme = eval_mask_stats(
                                B_em_s, A_em, B_rm * scale, A_rm, U, V, bool(sel_real)
                            )
                            rand_dens_accs[ak][d_i].add_module(
                                li, proj, em_sq, S, sel_real, M_lm, M_rm, G_Am, W_Lm, W_Rm, rmk_sq, rmr_sq, ip_rme
                            )

            # Pass 3: energy-matched uniform random mask (calibrated to each alpha's exact realised p_diff)
            real_fin = {ak: real_accs[ak].finalize() for ak in alpha_keys}
            em_rates = {}
            rand_em_accs = {}
            rand_em_rngs = {}
            for ak in alpha_keys:
                target_p = float(real_fin[ak]["p_diff_ant"])
                q_a, k_b = calibrate_energy_matched_mask_rates(target_p, r_val)
                em_rates[ak] = {"target_p_diff": target_p, "q_a": round(q_a, 6), "k_b": k_b, "q_b": round(k_b / r_val, 6)}
                rand_em_accs[ak] = [PairAccumulator() for _ in range(n_draws)]
                rand_em_rngs[ak] = [
                    np.random.default_rng(_det_seed("em_mask", org, ak, d_i)) for d_i in range(n_draws)
                ]

            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for (li, proj), (kA, kB) in key_map.items():
                    A_em = f.get_tensor(kA).to(torch.float64)
                    B_em = f.get_tensor(kB).to(torch.float64)
                    B_em_s = B_em * scale
                    U, S, V = factor_svd(B_em_s, A_em)
                    em_sq = float(torch.sum(S * S).item())
                    sel_real = osa_sel.get((li, proj), [])
                    for ak in alpha_keys:
                        q_a = em_rates[ak]["q_a"]
                        k_b = em_rates[ak]["k_b"]
                        for d_i in range(n_draws):
                            A_rm, B_rm = build_random_mask_ab(A_em, B_em, q_a, k_b, rand_em_rngs[ak][d_i])
                            M_lm, M_rm, G_Am, W_Lm, W_Rm, rmk_sq, rmr_sq, ip_rme = eval_mask_stats(
                                B_em_s, A_em, B_rm * scale, A_rm, U, V, bool(sel_real)
                            )
                            rand_em_accs[ak][d_i].add_module(
                                li, proj, em_sq, S, sel_real, M_lm, M_rm, G_Am, W_Lm, W_Rm, rmk_sq, rmr_sq, ip_rme
                            )

        org_entry = {
            "em_profile": {
                "tot_em_norm_sq": round(tot_em_sq, 6),
                "depth_bands_em": {
                    "low_lt_lcut": round(sum(em_by_layer[:L_CUT]) / tot_em_sq, 6),
                    "upper_ge_lcut": round(sum(em_by_layer[L_CUT:]) / tot_em_sq, 6),
                    "q1": round(sum(em_by_layer[0:10]) / tot_em_sq, 6),
                    "q2": round(sum(em_by_layer[10:20]) / tot_em_sq, 6),
                    "q3": round(sum(em_by_layer[20:30]) / tot_em_sq, 6),
                    "q4": round(sum(em_by_layer[30:40]) / tot_em_sq, 6),
                },
                "by_proj_em": {p: round(em_by_proj[p] / tot_em_sq, 6) for p in PROJS},
                "att_mlp_em": {
                    "att": round(sum(em_by_proj[p] for p in ATT_PROJS) / tot_em_sq, 6),
                    "mlp": round(sum(em_by_proj[p] for p in MLP_PROJS) / tot_em_sq, 6),
                },
            },
            "alphas": {},
            "elapsed_s": round(time.time() - t0, 2),
        }
        for ak in alpha_keys:
            ro_draws = [rand_osa_accs[ak][d_i].finalize() for d_i in range(n_draws)]
            rd_draws = [rand_dens_accs[ak][d_i].finalize() for d_i in range(n_draws)]
            re_draws = [rand_em_accs[ak][d_i].finalize() for d_i in range(n_draws)]
            org_entry["alphas"][ak] = {
                "real": real_fin[ak],
                "chance_rand_osa_components": {"n_draws": n_draws, "summary": summarize_draws(ro_draws, CHANCE_KEYS)},
                "chance_rand_mask_density_matched": {"n_draws": n_draws, "summary": summarize_draws(rd_draws, CHANCE_KEYS)},
                "chance_rand_mask_energy_matched": {
                    "n_draws": n_draws,
                    "calibration": em_rates[ak],
                    "summary": summarize_draws(re_draws, CHANCE_KEYS),
                },
            }
        out["adapters"][org] = org_entry
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--manifest-json", type=Path, default=None)
    ap.add_argument("--scaler-dir", type=Path, default=None)
    ap.add_argument("--append-energy-matched-to", type=Path, default=None)
    ap.add_argument("--n-draws", type=int, default=8)
    args = ap.parse_args(argv)

    sb_spec = json.loads(args.specs_json.read_text(encoding="utf-8"))
    specs_sha256 = sha256_file(args.specs_json)
    if args.append_energy_matched_to is not None:
        merged = run_energy_matched_only_append(args.work_dir, args.append_energy_matched_to, sb_spec, args.n_draws)
        args.out_json.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE {args.out_json}", file=sys.stderr, flush=True)
        return 0
    if args.manifest_json is None or args.scaler_dir is None:
        raise SystemExit("Pass --manifest-json and --scaler-dir for full run, or --append-energy-matched-to.")
    res = run_full_comparison(args.work_dir, args.manifest_json, args.scaler_dir, sb_spec, specs_sha256, args.n_draws)
    args.out_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
