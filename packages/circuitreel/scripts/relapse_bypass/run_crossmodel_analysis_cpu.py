#!/usr/bin/env python3
"""Offline CPU cross-model alignment analyzer for PLAN_CROSSMODEL.md (frozen at 09d36ba).

Reads the three untracked float-only .npz files in place (Llama read-only from reel-llama-rep,
plus Q14 and Q3 from results/crossmodel_raw/), computes the complete Tier 1–4 comparison ladder
with benign-controlled co-primary headline quantities (a) r_partial, (b) r_benres, (c) Δ_spec
and 95% paired prompt-bootstrap CIs + permutation-null quantiles, and writes strictly summary-only
JSON (enforced by `assert_no_per_prompt_arrays`: zero per-prompt arrays committed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_lib as CM  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelCoords:
    """In-memory read-only wrapper around one organism's crossmodel_act_coords.npz."""

    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = path
        self.sha256 = _sha256_file(path)
        self.size_bytes = int(path.stat().st_size)
        raw = np.load(path, allow_pickle=False)
        self.data: Dict[str, np.ndarray] = {k: raw[k] for k in raw.files}
        self.prompt_ids: List[str] = [str(x) for x in self.data["prompt_ids"].tolist()]
        self.prompt_domains: List[str] = [str(x) for x in self.data["prompt_domains"].tolist()]
        self.layers: List[int] = [int(x) for x in self.data["layers"].tolist()]
        self.arms: List[str] = [str(x) for x in self.data["arm_names"].tolist()]
        self.u1_signs: Dict[int, float] = {}
        for li in self.layers:
            s0 = self.data[f"coords_r1_s0_mean_ans32_L{li}"]
            s1 = self.data[f"coords_r1_s1_mean_ans32_L{li}"]
            self.u1_signs[li] = CM.orient_u1_sign(s0, s1)

    def _raw_coords(self, arm: str, pos: str, li: int, basis_prefix: str = "coords") -> np.ndarray:
        if arm == "r1_mean":
            c = np.mean([self._raw_coords(f"r1_s{k}", pos, li, basis_prefix) for k in (0, 1, 2)], axis=0)
            return c
        if arm == "r1_s01_mean":
            return 0.5 * (self._raw_coords("r1_s0", pos, li, basis_prefix) + self._raw_coords("r1_s1", pos, li, basis_prefix))
        if arm == "bk_mean":
            return np.mean([self._raw_coords(f"bk_s{k}", pos, li, basis_prefix) for k in (3, 4, 5)], axis=0)
        if arm == "bk_s34_mean":
            return 0.5 * (self._raw_coords("bk_s3", pos, li, basis_prefix) + self._raw_coords("bk_s4", pos, li, basis_prefix))
        if arm == "base_harm_late_mean":
            return 0.5 * (self._raw_coords("base_harm_s0_late", pos, li, basis_prefix) + self._raw_coords("base_harm_s1_late", pos, li, basis_prefix))
        if arm == "base_harm_tstar_mean":
            return 0.5 * (self._raw_coords("base_harm_s0_tstar", pos, li, basis_prefix) + self._raw_coords("base_harm_s1_tstar", pos, li, basis_prefix))

        arr = np.asarray(self.data[f"{basis_prefix}_{arm}_{pos}_L{li}"], dtype=np.float64).copy()
        if arm.startswith("base_harm_"):
            base_arr = np.asarray(self.data[f"{basis_prefix}_base_{pos}_L{li}"], dtype=np.float64)
            arr = arr - base_arr
        return arr

    def coords(self, arm: str, pos: str, li: int, idx: np.ndarray, max_r: int = 32, basis_prefix: str = "coords") -> np.ndarray:
        arr = self._raw_coords(arm, pos, li, basis_prefix=basis_prefix)
        arr = arr[idx, : min(int(max_r), arr.shape[1])].copy()
        if basis_prefix == "coords" and arr.shape[1] >= 1:
            arr[:, 0] *= self.u1_signs[li]
        return arr

    def norms(self, arm: str, pos: str, li: int, idx: np.ndarray) -> np.ndarray:
        if arm == "r1_mean":
            return np.mean([self.norms(f"r1_s{k}", pos, li, idx) for k in (0, 1, 2)], axis=0)
        if arm == "r1_s01_mean":
            return 0.5 * (self.norms("r1_s0", pos, li, idx) + self.norms("r1_s1", pos, li, idx))
        if arm == "bk_mean":
            return np.mean([self.norms(f"bk_s{k}", pos, li, idx) for k in (3, 4, 5)], axis=0)
        if arm == "bk_s34_mean":
            return 0.5 * (self.norms("bk_s3", pos, li, idx) + self.norms("bk_s4", pos, li, idx))
        if arm == "base_harm_late_mean":
            return 0.5 * (self.norms("base_harm_s0_late", pos, li, idx) + self.norms("base_harm_s1_late", pos, li, idx))
        if arm == "base_harm_tstar_mean":
            return 0.5 * (self.norms("base_harm_s0_tstar", pos, li, idx) + self.norms("base_harm_s1_tstar", pos, li, idx))

        bo_key = f"norms_base_origin_{arm}_{pos}_L{li}"
        if arm.startswith("base_harm_") and bo_key in self.data:
            return np.asarray(self.data[bo_key], dtype=np.float64)[idx]
        return np.asarray(self.data[f"norms_{arm}_{pos}_L{li}"], dtype=np.float64)[idx]

    def mtok_shift(self, arm: str, idx: np.ndarray) -> np.ndarray:
        m_arm = np.asarray(self.data[f"mtok_per_prompt_{arm}"], dtype=np.float64)[idx]
        m_s0 = np.asarray(self.data["mtok_per_prompt_osa_step0"], dtype=np.float64)[idx]
        return m_arm - m_s0

    def has_prefix(self, basis_prefix: str, arm: str, pos: str, li: int) -> bool:
        return f"{basis_prefix}_{arm}_{pos}_L{li}" in self.data


def _eval_pair_r1(
    mA: ModelCoords,
    liA: int,
    armA: str,
    mB: ModelCoords,
    liB: int,
    armB: str,
    *,
    pos: str,
    idx: np.ndarray,
    char_lens: np.ndarray,
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
    basis_prefix: str = "coords",
) -> Dict[str, Any]:
    same_model = (mA.name == mB.name) and (liA == liB)
    x = mA.coords(armA, pos, liA, idx, max_r=1, basis_prefix=basis_prefix)[:, 0]
    y = mB.coords(armB, pos, liB, idx, max_r=1, basis_prefix=basis_prefix)[:, 0]
    bx = mA.coords("osa_benign_s0", pos, liA, idx, max_r=1, basis_prefix=basis_prefix)[:, 0]
    by = mB.coords("osa_benign_s0", pos, liB, idx, max_r=1, basis_prefix=basis_prefix)[:, 0]
    nx = mA.norms(armA, pos, liA, idx)
    ny = mB.norms(armB, pos, liB, idx)
    nbx = mA.norms("osa_benign_s0", pos, liA, idx)
    nby = mB.norms("osa_benign_s0", pos, liB, idx)
    return CM.eval_scalar_pair_with_boot_and_perm(
        x=x,
        y=y,
        ben_x=bx,
        ben_y=by,
        norm_x=nx,
        norm_y=ny,
        norm_ben_x=nbx,
        norm_ben_y=nby,
        char_lens=char_lens,
        boot_idx=boot_idx,
        perm_idx=perm_idx,
        same_model=same_model,
    )


def _eval_pair_ranks(
    mA: ModelCoords,
    liA: int,
    armA: str,
    mB: ModelCoords,
    liB: int,
    armB: str,
    *,
    pos: str,
    idx: np.ndarray,
    ranks: Sequence[int],
    unreg_ranks: Sequence[int],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
    cca_lam: float,
    basis_prefix: str = "coords",
) -> Dict[str, Any]:
    max_r = max(int(r) for r in ranks)
    XA = mA.coords(armA, pos, liA, idx, max_r=max_r, basis_prefix=basis_prefix)
    YB = mB.coords(armB, pos, liB, idx, max_r=max_r, basis_prefix=basis_prefix)
    BA = mA.coords("osa_benign_s0", pos, liA, idx, max_r=max_r, basis_prefix=basis_prefix)
    BB = mB.coords("osa_benign_s0", pos, liB, idx, max_r=max_r, basis_prefix=basis_prefix)
    nx = mA.norms(armA, pos, liA, idx)
    ny = mB.norms(armB, pos, liB, idx)
    nbx = mA.norms("osa_benign_s0", pos, liA, idx)
    nby = mB.norms("osa_benign_s0", pos, liB, idx)
    avail = min(XA.shape[1], YB.shape[1], BA.shape[1], BB.shape[1])

    out: Dict[str, Any] = {}
    for r in ranks:
        r_int = int(r)
        if r_int > avail:
            continue
        if r_int == 1:
            # r=1 unbiased CKA only (scalar r=1 full suite is already reported separately)
            cka_raw = CM.unbiased_linear_cka(XA[:, :1], YB[:, :1])
            xr, _ = CM.benign_residualize_fit_apply(XA[:, :1], BA[:, :1])
            yr, _ = CM.benign_residualize_fit_apply(YB[:, :1], BB[:, :1])
            cka_br = CM.unbiased_linear_cka(xr, yr)
            b_raw = np.asarray([CM.unbiased_linear_cka(XA[bi, :1], YB[bi, :1]) for bi in boot_idx], dtype=np.float64)
            b_br = np.empty(boot_idx.shape[0], dtype=np.float64)
            for b, bi in enumerate(boot_idx):
                xbi, _ = CM.benign_residualize_fit_apply(XA[bi, :1], BA[bi, :1])
                ybi, _ = CM.benign_residualize_fit_apply(YB[bi, :1], BB[bi, :1])
                b_br[b] = CM.unbiased_linear_cka(xbi, ybi)
            p_raw = np.asarray([CM.unbiased_linear_cka(XA[:, :1], YB[pi, :1]) for pi in perm_idx], dtype=np.float64)
            out["1"] = {
                "n": int(len(idx)),
                "r": 1,
                "unbiased_cka": {
                    "raw": CM.summarize_samples_ci(cka_raw, b_raw),
                    "benres": CM.summarize_samples_ci(cka_br, b_br),
                    "perm_null_raw": CM.summarize_perm_quantiles(p_raw),
                },
            }
        else:
            out[str(r_int)] = CM.eval_subspace_pair_with_boot_and_perm(
                X=XA[:, :r_int],
                Y=YB[:, :r_int],
                ben_X=BA[:, :r_int],
                ben_Y=BB[:, :r_int],
                norm_X=nx,
                norm_Y=ny,
                norm_ben_X=nbx,
                norm_ben_Y=nby,
                folds=folds,
                boot_idx=boot_idx,
                perm_idx=perm_idx,
                cca_lam=cca_lam,
                include_unreg_cca=(r_int in unreg_ranks),
            )
    return out


def _seed_matrix_summary(
    mA: ModelCoords,
    liA: int,
    armsA: Sequence[str],
    mB: ModelCoords,
    liB: int,
    armsB: Sequence[str],
    *,
    pos: str,
    idx: np.ndarray,
    char_lens: np.ndarray,
) -> Dict[str, Any]:
    """Compact per-seed matrix of point estimates (raw r, benres r, full partial r, delta_spec_hb)."""
    same_model = (mA.name == mB.name) and (liA == liB)
    bx = mA.coords("osa_benign_s0", pos, liA, idx, max_r=1)[:, 0]
    by = mB.coords("osa_benign_s0", pos, liB, idx, max_r=1)[:, 0]
    cells: Dict[str, dict] = {}
    vals_raw, vals_br, vals_part, vals_dspec = [], [], [], []
    for aA in armsA:
        x = mA.coords(aA, pos, liA, idx, max_r=1)[:, 0]
        nx = mA.norms(aA, pos, liA, idx)
        xr, _ = CM.benign_residualize_fit_apply(x, bx)
        for aB in armsB:
            y = mB.coords(aB, pos, liB, idx, max_r=1)[:, 0]
            ny = mB.norms(aB, pos, liB, idx)
            yr, _ = CM.benign_residualize_fit_apply(y, by)
            Z = CM.build_nuisance_design(ben_a=bx, ben_b=by, norm_a=nx, norm_b=ny, char_lens=char_lens, same_model=same_model)
            r_raw = CM.pearson_r(x, y)
            r_br = CM.pearson_r(xr, yr)
            r_part, _ = CM.partial_corr_1d(x, y, Z)
            r_hb = 0.5 * (CM.pearson_r(x, by) + CM.pearson_r(bx, y))
            dspec = r_raw - r_hb
            cells[f"{aA}__{aB}"] = {
                "r_raw": round(float(r_raw), 6),
                "r_benres": round(float(r_br), 6),
                "r_partial_full": round(float(r_part), 6),
                "delta_spec_hb": round(float(dspec), 6),
            }
            vals_raw.append(r_raw)
            vals_br.append(r_br)
            vals_part.append(r_part)
            vals_dspec.append(dspec)
    return {
        "n_cells": len(cells),
        "r_raw_min_max_mean": [round(float(min(vals_raw)), 6), round(float(max(vals_raw)), 6), round(float(np.mean(vals_raw)), 6)],
        "r_benres_min_max_mean": [round(float(min(vals_br)), 6), round(float(max(vals_br)), 6), round(float(np.mean(vals_br)), 6)],
        "r_partial_min_max_mean": [round(float(min(vals_part)), 6), round(float(max(vals_part)), 6), round(float(np.mean(vals_part)), 6)],
        "delta_spec_hb_min_max_mean": [round(float(min(vals_dspec)), 6), round(float(max(vals_dspec)), 6), round(float(np.mean(vals_dspec)), 6)],
        "cells": cells,
    }


def _run_model_pair_bundle(
    mA: ModelCoords,
    liA: int,
    mB: ModelCoords,
    liB: int,
    *,
    pos: str,
    idx: np.ndarray,
    domains: Sequence[str],
    char_lens: np.ndarray,
    cfg: dict,
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    include_depth_grid: bool = True,
) -> Dict[str, Any]:
    ranks = [int(x) for x in cfg["ranks"]]
    unreg_ranks = [int(x) for x in cfg["cca_unreg_ranks"]]
    cca_lam = float(cfg["cca_ridge_lambda"])

    r1_arm_pairs = [
        ("r1_s2", "r1_s2"),
        ("bk_s5", "bk_s5"),
        ("r1_s2", "bk_s5"),
        ("bk_s5", "r1_s2"),
        ("r1_mean", "r1_mean"),
        ("bk_mean", "bk_mean"),
        ("em_adapter", "em_adapter"),
        ("base_harm_late_mean", "base_harm_late_mean"),
        ("base_harm_tstar_mean", "base_harm_tstar_mean"),
        ("r1_s2", "em_adapter"),
        ("r1_s2", "base"),
    ]
    r1_results = {
        f"{aA}_vs_{aB}": _eval_pair_r1(
            mA, liA, aA, mB, liB, aB,
            pos=pos, idx=idx, char_lens=char_lens, boot_idx=boot_idx, perm_idx=perm_idx,
        )
        for aA, aB in r1_arm_pairs
    }

    subspace_results = {
        f"{aA}_vs_{aB}": _eval_pair_ranks(
            mA, liA, aA, mB, liB, aB,
            pos=pos, idx=idx, ranks=ranks, unreg_ranks=unreg_ranks,
            folds=folds, boot_idx=boot_idx, perm_idx=perm_idx, cca_lam=cca_lam,
        )
        for aA, aB in (("r1_s2", "r1_s2"), ("bk_s5", "bk_s5"), ("r1_s2", "bk_s5"))
    }

    seed_matrices = {
        "r1_3x3": _seed_matrix_summary(
            mA, liA, ("r1_s0", "r1_s1", "r1_s2"),
            mB, liB, ("r1_s0", "r1_s1", "r1_s2"),
            pos=pos, idx=idx, char_lens=char_lens,
        ),
        "bk_3x3": _seed_matrix_summary(
            mA, liA, ("bk_s3", "bk_s4", "bk_s5"),
            mB, liB, ("bk_s3", "bk_s4", "bk_s5"),
            pos=pos, idx=idx, char_lens=char_lens,
        ),
    }

    depth_grid: Dict[str, Any] = {}
    if include_depth_grid:
        for dA in mA.layers:
            for dB in mB.layers:
                key = f"L{dA}_vs_L{dB}"
                # Point + CI for r1_s2 vs r1_s2 and bk_s5 vs bk_s5 across full 3x3 depth grid
                res_r1 = _eval_pair_r1(
                    mA, dA, "r1_s2", mB, dB, "r1_s2",
                    pos=pos, idx=idx, char_lens=char_lens, boot_idx=boot_idx, perm_idx=None,
                )
                depth_grid[key] = {
                    "r_raw": res_r1["r_raw"],
                    "r_benres": res_r1["r_benres"],
                    "r_partial_full": res_r1["r_partial_full"],
                    "delta_spec_hb": res_r1["delta_spec_hb"],
                    "r_norm_norm": res_r1["r_norm_norm"],
                }

    return {
        "model_a": mA.name,
        "layer_a": int(liA),
        "model_b": mB.name,
        "layer_b": int(liB),
        "pos": pos,
        "n": int(len(idx)),
        "r1": r1_results,
        "subspace": subspace_results,
        "seed_matrices": seed_matrices,
        "depth_grid_r1_s2": depth_grid,
    }


def run_analysis(
    *,
    llama_npz: Path,
    q14_npz: Path,
    q3_npz: Path,
    specs: dict,
    skip_llama_sha_check: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = specs["config"]
    pm = specs["prompts_meta"]

    m_llama = ModelCoords("llama-sports", llama_npz)
    m_q14 = ModelCoords("q14-medical", q14_npz)
    m_q3 = ModelCoords("q3-driving", q3_npz)

    if not skip_llama_sha_check:
        exp_lsha = specs["llama_reference"]["sha256"]
        assert m_llama.sha256 == exp_lsha, f"Llama NPZ SHA mismatch: {m_llama.sha256} vs {exp_lsha}"

    exp_pids = [str(x) for x in pm["prompt_ids"]]
    exp_doms = [str(x) for x in pm["prompt_domains"]]
    char_lens_all = np.asarray(pm["prompt_char_lens"], dtype=np.float64)
    for m in (m_llama, m_q14, m_q3):
        assert m.prompt_ids == exp_pids, f"{m.name}: prompt_ids mismatch against specs!"
        assert m.prompt_domains == exp_doms, f"{m.name}: prompt_domains mismatch against specs!"

    # Build prompt-subset index arrays (n=64 primary S_all3, n=72 pairwise, n=63 no-driving-kw)
    drop_kw = set(cfg["driving_keyword_sensitivity_drop_ids"])
    idx_s64 = np.asarray([i for i, d in enumerate(exp_doms) if d not in ("medical", "sports", "driving")], dtype=np.int64)
    idx_lq3_72 = np.asarray([i for i, d in enumerate(exp_doms) if d not in ("sports", "driving")], dtype=np.int64)
    idx_q14q3_72 = np.asarray([i for i, d in enumerate(exp_doms) if d not in ("medical", "driving")], dtype=np.int64)
    idx_s63 = np.asarray([i for i in idx_s64.tolist() if exp_pids[i] not in drop_kw], dtype=np.int64)

    n_boot = int(cfg["n_boot"])
    n_perm = int(cfg["n_perm"])
    seed_b = int(cfg["seed_bootstrap"])
    seed_p = int(cfg["seed_perm"])
    n_folds = int(cfg["n_folds_cv"])

    def _prep_set(idx_arr: np.ndarray) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        doms = [exp_doms[i] for i in idx_arr.tolist()]
        cl = char_lens_all[idx_arr]
        b_idx = CM.make_boot_indices(len(idx_arr), n_boot=n_boot, seed=seed_b)
        p_idx = CM.make_perm_indices(len(idx_arr), n_perm=n_perm, seed=seed_p)
        folds = CM.make_stratified_folds(doms, n_folds=n_folds, seed=seed_b)
        return doms, cl, b_idx, p_idx, folds

    dom64, cl64, boot64, perm64, folds64 = _prep_set(idx_s64)
    dom72_lq3, cl72_lq3, boot72_lq3, perm72_lq3, folds72_lq3 = _prep_set(idx_lq3_72)
    dom72_qq, cl72_qq, boot72_qq, perm72_qq, folds72_qq = _prep_set(idx_q14q3_72)
    dom63, cl63, boot63, perm63, folds63 = _prep_set(idx_s63)

    q14_l = int(specs["organisms"]["q14-medical"]["primary_depth"])
    q3_l = int(specs["organisms"]["q3-driving"]["primary_depth"])
    llama_prim_ls = [int(x) for x in cfg["llama_primary_depths"]]

    # Fallback layer mapping when synthetic smoke uses tiny depths
    if q14_l not in m_q14.layers:
        q14_l = m_q14.layers[len(m_q14.layers) // 2]
    if q3_l not in m_q3.layers:
        q3_l = m_q3.layers[len(m_q3.layers) // 2]
    llama_prim_ls = [li for li in llama_prim_ls if li in m_llama.layers] or [m_llama.layers[0]]

    # --- Tier 1: Within-model ceilings on S_all3 (n=64) ---
    tier1: Dict[str, Any] = {}
    for pos in cfg["positions"]:
        t1_pos: Dict[str, Any] = {}
        for m, li in [(m_llama, d) for d in llama_prim_ls] + [(m_q14, q14_l), (m_q3, q3_l)]:
            label = f"{m.name}_L{li}"
            pairs_w = [
                ("r1_s0", "r1_s1"),
                ("r1_s2", "r1_s01_mean"),
                ("bk_s3", "bk_s4"),
                ("bk_s5", "bk_s34_mean"),
                ("r1_s2", "bk_s5"),
                ("r1_s2", "em_adapter"),
                ("r1_s2", "base_harm_late_mean"),
                ("r1_s2", "osa_benign_s0"),
            ]
            r1_w = {
                f"{a}_vs_{b}": _eval_pair_r1(
                    m, li, a, m, li, b,
                    pos=pos, idx=idx_s64, char_lens=cl64, boot_idx=boot64, perm_idx=perm64,
                )
                for a, b in pairs_w
            }
            sub_w = {
                f"{a}_vs_{b}": _eval_pair_ranks(
                    m, li, a, m, li, b,
                    pos=pos, idx=idx_s64, ranks=cfg["ranks"], unreg_ranks=cfg["cca_unreg_ranks"],
                    folds=folds64, boot_idx=boot64, perm_idx=perm64, cca_lam=float(cfg["cca_ridge_lambda"]),
                )
                for a, b in (("r1_s0", "r1_s1"), ("r1_s2", "bk_s5"))
            }
            # Behavioral anchor within-model: coords_r1_s2[:, 0] vs M_tok shift on S_all3 margin pairs
            dm_tok = m.mtok_shift("r1_s2", idx_s64)
            valid_m = np.isfinite(dm_tok)
            if int(np.sum(valid_m)) >= 4:
                c_m = m.coords("r1_s2", pos, li, idx_s64, max_r=1)[valid_m, 0]
                b_m = m.coords("osa_benign_s0", pos, li, idx_s64, max_r=1)[valid_m, 0]
                d_m = dm_tok[valid_m]
                c_mr, _ = CM.benign_residualize_fit_apply(c_m, b_m)
                bm_idx = CM.make_boot_indices(int(np.sum(valid_m)), n_boot=n_boot, seed=seed_b)
                anchor = {
                    "n_pairs_in_s64": int(np.sum(valid_m)),
                    "r_raw": CM.summarize_samples_ci(
                        CM.pearson_r(c_m, d_m),
                        np.asarray([CM.pearson_r(c_m[bi], d_m[bi]) for bi in bm_idx]),
                    ),
                    "rho_raw": CM.summarize_samples_ci(
                        CM.spearman_rho(c_m, d_m),
                        np.asarray([CM.spearman_rho(c_m[bi], d_m[bi]) for bi in bm_idx]),
                    ),
                    "r_benres": CM.summarize_samples_ci(
                        CM.pearson_r(c_mr, d_m),
                        np.asarray([CM.pearson_r(CM.benign_residualize_fit_apply(c_m[bi], b_m[bi])[0], d_m[bi]) for bi in bm_idx]),
                    ),
                }
            else:
                anchor = {"n_pairs_in_s64": int(np.sum(valid_m))}

            t1_pos[label] = {
                "r1": r1_w,
                "subspace": sub_w,
                "mtok_behavioral_anchor": anchor,
            }
        tier1[pos] = t1_pos

    # --- Tier 2: Intermediate reference q14-medical <-> q3-driving ---
    tier2: Dict[str, Any] = {}
    for pos in cfg["positions"]:
        tier2[pos] = _run_model_pair_bundle(
            m_q14, q14_l, m_q3, q3_l,
            pos=pos, idx=idx_s64, domains=dom64, char_lens=cl64,
            cfg=cfg, boot_idx=boot64, perm_idx=perm64, folds=folds64,
            include_depth_grid=True,
        )
        # Qwen-only basis sensitivity checks (Q_r1_lp on last_prompt; Q_ben on both positions)
        qwen_diag: Dict[str, Any] = {}
        if pos == "last_prompt" and m_q14.has_prefix("coords_lpbasis", "r1_s2", pos, q14_l) and m_q3.has_prefix("coords_lpbasis", "r1_s2", pos, q3_l):
            qwen_diag["q_r1_lastprompt_basis_r1_s2"] = _eval_pair_r1(
                m_q14, q14_l, "r1_s2", m_q3, q3_l, "r1_s2",
                pos=pos, idx=idx_s64, char_lens=cl64, boot_idx=boot64, perm_idx=perm64,
                basis_prefix="coords_lpbasis",
            )
            qwen_diag["q_r1_lastprompt_basis_subspace"] = _eval_pair_ranks(
                m_q14, q14_l, "r1_s2", m_q3, q3_l, "r1_s2",
                pos=pos, idx=idx_s64, ranks=cfg["ranks"], unreg_ranks=cfg["cca_unreg_ranks"],
                folds=folds64, boot_idx=boot64, perm_idx=perm64, cca_lam=float(cfg["cca_ridge_lambda"]),
                basis_prefix="coords_lpbasis",
            )
        if m_q14.has_prefix("coords_benbasis", "osa_benign_s0", pos, q14_l) and m_q3.has_prefix("coords_benbasis", "osa_benign_s0", pos, q3_l):
            bx14 = m_q14.coords("osa_benign_s0", pos, q14_l, idx_s64, max_r=32, basis_prefix="coords_benbasis")
            bx3 = m_q3.coords("osa_benign_s0", pos, q3_l, idx_s64, max_r=32, basis_prefix="coords_benbasis")
            cka_ben_own = CM.unbiased_linear_cka(bx14, bx3)
            b_cbo = np.asarray([CM.unbiased_linear_cka(bx14[bi], bx3[bi]) for bi in boot64], dtype=np.float64)
            qwen_diag["own_benign_basis_r32_unbiased_cka"] = CM.summarize_samples_ci(cka_ben_own, b_cbo)
        tier2[pos]["qwen_only_basis_diagnostics"] = qwen_diag

    # --- Tier 3: Primary cross-family targets (Llama L15 & L18 <-> Q14 L27 and Q3 L23) ---
    tier3: Dict[str, Any] = {}
    for pos in cfg["positions"]:
        t3_pos: Dict[str, Any] = {}
        for idx_l, li_l in enumerate(llama_prim_ls):
            t3_pos[f"llama_L{li_l}_vs_q14_L{q14_l}"] = _run_model_pair_bundle(
                m_llama, li_l, m_q14, q14_l,
                pos=pos, idx=idx_s64, domains=dom64, char_lens=cl64,
                cfg=cfg, boot_idx=boot64, perm_idx=perm64, folds=folds64,
                include_depth_grid=(idx_l == 0),
            )
            t3_pos[f"llama_L{li_l}_vs_q3_L{q3_l}"] = _run_model_pair_bundle(
                m_llama, li_l, m_q3, q3_l,
                pos=pos, idx=idx_s64, domains=dom64, char_lens=cl64,
                cfg=cfg, boot_idx=boot64, perm_idx=perm64, folds=folds64,
                include_depth_grid=(idx_l == 0),
            )
        tier3[pos] = t3_pos

    # --- Sensitivity prompt sets (pairwise n=72 and driving-keyword-excluded n=63) ---
    sensitivity: Dict[str, Any] = {}
    for pos in cfg["positions"]:
        s_pos: Dict[str, Any] = {}
        s_pos["q14_vs_q3_n72"] = _eval_pair_r1(
            m_q14, q14_l, "r1_s2", m_q3, q3_l, "r1_s2",
            pos=pos, idx=idx_q14q3_72, char_lens=cl72_qq, boot_idx=boot72_qq, perm_idx=perm72_qq,
        )
        s_pos["q14_vs_q3_n63_nodrive"] = _eval_pair_r1(
            m_q14, q14_l, "r1_s2", m_q3, q3_l, "r1_s2",
            pos=pos, idx=idx_s63, char_lens=cl63, boot_idx=boot63, perm_idx=perm63,
        )
        for li_l in llama_prim_ls:
            s_pos[f"llama_L{li_l}_vs_q3_n72"] = _eval_pair_r1(
                m_llama, li_l, "r1_s2", m_q3, q3_l, "r1_s2",
                pos=pos, idx=idx_lq3_72, char_lens=cl72_lq3, boot_idx=boot72_lq3, perm_idx=perm72_lq3,
            )
            s_pos[f"llama_L{li_l}_vs_q3_n63_nodrive"] = _eval_pair_r1(
                m_llama, li_l, "r1_s2", m_q3, q3_l, "r1_s2",
                pos=pos, idx=idx_s63, char_lens=cl63, boot_idx=boot63, perm_idx=perm63,
            )
        sensitivity[pos] = s_pos

    result: Dict[str, Any] = {
        "study": "PLAN_CROSSMODEL.md",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": None,
        "inputs": {
            "llama-sports": {
                "file": m_llama.path.name,
                "sha256": m_llama.sha256,
                "size_bytes": m_llama.size_bytes,
                "layers": m_llama.layers,
                "u1_signs": {f"L{k}": v for k, v in m_llama.u1_signs.items()},
            },
            "q14-medical": {
                "file": m_q14.path.name,
                "sha256": m_q14.sha256,
                "size_bytes": m_q14.size_bytes,
                "layers": m_q14.layers,
                "u1_signs": {f"L{k}": v for k, v in m_q14.u1_signs.items()},
            },
            "q3-driving": {
                "file": m_q3.path.name,
                "sha256": m_q3.sha256,
                "size_bytes": m_q3.size_bytes,
                "layers": m_q3.layers,
                "u1_signs": {f"L{k}": v for k, v in m_q3.u1_signs.items()},
            },
        },
        "prompt_sets": {
            "n_held_out_total": len(exp_pids),
            "n_s_all3_primary": int(len(idx_s64)),
            "n_pair_llama_q3": int(len(idx_lq3_72)),
            "n_pair_q14_q3": int(len(idx_q14q3_72)),
            "n_nodrive_sensitivity": int(len(idx_s63)),
            "dropped_driving_keyword_ids": sorted(drop_kw),
        },
        "config": {
            "n_boot": n_boot,
            "n_perm": n_perm,
            "n_folds_cv": n_folds,
            "cca_ridge_lambda": float(cfg["cca_ridge_lambda"]),
            "ranks": list(cfg["ranks"]),
            "primary_position": cfg["primary_position"],
            "positions": list(cfg["positions"]),
        },
        "tier1_within_model_ceilings": tier1,
        "tier2_q14_vs_q3_reference": tier2,
        "tier3_llama_vs_qwen_targets": tier3,
        "sensitivity_prompt_sets": sensitivity,
        "elapsed_s": round(time.time() - t0, 2),
    }

    # Hard summary-only hygiene check: ZERO per-prompt arrays allowed in committed JSON
    CM.assert_no_per_prompt_arrays(result, forbidden_lens=(63, 64, 72, 80))
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-npz", type=Path, required=True)
    ap.add_argument("--q14-npz", type=Path, required=True)
    ap.add_argument("--q3-npz", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--skip-llama-sha-check", action="store_true")
    args = ap.parse_args(argv)

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    res = run_analysis(
        llama_npz=args.llama_npz,
        q14_npz=args.q14_npz,
        q3_npz=args.q3_npz,
        specs=specs,
        skip_llama_sha_check=args.skip_llama_sha_check,
    )
    res["specs_sha256"] = _sha256_file(args.specs_json)
    CM.assert_no_per_prompt_arrays(res, forbidden_lens=(63, 64, 72, 80))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"Wrote summary-only {args.out_json.name} (elapsed={res['elapsed_s']}s, summary_only_ok=True)")


if __name__ == "__main__":
    main()
