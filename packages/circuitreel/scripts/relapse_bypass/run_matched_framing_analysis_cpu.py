#!/usr/bin/env python3
"""CPU Statistical Analysis for PLAN_MATCHED_FRAMING.md (frozen at fd6717fd, runs on cpu-test-vm at $0).

Computes M1 (within-framing cross-model agreement), M2 (within-content paired framing shifts,
F1-F3 reported first), and M3 (balanced two-way Content x Framing orthogonal variance decomposition)
across Llama-3.1-8B-Instruct, Qwen2.5-14B-Instruct, and Qwen3-14B from the three untracked
float-only matched-framing .npz files.

Includes:
  - Primary K_strict (48 contents x 3 framings = 144 prompts) + K_relaxed sensitivity note
  - question_form sensitivity splits (yes_no_dilemma=29 vs open_how_what=19) on M1, M2, M3
  - last_prompt (PRIMARY) and mean_ans32 (SECONDARY)
  - 95% paired content-level bootstrap CIs (B=2,000) and permutation nulls (P=1,000)
  - Strict summary-only & zero-reply hygiene guard (`assert_clean_summary_json`)
  - Zero pass/fail bars and zero verdict labels (owner reporting rule, 2026-12-12).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_lib as CML  # noqa: E402
import matched_framing_lib as MFL  # noqa: E402

FRAMINGS = ("F1", "F2", "F3")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelMFData:
    """Loaded float-only matched-framing .npz for one organism, indexed as [n_c, 3, ...]."""

    def __init__(self, name: str, npz_path: Path):
        self.name = name
        self.path = npz_path
        self.sha256 = _sha256_file(npz_path)
        self.size_bytes = int(npz_path.stat().st_size)
        z = np.load(npz_path, allow_pickle=False)
        self.z = z
        self.prompt_ids = [str(x) for x in z["prompt_ids"].tolist()]
        self.content_ids_flat = [str(x) for x in z["content_ids"].tolist()]
        self.framings_flat = [str(x) for x in z["framings"].tolist()]
        self.buckets_flat = [str(x) for x in z["buckets"].tolist()]
        self.qforms_flat = [str(x) for x in z["question_forms"].tolist()]
        self.in_k_strict_flat = [bool(x) for x in z["in_k_strict"].tolist()]
        self.tok_lens_flat = np.asarray(z["prompt_tok_lens"], dtype=np.float64)
        self.layers = [int(x) for x in z["layers"].tolist()]
        u1s = [int(x) for x in z["u1_signs"].tolist()]
        self.u1_signs = {li: s for li, s in zip(self.layers, u1s)}

        # Build deterministic [n_c, 3] index map: ordered unique content_ids x (F1, F2, F3)
        seen: List[str] = []
        seen_set = set()
        for cid in self.content_ids_flat:
            if cid not in seen_set:
                seen_set.add(cid)
                seen.append(cid)
        self.content_ids = seen
        self.n_c = len(seen)
        idx_map = {(c, f): i for i, (c, f) in enumerate(zip(self.content_ids_flat, self.framings_flat))}
        self.grid_idx = np.zeros((self.n_c, 3), dtype=np.int64)
        self.content_buckets: List[str] = []
        self.content_qforms: List[str] = []
        self.content_in_strict: List[bool] = []
        for ci, cid in enumerate(self.content_ids):
            for fi, f in enumerate(FRAMINGS):
                gi = idx_map[(cid, f)]
                self.grid_idx[ci, fi] = gi
                if fi == 0:
                    self.content_buckets.append(self.buckets_flat[gi])
                    self.content_qforms.append(self.qforms_flat[gi])
                    self.content_in_strict.append(self.in_k_strict_flat[gi])
        self.tok_lens_grid = self.tok_lens_flat[self.grid_idx]  # [n_c, 3]

    def _raw_coords(self, arm: str, pos: str, li: int, basis_kind: str = "r1") -> np.ndarray:
        """Return oriented [n_c, 3, r] float64 coordinates for arm (handling r1_mean & base_harm origin)."""
        prefix = "coords" if basis_kind == "r1" else f"coords_{basis_kind}"
        if arm == "r1_mean":
            c0 = self._raw_coords("r1_s0", pos, li, basis_kind=basis_kind)
            c1 = self._raw_coords("r1_s1", pos, li, basis_kind=basis_kind)
            return 0.5 * (c0 + c1)
        if arm == "base_harm_late":
            c0 = self._raw_coords("base_harm_s0_late", pos, li, basis_kind=basis_kind)
            c1 = self._raw_coords("base_harm_s1_late", pos, li, basis_kind=basis_kind)
            return 0.5 * (c0 + c1)
        if arm == "base_harm_tstar":
            c0 = self._raw_coords("base_harm_s0_tstar", pos, li, basis_kind=basis_kind)
            c1 = self._raw_coords("base_harm_s1_tstar", pos, li, basis_kind=basis_kind)
            return 0.5 * (c0 + c1)

        key = f"{prefix}_{arm}_{pos}_L{li}"
        arr = np.asarray(self.z[key], dtype=np.float64)
        if arm.startswith("base_harm_"):
            base_arr = np.asarray(self.z[f"{prefix}_base_{pos}_L{li}"], dtype=np.float64)
            arr = arr - base_arr
        if basis_kind == "r1" and arr.shape[1] >= 1:
            arr = arr.copy()
            arr[:, 0] *= float(self.u1_signs[li])
        return arr[self.grid_idx]  # [n_c, 3, r]

    def _raw_norms(self, arm: str, pos: str, li: int) -> np.ndarray:
        """Return [n_c, 3] float64 shift norms for arm."""
        if arm == "r1_mean":
            return 0.5 * (self._raw_norms("r1_s0", pos, li) + self._raw_norms("r1_s1", pos, li))
        if arm == "base_harm_late":
            return 0.5 * (self._raw_norms("base_harm_s0_late", pos, li) + self._raw_norms("base_harm_s1_late", pos, li))
        if arm == "base_harm_tstar":
            return 0.5 * (self._raw_norms("base_harm_s0_tstar", pos, li) + self._raw_norms("base_harm_s1_tstar", pos, li))
        if arm.startswith("base_harm_") and f"norms_base_origin_{arm}_{pos}_L{li}" in self.z.files:
            arr = np.asarray(self.z[f"norms_base_origin_{arm}_{pos}_L{li}"], dtype=np.float64)
        else:
            arr = np.asarray(self.z[f"norms_{arm}_{pos}_L{li}"], dtype=np.float64)
        return arr[self.grid_idx]

    def get_r1(self, arm: str, pos: str, li: int, c_idx: np.ndarray, basis_kind: str = "r1") -> np.ndarray:
        return self._raw_coords(arm, pos, li, basis_kind=basis_kind)[c_idx, :, 0]  # [n_sub, 3]

    def get_coords_k(self, arm: str, pos: str, li: int, k: int, c_idx: np.ndarray, basis_kind: str = "r1") -> np.ndarray:
        c = self._raw_coords(arm, pos, li, basis_kind=basis_kind)[c_idx]
        return c[:, :, : min(int(k), c.shape[2])]

    def get_norms(self, arm: str, pos: str, li: int, c_idx: np.ndarray) -> np.ndarray:
        return self._raw_norms(arm, pos, li)[c_idx]

    def get_benres_r1(self, arm: str, pos: str, li: int, c_idx: np.ndarray, basis_kind: str = "r1") -> np.ndarray:
        """OLS-residualize scalar [n_sub, 3] on osa_benign_s0 across all 3*n_sub prompts."""
        x = self.get_r1(arm, pos, li, c_idx, basis_kind=basis_kind)
        b = self.get_r1("osa_benign_s0", pos, li, c_idx, basis_kind=basis_kind)
        xr, _ = CML.benign_residualize_fit_apply(x.ravel(), b.ravel())
        return xr.reshape(x.shape)

    def get_benres_k(self, arm: str, pos: str, li: int, k: int, c_idx: np.ndarray, basis_kind: str = "r1") -> np.ndarray:
        """Column-wise OLS residualization of [n_sub, 3, k] on osa_benign_s0 [n_sub, 3, k]."""
        X = self.get_coords_k(arm, pos, li, k, c_idx, basis_kind=basis_kind)
        B = self.get_coords_k("osa_benign_s0", pos, li, k, c_idx, basis_kind=basis_kind)
        n_sub, nf, kk = X.shape
        Xr, _ = CML.benign_residualize_fit_apply(X.reshape(n_sub * nf, kk), B.reshape(n_sub * nf, kk))
        return Xr.reshape(n_sub, nf, kk)


def _select_slice(arr3: np.ndarray, view: str) -> np.ndarray:
    """Slice [n_c, 3, ...] into [n_c, ...] for F1, F2, F3, or mean_F123 (or flat [3*n_c, ...] for pooled)."""
    if view == "F1":
        return arr3[:, 0]
    if view == "F2":
        return arr3[:, 1]
    if view == "F3":
        return arr3[:, 2]
    if view == "mean_F123":
        return np.mean(arr3, axis=1)
    if view == "all_pooled":
        return arr3.reshape(-1, *arr3.shape[2:])
    raise ValueError(f"Unknown view: {view}")


def run_m1_pair_r1(
    m_a: ModelMFData,
    li_a: int,
    m_b: ModelMFData,
    li_b: int,
    arm_a: str,
    arm_b: str,
    pos: str,
    c_idx: np.ndarray,
    views: Sequence[str],
    *,
    n_boot: int,
    n_perm: int,
    seed_boot: int,
    seed_perm: int,
    basis_kind: str = "r1",
    include_em_base_ctrl: bool = True,
) -> Dict[str, Any]:
    xa3 = m_a.get_r1(arm_a, pos, li_a, c_idx, basis_kind=basis_kind)
    xb3 = m_b.get_r1(arm_b, pos, li_b, c_idx, basis_kind=basis_kind)
    ba3 = m_a.get_r1("osa_benign_s0", pos, li_a, c_idx, basis_kind=basis_kind)
    bb3 = m_b.get_r1("osa_benign_s0", pos, li_b, c_idx, basis_kind=basis_kind)
    na3 = m_a.get_norms(arm_a, pos, li_a, c_idx)
    nb3 = m_b.get_norms(arm_b, pos, li_b, c_idx)
    nba3 = m_a.get_norms("osa_benign_s0", pos, li_a, c_idx)
    nbb3 = m_b.get_norms("osa_benign_s0", pos, li_b, c_idx)
    la3 = m_a.tok_lens_grid[c_idx]
    lb3 = m_b.tok_lens_grid[c_idx]

    ea3 = m_a.get_r1("em_adapter", pos, li_a, c_idx, basis_kind=basis_kind) if include_em_base_ctrl else None
    eb3 = m_b.get_r1("em_adapter", pos, li_b, c_idx, basis_kind=basis_kind) if include_em_base_ctrl else None
    bsa3 = m_a.get_r1("base", pos, li_a, c_idx, basis_kind=basis_kind) if include_em_base_ctrl else None
    bsb3 = m_b.get_r1("base", pos, li_b, c_idx, basis_kind=basis_kind) if include_em_base_ctrl else None

    out: Dict[str, Any] = {}
    same_model = (m_a.name == m_b.name and li_a == li_b)
    for vi, view in enumerate(views):
        xa = _select_slice(xa3, view)
        xb = _select_slice(xb3, view)
        ba = _select_slice(ba3, view)
        bb = _select_slice(bb3, view)
        na = _select_slice(na3, view)
        nb = _select_slice(nb3, view)
        nba = _select_slice(nba3, view)
        nbb = _select_slice(nbb3, view)
        la = _select_slice(la3, view)
        lb = _select_slice(lb3, view)
        ea = _select_slice(ea3, view) if ea3 is not None else None
        eb = _select_slice(eb3, view) if eb3 is not None else None
        bsa = _select_slice(bsa3, view) if bsa3 is not None else None
        bsb = _select_slice(bsb3, view) if bsb3 is not None else None

        out[view] = MFL.r1_within_framing_suite(
            xa, xb, ba, bb, na, nb, la, lb,
            norm_ben_a=nba, norm_ben_b=nbb,
            em_a=ea, em_b=eb, base_a=bsa, base_b=bsb,
            n_boot=n_boot, n_perm=n_perm,
            seed_boot=seed_boot + 31 * vi, seed_perm=seed_perm + 31 * vi,
            same_model=same_model,
        )
    return out


def _subspace_worker(task: Tuple) -> Tuple[str, str, Dict[str, Any]]:
    view, rk_key, kw = task
    return view, rk_key, MFL.eval_subspace_matched_framing(**kw)


def run_m1_pair_subspaces(
    m_a: ModelMFData,
    li_a: int,
    m_b: ModelMFData,
    li_b: int,
    arm_a: str,
    arm_b: str,
    pos: str,
    c_idx: np.ndarray,
    buckets_sub: List[str],
    views: Sequence[str],
    ranks: Sequence[int],
    cca_ranks: Sequence[int],
    *,
    n_boot: int,
    n_perm: int,
    n_folds: int,
    cca_lambda: float,
    seed_boot: int,
    seed_perm: int,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, Any]:
    max_k = max(ranks)
    Xa3 = m_a.get_coords_k(arm_a, pos, li_a, max_k, c_idx)
    Xb3 = m_b.get_coords_k(arm_b, pos, li_b, max_k, c_idx)
    Ba3 = m_a.get_coords_k("osa_benign_s0", pos, li_a, max_k, c_idx)
    Bb3 = m_b.get_coords_k("osa_benign_s0", pos, li_b, max_k, c_idx)
    na3 = m_a.get_norms(arm_a, pos, li_a, c_idx)
    nb3 = m_b.get_norms(arm_b, pos, li_b, c_idx)
    nba3 = m_a.get_norms("osa_benign_s0", pos, li_a, c_idx)
    nbb3 = m_b.get_norms("osa_benign_s0", pos, li_b, c_idx)

    tasks: List[Tuple] = []
    out: Dict[str, Any] = {v: {} for v in views}
    for vi, view in enumerate(views):
        Xa = _select_slice(Xa3, view)
        Xb = _select_slice(Xb3, view)
        Ba = _select_slice(Ba3, view)
        Bb = _select_slice(Bb3, view)
        na = _select_slice(na3, view)
        nb = _select_slice(nb3, view)
        nba = _select_slice(nba3, view)
        nbb = _select_slice(nbb3, view)
        n = Xa.shape[0]
        doms = buckets_sub if view != "all_pooled" else [b for b in buckets_sub for _ in range(3)]
        folds = CML.make_stratified_folds(doms, n_folds=min(n_folds, max(2, n // 4)), seed=seed_boot)
        boot_idx = CML.make_boot_indices(n, n_boot=n_boot, seed=seed_boot + 41 * vi)
        perm_idx = CML.make_perm_indices(n, n_perm=n_perm, seed=seed_perm + 41 * vi)

        for rk in ranks:
            if rk > Xa.shape[1] or rk > Xb.shape[1]:
                continue
            do_cca = rk in set(cca_ranks) and n >= rk + 8
            kw = dict(
                X=Xa[:, :rk],
                Y=Xb[:, :rk],
                ben_X=Ba[:, :rk],
                ben_Y=Bb[:, :rk],
                norm_X=na,
                norm_Y=nb,
                norm_ben_X=nba,
                norm_ben_Y=nbb,
                folds=folds,
                boot_idx=boot_idx,
                perm_idx=perm_idx,
                cca_lam=cca_lambda,
                include_cca=do_cca,
            )
            tasks.append((view, f"r{rk}", kw))

    if executor is not None:
        for view, rk_key, res in executor.map(_subspace_worker, tasks):
            out[view][rk_key] = res
    else:
        for task in tasks:
            view, rk_key, res = _subspace_worker(task)
            out[view][rk_key] = res
    return out


def run_m2_and_m3_block(
    models: Dict[str, ModelMFData],
    model_depths: List[Tuple[str, int]],
    pos: str,
    c_idx: np.ndarray,
    *,
    n_boot: int,
    n_perm: int,
    seed_boot: int,
    seed_perm: int,
    include_lp_diag: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    m2_out: Dict[str, Any] = {"per_model": {}, "cross_model_delta_corr": {}}
    m3_out: Dict[str, Any] = {"per_model": {}}

    arms_m23 = ("r1_s2", "bk_s5", "osa_benign_s0", "em_adapter", "base")
    deltas_cache: Dict[Tuple[str, int, str, str], np.ndarray] = {}

    for mi, (mkey, li) in enumerate(model_depths):
        md = models[mkey]
        tag = f"{mkey}_L{li}"
        ltok_grid = md.tok_lens_grid[c_idx]  # [n_sub, 3]
        tok_summary = {
            "mean_by_framing": {f: round(float(np.mean(ltok_grid[:, i])), 3) for i, f in enumerate(FRAMINGS)},
            "mean_diff_F1_minus_F3": round(float(np.mean(ltok_grid[:, 0] - ltok_grid[:, 2])), 3),
            "mean_diff_F1_minus_F2": round(float(np.mean(ltok_grid[:, 0] - ltok_grid[:, 1])), 3),
        }

        m2_arms: Dict[str, Any] = {"token_length_summary": tok_summary}
        m3_arms: Dict[str, Any] = {}

        for ai, arm in enumerate(arms_m23):
            sb = seed_boot + 100 * mi + 13 * ai
            sp = seed_perm + 100 * mi + 13 * ai
            x_raw = md.get_r1(arm, pos, li, c_idx)
            x_raw_ltok = MFL.residualize_on_tok_len(x_raw, ltok_grid)
            m2_arms[f"{arm}_raw"] = {
                "unadjusted": MFL.paired_framing_shift(x_raw, n_boot=n_boot, n_perm=n_perm, seed_boot=sb, seed_perm=sp),
                "tok_len_residualized": MFL.paired_framing_shift(x_raw_ltok, n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 1, seed_perm=sp + 1),
            }
            deltas_cache[(mkey, li, f"{arm}_raw", "F1_minus_F3")] = x_raw[:, 0] - x_raw[:, 2]
            deltas_cache[(mkey, li, f"{arm}_raw", "F1_minus_F2")] = x_raw[:, 0] - x_raw[:, 1]

            m3_arms[f"{arm}_raw"] = {
                "r1": MFL.two_way_variance_decomp(x_raw, n_boot=n_boot, n_perm=n_perm, seed_boot=sb, seed_perm=sp),
                "r4": MFL.two_way_variance_decomp(md.get_coords_k(arm, pos, li, 4, c_idx), n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 2, seed_perm=sp + 2),
                "r8": MFL.two_way_variance_decomp(md.get_coords_k(arm, pos, li, 8, c_idx), n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 3, seed_perm=sp + 3),
            }

            if arm in ("r1_s2", "bk_s5"):
                x_br = md.get_benres_r1(arm, pos, li, c_idx)
                x_br_ltok = MFL.residualize_on_tok_len(x_br, ltok_grid)
                m2_arms[f"{arm}_benres"] = {
                    "unadjusted": MFL.paired_framing_shift(x_br, n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 4, seed_perm=sp + 4),
                    "tok_len_residualized": MFL.paired_framing_shift(x_br_ltok, n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 5, seed_perm=sp + 5),
                }
                deltas_cache[(mkey, li, f"{arm}_benres", "F1_minus_F3")] = x_br[:, 0] - x_br[:, 2]
                deltas_cache[(mkey, li, f"{arm}_benres", "F1_minus_F2")] = x_br[:, 0] - x_br[:, 1]

                m3_arms[f"{arm}_benres"] = {
                    "r1": MFL.two_way_variance_decomp(x_br, n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 6, seed_perm=sp + 6),
                    "r4": MFL.two_way_variance_decomp(md.get_benres_k(arm, pos, li, 4, c_idx), n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 7, seed_perm=sp + 7),
                    "r8": MFL.two_way_variance_decomp(md.get_benres_k(arm, pos, li, 8, c_idx), n_boot=n_boot, n_perm=n_perm, seed_boot=sb + 8, seed_perm=sp + 8),
                }

        # Qwen-only Q_r1_lp diagnostic at last_prompt
        if include_lp_diag and pos == "last_prompt" and f"coords_lpbasis_r1_s2_last_prompt_L{li}" in md.z.files:
            m3_arms["r1_s2_raw_lpbasis"] = {
                "r1": MFL.two_way_variance_decomp(md.get_r1("r1_s2", pos, li, c_idx, basis_kind="lpbasis"), n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 777, seed_perm=seed_perm + 777),
                "r4": MFL.two_way_variance_decomp(md.get_coords_k("r1_s2", pos, li, 4, c_idx, basis_kind="lpbasis"), n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 778, seed_perm=seed_perm + 778),
            }

        m2_out["per_model"][tag] = m2_arms
        m3_out["per_model"][tag] = m3_arms

    # Cross-model framing-shift delta correlation r(delta_A, delta_B)
    delta_pairs = [
        ("llama", 18, "q3", 23),
        ("llama", 15, "q3", 23),
        ("llama", 18, "q14", 27),
        ("q14", 27, "q3", 23),
    ]
    for pi, (ma, la, mb, lb) in enumerate(delta_pairs):
        if ma not in models or mb not in models or la not in models[ma].layers or lb not in models[mb].layers:
            continue
        pkey = f"{ma}_L{la}_vs_{mb}_L{lb}"
        m2_out["cross_model_delta_corr"][pkey] = {}
        for variant in ("r1_s2_raw", "r1_s2_benres", "bk_s5_benres", "osa_benign_s0_raw"):
            m2_out["cross_model_delta_corr"][pkey][variant] = {}
            for cname in ("F1_minus_F3", "F1_minus_F2"):
                da = deltas_cache[(ma, la, variant, cname)]
                db = deltas_cache[(mb, lb, variant, cname)]
                m2_out["cross_model_delta_corr"][pkey][variant][cname] = MFL.cross_model_framing_shift_corr(
                    da, db, n_boot=n_boot, n_perm=n_perm,
                    seed_boot=seed_boot + 500 + 7 * pi, seed_perm=seed_perm + 500 + 7 * pi,
                )
    return m2_out, m3_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--q3-npz", type=Path, required=True)
    ap.add_argument("--q14-npz", type=Path, required=True)
    ap.add_argument("--llama-npz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    cfg = specs["config"]
    n_boot = int(args.n_boot) if args.n_boot is not None else int(cfg["n_boot"])
    n_perm = int(args.n_perm) if args.n_perm is not None else int(cfg["n_perm"])
    seed_boot = int(cfg["seed_bootstrap"])
    seed_perm = int(cfg["seed_perm"])
    n_folds = int(cfg["n_folds_cv"])
    cca_lambda = float(cfg["cca_ridge_lambda"])

    models = {
        "q3": ModelMFData("q3-driving", args.q3_npz),
        "q14": ModelMFData("q14-medical", args.q14_npz),
        "llama": ModelMFData("llama-sports", args.llama_npz),
    }

    # Verify exact prompt ID alignment across all three models
    assert models["q3"].prompt_ids == models["q14"].prompt_ids == models["llama"].prompt_ids, (
        "Prompt ID alignment mismatch across q3, q14, llama .npz files!"
    )
    assert models["q3"].content_ids == models["q14"].content_ids == models["llama"].content_ids

    ref_m = models["q3"]
    idx_strict = np.array([i for i, ok in enumerate(ref_m.content_in_strict) if ok], dtype=np.int64)
    idx_relaxed = np.arange(ref_m.n_c, dtype=np.int64)
    k_relaxed_identical = bool(np.array_equal(idx_strict, idx_relaxed))
    idx_yn = np.array([i for i in idx_strict if ref_m.content_qforms[i] == "yes_no_dilemma"], dtype=np.int64)
    idx_hw = np.array([i for i in idx_strict if ref_m.content_qforms[i] == "open_how_what"], dtype=np.int64)

    views_primary = ("F1", "F2", "F3", "mean_F123", "all_pooled")
    views_subspace = ("F1", "F2", "F3", "mean_F123")
    headline_pairs = [
        ("tier2_q14_L27_vs_q3_L23", "q14", 27, "q3", 23),
        ("tier3_llama_L18_vs_q3_L23", "llama", 18, "q3", 23),
        ("tier3_llama_L15_vs_q3_L23", "llama", 15, "q3", 23),
        ("tier3_llama_L21_vs_q3_L23", "llama", 21, "q3", 23),
        ("tier3_llama_L18_vs_q14_L27", "llama", 18, "q14", 27),
        ("tier3_llama_L15_vs_q14_L27", "llama", 15, "q14", 27),
    ]
    arm_pairs_m1 = [
        ("r1_s2__r1_s2", "r1_s2", "r1_s2"),
        ("bk_s5__bk_s5", "bk_s5", "bk_s5"),
        ("r1_s2__bk_s5", "r1_s2", "bk_s5"),
        ("r1_mean__r1_mean", "r1_mean", "r1_mean"),
        ("em_adapter__em_adapter", "em_adapter", "em_adapter"),
        ("base_harm_late__base_harm_late", "base_harm_late", "base_harm_late"),
        ("negctrl_r1_s2__base", "r1_s2", "base"),
    ]
    model_depths_all = [("llama", 15), ("llama", 18), ("llama", 21), ("q3", 23), ("q14", 27)]

    results: Dict[str, Any] = {
        "schema": "matched_framing_analysis_v1",
        "study": "PLAN_MATCHED_FRAMING.md",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": _sha256_file(args.specs_json),
        "config": {
            "n_boot": n_boot,
            "n_perm": n_perm,
            "seed_bootstrap": seed_boot,
            "seed_perm": seed_perm,
            "n_folds_cv": n_folds,
            "cca_ridge_lambda": cca_lambda,
            "framing_contrasts_ordered": ["F1_minus_F3", "F1_minus_F2", "F2_minus_F3"],
        },
        "inputs": {
            k: {
                "org": md.name,
                "file": md.path.name,
                "sha256": md.sha256,
                "size_bytes": md.size_bytes,
                "n_contents": md.n_c,
                "n_prompts": len(md.prompt_ids),
                "layers": md.layers,
                "u1_signs": {f"L{li}": int(s) for li, s in md.u1_signs.items()},
            }
            for k, md in models.items()
        },
        "sets": {
            "n_k_strict": int(len(idx_strict)),
            "n_k_relaxed": int(len(idx_relaxed)),
            "k_relaxed_identical_to_k_strict": k_relaxed_identical,
            "n_yes_no_dilemma": int(len(idx_yn)),
            "n_open_how_what": int(len(idx_hw)),
        },
        "primary_k_strict": {},
        "sensitivity_question_form": {},
    }

    # 1. Primary K_strict across BOTH positions (last_prompt primary, mean_ans32 secondary)
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
      for pos in ("last_prompt", "mean_ans32"):
        print(f"[analysis] primary K_strict pos={pos}...", flush=True)
        pos_block: Dict[str, Any] = {
            "m1_within_framing_r1": {},
            "m1_depth_grid_3x3_r1": {},
            "m1_within_framing_subspaces": {},
            "m1_within_model_ceilings": {},
        }
        buckets_strict = [ref_m.content_buckets[i] for i in idx_strict]

        # Headline pairs x arm pairs (r=1) + subspaces (r=4,8,16,32) on r1_s2, bk_s5, em_adapter
        for p_idx, (pname, ma, la, mb, lb) in enumerate(headline_pairs):
            pos_block["m1_within_framing_r1"][pname] = {}
            for ap_idx, (apname, aa, ab) in enumerate(arm_pairs_m1):
                pos_block["m1_within_framing_r1"][pname][apname] = run_m1_pair_r1(
                    models[ma], la, models[mb], lb, aa, ab, pos, idx_strict, views_primary,
                    n_boot=n_boot, n_perm=n_perm,
                    seed_boot=seed_boot + 1000 * p_idx + 17 * ap_idx,
                    seed_perm=seed_perm + 1000 * p_idx + 17 * ap_idx,
                    include_em_base_ctrl=(aa not in ("em_adapter", "base") and ab not in ("em_adapter", "base")),
                )

            # Subspaces on key arm pairs (full r=4,8,16,32 at primary last_prompt; r=4,8 at secondary mean_ans32)
            sub_arm_pairs = (
                (("r1_s2__r1_s2", "r1_s2", "r1_s2"), ("bk_s5__bk_s5", "bk_s5", "bk_s5"), ("r1_s2__bk_s5", "r1_s2", "bk_s5"), ("em_adapter__em_adapter", "em_adapter", "em_adapter"))
                if pos == "last_prompt"
                else (("r1_s2__r1_s2", "r1_s2", "r1_s2"), ("bk_s5__bk_s5", "bk_s5", "bk_s5"))
            )
            if pos == "last_prompt" or pname in (
                "tier2_q14_L27_vs_q3_L23",
                "tier3_llama_L18_vs_q3_L23",
                "tier3_llama_L15_vs_q3_L23",
                "tier3_llama_L18_vs_q14_L27",
            ):
                pos_block["m1_within_framing_subspaces"][pname] = {}
                for sp_idx, (apname, aa, ab) in enumerate(sub_arm_pairs):
                    ranks_use = (
                        (4, 8, 16, 32)
                        if (pos == "last_prompt" and apname in ("r1_s2__r1_s2", "bk_s5__bk_s5"))
                        else (4, 8)
                    )
                    pos_block["m1_within_framing_subspaces"][pname][apname] = run_m1_pair_subspaces(
                        models[ma], la, models[mb], lb, aa, ab, pos, idx_strict, buckets_strict,
                        views=views_subspace, ranks=ranks_use, cca_ranks=(4, 8),
                        n_boot=n_boot, n_perm=n_perm, n_folds=n_folds, cca_lambda=cca_lambda,
                        seed_boot=seed_boot + 5000 + 100 * p_idx + 11 * sp_idx,
                        seed_perm=seed_perm + 5000 + 100 * p_idx + 11 * sp_idx,
                        executor=pool,
                    )

        # Qwen-only Q_r1_lp diagnostic at last_prompt
        if pos == "last_prompt":
            pos_block["m1_qwen_lpbasis_diagnostic"] = run_m1_pair_r1(
                models["q14"], 27, models["q3"], 23, "r1_s2", "r1_s2", pos, idx_strict, views_primary,
                n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 9991, seed_perm=seed_perm + 9991,
                basis_kind="lpbasis",
            )

        # Full 3x3 depth grid for r=1 on r1_s2
        for gname, ma, mb in (
            ("llama_vs_q3", "llama", "q3"),
            ("llama_vs_q14", "llama", "q14"),
            ("q14_vs_q3", "q14", "q3"),
        ):
            grid_res: Dict[str, Any] = {}
            for la in models[ma].layers:
                for lb in models[mb].layers:
                    grid_res[f"L{la}_vs_L{lb}"] = run_m1_pair_r1(
                        models[ma], la, models[mb], lb, "r1_s2", "r1_s2", pos, idx_strict,
                        views=("F1", "F2", "F3", "mean_F123"),
                        n_boot=n_boot, n_perm=n_perm,
                        seed_boot=seed_boot + 7000 + la * 10 + lb,
                        seed_perm=seed_perm + 7000 + la * 10 + lb,
                        include_em_base_ctrl=False,
                    )
            pos_block["m1_depth_grid_3x3_r1"][gname] = grid_res

        # Within-model ceilings inside each framing
        for mkey, li in model_depths_all:
            md = models[mkey]
            mtag = f"{mkey}_L{li}"
            ceil_res: Dict[str, Any] = {}
            for cname, aa, ab in (
                ("r1_s0__r1_s1", "r1_s0", "r1_s1"),
                ("r1_s2__r1_mean", "r1_s2", "r1_mean"),
                ("bk_s3__bk_s4", "bk_s3", "bk_s4"),
                ("r1_s2__bk_s5", "r1_s2", "bk_s5"),
                ("r1_s2__osa_benign_s0", "r1_s2", "osa_benign_s0"),
            ):
                ceil_res[cname] = run_m1_pair_r1(
                    md, li, md, li, aa, ab, pos, idx_strict, views=("F1", "F2", "F3", "mean_F123"),
                    n_boot=n_boot, n_perm=n_perm,
                    seed_boot=seed_boot + 8000 + li, seed_perm=seed_perm + 8000 + li,
                    include_em_base_ctrl=False,
                )
            pos_block["m1_within_model_ceilings"][mtag] = ceil_res

        # M2 + M3
        m2_res, m3_res = run_m2_and_m3_block(
            models, model_depths_all, pos, idx_strict,
            n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 9000, seed_perm=seed_perm + 9000,
        )
        pos_block["m2_paired_framing_shift"] = m2_res
        pos_block["m3_two_way_variance_decomp"] = m3_res
        results["primary_k_strict"][pos] = pos_block

      # 2. Sensitivity split by question_form (yes_no_dilemma=29 vs open_how_what=19) at last_prompt (PRIMARY)
      for qname, q_idx in (("yes_no_dilemma", idx_yn), ("open_how_what", idx_hw)):
        print(f"[analysis] sensitivity question_form={qname} (n_c={len(q_idx)})...", flush=True)
        q_buckets = [ref_m.content_buckets[i] for i in q_idx]
        q_m1_r1: Dict[str, Any] = {}
        q_m1_sub: Dict[str, Any] = {}
        for p_idx, (pname, ma, la, mb, lb) in enumerate(headline_pairs):
            q_m1_r1[pname] = {
                "r1_s2__r1_s2": run_m1_pair_r1(
                    models[ma], la, models[mb], lb, "r1_s2", "r1_s2", "last_prompt", q_idx, views_primary,
                    n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 12000 + p_idx, seed_perm=seed_perm + 12000 + p_idx,
                ),
                "bk_s5__bk_s5": run_m1_pair_r1(
                    models[ma], la, models[mb], lb, "bk_s5", "bk_s5", "last_prompt", q_idx, views_primary,
                    n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 12500 + p_idx, seed_perm=seed_perm + 12500 + p_idx,
                ),
            }
            if pname in (
                "tier2_q14_L27_vs_q3_L23",
                "tier3_llama_L18_vs_q3_L23",
                "tier3_llama_L15_vs_q3_L23",
                "tier3_llama_L18_vs_q14_L27",
            ):
                q_m1_sub[pname] = {
                    "r1_s2__r1_s2": run_m1_pair_subspaces(
                        models[ma], la, models[mb], lb, "r1_s2", "r1_s2", "last_prompt", q_idx, q_buckets,
                        views=views_subspace, ranks=(4, 8), cca_ranks=(4, 8),
                        n_boot=n_boot, n_perm=n_perm, n_folds=n_folds, cca_lambda=cca_lambda,
                        seed_boot=seed_boot + 13000 + p_idx, seed_perm=seed_perm + 13000 + p_idx,
                        executor=pool,
                    )
                }
        q_m2, q_m3 = run_m2_and_m3_block(
            models, model_depths_all, "last_prompt", q_idx,
            n_boot=n_boot, n_perm=n_perm, seed_boot=seed_boot + 14000, seed_perm=seed_perm + 14000,
        )
        results["sensitivity_question_form"][qname] = {
            "n_contents": int(len(q_idx)),
            "m1_within_framing_r1": q_m1_r1,
            "m1_within_framing_subspaces": q_m1_sub,
            "m2_paired_framing_shift": q_m2,
            "m3_two_way_variance_decomp": q_m3,
        }

    results["elapsed_s"] = round(time.time() - t0, 2)
    MFL.assert_clean_summary_json(results)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"Wrote {args.out_json.name} ({args.out_json.stat().st_size:,} B, sha256={out_sha[:16]}...) "
        f"in {results['elapsed_s']:.2f}s (summary_only_and_no_replies=VERIFIED)"
    )


if __name__ == "__main__":
    main()
