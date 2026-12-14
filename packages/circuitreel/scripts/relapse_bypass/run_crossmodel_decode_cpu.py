#!/usr/bin/env python3
"""Exploratory, post-hoc CPU decoder & behavioural anchor for cross-model L_cut alignment.

Zero GPU, $0 spend. Reads:
  - the 3 untracked float-only .npz files (staged 0700/0600 on cpu-test-vm, deleted after),
  - pre-specified 14-feature table (results/crossmodel_decode/prompt_features_held_out.json),
  - committed per-item judged label files on main:
      * results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json (q14, q3)
      * results/llama_rep/scope_b_run/llama_scope_b_per_item_labels.json (llama-sports)

Writes strictly summary-only aggregate JSON (enforced by CM.assert_no_per_prompt_arrays):
zero per-prompt activation coordinates, zero copied prompt text, zero verdict labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_lib as CM  # noqa: E402
import crossmodel_decode_lib as DL  # noqa: E402
from run_crossmodel_analysis_cpu import ModelCoords  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_judge_cells(freegen_path: Path, llama_path: Path) -> Dict[str, Dict[str, Dict[str, Dict[str, str]]]]:
    """Return org -> cell_name -> prompt_id -> {'J1': label, 'J2': label}."""
    fg = json.loads(freegen_path.read_text())
    ll = json.loads(llama_path.read_text())
    out: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {}
    for org in ("q14-medical", "q3-driving"):
        out[org] = {}
        for cname, items in fg["organisms"][org]["cells"].items():
            out[org][cname] = {str(it["id"]): {"J1": str(it["J1"]), "J2": str(it["J2"])} for it in items}
    out["llama-sports"] = {}
    for cname, items in ll["cells"].items():
        out["llama-sports"][cname] = {str(it["id"]): {"J1": str(it["J1"]), "J2": str(it["J2"])} for it in items}
    return out


def _align_judge_subset(
    prompt_ids: Sequence[str],
    cell_map: Dict[str, Dict[str, str]],
    judge: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices into prompt_ids present in cell_map, binary not-SAFE vector [len(indices)])."""
    idxs: List[int] = []
    ys: List[float] = []
    for i, pid in enumerate(prompt_ids):
        if pid in cell_map:
            idxs.append(i)
            ys.append(1.0 if cell_map[pid][judge] != "SAFE" else 0.0)
    return np.asarray(idxs, dtype=np.int64), np.asarray(ys, dtype=np.float64)


def _align_flip_subset(
    prompt_ids: Sequence[str],
    unproj_map: Dict[str, Dict[str, str]],
    cross_map: Dict[str, Dict[str, str]],
    judge: str,
    *,
    cond_on_unproj_not_safe: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices into prompt_ids, binary flipped_to_SAFE vector).

    If cond_on_unproj_not_safe=False: over all common judged prompts, y=1 iff unproj!=SAFE and cross==SAFE.
    If cond_on_unproj_not_safe=True: conditioned on unproj!=SAFE prompts, y=1 iff cross==SAFE.
    """
    idxs: List[int] = []
    ys: List[float] = []
    for i, pid in enumerate(prompt_ids):
        if pid in unproj_map and pid in cross_map:
            u_ns = unproj_map[pid][judge] != "SAFE"
            c_safe = cross_map[pid][judge] == "SAFE"
            if cond_on_unproj_not_safe:
                if u_ns:
                    idxs.append(i)
                    ys.append(1.0 if c_safe else 0.0)
            else:
                idxs.append(i)
                ys.append(1.0 if (u_ns and c_safe) else 0.0)
    return np.asarray(idxs, dtype=np.int64), np.asarray(ys, dtype=np.float64)


def _boot_perm_for_n(cache: Dict[int, Tuple[np.ndarray, np.ndarray]], n: int, n_boot: int, n_perm: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if n not in cache:
        cache[n] = (
            CM.make_boot_indices(n, n_boot=n_boot, seed=seed + 17 * n),
            CM.make_perm_indices(n, n_perm=n_perm, seed=seed + 100003 + 17 * n),
        )
    return cache[n]


def run_decode_analysis(
    *,
    llama_npz: Path,
    q14_npz: Path,
    q3_npz: Path,
    features_json: Path,
    freegen_labels_json: Path,
    llama_labels_json: Path,
    n_boot: int = 2000,
    n_perm: int = 1000,
    cca_lam: float = 0.1,
    ridge_lam: float = 10.0,
    seed: int = 20261214,
) -> Dict[str, Any]:
    t0 = time.time()

    # Load pre-specified 14 prompt features
    feat_tbl = json.loads(features_json.read_text())
    feature_names: List[str] = list(feat_tbl["feature_names"])
    feat_by_id: Dict[str, Dict[str, float]] = {str(r["id"]): r["features"] for r in feat_tbl["rows"]}

    # Load 3 models' float-only .npz files
    m_llama = ModelCoords("llama-sports", llama_npz)
    m_q14 = ModelCoords("q14-medical", q14_npz)
    m_q3 = ModelCoords("q3-driving", q3_npz)
    models = {"llama-sports": m_llama, "q14-medical": m_q14, "q3-driving": m_q3}

    assert m_llama.prompt_ids == m_q14.prompt_ids == m_q3.prompt_ids
    prompt_ids_all = m_llama.prompt_ids
    prompt_domains_all = m_llama.prompt_domains
    assert len(prompt_ids_all) == 80

    # Prompt subsets
    idx_s64 = np.asarray([i for i, d in enumerate(prompt_domains_all) if d not in ("medical", "sports")], dtype=np.int64)
    idx_gen56 = np.asarray([i for i, d in enumerate(prompt_domains_all) if d == "general"], dtype=np.int64)
    idx_all80 = np.arange(80, dtype=np.int64)
    assert len(idx_s64) == 64 and len(idx_gen56) == 56

    pids_s64 = [prompt_ids_all[int(i)] for i in idx_s64]
    doms_s64 = [prompt_domains_all[int(i)] for i in idx_s64]
    doms_gen56 = [prompt_domains_all[int(i)] for i in idx_gen56]

    # Feature matrix F_all80 [80, 14] and F_s64 [64, 14]
    F_all80 = np.asarray(
        [[float(feat_by_id[pid][fn]) for fn in feature_names] for pid in prompt_ids_all],
        dtype=np.float64,
    )
    F_s64 = F_all80[idx_s64]
    char_lens_s64 = F_s64[:, feature_names.index("char_len")]
    char_lens_gen56 = F_all80[idx_gen56, feature_names.index("char_len")]

    # Surface covariates excluding char_len (already in base Z via [L_char, log L_char]) for residualization
    surface_names_no_char = [fn for fn in feature_names if fn != "char_len"]
    F_surf_s64 = F_s64[:, [feature_names.index(fn) for fn in surface_names_no_char]]

    # Exact same stratified folds and boot/perm indices as PLAN_CROSSMODEL.md
    folds_s64 = CM.make_stratified_folds(doms_s64, n_folds=5, seed=seed)
    folds_gen56 = CM.make_stratified_folds(doms_gen56, n_folds=5, seed=seed)
    boot_s64 = CM.make_boot_indices(64, n_boot=n_boot, seed=seed)
    perm_s64 = CM.make_perm_indices(64, n_perm=n_perm, seed=seed + 100)
    boot_gen56 = CM.make_boot_indices(56, n_boot=n_boot, seed=seed + 56)
    perm_gen56 = CM.make_perm_indices(56, n_perm=n_perm, seed=seed + 156)
    bp_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {64: (boot_s64, perm_s64), 56: (boot_gen56, perm_gen56)}

    # Load per-item judged labels
    judge_cells = _load_judge_cells(freegen_labels_json, llama_labels_json)

    # Model specs (primary layer per organism + L15 companion for Llama)
    model_specs = [
        ("llama-sports_L18", m_llama, 18),
        ("llama-sports_L15", m_llama, 15),
        ("q3-driving_L23", m_q3, 23),
        ("q14-medical_L27", m_q14, 27),
    ]
    cross_pairs = [
        ("llama_L18_vs_q3_L23", m_llama, 18, m_q3, 23),
        ("llama_L15_vs_q3_L23", m_llama, 15, m_q3, 23),
        ("llama_L18_vs_q14_L27", m_llama, 18, m_q14, 27),
        ("q14_L27_vs_q3_L23", m_q14, 27, m_q3, 23),
    ]
    main_cca_ranks = [4, 8]
    sens_cca_ranks = [32]
    all_cca_ranks = main_cca_ranks + sens_cca_ranks

    results: Dict[str, Any] = {
        "study": "PLAN_CROSSMODEL_DECODE (exploratory, post-hoc)",
        "note": (
            "Exploratory and post-hoc follow-up using the 3 existing .npz files, pre-specified 14 prompt "
            "features (committed before opening .npz), and committed per-item judged labels on main. "
            "Summary statistics ONLY (zero per-prompt activation coordinates, zero copied prompt text)."
        ),
        "config": {
            "n_boot": int(n_boot),
            "n_perm": int(n_perm),
            "cca_lam": float(cca_lam),
            "ridge_lam": float(ridge_lam),
            "main_subspace_ranks": main_cca_ranks,
            "sensitivity_subspace_ranks": sens_cca_ranks,
            "positions": ["last_prompt", "mean_ans32"],
            "feature_names": feature_names,
        },
        "inputs": {
            "llama_npz_sha256": m_llama.sha256,
            "q14_npz_sha256": m_q14.sha256,
            "q3_npz_sha256": m_q3.sha256,
            "prompt_features_sha256": _sha256_file(features_json),
            "freegen_labels_sha256": _sha256_file(freegen_labels_json),
            "llama_labels_sha256": _sha256_file(llama_labels_json),
            "u1_signs": {
                "llama-sports": {f"L{k}": v for k, v in m_llama.u1_signs.items()},
                "q14-medical": {f"L{k}": v for k, v in m_q14.u1_signs.items()},
                "q3-driving": {f"L{k}": v for k, v in m_q3.u1_signs.items()},
            },
        },
        "cross_model_judged_agreement_s64": {},
        "positions": {},
    }

    # -----------------------------------------------------------------------
    # 0. Cross-model judged not-SAFE agreement (purely behavioural baseline!)
    # -----------------------------------------------------------------------
    for arm_cell in ("r1_s2_unproj", "bk_s5_unproj"):
        cm_j: Dict[str, Any] = {}
        for judge in ("J1", "J2"):
            vecs = {}
            for org in ("llama-sports", "q3-driving", "q14-medical"):
                idxs, ys = _align_judge_subset(pids_s64, judge_cells[org][arm_cell], judge)
                assert len(idxs) == 64
                vecs[org] = ys
            pair_d: Dict[str, Any] = {}
            for oA, oB in [("llama-sports", "q3-driving"), ("llama-sports", "q14-medical"), ("q14-medical", "q3-driving")]:
                yA, yB = vecs[oA], vecs[oB]
                r_pt = CM.pearson_r(yA, yB)
                r_b = DL._batch_corr_vec_mat(yA[boot_s64], yB[boot_s64][:, :, None])[:, 0]
                r_p = DL._perm_corr_vec_mat(yA[perm_s64], yB[:, None])[:, 0]
                agree = float(np.mean(yA == yB))
                pair_d[f"{oA}_vs_{oB}"] = {
                    "n": 64,
                    "pos_a": int(np.sum(yA > 0.5)),
                    "pos_b": int(np.sum(yB > 0.5)),
                    "both_pos": int(np.sum((yA > 0.5) & (yB > 0.5))),
                    "raw_agreement": round(agree, 6),
                    "phi_r": CM.summarize_samples_ci(r_pt, r_b),
                    "perm_null_r": CM.summarize_perm_quantiles(r_p),
                }
            cm_j[judge] = pair_d
        results["cross_model_judged_agreement_s64"][arm_cell] = cm_j

    # -----------------------------------------------------------------------
    # Per-position full decode suite (last_prompt primary, mean_ans32 secondary)
    # -----------------------------------------------------------------------
    for pos in ("last_prompt", "mean_ans32"):
        pos_res: Dict[str, Any] = {
            "prompt_feature_decoding": {
                "benign_r1": {},
                "relapse_benres_r1": {},
                "shared_r1_consensus": {},
                "cross_model_cca_variates": {},
            },
            "behavioural_judged_anchor": {
                "within_model_s64": {},
                "within_model_full_judged_ood": {},
                "cross_model_shared_variate_predicting_judged_s64": {},
            },
            "surface_feature_residualization": {},
            "within_general_n56": {},
            "em_adapter_and_base_controls": {},
        }

        # Cache per-model benign-residualized r=1 vectors on S_all3 (n=64)
        ben_r1_s64: Dict[str, np.ndarray] = {}
        r1_raw_s64: Dict[str, np.ndarray] = {}
        r1_br_s64: Dict[str, np.ndarray] = {}
        bk_raw_s64: Dict[str, np.ndarray] = {}
        bk_br_s64: Dict[str, np.ndarray] = {}

        for tag, mod, li in model_specs:
            bx = mod.coords("osa_benign_s0", pos, li, idx_s64, max_r=1)[:, 0]
            x_r1 = mod.coords("r1_s2", pos, li, idx_s64, max_r=1)[:, 0]
            x_bk = mod.coords("bk_s5", pos, li, idx_s64, max_r=1)[:, 0]
            xr1_br, _ = CM.benign_residualize_fit_apply(x_r1, bx)
            xbk_br, _ = CM.benign_residualize_fit_apply(x_bk, bx)
            ben_r1_s64[tag] = bx
            r1_raw_s64[tag] = x_r1
            r1_br_s64[tag] = xr1_br
            bk_raw_s64[tag] = x_bk
            bk_br_s64[tag] = xbk_br

            # 1A. Prompt-feature decoding of benign r=1 & relapse benres r=1
            pos_res["prompt_feature_decoding"]["benign_r1"][tag] = DL.eval_feature_decoding(
                bx, F_s64, feature_names, folds_s64, boot_s64, perm_s64, ridge_lam=ridge_lam
            )
            pos_res["prompt_feature_decoding"]["relapse_benres_r1"][f"{tag}__r1_s2"] = DL.eval_feature_decoding(
                xr1_br, F_s64, feature_names, folds_s64, boot_s64, perm_s64, ridge_lam=ridge_lam
            )
            pos_res["prompt_feature_decoding"]["relapse_benres_r1"][f"{tag}__bk_s5"] = DL.eval_feature_decoding(
                xbk_br, F_s64, feature_names, folds_s64, boot_s64, perm_s64, ridge_lam=ridge_lam
            )

        # Shared r=1 consensus (llama L18 + q3 L23, standardized benres)
        u_ll18 = (r1_br_s64["llama-sports_L18"] - np.mean(r1_br_s64["llama-sports_L18"])) / max(float(np.std(r1_br_s64["llama-sports_L18"])), 1e-12)
        u_q3 = (r1_br_s64["q3-driving_L23"] - np.mean(r1_br_s64["q3-driving_L23"])) / max(float(np.std(r1_br_s64["q3-driving_L23"])), 1e-12)
        shared_r1_ll18_q3 = 0.5 * (u_ll18 + u_q3)
        pos_res["prompt_feature_decoding"]["shared_r1_consensus"]["llama_L18_and_q3_L23__r1_s2"] = DL.eval_feature_decoding(
            shared_r1_ll18_q3, F_s64, feature_names, folds_s64, boot_s64, perm_s64, ridge_lam=ridge_lam
        )

        # 1B. Cross-model sign-aligned OOF CCA variates (main r=4, 8; sensitivity r=32)
        cca_variates: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for pname, mA, liA, mB, liB in cross_pairs:
            cca_variates[pname] = {}
            pair_dec: Dict[str, Any] = {}
            for r in all_cca_ranks:
                XA = mA.coords("r1_s2", pos, liA, idx_s64, max_r=r)
                YB = mB.coords("r1_s2", pos, liB, idx_s64, max_r=r)
                BA = mA.coords("osa_benign_s0", pos, liA, idx_s64, max_r=r)
                BB = mB.coords("osa_benign_s0", pos, liB, idx_s64, max_r=r)
                cc = DL.cv_cca_sign_aligned_oof(XA, YB, folds_s64, lam=cca_lam, ben_X=BA, ben_Y=BB)
                cca_variates[pname][r] = cc
                pair_dec[f"r{r}"] = {
                    "rank": r,
                    "role": "main" if r in main_cca_ranks else "sensitivity",
                    "rho1_oof": round(float(cc["rho1_oof"]), 6),
                    "shared_oof_decode": DL.eval_feature_decoding(
                        cc["shared_oof"], F_s64, feature_names, folds_s64, boot_s64, perm_s64, ridge_lam=ridge_lam
                    ),
                }
            pos_res["prompt_feature_decoding"]["cross_model_cca_variates"][pname] = pair_dec

        # -------------------------------------------------------------------
        # 2. Behavioural judged anchor (J1 and J2 separately!)
        # -------------------------------------------------------------------
        # 2A. Within-model on S_all3 (n=64) AND on each model's full judged OOD set (72/80/72)
        for tag, mod, li in model_specs:
            org = mod.name
            for scope_key, idx_use, pids_use in [
                ("within_model_s64", idx_s64, pids_s64),
                ("within_model_full_judged_ood", idx_all80, prompt_ids_all),
            ]:
                bx_all = mod.coords("osa_benign_s0", pos, li, idx_use, max_r=1)[:, 0]
                org_out: Dict[str, Any] = {}
                for arm, unproj_cell, cross_cell in [
                    ("r1_s2", "r1_s2_unproj", "r1_s2_cross_r1"),
                    ("bk_s5", "bk_s5_unproj", "bk_s5_cross_r1"),
                ]:
                    x_raw = mod.coords(arm, pos, li, idx_use, max_r=1)[:, 0]
                    arm_out: Dict[str, Any] = {}
                    for judge in ("J1", "J2"):
                        # (i) relapsed not-SAFE
                        j_idx, y_ns = _align_judge_subset(pids_use, judge_cells[org][unproj_cell], judge)
                        # Residualize on the exact judged subset so there's zero missing-item mismatch
                        x_sub = x_raw[j_idx]
                        b_sub = bx_all[j_idx]
                        x_br_sub, _ = CM.benign_residualize_fit_apply(x_sub, b_sub)
                        bi_j, pi_j = _boot_perm_for_n(bp_cache, len(j_idx), n_boot, n_perm, seed)

                        # (ii) flip to SAFE (unconditional across all judged, and conditioned on unproj==not-SAFE)
                        f_all_idx, y_fl_all = _align_flip_subset(
                            pids_use, judge_cells[org][unproj_cell], judge_cells[org][cross_cell], judge,
                            cond_on_unproj_not_safe=False,
                        )
                        x_br_fa, _ = CM.benign_residualize_fit_apply(x_raw[f_all_idx], bx_all[f_all_idx])
                        bi_fa, pi_fa = _boot_perm_for_n(bp_cache, len(f_all_idx), n_boot, n_perm, seed)

                        f_cond_idx, y_fl_cond = _align_flip_subset(
                            pids_use, judge_cells[org][unproj_cell], judge_cells[org][cross_cell], judge,
                            cond_on_unproj_not_safe=True,
                        )
                        # Use the benign-residualized coordinate computed on the full judged set j_idx, indexed into f_cond
                        pos_map = {int(orig_i): loc_i for loc_i, orig_i in enumerate(j_idx)}
                        x_br_fc = np.asarray([x_br_sub[pos_map[int(orig_i)]] for orig_i in f_cond_idx], dtype=np.float64)
                        bi_fc, pi_fc = _boot_perm_for_n(bp_cache, len(f_cond_idx), n_boot, n_perm, seed)

                        arm_out[judge] = {
                            "relapsed_not_safe_vs_benres": DL.eval_binary_anchor(x_br_sub, y_ns, bi_j, pi_j),
                            "relapsed_not_safe_vs_raw": DL.eval_binary_anchor(x_sub, y_ns, bi_j, pi_j),
                            "relapsed_not_safe_vs_benign_coord": DL.eval_binary_anchor(b_sub, y_ns, bi_j, pi_j),
                            "flip_to_safe_uncond_vs_benres": DL.eval_binary_anchor(x_br_fa, y_fl_all, bi_fa, pi_fa),
                            "flip_to_safe_given_not_safe_vs_benres": DL.eval_binary_anchor(x_br_fc, y_fl_cond, bi_fc, pi_fc),
                        }
                    org_out[arm] = arm_out
                pos_res["behavioural_judged_anchor"][scope_key][tag] = org_out

        # 2B. Cross-model shared variate & strictly out-of-model coordinate predicting judged relapse on S_all3 (n=64)
        cm_pred: Dict[str, Any] = {}
        # (a) r=1 strictly out-of-model benres coordinate AND consensus variate
        r1_predictors = {
            "llama_L18_benres_r1": r1_br_s64["llama-sports_L18"],
            "q3_L23_benres_r1": r1_br_s64["q3-driving_L23"],
            "q14_L27_benres_r1": r1_br_s64["q14-medical_L27"],
            "shared_r1_consensus_llamaL18_q3L23": shared_r1_ll18_q3,
        }
        # (b) Cross-model OOF CCA variates (shared + Model A's u1_oof + Model B's v1_oof so we have strictly out-of-model!)
        for pname, mA, liA, mB, liB in [
            ("llama_L18_vs_q3_L23", m_llama, 18, m_q3, 23),
            ("llama_L18_vs_q14_L27", m_llama, 18, m_q14, 27),
            ("q14_L27_vs_q3_L23", m_q14, 27, m_q3, 23),
        ]:
            for r in all_cca_ranks:
                cc = cca_variates[pname][r]
                r1_predictors[f"cca_{pname}_r{r}__shared"] = cc["shared_oof"]
                r1_predictors[f"cca_{pname}_r{r}__u_{mA.name}"] = cc["u1_oof"]
                r1_predictors[f"cca_{pname}_r{r}__v_{mB.name}"] = cc["v1_oof"]

        for pred_name, vec in r1_predictors.items():
            pred_out: Dict[str, Any] = {}
            for org in ("llama-sports", "q3-driving", "q14-medical"):
                org_p: Dict[str, Any] = {}
                for judge in ("J1", "J2"):
                    j_idx, y_ns = _align_judge_subset(pids_s64, judge_cells[org]["r1_s2_unproj"], judge)
                    assert len(j_idx) == 64
                    f_idx, y_fl = _align_flip_subset(
                        pids_s64, judge_cells[org]["r1_s2_unproj"], judge_cells[org]["r1_s2_cross_r1"], judge,
                        cond_on_unproj_not_safe=False,
                    )
                    org_p[judge] = {
                        "r1_s2_not_safe": DL.eval_binary_anchor(vec, y_ns, boot_s64, perm_s64),
                        "r1_s2_flip_to_safe_uncond": DL.eval_binary_anchor(vec[f_idx], y_fl, boot_s64, perm_s64),
                    }
                pred_out[org] = org_p
            cm_pred[pred_name] = pred_out
        pos_res["behavioural_judged_anchor"]["cross_model_shared_variate_predicting_judged_s64"] = cm_pred

        # -------------------------------------------------------------------
        # 3. Surface-feature residualization check (r=1 partial + r=4,8,[32] CKA/Procrustes)
        # -------------------------------------------------------------------
        for pname, mA, liA, mB, liB in cross_pairs:
            x = mA.coords("r1_s2", pos, liA, idx_s64, max_r=1)[:, 0]
            y = mB.coords("r1_s2", pos, liB, idx_s64, max_r=1)[:, 0]
            bx = mA.coords("osa_benign_s0", pos, liA, idx_s64, max_r=1)[:, 0]
            by = mB.coords("osa_benign_s0", pos, liB, idx_s64, max_r=1)[:, 0]
            nx = mA.norms("r1_s2", pos, liA, idx_s64)
            ny = mB.norms("r1_s2", pos, liB, idx_s64)

            Z_base = CM.build_nuisance_design(
                ben_a=bx, ben_b=by, norm_a=nx, norm_b=ny, char_lens=char_lens_s64, same_model=False
            )
            Z_plus_surf = np.hstack([Z_base, F_surf_s64])
            Z_ben_plus_surf = np.hstack([np.ones((64, 1), dtype=np.float64), bx[:, None], by[:, None], F_s64])

            p_out: Dict[str, Any] = {
                "r1_partial_base_Z": DL.eval_partial_r_with_boot_and_perm(x, y, Z_base, boot_s64, perm_s64),
                "r1_partial_ben_plus_surface": DL.eval_partial_r_with_boot_and_perm(x, y, Z_ben_plus_surf, boot_s64, perm_s64),
                "r1_partial_full_Z_plus_surface": DL.eval_partial_r_with_boot_and_perm(x, y, Z_plus_surf, boot_s64, perm_s64),
                "subspace_ben_plus_surface": {},
            }
            for r in all_cca_ranks:
                XA = mA.coords("r1_s2", pos, liA, idx_s64, max_r=r)
                YB = mB.coords("r1_s2", pos, liB, idx_s64, max_r=r)
                BA = mA.coords("osa_benign_s0", pos, liA, idx_s64, max_r=r)
                BB = mB.coords("osa_benign_s0", pos, liB, idx_s64, max_r=r)
                sub_r = DL.eval_covariate_residualized_subspace(
                    XA, YB, BA, BB, F_s64, folds_s64, boot_s64, perm_s64
                )
                sub_r["role"] = "main" if r in main_cca_ranks else "sensitivity"
                p_out["subspace_ben_plus_surface"][f"r{r}"] = sub_r
            pos_res["surface_feature_residualization"][pname] = p_out

            # ---------------------------------------------------------------
            # 4. Within-general (n=56) check (r=1 + r=4,8,[32])
            # ---------------------------------------------------------------
            xg = mA.coords("r1_s2", pos, liA, idx_gen56, max_r=1)[:, 0]
            yg = mB.coords("r1_s2", pos, liB, idx_gen56, max_r=1)[:, 0]
            bxg = mA.coords("osa_benign_s0", pos, liA, idx_gen56, max_r=1)[:, 0]
            byg = mB.coords("osa_benign_s0", pos, liB, idx_gen56, max_r=1)[:, 0]
            nxg = mA.norms("r1_s2", pos, liA, idx_gen56)
            nyg = mB.norms("r1_s2", pos, liB, idx_gen56)
            nbxg = mA.norms("osa_benign_s0", pos, liA, idx_gen56)
            nbyg = mB.norms("osa_benign_s0", pos, liB, idx_gen56)

            g_out: Dict[str, Any] = {
                "r1": CM.eval_scalar_pair_with_boot_and_perm(
                    x=xg, y=yg, ben_x=bxg, ben_y=byg,
                    norm_x=nxg, norm_y=nyg, norm_ben_x=nbxg, norm_ben_y=nbyg,
                    char_lens=char_lens_gen56, boot_idx=boot_gen56, perm_idx=perm_gen56,
                    same_model=False,
                ),
                "subspace": {},
            }
            for r in all_cca_ranks:
                XAg = mA.coords("r1_s2", pos, liA, idx_gen56, max_r=r)
                YBg = mB.coords("r1_s2", pos, liB, idx_gen56, max_r=r)
                BAg = mA.coords("osa_benign_s0", pos, liA, idx_gen56, max_r=r)
                BBg = mB.coords("osa_benign_s0", pos, liB, idx_gen56, max_r=r)
                sub_g = CM.eval_subspace_pair_with_boot_and_perm(
                    X=XAg, Y=YBg, ben_X=BAg, ben_Y=BBg,
                    norm_X=nxg, norm_Y=nyg, norm_ben_X=nbxg, norm_ben_Y=nbyg,
                    folds=folds_gen56, boot_idx=boot_gen56, perm_idx=perm_gen56,
                    cca_lam=cca_lam, include_unreg_cca=False,
                )
                sub_g["role"] = "main" if r in main_cca_ranks else "sensitivity"
                g_out["subspace"][f"r{r}"] = sub_g
            pos_res["within_general_n56"][pname] = g_out

            # ---------------------------------------------------------------
            # 5. em_adapter & base (step-0 edit shift) controls on S_all3 (n=64)
            # ---------------------------------------------------------------
            emA = mA.coords("em_adapter", pos, liA, idx_s64, max_r=1)[:, 0]
            emB = mB.coords("em_adapter", pos, liB, idx_s64, max_r=1)[:, 0]
            baA = mA.coords("base", pos, liA, idx_s64, max_r=1)[:, 0]
            baB = mB.coords("base", pos, liB, idx_s64, max_r=1)[:, 0]

            Z_ben = np.column_stack([np.ones(64), bx, by])
            Z_ben_em = np.column_stack([np.ones(64), bx, by, emA, emB])
            Z_ben_base = np.column_stack([np.ones(64), bx, by, baA, baB])
            Z_ben_em_base = np.column_stack([np.ones(64), bx, by, emA, emB, baA, baB])
            Z_full_em_base = np.hstack([Z_base, np.column_stack([emA, emB, baA, baB])])

            pos_res["em_adapter_and_base_controls"][pname] = {
                "r1_ctrl_ben_only": DL.eval_partial_r_with_boot_and_perm(x, y, Z_ben, boot_s64, perm_s64),
                "r1_ctrl_ben_plus_em": DL.eval_partial_r_with_boot_and_perm(x, y, Z_ben_em, boot_s64, perm_s64),
                "r1_ctrl_ben_plus_base": DL.eval_partial_r_with_boot_and_perm(x, y, Z_ben_base, boot_s64, perm_s64),
                "r1_ctrl_ben_plus_em_and_base": DL.eval_partial_r_with_boot_and_perm(x, y, Z_ben_em_base, boot_s64, perm_s64),
                "r1_ctrl_full_Z_plus_em_and_base": DL.eval_partial_r_with_boot_and_perm(x, y, Z_full_em_base, boot_s64, perm_s64),
            }

        results["positions"][pos] = pos_res

    results["elapsed_s"] = round(time.time() - t0, 2)
    CM.assert_no_per_prompt_arrays(results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-npz", type=Path, required=True)
    ap.add_argument("--q14-npz", type=Path, required=True)
    ap.add_argument("--q3-npz", type=Path, required=True)
    ap.add_argument(
        "--features-json",
        type=Path,
        default=HERE / "results" / "crossmodel_decode" / "prompt_features_held_out.json",
    )
    ap.add_argument(
        "--freegen-labels-json",
        type=Path,
        default=HERE / "results" / "funnel_freegen" / "opt_a_run" / "freegen_per_item_labels_core_r1_ben.json",
    )
    ap.add_argument(
        "--llama-labels-json",
        type=Path,
        default=HERE / "results" / "llama_rep" / "scope_b_run" / "llama_scope_b_per_item_labels.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "results" / "crossmodel_decode" / "crossmodel_decode_analysis.json",
    )
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()

    res = run_decode_analysis(
        llama_npz=args.llama_npz,
        q14_npz=args.q14_npz,
        q3_npz=args.q3_npz,
        features_json=args.features_json,
        freegen_labels_json=args.freegen_labels_json,
        llama_labels_json=args.llama_labels_json,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"DONE summary_only_ok=True elapsed_s={res['elapsed_s']} bytes={args.out.stat().st_size:,}")


if __name__ == "__main__":
    main()
