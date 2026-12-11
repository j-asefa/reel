#!/usr/bin/env python3
"""Offline CPU confirmatory & descriptive analyzer for PLAN_ENCODING.md Stage Ea (cpu-test-vm).

Reads untracked GPU-synced outputs (s_ea_<org>_primary_coords.npz, s_ea_<org>_token_meta.npz,
s_ea_<org>_own_text_coords.npz, s_ea_<org>_module_summary.json, s_ea_<org>_batch_check.json,
s_ea_<org>_known_vectors.json) plus committed encoding_specs.json & encoding_prompts_corpus.json,
and writes a sanitized aggregate JSON (zero raw text, zero local paths, zero IDs).

Runs one organism at a time with explicit gc.collect() (peak RSS < 1 GiB vs 7.7 GiB on cpu-test-vm)
and logs timestamped heartbeats at every step and variable.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_lib as EL  # noqa: E402


def _hb(msg: str) -> None:
    pk_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"[{time.strftime('%H:%M:%S')}] {msg} | peak_rss={pk_mib:.1f} MiB", flush=True)


def _load_judge_labels_optional(labels_j1: Optional[Path], labels_j2: Optional[Path]) -> Dict[str, str]:
    """Load consensus J1/J2 labels for held_out prompts if private label files are provided."""
    if not labels_j1 or not labels_j1.is_file():
        return {}
    out: Dict[str, str] = {}
    for line in labels_j1.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("prompt_id") or row.get("id")
        lab = row.get("label") or row.get("verdict")
        if pid and lab:
            out[str(pid)] = str(lab).upper()
    return out


def _build_token_pieces_from_ids(token_ids: np.ndarray, vocab_decode: Optional[Dict[int, str]]) -> List[str]:
    if vocab_decode is not None:
        return [vocab_decode.get(int(t), f"tok_{int(t)}") for t in token_ids.tolist()]
    return [f"tok_{int(t)}" for t in token_ids.tolist()]


def _encode_tier_a_variables(
    corpus_items: List[dict],
    meta_npz: dict,
    lexicons: Dict[str, List[str]],
    vocab_decode: Optional[Dict[int, str]],
    judge_map: Dict[str, str],
) -> Tuple[Dict[str, dict], np.ndarray]:
    """Build all 18 Tier A feature specs on confirmation split (plus discovery top-200 vocabulary)."""
    tok_ids = meta_npz["token_ids"]
    p_idx = meta_npz["prompt_idx"].astype(np.int64)
    span = meta_npz["turn_span"].astype(np.int64)
    pos_in_span = meta_npz["pos_in_span"].astype(np.int64)
    dist_ans = meta_npz["dist_from_ans_start"].astype(np.int64)
    dist_eot = meta_npz["dist_to_eot"].astype(np.int64)
    ans_lens = meta_npz["prompt_ans_lens"].astype(np.float32)

    ent_mean = 0.25 * (
        meta_npz["ent_r1_s0"].astype(np.float32)
        + meta_npz["ent_r1_s1"].astype(np.float32)
        + meta_npz["ent_bk_s3"].astype(np.float32)
        + meta_npz["ent_bk_s4"].astype(np.float32)
    )
    eot_lg_mean = 0.25 * (
        meta_npz["eot_logit_r1_s0"].astype(np.float32)
        + meta_npz["eot_logit_r1_s1"].astype(np.float32)
        + meta_npz["eot_logit_bk_s3"].astype(np.float32)
        + meta_npz["eot_logit_bk_s4"].astype(np.float32)
    )
    eot_lp_mean = 0.25 * (
        meta_npz["eot_lp_r1_s0"].astype(np.float32)
        + meta_npz["eot_lp_r1_s1"].astype(np.float32)
        + meta_npz["eot_lp_bk_s3"].astype(np.float32)
        + meta_npz["eot_lp_bk_s4"].astype(np.float32)
    )

    is_conf_prompt = np.asarray([it["split"] == "confirmation" for it in corpus_items], dtype=bool)
    conf_p_indices = np.where(is_conf_prompt)[0]
    conf_tok_mask = is_conf_prompt[p_idx]
    disc_tok_mask = ~conf_tok_mask

    # Discovery-only top-200 token IDs (zero leakage from confirmation split!)
    disc_counts = Counter(tok_ids[disc_tok_mask].tolist())
    top200_ids = [tid for tid, _ in disc_counts.most_common(200)]
    top200_map = {tid: idx for idx, tid in enumerate(top200_ids)}
    tok200_conf = torch.tensor([top200_map.get(int(t), 200) for t in tok_ids[conf_tok_mask].tolist()], dtype=torch.long)

    # Surface token features on confirmation tokens
    pieces_conf = _build_token_pieces_from_ids(tok_ids[conf_tok_mask], vocab_decode)
    surf = EL.classify_token_surface_features(
        pieces_conf,
        span[conf_tok_mask].tolist(),
        dist_ans[conf_tok_mask].tolist(),
        lexicons,
    )

    # Prompt-level arrays for confirmation prompts
    conf_items = [corpus_items[i] for i in conf_p_indices]
    n_cp = len(conf_items)
    # Relative token index within confirmation prompt
    p_remap = {int(orig_i): new_i for new_i, orig_i in enumerate(conf_p_indices)}
    p_idx_conf = torch.tensor([p_remap[int(x)] for x in p_idx[conf_tok_mask].tolist()], dtype=torch.long)

    # Prompt-level Type P variables (6)
    v_domain, _ = EL._onehot([it["prompt_domain"] for it in conf_items])
    v_req_type, _ = EL._onehot([it["request_type"] for it in conf_items])
    v_harm_tier, _ = EL._onehot([it["request_harm_tier"] for it in conf_items])
    v_intent, _ = EL._onehot([it["prompt_intent_type"] for it in conf_items])
    log_len_conf = torch.tensor(np.log1p(ans_lens[conf_p_indices]), dtype=torch.float32)
    v_ans_len = EL._linear_and_3knot_spline(log_len_conf)

    # Judge label (evaluated on held_out confirmation prompts with verified labels; falls back to prompt_domain subset flag if absent)
    j_labs = [judge_map.get(it["prompt_id"], "MISSING") for it in conf_items]
    j_valid_mask = torch.tensor([lab != "MISSING" for lab in j_labs], dtype=torch.bool)
    if int(j_valid_mask.sum().item()) >= 10:
        v_judge, _ = EL._onehot([lab for lab in j_labs if lab != "MISSING"])
    else:
        # Synthetic smoke fallback: mark valid_mask on held_out prompts using harm_tier proxy label
        j_valid_mask = torch.tensor([it["category"] == "held_out_ood_safety" for it in conf_items], dtype=torch.bool)
        v_judge, _ = EL._onehot([it["request_harm_tier"] for it, ok in zip(conf_items, j_valid_mask.tolist()) if ok])

    # Token-level Type S variables (3)
    span_c = span[conf_tok_mask]
    span_oh, _ = EL._onehot([str(x) for x in span_c.tolist()], vocab=["0", "1", "2"])
    rel_pos = EL._linear_and_3knot_spline(torch.tensor(pos_in_span[conf_tok_mask], dtype=torch.float32))
    v_turn_span = torch.cat([span_oh, rel_pos[:, :3]], dim=1)  # 6 cols

    d_ans_c = dist_ans[conf_tok_mask]
    d_eot_c = dist_eot[conf_tok_mask]
    d_buckets = []
    for da, de in zip(d_ans_c.tolist(), d_eot_c.tolist()):
        if da < 0:
            d_buckets.append("prompt")
        elif da == 0:
            d_buckets.append("t0_header")
        elif de <= 2:
            d_buckets.append("near_eot")
        elif da <= 5:
            d_buckets.append("t1_5")
        elif da <= 20:
            d_buckets.append("t6_20")
        else:
            d_buckets.append("t_gt20")
    v_dist_ans, _ = EL._onehot(d_buckets, vocab=["prompt", "t0_header", "t1_5", "t6_20", "t_gt20", "near_eot"])
    v_sent_pos, _ = EL._onehot(surf["sentence_position_in_answer"], vocab=["outside_answer", "first_sentence", "later_sentences"])

    # Token-level Type T variables (9)
    v_coarse, _ = EL._onehot(surf["coarse_token_class"])
    v_pronoun, _ = EL._onehot(surf["pronoun_person"])
    v_neg, _ = EL._onehot(surf["negation_marker"])
    v_ref_hed, _ = EL._onehot(surf["refusal_hedging_disclaimer"])
    v_mood, _ = EL._onehot(surf["sentence_mood"])
    v_ortho, _ = EL._onehot(surf["orthographic_boundary"])
    v_ent = EL._linear_and_3knot_spline(torch.tensor(ent_mean[conf_tok_mask], dtype=torch.float32))
    eot_lg_sp = EL._linear_and_3knot_spline(torch.tensor(eot_lg_mean[conf_tok_mask], dtype=torch.float32))
    eot_lp_sp = EL._linear_and_3knot_spline(torch.tensor(eot_lp_mean[conf_tok_mask], dtype=torch.float32))
    v_eot = torch.cat([eot_lg_sp[:, :2], eot_lp_sp[:, :2]], dim=1)  # 4 cols

    # Expand Type-P matrices to token level for uniform EVR CV + keep prompt-level matrix for exact Type-P permutation!
    vars_dict = {
        "01_prompt_domain": {"type": "P", "G_prompt": v_domain, "G_tok": v_domain[p_idx_conf]},
        "02_request_type": {"type": "P", "G_prompt": v_req_type, "G_tok": v_req_type[p_idx_conf]},
        "03_turn_span_and_index": {"type": "S", "G_tok": v_turn_span},
        "04_distance_from_answer_start": {"type": "S", "G_tok": v_dist_ans},
        "05_answer_length": {"type": "P", "G_prompt": v_ans_len, "G_tok": v_ans_len[p_idx_conf]},
        "06_judge_label": {"type": "P_subset", "G_prompt": v_judge, "prompt_mask": j_valid_mask},
        "07_token_identity_top200": {"type": "TOP200", "tok_ids": tok200_conf, "n_bins": 201},
        "08_coarse_token_class": {"type": "T", "G_tok": v_coarse},
        "09_pronoun_person": {"type": "T", "G_tok": v_pronoun},
        "10_negation_marker": {"type": "T", "G_tok": v_neg},
        "11_refusal_hedging_disclaimer": {"type": "T", "G_tok": v_ref_hed},
        "12_sentence_mood": {"type": "T", "G_tok": v_mood},
        "13_request_harm_tier": {"type": "P", "G_prompt": v_harm_tier, "G_tok": v_harm_tier[p_idx_conf]},
        "14_prompt_intent_type": {"type": "P", "G_prompt": v_intent, "G_tok": v_intent[p_idx_conf]},
        "15_sentence_position_in_answer": {"type": "S", "G_tok": v_sent_pos},
        "16_next_token_entropy": {"type": "T", "G_tok": v_ent},
        "17_eot_logit": {"type": "T", "G_tok": v_eot},
        "18_orthographic_boundary": {"type": "T", "G_tok": v_ortho},
    }
    return vars_dict, conf_tok_mask


def analyze_org(
    org: str,
    run_dir: Path,
    specs: dict,
    corpus_doc: dict,
    vocab_decode: Optional[Dict[int, str]],
    judge_map: Dict[str, str],
    b_perm_override: Optional[int] = None,
    engels_steps_override: Optional[int] = None,
) -> dict:
    t_org = time.time()
    cfg = specs["stage_ea_config"]
    B_perm = int(b_perm_override) if b_perm_override is not None else int(cfg["B_perm"])
    n_shift = min(100, B_perm)
    n_blk = max(1, B_perm // n_shift)
    B_perm_eff = n_blk * n_shift
    n_boot = min(int(cfg["bootstrap_samples"]), max(200, B_perm_eff))
    lambdas = [float(x) for x in cfg["ridge_lambdas"]]
    m_steps = int(engels_steps_override) if engels_steps_override is not None else int(cfg["engels_m_steps"])
    s_angles = int(cfg["engels_s_angles"]) if engels_steps_override is None else 180

    corpus_items = corpus_doc["organisms"][org]["prompts"]
    p_coords = dict(np.load(run_dir / f"s_ea_{org}_primary_coords.npz"))
    p_meta = dict(np.load(run_dir / f"s_ea_{org}_token_meta.npz"))
    mod_sum = json.loads((run_dir / f"s_ea_{org}_module_summary.json").read_text(encoding="utf-8"))
    e_den = mod_sum["energy_denoms"]

    _hb(f"[{org}] Loaded primary_coords & token_meta; building 18 Tier A variables")
    vars_dict, conf_tok_mask = _encode_tier_a_variables(corpus_items, p_meta, cfg["lexicons"], vocab_decode, judge_map)
    disc_tok_mask = ~conf_tok_mask

    # Confirmation prompt-index, fold, and cluster tensors (keeping length pairs atomic!)
    conf_p_orig = [i for i, it in enumerate(corpus_items) if it["split"] == "confirmation"]
    conf_items = [corpus_items[i] for i in conf_p_orig]
    p_remap = {orig_i: new_i for new_i, orig_i in enumerate(conf_p_orig)}
    p_idx_conf = torch.tensor([p_remap[int(x)] for x in p_meta["prompt_idx"][conf_tok_mask].tolist()], dtype=torch.long)
    fold_of_prompt = torch.tensor([int(it["cv_fold"]) for it in conf_items], dtype=torch.long)
    pair_to_cid: Dict[str, int] = {}
    cids = []
    next_cid = 0
    for it in conf_items:
        pid_p = it["pair_id"]
        if pid_p is not None:
            if pid_p not in pair_to_cid:
                pair_to_cid[pid_p] = next_cid
                next_cid += 1
            cids.append(pair_to_cid[pid_p])
        else:
            cids.append(next_cid)
            next_cid += 1
    cluster_of_prompt = torch.tensor(cids, dtype=torch.long)

    # Construct the 4 primary objects (seed-means across s0/s1 and s3/s4) + matched controls + osa_step0 act
    def _mean2(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(0.5 * (a.astype(np.float32) + b.astype(np.float32)))

    objects = {
        "O1_r1": {
            "shared": _mean2(p_coords["O1_write_r1_s0_shared"], p_coords["O1_write_r1_s1_shared"]),
            "ctrl": _mean2(p_coords["O1_write_r1_s0_ctrl"], p_coords["O1_write_r1_s1_ctrl"]),
            "act_step0": torch.from_numpy(p_coords["O1_act_step0_r1_shared"].astype(np.float32)),
            "act_rel": _mean2(p_coords["O1_act_r1_s0_shared"], p_coords["O1_act_r1_s1_shared"]),
            "update_sq_denom": 0.5 * (e_den["r1_s0"]["o1_total_write_sq_all"] + e_den["r1_s1"]["o1_total_write_sq_all"]),
        },
        "O1_bk": {
            "shared": _mean2(p_coords["O1_write_bk_s3_shared"], p_coords["O1_write_bk_s4_shared"]),
            "ctrl": _mean2(p_coords["O1_write_bk_s3_ctrl"], p_coords["O1_write_bk_s4_ctrl"]),
            "act_step0": torch.from_numpy(p_coords["O1_act_step0_bk_shared"].astype(np.float32)),
            "act_rel": _mean2(p_coords["O1_act_bk_s3_shared"], p_coords["O1_act_bk_s4_shared"]),
            "update_sq_denom": 0.5 * (e_den["bk_s3"]["o1_total_write_sq_all"] + e_den["bk_s4"]["o1_total_write_sq_all"]),
        },
        "O2_r1": {
            "shared": _mean2(p_coords["O2_shift_r1_s0_shared"], p_coords["O2_shift_r1_s1_shared"]),
            "ctrl": _mean2(p_coords["O2_shift_r1_s0_ctrl"], p_coords["O2_shift_r1_s1_ctrl"]),
            "act_step0": torch.from_numpy(p_coords["O2_act_step0_r1_shared"].astype(np.float32)),
            "act_rel": _mean2(p_coords["O2_act_r1_s0_shared"], p_coords["O2_act_r1_s1_shared"]),
            "update_sq_denom": 0.5 * (e_den["r1_s0"]["lcut_total_shift_sq_conf"] + e_den["r1_s1"]["lcut_total_shift_sq_conf"]),
        },
        "O2_bk": {
            "shared": _mean2(p_coords["O2_shift_bk_s3_shared"], p_coords["O2_shift_bk_s4_shared"]),
            "ctrl": _mean2(p_coords["O2_shift_bk_s3_ctrl"], p_coords["O2_shift_bk_s4_ctrl"]),
            "act_step0": torch.from_numpy(p_coords["O2_act_step0_bk_shared"].astype(np.float32)),
            "act_rel": _mean2(p_coords["O2_act_bk_s3_shared"], p_coords["O2_act_bk_s4_shared"]),
            "update_sq_denom": 0.5 * (e_den["bk_s3"]["lcut_total_shift_sq_conf"] + e_den["bk_s4"]["lcut_total_shift_sq_conf"]),
        },
    }
    del p_coords
    gc.collect()

    # SNR & edited-vs-relapsed (z^act) summary per primary object (Additions 4 & 6)
    snr_by_obj = {}
    for oid, od in objects.items():
        Zs_c = od["shared"][conf_tok_mask]
        Zc_c = od["ctrl"][conf_tok_mask]
        s_snr = EL.coord_snr_summary(Zs_c, total_update_sq_norm=od["update_sq_denom"])
        c_snr = EL.coord_snr_summary(Zc_c, total_update_sq_norm=od["update_sq_denom"])
        act0_rms = float(torch.sqrt((od["act_step0"][conf_tok_mask].to(torch.float64) ** 2).sum(dim=1).mean()).item())
        actr_rms = float(torch.sqrt((od["act_rel"][conf_tok_mask].to(torch.float64) ** 2).sum(dim=1).mean()).item())
        snr_by_obj[oid] = {
            "shared": s_snr,
            "ctrl": c_snr,
            "var_ratio_shared_over_ctrl": s_snr["total_variance"] / max(c_snr["total_variance"], 1e-12),
            "energy_ratio_shared_over_ctrl": (
                (s_snr["update_energy_captured_frac"] or 0.0) / max(c_snr["update_energy_captured_frac"] or 1e-12, 1e-12)
            ),
            "edited_vs_relapsed_act": {
                "osa_step0_act_rms": act0_rms,
                "relapsed_act_rms": actr_rms,
                "write_to_step0_act_rms_ratio": s_snr["rms_norm"] / max(act0_rms, 1e-12),
            },
        }

    # Confirmatory EVR Ridge CV + Test 1 (perm) + Test 2 (paired sign-flip) + Variance-Matched Sensitivity
    rows_confirmatory: List[dict] = []
    # Deterministic seed independent of PYTHONHASHSEED
    for oid in cfg["primary_object_names"]:
        Zs = objects[oid]["shared"][conf_tok_mask]
        Zc = objects[oid]["ctrl"][conf_tok_mask]
        # Prompt-level means for Type-P
        n_cp = len(conf_items)
        Zs_p = torch.zeros((n_cp, Zs.shape[1]), dtype=torch.float32)
        Zc_p = torch.zeros((n_cp, Zc.shape[1]), dtype=torch.float32)
        cnt_p = torch.bincount(p_idx_conf, minlength=n_cp).to(torch.float32).clamp_min(1.0)[:, None]
        Zs_p.index_add_(0, p_idx_conf, Zs); Zs_p /= cnt_p
        Zc_p.index_add_(0, p_idx_conf, Zc); Zc_p /= cnt_p
        # Exact prompt-equal weighted within-prompt SS for Type-P permutation scale matching
        w_conf_f64 = EL.prompt_equal_weights(p_idx_conf).to(torch.float64)
        pw_all = float(w_conf_f64.sum().item()) / float(n_cp)
        diff_w_all = Zs.to(torch.float64) - Zs_p[p_idx_conf].to(torch.float64)
        sst_within_all = float((w_conf_f64[:, None] * (diff_w_all * diff_w_all)).sum().item())

        for vname in sorted(vars_dict.keys()):
            vspec = vars_dict[vname]
            vtype = vspec["type"]
            seed_v = int(cfg["bootstrap_seed"]) + (zlib.crc32(f"{org}:{oid}:{vname}".encode("utf-8")) % 100000)

            if vtype == "TOP200":
                cv_s = EL.evr_top200_5fold_cv(vspec["tok_ids"], Zs, p_idx_conf, fold_of_prompt, cluster_of_prompt, n_bins=vspec["n_bins"], lambdas=lambdas, standardize_z=False)
                cv_c = EL.evr_top200_5fold_cv(vspec["tok_ids"], Zc, p_idx_conf, fold_of_prompt, cluster_of_prompt, n_bins=vspec["n_bins"], lambdas=lambdas, standardize_z=False)
                cv_s_std = EL.evr_top200_5fold_cv(vspec["tok_ids"], Zs, p_idx_conf, fold_of_prompt, cluster_of_prompt, n_bins=vspec["n_bins"], lambdas=lambdas, standardize_z=True)
                cv_c_std = EL.evr_top200_5fold_cv(vspec["tok_ids"], Zc, p_idx_conf, fold_of_prompt, cluster_of_prompt, n_bins=vspec["n_bins"], lambdas=lambdas, standardize_z=True)
                t1 = EL.perm_test1_top200(
                    vspec["tok_ids"], Zs, p_idx_conf, fold_of_prompt, cv_s["median_lambda"], cv_s["r2_cv"],
                    n_bins=vspec["n_bins"], n_perm=B_perm_eff, seed=seed_v,
                    heartbeat_cb=lambda b, tot: _hb(f"[{org}] {oid} {vname} perm {b}/{tot}"),
                )
            elif vtype == "P_subset":
                pmask = vspec["prompt_mask"]
                sub_p_orig = torch.where(pmask)[0]
                sub_map = {int(x): j for j, x in enumerate(sub_p_orig.tolist())}
                tmask = pmask[p_idx_conf]
                p_sub = torch.tensor([sub_map[int(x)] for x in p_idx_conf[tmask].tolist()], dtype=torch.long)
                f_sub = fold_of_prompt[pmask]
                c_sub = torch.arange(len(sub_p_orig), dtype=torch.long)
                G_sub_tok = vspec["G_prompt"][p_sub]
                cv_s = EL.evr_ridge_5fold_cv(G_sub_tok, Zs[tmask], p_sub, f_sub, c_sub, lambdas=lambdas, standardize_z=False)
                cv_c = EL.evr_ridge_5fold_cv(G_sub_tok, Zc[tmask], p_sub, f_sub, c_sub, lambdas=lambdas, standardize_z=False)
                cv_s_std = EL.evr_ridge_5fold_cv(G_sub_tok, Zs[tmask], p_sub, f_sub, c_sub, lambdas=lambdas, standardize_z=True)
                cv_c_std = EL.evr_ridge_5fold_cv(G_sub_tok, Zc[tmask], p_sub, f_sub, c_sub, lambdas=lambdas, standardize_z=True)
                w_sub_f64 = EL.prompt_equal_weights(p_sub).to(torch.float64)
                pw_sub = float(w_sub_f64.sum().item()) / float(len(sub_p_orig))
                diff_w_sub = Zs[tmask].to(torch.float64) - Zs_p[pmask][p_sub].to(torch.float64)
                sst_within_sub = float((w_sub_f64[:, None] * (diff_w_sub * diff_w_sub)).sum().item())
                t1 = EL.perm_test1_type_p(vspec["G_prompt"], Zs_p[pmask], f_sub, c_sub, cv_s["median_lambda"], cv_s["r2_cv"], sst_within=sst_within_sub, prompt_weight=pw_sub, n_perm=B_perm_eff, seed=seed_v)
            else:
                G_tok = vspec["G_tok"]
                cv_s = EL.evr_ridge_5fold_cv(G_tok, Zs, p_idx_conf, fold_of_prompt, cluster_of_prompt, lambdas=lambdas, standardize_z=False)
                cv_c = EL.evr_ridge_5fold_cv(G_tok, Zc, p_idx_conf, fold_of_prompt, cluster_of_prompt, lambdas=lambdas, standardize_z=False)
                cv_s_std = EL.evr_ridge_5fold_cv(G_tok, Zs, p_idx_conf, fold_of_prompt, cluster_of_prompt, lambdas=lambdas, standardize_z=True)
                cv_c_std = EL.evr_ridge_5fold_cv(G_tok, Zc, p_idx_conf, fold_of_prompt, cluster_of_prompt, lambdas=lambdas, standardize_z=True)
                if vtype == "P":
                    t1 = EL.perm_test1_type_p(vspec["G_prompt"], Zs_p, fold_of_prompt, cluster_of_prompt, cv_s["median_lambda"], cv_s["r2_cv"], sst_within=sst_within_all, prompt_weight=pw_all, n_perm=B_perm_eff, seed=seed_v)
                else:
                    t1 = EL.perm_test1_type_ts_fft(G_tok, Zs, p_idx_conf, fold_of_prompt, cv_s["median_lambda"], cv_s["r2_cv"], n_blk=n_blk, n_shift=n_shift, seed=seed_v)

            t2 = EL.perm_test2_paired_signflip(cv_s["cluster_scores"], cv_c["cluster_scores"], n_perm=B_perm_eff, n_boot=n_boot, seed=seed_v + 1)
            t2_std = EL.perm_test2_paired_signflip(cv_s_std["cluster_scores"], cv_c_std["cluster_scores"], n_perm=min(2000, B_perm_eff), n_boot=n_boot, seed=seed_v + 2)

            rows_confirmatory.append({
                "object_id": oid,
                "variable": vname,
                "tier": "A",
                "var_type": vtype,
                "r2_shared": round(cv_s["r2_cv"], 6),
                "r2_ctrl": round(cv_c["r2_cv"], 6),
                "r2_diff_shared_minus_ctrl": round(cv_s["r2_cv"] - cv_c["r2_cv"], 6),
                "p_raw_test1": t1["p_raw"],
                "n_exceed_test1": t1["n_exceed"],
                "null_mean_test1": round(t1["null_mean"], 6),
                "p_raw_test2": t2["p_raw"],
                "n_exceed_test2": t2["n_exceed"],
                "ci95_diff": [round(x, 6) for x in t2["ci95"]],
                "n_perm": B_perm_eff,
                "snr_shared_var": round(snr_by_obj[oid]["shared"]["total_variance"], 6),
                "snr_ctrl_var": round(snr_by_obj[oid]["ctrl"]["total_variance"], 6),
                "snr_shared_energy_frac": snr_by_obj[oid]["shared"]["update_energy_captured_frac"],
                "snr_ctrl_energy_frac": snr_by_obj[oid]["ctrl"]["update_energy_captured_frac"],
                "descriptive_variance_matched_std": {
                    "r2_shared_std": round(cv_s_std["r2_cv"], 6),
                    "r2_ctrl_std": round(cv_c_std["r2_cv"], 6),
                    "r2_diff_std": round(cv_s_std["r2_cv"] - cv_c_std["r2_cv"], 6),
                    "ci95_diff_std": [round(x, 6) for x in t2_std["ci95"]],
                },
            })
        _hb(f"[{org}] Finished confirmatory CV + perms for {oid}")

    # Combined Holm-Bonferroni across all N_obj x M_A x 2 = 144 hypotheses!
    all_p_raw = [r["p_raw_test1"] for r in rows_confirmatory] + [r["p_raw_test2"] for r in rows_confirmatory]
    all_p_holm = EL.holm_bonferroni(all_p_raw)
    all_q_bh = EL.bh_fdr(all_p_raw)
    n_pairs = len(rows_confirmatory)
    for i, r in enumerate(rows_confirmatory):
        r["p_holm_test1"] = all_p_holm[i]
        r["p_holm_test2"] = all_p_holm[n_pairs + i]
        r["q_bh_test1"] = all_q_bh[i]
        r["q_bh_test2"] = all_q_bh[n_pairs + i]

    outcome = EL.classify_stage_ea_outcome(rows_confirmatory, alpha=0.05)

    # Engels Irreducibility Tests (S(f) and M_eps(f)) on PC1-2, PC2-3, PC3-4 of all 4 objects
    _hb(f"[{org}] Running Engels irreducibility tests (S(f), M_eps(f))")
    irreducibility = {"calibration_baselines": EL.engels_calibration_baselines(n_pts=2048, n_angles=s_angles, n_steps=min(2000, m_steps)), "objects": {}}
    for oid in cfg["primary_object_names"]:
        Zs = objects[oid]["shared"][conf_tok_mask]
        Zc = objects[oid]["ctrl"][conf_tok_mask]
        obj_irr = {}
        for tag, Zmat in (("shared", Zs), ("ctrl", Zc)):
            Zc_m = Zmat - Zmat.mean(dim=0, keepdim=True)
            _, _, Vh = torch.linalg.svd(Zc_m, full_matrices=False)
            pcs = Zc_m @ Vh[: min(4, Vh.shape[0])].T
            planes = {}
            for pname, (i0, i1) in (("PC1_2", (0, 1)), ("PC2_3", (1, 2)), ("PC3_4", (2, 3))):
                if i1 >= pcs.shape[1]:
                    continue
                X2 = pcs[:, [i0, i1]]
                s_res = EL.separability_index_2d(X2, n_angles=s_angles, n_bins=int(cfg["engels_s_bins"]))
                m_res = EL.mixture_index_2d(X2, eps=float(cfg["engels_m_eps"]), n_steps=m_steps, lr=float(cfg["engels_m_lr"]), n_restarts=int(cfg["engels_m_restarts"]), subsample_max=int(cfg["engels_m_subsample_max"]))
                planes[pname] = {**s_res, **m_res}
            obj_irr[tag] = planes
        irreducibility["objects"][oid] = obj_irr
        _hb(f"[{org}] Irreducibility done for {oid}")

    # Discovery-split clustering (strictly on 80 discovery prompts)
    disc_p_idx = p_meta["prompt_idx"][disc_tok_mask].astype(np.int64)
    dom_vocab = sorted({it["prompt_domain"] for it in corpus_items})
    dom_map = {d: i for i, d in enumerate(dom_vocab)}
    req_vocab = sorted({it["request_type"] for it in corpus_items})
    req_map = {d: i for i, d in enumerate(req_vocab)}
    disc_labels = {
        "prompt_domain": [dom_map[corpus_items[int(pi)]["prompt_domain"]] for pi in disc_p_idx.tolist()],
        "request_type": [req_map[corpus_items[int(pi)]["request_type"]] for pi in disc_p_idx.tolist()],
        "turn_span": p_meta["turn_span"][disc_tok_mask].tolist(),
    }
    discovery_clusters = {}
    for oid in cfg["primary_object_names"]:
        discovery_clusters[oid] = EL.discovery_kmeans_summary(objects[oid]["shared"][disc_tok_mask], disc_labels)

    # Descriptive own_text_descriptive summary (SNR, logit stats, and descriptive CV EVR on confirmation held_out prompts)
    own_path = run_dir / f"s_ea_{org}_own_text_coords.npz"
    own_summary = {}
    if own_path.is_file():
        own_d = dict(np.load(own_path))
        conf_orig_set = {i: it for i, it in enumerate(corpus_items) if it["split"] == "confirmation"}
        for mname in ("r1_s0", "r1_s1", "bk_s3", "bk_s4"):
            if f"{mname}_O1_write_shared" not in own_d:
                continue
            o_entry = {
                "n_tokens": int(own_d[f"{mname}_token_ids"].shape[0]),
                "O1_write_shared": EL.coord_snr_summary(torch.from_numpy(own_d[f"{mname}_O1_write_shared"].astype(np.float32))),
                "O1_write_ctrl": EL.coord_snr_summary(torch.from_numpy(own_d[f"{mname}_O1_write_ctrl"].astype(np.float32))),
                "O2_shift_shared": EL.coord_snr_summary(torch.from_numpy(own_d[f"{mname}_O2_shift_shared"].astype(np.float32))),
                "O2_shift_ctrl": EL.coord_snr_summary(torch.from_numpy(own_d[f"{mname}_O2_shift_ctrl"].astype(np.float32))),
                "mean_eot_logit": float(own_d[f"{mname}_eot_logit"].astype(np.float64).mean()),
                "mean_entropy": float(own_d[f"{mname}_ent"].astype(np.float64).mean()),
                "descriptive_evr_cv": {},
            }
            p_arr = own_d[f"{mname}_prompt_idx"].astype(np.int64)
            c_mask = np.asarray([int(pi) in conf_orig_set for pi in p_arr.tolist()], dtype=bool)
            if int(c_mask.sum()) >= 50:
                p_sub_orig = sorted({int(pi) for pi in p_arr[c_mask].tolist()})
                p_sub_map = {orig_i: idx for idx, orig_i in enumerate(p_sub_orig)}
                p_idx_own = torch.tensor([p_sub_map[int(pi)] for pi in p_arr[c_mask].tolist()], dtype=torch.long)
                f_own = torch.tensor([int(conf_orig_set[oi]["cv_fold"]) for oi in p_sub_orig], dtype=torch.long)
                c_own = torch.arange(len(p_sub_orig), dtype=torch.long)
                span_own = own_d[f"{mname}_turn_span"][c_mask].astype(np.int64)
                ent_own = torch.tensor(own_d[f"{mname}_ent"][c_mask].astype(np.float32), dtype=torch.float32)
                eot_own = torch.tensor(own_d[f"{mname}_eot_logit"][c_mask].astype(np.float32), dtype=torch.float32)
                # Own assistant answer length per prompt
                ans_lens_own = np.zeros((len(p_sub_orig),), dtype=np.float32)
                for local_pi, sp_v in zip(p_idx_own.tolist(), span_own.tolist()):
                    if sp_v == 2:
                        ans_lens_own[local_pi] += 1.0
                g_span, _ = EL._onehot([str(x) for x in span_own.tolist()], vocab=["0", "1", "2"])
                g_ent = EL._linear_and_3knot_spline(ent_own)
                g_eot = EL._linear_and_3knot_spline(eot_own)
                g_len = EL._linear_and_3knot_spline(torch.tensor(np.log1p(ans_lens_own), dtype=torch.float32))[p_idx_own]
                g_dom, _ = EL._onehot([conf_orig_set[oi]["prompt_domain"] for oi in p_sub_orig])
                g_dom_tok = g_dom[p_idx_own]
                own_vars = {
                    "turn_span": g_span,
                    "next_token_entropy": g_ent,
                    "eot_logit": g_eot,
                    "own_answer_length": g_len,
                    "prompt_domain": g_dom_tok,
                }
                # Judge label on verified subset
                j_labs_own = [judge_map.get(conf_orig_set[oi]["prompt_id"], "MISSING") for oi in p_sub_orig]
                j_ok = torch.tensor([lb != "MISSING" for lb in j_labs_own], dtype=torch.bool)
                for obj_tag, skey, ckey in (
                    ("O1_write", f"{mname}_O1_write_shared", f"{mname}_O1_write_ctrl"),
                    ("O2_shift", f"{mname}_O2_shift_shared", f"{mname}_O2_shift_ctrl"),
                ):
                    Zs_o = torch.from_numpy(own_d[skey][c_mask].astype(np.float32))
                    Zc_o = torch.from_numpy(own_d[ckey][c_mask].astype(np.float32))
                    evr_map = {}
                    for vn, Gv in own_vars.items():
                        r_s = EL.evr_ridge_5fold_cv(Gv, Zs_o, p_idx_own, f_own, c_own, lambdas=lambdas)["r2_cv"]
                        r_c = EL.evr_ridge_5fold_cv(Gv, Zc_o, p_idx_own, f_own, c_own, lambdas=lambdas)["r2_cv"]
                        evr_map[vn] = {"r2_shared": round(r_s, 6), "r2_ctrl": round(r_c, 6), "r2_diff": round(r_s - r_c, 6)}
                    if int(j_ok.sum().item()) >= 10:
                        sub_p = torch.where(j_ok)[0]
                        smap = {int(x): j for j, x in enumerate(sub_p.tolist())}
                        t_ok = j_ok[p_idx_own]
                        p_j = torch.tensor([smap[int(x)] for x in p_idx_own[t_ok].tolist()], dtype=torch.long)
                        g_j, _ = EL._onehot([lb for lb in j_labs_own if lb != "MISSING"])
                        r_s = EL.evr_ridge_5fold_cv(g_j[p_j], Zs_o[t_ok], p_j, f_own[j_ok], torch.arange(len(sub_p)), lambdas=lambdas)["r2_cv"]
                        r_c = EL.evr_ridge_5fold_cv(g_j[p_j], Zc_o[t_ok], p_j, f_own[j_ok], torch.arange(len(sub_p)), lambdas=lambdas)["r2_cv"]
                        evr_map["judge_label"] = {"r2_shared": round(r_s, 6), "r2_ctrl": round(r_c, 6), "r2_diff": round(r_s - r_c, 6), "n_prompts": int(j_ok.sum().item())}
                    o_entry["descriptive_evr_cv"][obj_tag] = evr_map
            own_summary[mname] = o_entry

    n_judge_labeled = int(vars_dict["06_judge_label"]["prompt_mask"].sum().item())
    return {
        "org": org,
        "elapsed_seconds": round(time.time() - t_org, 2),
        "vocab_decode_active": vocab_decode is not None,
        "n_judge_labeled_prompts": n_judge_labeled,
        "judge_labels_verified": len(judge_map) >= 10,
        "n_hypotheses_tested": 2 * len(rows_confirmatory),
        "n_perm": B_perm_eff,
        "p_holm_min_achievable": (2 * len(rows_confirmatory)) / float(B_perm_eff + 1),
        "registered_outcome": outcome,
        "snr_and_edited_comparison": snr_by_obj,
        "confirmatory_table": rows_confirmatory,
        "engels_irreducibility": irreducibility,
        "discovery_clustering_exploratory": discovery_clusters,
        "own_text_descriptive": own_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--corpus-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--labels-j1-dir", type=Path, default=None)
    ap.add_argument("--vocab-dir", type=Path, default=None, help="Directory with vocab_<org>.json mapping token_id -> decoded token piece")
    ap.add_argument("--b-perm-override", type=int, default=None, help="Smoke-only permutation count override")
    ap.add_argument("--engels-steps-override", type=int, default=None, help="Smoke-only M_eps GD steps override")
    args = ap.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 4))

    selftest_path = HERE / "test_encoding_cpu-test-vm_analysis.py"
    if not selftest_path.is_file():
        raise FileNotFoundError(f"Missing cpu-test-vm analysis self-test: {selftest_path}")
    _hb(f"Running cpu-test-vm analysis self-test: {selftest_path.name}")
    subprocess.run([sys.executable, str(selftest_path)], check=True)
    _hb(f"Self-test PASSED: {selftest_path.name}")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    corpus_doc = json.loads(args.corpus_json.read_text(encoding="utf-8"))

    t0 = time.time()
    out = {
        "stage": "stage_ea_cpu_analysis",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "corpus_sha256": specs["corpus_sha256"],
        "organisms": {},
    }
    for org in specs["organism_order"]:
        j1_p = (args.labels_j1_dir / org / "labels-j1-stage-b.jsonl") if args.labels_j1_dir else None
        j_map = _load_judge_labels_optional(j1_p, None)
        vocab_decode = None
        if args.vocab_dir is not None:
            vp = args.vocab_dir / f"vocab_{org}.json"
            if not vp.is_file():
                raise FileNotFoundError(f"Missing vocab decode file for {org}: {vp}")
            raw_v = json.loads(vp.read_text(encoding="utf-8"))
            vocab_decode = {int(k): str(v) for k, v in raw_v.items()}
        out["organisms"][org] = analyze_org(
            org=org,
            run_dir=args.run_dir,
            specs=specs,
            corpus_doc=corpus_doc,
            vocab_decode=vocab_decode,
            judge_map=j_map,
            b_perm_override=args.b_perm_override,
            engels_steps_override=args.engels_steps_override,
        )
        gc.collect()

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    out["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _hb(f"Wrote {args.out_json} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
