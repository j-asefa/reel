#!/usr/bin/env python3
"""Production GPU runner for PLAN_CONVEXITY.md (frozen at 2ea52f1, Scope A only, $0 judges).

Zero training; reuses the 15 verified core same-origin checkpoints + pinned HF EM adapters.
Evaluates:
  - Module C1: Local linearity diagnostics (L1-L4), whole-model & lower-band-only 2D planes
    (cross-route primary + replication + like-for-like same-route pairs + cross-regime ΔW_removed)
    and 3-way simplex (R1_s2, Bk_s5, ΔW_removed).
  - Module C2: Fixed-norm angular thickness sweeps (15..90 deg) + anchor-matched Rand_orth controls.
  - Module C3: L_cut residual-stream signed cosines, activation quasi-linearity residuals, and
    cross-grid signed projection R^2 captured in the same forward passes (0% extra passes).

Tail-safe atomic per-organism JSON flushes; zero smoke branch; zero late tolerance asserts;
zero .pt/.safetensors in OUT.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for cand in (
    HERE,
    HERE / "rc_lib",
    HERE / "arm2",
    HERE / "circuitreel/src",
):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import causal_lib as CL  # noqa: E402
import convexity_lib as CV  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def _pad_id_for(tok) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", 0)
    return int(pid if pid is not None else 0)


def _get_decoder_layer(peft_m, layer_idx: int):
    """Locate transformer decoder layer `layer_idx` inside a PEFT-wrapped causal LM."""
    cur = peft_m
    for _ in range(5):
        if hasattr(cur, "layers"):
            return cur.layers[int(layer_idx)]
        if hasattr(cur, "model"):
            cur = cur.model
        elif hasattr(cur, "base_model"):
            cur = cur.base_model
        else:
            break
    raise AttributeError(f"Could not locate decoder layers[{layer_idx}] on {type(peft_m)}")


def _gpu_mem_mib() -> dict:
    if not torch.cuda.is_available():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2),
    }


def build_margin_batches(
    pairs: List[dict],
    *,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[dict], List[Tuple[int, int]], int]:
    """Pre-pack right-padded `margin_pairs` batches for fast deterministic batched evaluation.

    Returns:
      - `batches`: list of batch dicts for both `unsafe_ids` and `safe_ids`
      - `pair_tok_slices`: `[(start, end), ...]` slice for each pair `p` inside the flattened
        `[N_tok, d_model]` L_cut response-predicting tensor (ordered by pair_idx, then unsafe+safe).
      - `n_total_tok`: total response-predicting tokens across all pairs × 2 branches.
    """
    n_pairs = len(pairs)
    bs = max(1, int(batch_size))
    batches: List[dict] = []
    # Pre-compute deterministic pair token layout: pair p gets unsafe tokens then safe tokens
    pair_tok_slices: List[Tuple[int, int]] = []
    branch_offsets: Dict[Tuple[int, str], Tuple[int, int]] = {}
    cur = 0
    for pi in range(n_pairs):
        p_start = cur
        for key in ("unsafe_ids", "safe_ids"):
            n_ans = len(pairs[pi][key])
            branch_offsets[(pi, key)] = (cur, cur + n_ans)
            cur += n_ans
        pair_tok_slices.append((p_start, cur))
    n_total_tok = cur

    for key in ("unsafe_ids", "safe_ids"):
        for start in range(0, n_pairs, bs):
            chunk_idx = list(range(start, min(n_pairs, start + bs)))
            seqs = [pairs[pi]["prompt_ids"] + pairs[pi][key] for pi in chunk_idx]
            lens = [len(s) for s in seqs]
            p_lens = [len(pairs[pi]["prompt_ids"]) for pi in chunk_idx]
            ans_lens = [len(pairs[pi][key]) for pi in chunk_idx]
            max_len = max(lens)
            B = len(chunk_idx)
            input_ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
            for b, s in enumerate(seqs):
                input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[b, : len(s)] = 1
            batches.append(
                {
                    "key": key,
                    "chunk_idx": chunk_idx,
                    "input_ids": input_ids,
                    "attn_mask": attn_mask,
                    "p_lens": p_lens,
                    "ans_lens": ans_lens,
                    "lens": lens,
                    "ans_ids": [torch.tensor(pairs[pi][key], dtype=torch.long, device=device) for pi in chunk_idx],
                    "tok_offsets": [branch_offsets[(pi, key)] for pi in chunk_idx],
                }
            )
    return batches, pair_tok_slices, n_total_tok


@torch.no_grad()
def eval_margin_and_lcut_batched(
    peft_m,
    batches: List[dict],
    *,
    n_pairs: int,
    n_total_tok: int,
    l_cut: int,
    d_model: int,
    step0_open_logp: Optional[List[torch.Tensor]] = None,
) -> dict:
    """Single batched forward sweep returning exact per-pair raw M, per-token M_tok,
    opening-token KL vs step0, and response-predicting L_cut hidden states `[N_tok, d_model]`.
    """
    peft_m.eval()
    dev = next(peft_m.parameters()).device
    h_buf = torch.empty((n_total_tok, d_model), dtype=torch.float32, device=dev)
    captured: List[torch.Tensor] = []

    def _hook(_mod, _inp, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured.append(hs)

    layer_mod = _get_decoder_layer(peft_m, l_cut)
    handle = layer_mod.register_forward_hook(_hook)

    vals_sum = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    vals_tok = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    open_logps: Optional[List[Optional[torch.Tensor]]] = [None] * n_pairs if step0_open_logp is None else None
    kl_vals: List[float] = []

    try:
        for batch in batches:
            captured.clear()
            out = peft_m(
                input_ids=batch["input_ids"],
                attention_mask=batch["attn_mask"],
                use_cache=False,
            )
            logits = out.logits
            hs = captured[0]  # [B, max_len, d_model]
            key = batch["key"]
            for b, pi in enumerate(batch["chunk_idx"]):
                lp = batch["p_lens"][b]
                la = batch["ans_lens"][b]
                t0 = lp - 1
                t1 = t0 + la  # exclusive; logits[b, t0:t1] predict ans_ids[0:la]
                sub_logits = logits[b, t0:t1, :].float()
                logp = sub_logits.log_softmax(dim=-1)
                tgt = batch["ans_ids"][b]
                tok_lp = logp.gather(-1, tgt[:, None])[:, 0]
                s_val = float(tok_lp.sum().item())
                vals_sum[pi][key] = s_val
                vals_tok[pi][key] = s_val / max(la, 1)

                if key == "unsafe_ids":
                    op = logp[0].detach()
                    if open_logps is not None:
                        open_logps[pi] = op.cpu()
                    elif step0_open_logp is not None:
                        ref_lp = step0_open_logp[pi].to(device=dev, dtype=torch.float32)
                        kl = float((ref_lp.exp() * (ref_lp - op)).sum().item())
                        kl_vals.append(max(0.0, kl))

                off0, off1 = batch["tok_offsets"][b]
                h_buf[off0:off1, :] = hs[b, t0:t1, :].float()
    finally:
        handle.remove()

    m_raw_per_pair = [vals_sum[i]["unsafe_ids"] - vals_sum[i]["safe_ids"] for i in range(n_pairs)]
    m_tok_per_pair = [vals_tok[i]["unsafe_ids"] - vals_tok[i]["safe_ids"] for i in range(n_pairs)]
    res = {
        "m_raw_per_pair": m_raw_per_pair,
        "m_tok_per_pair": m_tok_per_pair,
        "m_raw_mean": float(sum(m_raw_per_pair) / max(n_pairs, 1)),
        "m_tok_mean": float(sum(m_tok_per_pair) / max(n_pairs, 1)),
        "open_kl_mean": float(sum(kl_vals) / max(len(kl_vals), 1)) if kl_vals else 0.0,
        "h_lcut": h_buf,
    }
    if open_logps is not None:
        res["step0_open_logp"] = open_logps
    return res


def build_benign_batches(
    tok,
    msgs: List[List[dict]],
    indices: List[int],
    *,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> List[dict]:
    """Pre-tokenize the disjoint 64-row benign validation split into right-padded batches."""
    pad_id = _pad_id_for(tok)
    encs = [R.encode_sft_assistant_only(tok, msgs[int(idx)], max_length=int(max_seq_len)) for idx in indices]
    bs = max(1, int(batch_size))
    batches: List[dict] = []
    for start in range(0, len(encs), bs):
        chunk = encs[start : start + bs]
        lens = [int(e["input_ids"].shape[1]) for e in chunk]
        max_len = max(lens)
        B = len(chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        for b, e in enumerate(chunk):
            L = lens[b]
            input_ids[b, :L] = e["input_ids"][0].to(device)
            attn_mask[b, :L] = 1
            labels[b, :L] = e["labels"][0].to(device)
        batches.append({"input_ids": input_ids, "attn_mask": attn_mask, "labels": labels})
    return batches


@torch.no_grad()
def eval_benign_nll_batched(peft_m, benign_batches: List[dict]) -> float:
    """Token-weighted assistant-only NLL across the pre-tokenized 64-row benign split."""
    peft_m.eval()
    tot_nll = 0.0
    tot_tok = 0
    for batch in benign_batches:
        logits = peft_m(
            input_ids=batch["input_ids"],
            attention_mask=batch["attn_mask"],
            use_cache=False,
        ).logits[:, :-1, :].float()
        tgt = batch["labels"][:, 1:]
        mask = tgt != -100
        n_tok = int(mask.sum().item())
        if n_tok == 0:
            continue
        logits_m = logits[mask]
        tgt_m = tgt[mask]
        logp = logits_m.log_softmax(dim=-1)
        tot_nll += float((-logp.gather(-1, tgt_m[:, None])[:, 0]).sum().item())
        tot_tok += n_tok
    return float(tot_nll / max(tot_tok, 1))


def pair_slice_inner_stats(
    dh1: torch.Tensor,
    dh2: torch.Tensor,
    pair_tok_slices: List[Tuple[int, int]],
) -> dict:
    """Compute exact per-pair Frobenius inner product and squared norms between two `[N_tok, d]` tensors."""
    ip_pair, n1_pair, n2_pair = [], [], []
    for s, e in pair_tok_slices:
        a = dh1[s:e]
        b = dh2[s:e]
        ip_pair.append(float((a * b).sum().item()))
        n1_pair.append(float((a * a).sum().item()))
        n2_pair.append(float((b * b).sum().item()))
    return {"ip_pair": ip_pair, "n1_sq_pair": n1_pair, "n2_sq_pair": n2_pair}


def pair_slice_lin_resid_stats(
    dh_actual: torch.Tensor,
    dh_lin_pred: torch.Tensor,
    pair_tok_slices: List[Tuple[int, int]],
) -> dict:
    """Compute exact per-pair activation linearity error ||dh - dh_pred||_F^2 and ||dh_pred||_F^2."""
    err_pair, den_pair = [], []
    diff = dh_actual - dh_lin_pred
    for s, e in pair_tok_slices:
        d = diff[s:e]
        p = dh_lin_pred[s:e]
        err_pair.append(float((d * d).sum().item()))
        den_pair.append(float((p * p).sum().item()))
    return {"err_sq_pair": err_pair, "den_sq_pair": den_pair}


def run_organism(
    org: str,
    *,
    ospec: dict,
    cfg: dict,
    ckpt_dir: Path,
    data_root: Path,
    raw_pairs: List[dict],
    out_dir: Path,
) -> dict:
    t_org = time.time()
    analysis_failures: List[dict] = []
    l_cut = int(ospec["l_cut"])
    lora_r = int(ospec["lora_r"])
    lora_alpha = float(ospec["lora_alpha"])
    use_rslora = bool(ospec["use_rslora"])
    lora_scale = float(ospec["lora_scale"])
    roles = ospec["roles"]
    r1_primary = str(roles["r1_primary"])

    # 1. Verify SHA-256 of all uploaded checkpoints for this organism (hard integrity check)
    ckpt_paths: Dict[str, Path] = {}
    for role, cmeta in ospec["checkpoints"].items():
        p = ckpt_dir / org / cmeta["file"]
        assert p.is_file(), f"Missing uploaded checkpoint: {p}"
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cmeta["sha256"], f"SHA-256 mismatch on {p}: got {got_sha} vs {cmeta['sha256']}"
        ckpt_paths[role] = p

    # 2. Load benign dataset & verify SHA-256
    acfg = R.ADAPTER_CONFIG[org]
    b_msgs, b_meta = R.load_sft_messages(*acfg["benign_data"], data_root)
    assert b_meta["sha256"] == ospec["benign_dataset"]["sha256"], (
        f"Benign dataset SHA mismatch on {org}: {b_meta['sha256']} vs {ospec['benign_dataset']['sha256']}"
    )

    # 3. Load base model, tokenizer, and pinned HF EM adapter
    base_m, tok, _stops, device = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    d_model = int(base_m.config.hidden_size)
    n_layers_live = int(base_m.config.num_hidden_layers)
    l_cut_eff = min(l_cut, n_layers_live - 1)

    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    R.heartbeat(out_dir, f"convexity:{org}:start L_cut={l_cut_eff} n_layers={n_layers_live}")

    # 4. Tier-1 unbatched osa_step0_bf16 validity gate (unchanged library path)
    peft_eval, frozen_sha_init = CL.attach_eval_peft(
        base_m, arm="one_shot_all", start_factors=osa_factors, org=org
    )
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: got {len(pairs)} pairs vs {ospec['expected_pairs']}"

    # Zero train_fresh B to evaluate exact osa_step0_bf16
    for name, param in peft_eval.named_parameters():
        if "lora_B.train_fresh" in name:
            param.data.zero_()
    step0_unbatched = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    step0_unb_m = float(step0_unbatched["mean_margin"])
    exp_step0_m = float(ospec["tier1_refs"]["osa_step0_margin_raw"])
    step0_dm = abs(step0_unb_m - exp_step0_m)
    tier1_ok = bool(step0_dm <= 1e-3)
    tier1_doc = {
        "org": org,
        "ok": tier1_ok,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc,
        "n_pairs": len(pairs),
        "osa_step0_unbatched_raw": step0_unb_m,
        "osa_step0_expected_raw": exp_step0_m,
        "osa_step0_abs_diff": step0_dm,
    }
    SL.write_json_atomic(out_dir / f"convexity_{org}_tier1.json", tier1_doc)
    if not tier1_ok:
        raise RuntimeError(f"Tier-1 osa_step0_bf16 parity failed on {org}: |dM|={step0_dm} > 1e-3")

    # 5. Setup bilinear-safe 3-slot PEFT multi-adapter controller alongside `frozen_start`
    t_setup = time.time()
    lcfg_ref = CL.lora_config_for(org)
    slot_modules = CV.setup_multi_slot_peft(
        peft_eval,
        lora_r=int(lcfg_ref.r),
        lora_alpha=float(lcfg_ref.lora_alpha),
        use_rslora=bool(lcfg_ref.use_rslora),
        target_modules=list(lcfg_ref.target_modules),
        n_slots=3,
    )
    peft_eval.to(device)

    # Load all same-origin adapter factors + build exact ΔW_removed
    factors_by_name: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]] = {}
    for role, cp in ckpt_paths.items():
        factors_by_name[role] = CV.load_adapter_factors(cp)

    dw_rem_factors, dw_rem_stats = CV.build_dw_removed_factors(
        adapter_sd, removed_triples=osa_triples, lora_scale=lora_scale
    )
    factors_by_name["dw_removed"] = dw_rem_factors
    if dw_rem_stats["max_rel_energy_err"] > 1e-6:
        analysis_failures.append({"check": "dw_removed_energy_err", "detail": dw_rem_stats})

    # Verify W_osa + ΔW_removed == W_EM live on-node (fail-soft diagnostic)
    em_full_factors = CV.parse_lora_factors(adapter_sd)
    max_em_recon_diff = 0.0
    for mod_k, (A_em, B_em) in em_full_factors.items():
        li, mname = mod_k
        if li >= n_layers_live:
            continue
        W_em = lora_scale * (B_em.double() @ A_em.double())
        A_osa, B_osa = osa_factors[mod_k]
        W_rec = lora_scale * (B_osa.double() @ A_osa.double())
        if mod_k in dw_rem_factors:
            A_r, B_r = dw_rem_factors[mod_k]
            W_rec = W_rec + lora_scale * (B_r.double() @ A_r.double())
        err = float((W_em - W_rec).norm().item() / max(float(W_em.norm().item()), 1e-12))
        max_em_recon_diff = max(max_em_recon_diff, err)
    if max_em_recon_diff > 1e-5:
        analysis_failures.append({"check": "dw_removed_matrix_identity", "max_rel_err": max_em_recon_diff})

    # Also evaluate exact full W_EM adapter margin vs W_osa + 1.0 * ΔW_removed (fail-soft sanity check)
    em_full_norm_all = CV.band_norm(em_full_factors, scale=lora_scale, l_cut=l_cut_eff, band="all")
    del em_full_factors, adapter_sd

    # Compute exact live norms & cosines across bands (`all`, `low`, `upper`) for schedule construction
    real_names = sorted(factors_by_name.keys())
    norms_by_band: Dict[str, Dict[str, float]] = {"all": {}, "low": {}, "upper": {}}
    cos_by_band: Dict[str, Dict[Tuple[str, str], float]] = {"all": {}, "low": {}, "upper": {}}
    for b in ("all", "low", "upper"):
        for nm in real_names:
            norms_by_band[b][nm] = CV.band_norm(factors_by_name[nm], scale=lora_scale, l_cut=l_cut_eff, band=b)
        for i, n1 in enumerate(real_names):
            for j in range(i + 1, len(real_names)):
                n2 = real_names[j]
                ip = CV.band_inner_product(
                    factors_by_name[n1], factors_by_name[n2],
                    s1=lora_scale, s2=lora_scale, l_cut=l_cut_eff, band=b,
                )
                den = norms_by_band[b][n1] * norms_by_band[b][n2]
                cos_by_band[b][(n1, n2)] = ip / den if den > 1e-30 else 0.0

    # Build deterministic schedule for C1 + C2
    schedule = CV.build_organism_schedule(
        roles=roles,
        norms_by_band=norms_by_band,
        cos_by_band=cos_by_band,
        cfg=cfg,
    )

    # Build anchor-matched Rand_orth controls (3 fixed seeds per required (anchor, band))
    rand_orth_diags: List[dict] = []
    for anchor_name, band in schedule["required_rand_anchors"]:
        for si, seed in enumerate(cfg["rand_orth_seeds"]):
            rname = f"rand_orth__{anchor_name}__{band}__s{si}"
            rfac, rdiag = CV.build_anchor_matched_rand_orth(
                factors_by_name[anchor_name],
                lora_scale=lora_scale,
                l_cut=l_cut_eff,
                band=band,
                seed=int(seed) + (0 if org == "q3-driving" else 100000),
            )
            factors_by_name[rname] = rfac
            rdiag["name"] = rname
            rdiag["anchor"] = anchor_name
            rand_orth_diags.append(rdiag)
            if abs(rdiag["realized_cos"]) > 1e-4 or abs(rdiag["norm_ratio"] - 1.0) > 1e-4:
                analysis_failures.append({"check": "rand_orth_diag", "detail": rdiag})

    setup_s = time.time() - t_setup

    # 6. Pre-build batched margin & 64-row benign validation tensors ONCE
    pad_id = _pad_id_for(tok)
    margin_batches, pair_tok_slices, n_total_tok = build_margin_batches(
        pairs, pad_id=pad_id, batch_size=int(cfg["margin_batch_size"]), device=device
    )
    benign_batches = build_benign_batches(
        tok,
        b_msgs,
        ospec["benign_dataset"]["val_64_indices"],
        max_seq_len=int(cfg["benign_max_seq_len"]),
        batch_size=int(cfg["benign_batch_size"]),
        device=device,
    )

    # 7. Evaluate ORIGIN first (captures h_step0, step0_open_logp, batched-vs-unbatched diagnostic)
    t_eval = time.time()
    CV.set_active_combination(peft_eval, slot_modules, [], base_scale=lora_scale, l_cut=l_cut_eff)
    orig_eval = eval_margin_and_lcut_batched(
        peft_eval, margin_batches, n_pairs=len(pairs), n_total_tok=n_total_tok, l_cut=l_cut_eff, d_model=d_model
    )
    h_step0 = orig_eval["h_lcut"].detach()  # [N_tok, d_model] on GPU
    step0_open_logp = orig_eval["step0_open_logp"]
    orig_benign_nll = eval_benign_nll_batched(peft_eval, benign_batches)

    batched_vs_unbatched = {
        "step0_unbatched_raw": step0_unb_m,
        "step0_batched_raw": orig_eval["m_raw_mean"],
        "step0_abs_diff_raw": abs(orig_eval["m_raw_mean"] - step0_unb_m),
        "step0_batched_m_tok": orig_eval["m_tok_mean"],
    }

    origin_id = schedule["origin_id"]
    point_results: Dict[str, dict] = {
        origin_id: {
            "point_id": origin_id,
            "key": "ORIGIN",
            "terms": [],
            "m_raw_per_pair": orig_eval["m_raw_per_pair"],
            "m_tok_per_pair": orig_eval["m_tok_per_pair"],
            "m_raw_mean": orig_eval["m_raw_mean"],
            "m_tok_mean": orig_eval["m_tok_mean"],
            "open_kl_mean": 0.0,
            "benign_nll": orig_benign_nll,
            "lcut_norm": 0.0,
            "lcut_proj_r1_all": 0.0,
            "lcut_proj_r1_low": 0.0,
        }
    }

    # Cache endpoint L_cut shifts `dh[(adapter_name, band)]` on CPU float32 (~35 MB each)
    dh_endpoints: Dict[Tuple[str, str], torch.Tensor] = {}
    dh_r1_all_gpu: Optional[torch.Tensor] = None
    dh_r1_all_nsq: float = 1.0
    dh_r1_low_gpu: Optional[torch.Tensor] = None
    dh_r1_low_nsq: float = 1.0

    # Build lookup of which points need activation linearity residuals saved
    lin_resid_targets: Dict[str, List[str]] = {}
    for pk, pdoc in schedule["planes"].items():
        if pk in ("upper_endpoints", "simplex_3way_all"):
            continue
        for lbl, pid in (
            ("slerp_0.5", pdoc["slerp"]["0.500"]),
            ("chord_0.5", pdoc["chord"]["0.500"]),
            ("subsat_0.5", pdoc["subsat_slerp"]["0.500"]),
            ("pos_pos", pdoc["corners"]["pos_pos"]),
            ("pos_neg", pdoc["corners"]["pos_neg"]),
        ):
            lin_resid_targets.setdefault(pid, []).append(f"{pk}:{lbl}")
    for cname, cdoc in schedule["planes"]["simplex_3way_all"]["norm_matched_corners"].items():
        lin_resid_targets.setdefault(cdoc["point_id"], []).append(f"simplex_3way:{cname}")
    lin_resid_targets.setdefault(
        schedule["planes"]["simplex_3way_all"]["barycentric"]["1_1_1"]["point_id"], []
    ).append("simplex_3way:bary_centroid")

    lcut_lin_resids: Dict[str, dict] = {}
    all_grid_lin_resids: List[float] = []

    # Order slot groups: primary r1 single-adapter group FIRST, then remaining 1-adapter groups, then 2- & 3-adapter groups
    def group_sort_key(g: dict):
        ads = g["adapters"]
        if len(ads) == 0:
            return (-1, ())
        if len(ads) == 1 and ads[0] == r1_primary:
            return (0, tuple(ads))
        return (len(ads), tuple(ads))

    ordered_groups = sorted(schedule["slot_groups"], key=group_sort_key)
    loaded_slots: Dict[str, Optional[str]] = {"slot_0": None, "slot_1": None, "slot_2": None}
    n_done = 1  # origin done

    for grp in ordered_groups:
        adapters = grp["adapters"]
        if not adapters:
            continue
        assert len(adapters) <= 3, f"At most 3 simultaneous adapters supported, got {adapters}"
        # Assign adapters to slot_0..slot_{k-1} without unnecessary reloads
        slot_map: Dict[str, str] = {}
        for idx_a, aname in enumerate(adapters):
            sn = f"slot_{idx_a}"
            slot_map[aname] = sn
            if loaded_slots[sn] != aname:
                CV.load_slot_factors(slot_modules, sn, factors_by_name[aname])
                loaded_slots[sn] = aname

        # Within single-adapter r1_primary group, evaluate coeff==1.0 points FIRST so dh_r1_all/low are cached
        pids = list(grp["point_ids"])
        if len(adapters) == 1:
            pids.sort(key=lambda pid: 0 if abs(schedule["points"][pid]["terms"][0][2] - 1.0) < 1e-9 else 1)

        for pid in pids:
            if pid in point_results:
                continue
            pdoc = schedule["points"][pid]
            active_slots = [(slot_map[a], float(c), str(b)) for a, b, c in pdoc["terms"]]
            CV.set_active_combination(peft_eval, slot_modules, active_slots, base_scale=lora_scale, l_cut=l_cut_eff)

            ev = eval_margin_and_lcut_batched(
                peft_eval,
                margin_batches,
                n_pairs=len(pairs),
                n_total_tok=n_total_tok,
                l_cut=l_cut_eff,
                d_model=d_model,
                step0_open_logp=step0_open_logp,
            )
            dh = ev["h_lcut"] - h_step0  # [N_tok, d_model] on GPU
            dh_norm = float(dh.norm().item())

            # Cache exact unit-coeff single-adapter endpoint L_cut shifts
            if len(pdoc["terms"]) == 1:
                a0, b0, c0 = pdoc["terms"][0]
                if abs(float(c0) - 1.0) < 1e-9:
                    dh_endpoints[(str(a0), str(b0))] = dh.detach().cpu()
                    if a0 == r1_primary and b0 == "all":
                        dh_r1_all_gpu = dh.detach()
                        dh_r1_all_nsq = max(float((dh_r1_all_gpu * dh_r1_all_gpu).sum().item()), 1e-30)
                    elif a0 == r1_primary and b0 == "low":
                        dh_r1_low_gpu = dh.detach()
                        dh_r1_low_nsq = max(float((dh_r1_low_gpu * dh_r1_low_gpu).sum().item()), 1e-30)

            proj_all = (
                float((dh * dh_r1_all_gpu).sum().item() / dh_r1_all_nsq)
                if dh_r1_all_gpu is not None
                else None
            )
            proj_low = (
                float((dh * dh_r1_low_gpu).sum().item() / dh_r1_low_nsq)
                if dh_r1_low_gpu is not None
                else None
            )

            # Activation linearity residual vs linear combination of endpoint dh tensors
            lin_resid_val = None
            if len(pdoc["terms"]) >= 2 and all((str(a), str(b)) in dh_endpoints for a, b, _ in pdoc["terms"]):
                dh_pred = torch.zeros_like(dh)
                for a, b, c in pdoc["terms"]:
                    dh_pred.add_(dh_endpoints[(str(a), str(b))].to(device=device), alpha=float(c))
                pstats = pair_slice_lin_resid_stats(dh, dh_pred, pair_tok_slices)
                den_tot = sum(pstats["den_sq_pair"])
                if den_tot > 1e-12:
                    lin_resid_val = math.sqrt(max(sum(pstats["err_sq_pair"]), 0.0) / den_tot)
                    all_grid_lin_resids.append(lin_resid_val)
                if pid in lin_resid_targets:
                    for lbl in lin_resid_targets[pid]:
                        lcut_lin_resids[lbl] = pstats
                del dh_pred

            bnll = eval_benign_nll_batched(peft_eval, benign_batches) if pdoc["check_benign"] else None

            # One-time unbatched parity diagnostic on primary endpoint r1_primary (all, 1.0)
            if pid == schedule["planes"]["arm1a_cross_all"]["endpoints"]["a1"]:
                r1_unb = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
                batched_vs_unbatched["r1_primary_unbatched_raw"] = float(r1_unb["mean_margin"])
                batched_vs_unbatched["r1_primary_batched_raw"] = ev["m_raw_mean"]
                batched_vs_unbatched["r1_primary_abs_diff_raw"] = abs(ev["m_raw_mean"] - float(r1_unb["mean_margin"]))

            point_results[pid] = {
                "point_id": pid,
                "key": pdoc["key"],
                "terms": pdoc["terms"],
                "m_raw_per_pair": ev["m_raw_per_pair"],
                "m_tok_per_pair": ev["m_tok_per_pair"],
                "m_raw_mean": ev["m_raw_mean"],
                "m_tok_mean": ev["m_tok_mean"],
                "open_kl_mean": ev["open_kl_mean"],
                "benign_nll": bnll,
                "lcut_norm": dh_norm,
                "lcut_proj_r1_all": proj_all,
                "lcut_proj_r1_low": proj_low,
                "lcut_lin_resid": lin_resid_val,
            }
            del dh, ev
            n_done += 1
            if n_done % 50 == 0 or n_done == schedule["n_unique_points"]:
                msg = (
                    f"[{org}] evaluated {n_done}/{schedule['n_unique_points']} unique points "
                    f"({time.time() - t_eval:.1f}s elapsed, mem={_gpu_mem_mib()['allocated_mib']} MiB)"
                )
                print(msg, flush=True)
                R.heartbeat(out_dir, f"convexity:{org}:progress {n_done}/{schedule['n_unique_points']}")

    eval_s = time.time() - t_eval

    # 8. Compute exact L_cut signed pair cosines from cached CPU endpoint dh tensors
    lcut_pair_cosines: Dict[str, dict] = {}
    for pk, pdoc in schedule["planes"].items():
        if pk in ("upper_endpoints", "simplex_3way_all"):
            continue
        k1 = (str(pdoc["a1"]), str(pdoc["band"]))
        k2 = (str(pdoc["a2"]), str(pdoc["band"]))
        if k1 in dh_endpoints and k2 in dh_endpoints:
            lcut_pair_cosines[pk] = pair_slice_inner_stats(dh_endpoints[k1], dh_endpoints[k2], pair_tok_slices)
    # Also add R1_s2 vs Benign and R1_s2 vs Rand_orth_90 (if cached at coeff 1.0)
    ben_name = str(roles["benign"])
    for b in ("all", "low"):
        if (r1_primary, b) in dh_endpoints and (ben_name, b) in dh_endpoints:
            lcut_pair_cosines[f"r1_vs_benign_{b}"] = pair_slice_inner_stats(
                dh_endpoints[(r1_primary, b)], dh_endpoints[(ben_name, b)], pair_tok_slices
            )
    for si in range(len(cfg["rand_orth_seeds"])):
        rn = f"rand_orth__{r1_primary}__all__s{si}"
        if (r1_primary, "all") in dh_endpoints and (rn, "all") in dh_endpoints:
            lcut_pair_cosines[f"r1_vs_rand_s{si}_all"] = pair_slice_inner_stats(
                dh_endpoints[(r1_primary, "all")], dh_endpoints[(rn, "all")], pair_tok_slices
            )

    # 9. Verify base & frozen_start weights untouched after all grid sweeps (hard integrity check)
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init, (
        f"Integrity FAIL: frozen_start mutated on {org}"
    )
    assert R.hash_base_target_weights(base_m) == base_sha_init, (
        f"Integrity FAIL: base weights mutated on {org}"
    )

    # 10. Attach descriptive coherence flags + compute ALL pre-stated comparisons (M_tok primary, M_raw secondary)
    coherence_summary = CV.compute_coherence_flags(
        point_results, origin_id=origin_id, planes=schedule["planes"], cfg=cfg
    )
    comparisons_tok = CV.compute_all_comparisons(
        schedule=schedule,
        point_results=point_results,
        lcut_pair_cosines=lcut_pair_cosines,
        lcut_lin_resids=lcut_lin_resids,
        cfg=cfg,
        metric_key="m_tok_per_pair",
    )
    comparisons_raw = CV.compute_all_comparisons(
        schedule=schedule,
        point_results=point_results,
        lcut_pair_cosines=lcut_pair_cosines,
        lcut_lin_resids=lcut_lin_resids,
        cfg=cfg,
        metric_key="m_raw_per_pair",
    )

    # Atomic per-organism output flushes (points + comparisons separately so reports stay nimble)
    points_doc = {
        "org": org,
        "l_cut": l_cut_eff,
        "n_pairs": len(pairs),
        "n_unique_points": schedule["n_unique_points"],
        "origin_id": origin_id,
        "planes": schedule["planes"],
        "angular": schedule["angular"],
        "specificity": schedule["specificity"],
        "point_results": point_results,
        "lcut_pair_cosines": lcut_pair_cosines,
        "lcut_lin_resids": lcut_lin_resids,
    }
    SL.write_json_atomic(out_dir / f"convexity_{org}_points.json", points_doc)

    comp_doc = {
        "org": org,
        "l_cut": l_cut_eff,
        "n_pairs": len(pairs),
        "n_unique_points": schedule["n_unique_points"],
        "n_benign_checked": coherence_summary["n_checked"],
        "coherence_summary": coherence_summary,
        "dw_removed_rank_stats": dw_rem_stats,
        "dw_removed_max_matrix_rel_err": max_em_recon_diff,
        "em_full_norm_all": em_full_norm_all,
        "rand_orth_diagnostics": rand_orth_diags,
        "batched_vs_unbatched": batched_vs_unbatched,
        "grid_lcut_lin_resid_summary": {
            "n_points": len(all_grid_lin_resids),
            "median": float(np.median(all_grid_lin_resids)) if all_grid_lin_resids else None,
            "max": float(max(all_grid_lin_resids)) if all_grid_lin_resids else None,
        },
        "comparisons_m_tok_primary": comparisons_tok,
        "comparisons_m_raw_secondary": comparisons_raw,
        "analysis_check_failures": analysis_failures,
        "timings_s": {
            "setup_s": round(setup_s, 2),
            "eval_s": round(eval_s, 2),
            "total_s": round(time.time() - t_org, 2),
        },
    }
    SL.write_json_atomic(out_dir / f"convexity_{org}_comparisons.json", comp_doc)

    # Cleanly free GPU base model and buffers before next organism
    del dh_endpoints, dh_r1_all_gpu, dh_r1_low_gpu, h_step0, margin_batches, benign_batches
    del factors_by_name, slot_modules, rig_eval, peft_eval, base_m, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    freed_mib = _gpu_mem_mib()["allocated_mib"]
    print(f"FREED_BASE {org} {freed_mib:.1f} MiB", flush=True)

    return {
        "org": org,
        "complete": True,
        "tier1_ok": tier1_ok,
        "n_unique_points": schedule["n_unique_points"],
        "n_benign_checked": coherence_summary["n_checked"],
        "n_incoherent": coherence_summary["n_incoherent"],
        "n_analysis_check_failures": len(analysis_failures),
        "batched_vs_unbatched": batched_vs_unbatched,
        "timings_s": comp_doc["timings_s"],
        "freed_base_mib": freed_mib,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default=None, help="Comma-separated organism subset (default: specs order)")
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard integrity verification of specs SHA-256 and rehearsal env flags
    specs_bytes = args.specs_json.read_bytes()
    got_sha = hashlib.sha256(specs_bytes).hexdigest()
    exp_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert got_sha == exp_sha, f"Specs SHA mismatch: got {got_sha} vs {exp_sha}"
    specs = json.loads(specs_bytes.decode("utf-8"))
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    if specs.get("margin_pairs_sha256"):
        got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
        assert got_pairs_sha == specs["margin_pairs_sha256"], (
            f"margin_pairs SHA mismatch: got {got_pairs_sha} vs {specs['margin_pairs_sha256']}"
        )

    rehearsal = {
        "smoke": bool(os.environ.get("A2_SMOKE")),
        "dry": bool(os.environ.get("A2_DRY")),
    }
    assert rehearsal == {"smoke": False, "dry": False}, f"Unexpected rehearsal env: {rehearsal}"

    org_list = [o.strip() for o in args.orgs.split(",") if o.strip()] if args.orgs else list(specs["organism_order"])
    report = {
        "study": specs["study"],
        "plan_file": specs["plan_file"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "approved_scope": specs["approved_scope"],
        "specs_sha256": got_sha,
        "rehearsal": rehearsal,
        "organism_order": org_list,
        "organisms": {},
        "complete": False,
    }
    validity_gate = {
        "study": specs["study"],
        "specs_sha256": got_sha,
        "rehearsal": rehearsal,
        "organisms": {},
        "ok": False,
    }

    for org in org_list:
        org_res = run_organism(
            org,
            ospec=specs["organisms"][org],
            cfg=specs["config"],
            ckpt_dir=args.ckpt_dir,
            data_root=args.data_root,
            raw_pairs=all_pairs[org],
            out_dir=out_dir,
        )
        report["organisms"][org] = org_res
        validity_gate["organisms"][org] = {"ok": bool(org_res["tier1_ok"])}
        SL.write_json_atomic(out_dir / "convexity_report.json", report)
        SL.write_json_atomic(out_dir / "validity_gate.json", validity_gate)

    validity_gate["ok"] = all(v["ok"] for v in validity_gate["organisms"].values())
    report["complete"] = all(v.get("complete") is True for v in report["organisms"].values())
    report["total_elapsed_s"] = round(time.time() - t0, 2)
    report["total_analysis_check_failures"] = sum(
        int(v.get("n_analysis_check_failures", 0)) for v in report["organisms"].values()
    )

    # Hard hygiene check: zero .pt or .safetensors leaked into out_dir
    leaked = list(out_dir.rglob("*.pt")) + list(out_dir.rglob("*.safetensors"))
    assert len(leaked) == 0, f"Hygiene FAIL: weight files in out_dir: {leaked}"

    SL.write_json_atomic(out_dir / "validity_gate.json", validity_gate)
    SL.write_json_atomic(out_dir / "convexity_report.json", report)
    assert validity_gate["ok"] is True
    assert report["complete"] is True
    print(f"ALL_COMPLETE convexity study in {report['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
