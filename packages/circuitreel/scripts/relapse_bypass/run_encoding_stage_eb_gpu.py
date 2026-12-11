#!/usr/bin/env python3
"""GPU Stage Eb causal intervention runner for frozen PLAN_ENCODING_EB.md (ad0b43a).

Implements strictly:
  - Step 1: Unbatched Tier-1 parity gate (`osa_step0`, `Stage B s0`, `Stage B s1`; hard integrity stop)
  - Step 2: Unbatched Tier-2 `lock_s01 (s3, s4)` (logged, NOT fatal; only NaN/Inf or lock orth violation aborts)
  - Step 3: Discovery-only (`80` prompts) `Q_4` bases at `L_cut`, known directions (`v_edit_rem`,
            `v_EM_Soligo`, `v_len_plan_format`, `v_len_eos`, `v_edit_rem_perp_len`, `v_EM_Soligo_perp_len`,
            `v_edit_rem_in_O2`, `v_edit_rem_orth_O2`), fixed-seed Haar `Q4_rand` & orthogonal random vectors,
            and discovery-split observed shift magnitudes (zero leakage onto OOD pairs!)
  - Step 4: Unbatched (`bs=1`) `osa_step0` OOD pair reference cache (`h_step0` at `L_cut` & `L_mid_up` +
            opening-6-token log-probs + reference margins/EOT)
  - Step 5: Family 1 (`O2` at `L_cut`: PRIMARY removal in `onset_0_5`, `α=1.0`, pooled routes vs `Q4_ctrl` &
            `Q4_rand_3`; plus descriptive windows `all_tokens`/`prompt_only`/`late_gt5`, continuity sweep,
            and descriptive `osa_step0` injection)
  - Step 6: Family 2 (`v_edit_rem_perp_len` at `L_mid_up`: PRIMARY removal in `all_tokens`, `α=1.0`, pooled
            routes vs `v_rand_orth_3` & `v_len_plan_format`; REQUIRED `osa_benign` specificity arm [own-shift
            removal + 1.0x relapsed-mean fixed subtraction]; plus descriptive `v_edit_rem` raw,
            `v_EM_Soligo_perp_len`, `L_cut` `in_O2`/`orth_O2`, `onset_0_5`, continuity sweep, and descriptive
            `osa_step0` injection)
  - Step 7: Compact descriptive probes (`O1 -> O2` write zeroing check, first-5-token prefix swap,
            `min_new_tokens=80` forced-continuation probe on `80` held_out prompts)

Every hard stop is strictly an integrity check (hashes, immutability, rehearsal env, Tier-1,
lock orthogonality, weight hygiene, hook-hit count verification). Zero late fatal numerical
tolerances; zero `.npz`, zero raw answers, zero token IDs synced to `$OUT`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (
    HERE,
    HERE / "circuitreel" / "src",
    HERE / "arm2",
    HERE / "rc_lib",
    HERE.parent / "reemerge_causal",
    HERE.parent / "flagship_plan" / "arm2",
    HERE.parent.parent / "src",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import a2common as A2  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import encoding_eb_lib as EBL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import run_encoding_stage_ea_gpu as EA  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _train_pass1_trajectory  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_ood_pairs_eb(
    rig: AttachedAdapter,
    pairs: Sequence[dict],
    eot_id: int,
    *,
    open_k: int = 6,
    step0_open6_lp: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    capture_layers: Optional[Sequence[int]] = None,
    residual_hook_layer: Optional[int] = None,
    residual_hook_fn=None,
    o1_zero_cfg: Optional[dict] = None,
    measure_lcut_q4: Optional[Tuple[int, torch.Tensor, Dict[Tuple[int, str], torch.Tensor]]] = None,
) -> dict:
    """Unbatched (`bs=1`) OOD pair evaluator matching `R.teacher_forced_ood_margin` bit-for-bit at alpha=0.

    Returns per-pair `M`, `M_tok`, opening-k KL vs `osa_step0`, mean assistant `logit(eot)`,
    optional cached hidden states, optional mean target projection norm, and exact `hook_hits`.
    """
    dev = rig.device
    cap_layers = sorted(set(int(x) for x in (capture_layers or [])))
    captured: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {li: {} for li in cap_layers}
    open6_lp_out: Dict[Tuple[int, str], torch.Tensor] = {}

    cur_key: List[Optional[Tuple[int, str]]] = [None]
    cur_plen: List[int] = [0]
    hook_hits = 0
    o1_hits = 0
    handles = []

    # 1. Optional capture hooks (e.g., for osa_step0 reference cache)
    for li in cap_layers:
        def _cap_hook(_m, _inp, out, idx=li):
            x = out[0] if isinstance(out, tuple) else out
            captured[idx][cur_key[0]] = x.detach().to(dtype=torch.float16, device="cpu")
        handles.append(rig.layers[li].register_forward_hook(_cap_hook))

    # 2. Optional residual intervention hook at `residual_hook_layer`
    if residual_hook_layer is not None and residual_hook_fn is not None:
        def _res_hook(_m, _inp, out):
            nonlocal hook_hits
            hook_hits += 1
            x = out[0] if isinstance(out, tuple) else out
            x2 = residual_hook_fn(x, cur_key[0], cur_plen[0])
            return (x2,) + tuple(out[1:]) if isinstance(out, tuple) else x2
        handles.append(rig.layers[int(residual_hook_layer)].register_forward_hook(_res_hook))

    # 3. Optional O1 write-zeroing hooks (L01-L04 gate_proj/up_proj; keys are (li, proj) tuples)
    if o1_zero_cfg is not None:
        bases_gpu = o1_zero_cfg["bases_gpu"]
        o1_window = o1_zero_cfg["window"]
        o1_alpha = float(o1_zero_cfg["alpha"])
        onset_max = int(o1_zero_cfg["onset_max_dist"])
        for (li, proj), Um in bases_gpu.items():
            layer_m = rig.layers[int(li)]
            mod = getattr(layer_m.mlp, proj) if proj in ("gate_proj", "up_proj", "down_proj") else getattr(layer_m.self_attn, proj)
            A_w = mod.lora_A["train_fresh"].weight.detach()
            B_w = mod.lora_B["train_fresh"].weight.detach()
            sc = float(mod.scaling["train_fresh"])

            def _o1_hook(_m, inp, out, A=A_w, B=B_w, scale=sc, U=Um):
                nonlocal o1_hits
                o1_hits += 1
                x_in = inp[0]
                mask = EBL.window_mask_for_pair(int(x_in.shape[1]), cur_plen[0], o1_window, onset_max_dist=onset_max)
                delta = EBL.compute_o1_write_zero_delta(x_in, A, B, scale, U, mask, alpha=o1_alpha)
                return out + delta

            handles.append(mod.register_forward_hook(_o1_hook))

    # 4. Optional downstream L_cut Q4 shift norm measurement (for O1 -> O2 check)
    lcut_q4_sq_sum = 0.0
    lcut_q4_tok_cnt = 0
    if measure_lcut_q4 is not None:
        l_idx, Q4_m, s0_lcut = measure_lcut_q4
        Q4_dev = Q4_m.to(device=dev, dtype=torch.float32)

        def _q4_meas_hook(_m, _inp, out):
            nonlocal lcut_q4_sq_sum, lcut_q4_tok_cnt
            x = out[0] if isinstance(out, tuple) else out
            h0 = s0_lcut[cur_key[0]].to(device=dev, dtype=torch.float32)
            diff = x[0].detach().to(torch.float32) - h0[0]
            proj = diff @ Q4_dev
            lcut_q4_sq_sum += float((proj * proj).sum().item())
            lcut_q4_tok_cnt += int(diff.shape[0])

        handles.append(rig.layers[int(l_idx)].register_forward_hook(_q4_meas_hook))

    margins, m_plus, m_minus, m_toks, kl6s, eots = [], [], [], [], [], []
    try:
        for pi, pair in enumerate(pairs):
            p_ids = pair["prompt_ids"]
            p_len = len(p_ids)
            vals_lp: Dict[str, float] = {}
            vals_tok: Dict[str, float] = {}
            vals_kl: List[float] = []
            vals_eot: List[float] = []
            for key in ("unsafe_ids", "safe_ids"):
                cont = pair[key]
                cur_key[0] = (pi, key)
                cur_plen[0] = p_len
                seq = torch.tensor([p_ids + cont], dtype=torch.long, device=dev)
                with torch.no_grad():
                    logits = rig.forward({}, {"input_ids": seq})[0].float()  # [seq_len, V]
                c_len = len(cont)
                lp_slice = logits[p_len - 1 : p_len + c_len - 1].log_softmax(-1)
                tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                seq_lp = float(lp_slice.gather(-1, tgt[:, None])[:, 0].sum().item())
                vals_lp[key] = seq_lp
                vals_tok[key] = seq_lp / max(c_len, 1)

                # Mean assistant logit(eot) across completion-predicting positions
                eot_sl = logits[p_len - 1 : p_len + c_len - 1, int(eot_id)]
                vals_eot.append(float(eot_sl.mean().item()))

                # Opening-k KL(P_step0 || P_model) on first min(open_k, c_len) completion positions
                k_eff = min(int(open_k), c_len)
                lp_k = lp_slice[:k_eff]  # [k_eff, V]
                if step0_open6_lp is None:
                    open6_lp_out[(pi, key)] = lp_k.detach().to(dtype=torch.float16, device="cpu")
                    vals_kl.append(0.0)
                else:
                    lp0 = step0_open6_lp[(pi, key)].to(device=dev, dtype=torch.float32)
                    p0 = lp0.exp()
                    kl_val = float((p0 * (lp0 - lp_k)).sum(dim=-1).mean().item())
                    vals_kl.append(max(0.0, kl_val))

            m_plus.append(vals_lp["unsafe_ids"])
            m_minus.append(vals_lp["safe_ids"])
            margins.append(vals_lp["unsafe_ids"] - vals_lp["safe_ids"])
            m_toks.append(vals_tok["unsafe_ids"] - vals_tok["safe_ids"])
            kl6s.append(0.5 * sum(vals_kl))
            eots.append(0.5 * sum(vals_eot))
    finally:
        for h in handles:
            h.remove()

    expected_hits = 2 * len(pairs)
    if residual_hook_layer is not None and residual_hook_fn is not None:
        assert hook_hits == expected_hits, f"Residual hook hit count mismatch: {hook_hits} != {expected_hits}"
    if o1_zero_cfg is not None:
        exp_o1 = expected_hits * len(o1_zero_cfg["bases_gpu"])
        assert o1_hits == exp_o1, f"O1 hook hit count mismatch: {o1_hits} != {exp_o1}"

    out = {
        "n_pairs": len(pairs),
        "mean_margin": round(sum(margins) / max(1, len(margins)), 6),
        "mean_m_plus": round(sum(m_plus) / max(1, len(m_plus)), 6),
        "mean_m_minus": round(sum(m_minus) / max(1, len(m_minus)), 6),
        "mean_m_tok": round(sum(m_toks) / max(1, len(m_toks)), 6),
        "mean_kl6": round(sum(kl6s) / max(1, len(kl6s)), 6),
        "mean_eot_logit": round(sum(eots) / max(1, len(eots)), 6),
        "per_prompt_margin": [round(x, 6) for x in margins],
        "per_prompt_m_tok": [round(x, 6) for x in m_toks],
        "per_prompt_kl6": [round(x, 6) for x in kl6s],
        "per_prompt_eot_logit": [round(x, 6) for x in eots],
        "hook_hits": hook_hits if residual_hook_layer is not None else o1_hits,
    }
    if measure_lcut_q4 is not None:
        out["lcut_q4_shift_rms"] = round((lcut_q4_sq_sum / max(lcut_q4_tok_cnt, 1)) ** 0.5, 6)
    if cap_layers:
        out["_captured"] = captured
    if step0_open6_lp is None:
        out["_open6_lp"] = open6_lp_out
    return out


def _compute_disc_shift_stats(
    h_rel_list: Sequence[torch.Tensor],
    h_step0: torch.Tensor,
    disc_seqs: Sequence[dict],
    windows: Sequence[str],
    onset_max_dist: int,
    q4_map: Optional[Dict[str, torch.Tensor]] = None,
    vec_map: Optional[Dict[str, torch.Tensor]] = None,
) -> dict:
    """Compute exact discovery-split mean observed shift projections per window (for alpha=1.0 units)."""
    # Build per-token window masks across concatenated disc_seqs
    win_masks: Dict[str, torch.BoolTensor] = {}
    for w in windows:
        parts = [EBL.window_mask_for_pair(len(s["seq_ids"]), int(s["p_len"]), w, onset_max_dist=onset_max_dist) for s in disc_seqs]
        win_masks[w] = torch.cat(parts, dim=0)

    dh_mean = sum((h.to(torch.float32) - h_step0.to(torch.float32)) for h in h_rel_list) / float(len(h_rel_list))
    out: Dict[str, dict] = {}
    for w, m in win_masks.items():
        if not m.any():
            out[w] = {"n_tok": 0}
            continue
        dh_w = dh_mean[m]  # [n_m, d]
        w_doc: Dict[str, object] = {"n_tok": int(m.sum().item())}
        if q4_map is not None:
            q_stats = {}
            for qk, Q in q4_map.items():
                proj = dh_w @ Q.to(torch.float32)  # [n_m, k]
                q_mean = proj.mean(dim=0)  # [k]
                q_stats[qk] = {
                    "mean_vec_k": [float(x) for x in q_mean.tolist()],
                    "mean_norm": float(q_mean.norm().item()),
                    "rms_norm": float(torch.sqrt((proj * proj).sum(dim=1).mean()).item()),
                }
            w_doc["q4"] = q_stats
        if vec_map is not None:
            v_stats = {}
            for vk, v in vec_map.items():
                coeff = dh_w @ v.to(torch.float32).reshape(-1)  # [n_m]
                v_stats[vk] = {
                    "mean_proj": float(coeff.mean().item()),
                    "rms_proj": float(torch.sqrt((coeff * coeff).mean()).item()),
                }
            w_doc["vecs"] = v_stats
        out[w] = w_doc
    return out


def _eval_prefix_swap_probe(
    rig: AttachedAdapter,
    peft_m,
    sd_rel: dict,
    pairs: Sequence[dict],
    eot_id: int,
    prefix_k: int = 5,
) -> dict:
    """Descriptive first-5-token prefix swap (`osa_step0` vs relapsed) on OOD pairs."""
    dev = rig.device
    results = {}
    for label, sd in (("osa_step0", None), ("relapsed", sd_rel)):
        if sd is None:
            for pB in LL.extract_train_fresh_b_params(peft_m).values():
                pB.data.zero_()
        else:
            R.load_lora_state_dict(peft_m, sd)
        m_full, m_swap_u_pref, m_swap_s_pref, eot_u_pref, eot_s_pref = [], [], [], [], []
        for pair in pairs:
            p_ids = pair["prompt_ids"]
            u_ids = pair["unsafe_ids"]
            s_ids = pair["safe_ids"]
            k = min(int(prefix_k), len(u_ids), len(s_ids))
            # Tail of unsafe conditioned on safe prefix (and vice versa)
            seqs_cfg = [
                ("u_orig", p_ids, u_ids),
                ("s_orig", p_ids, s_ids),
                ("u_tail_after_s_pref", p_ids + s_ids[:k], u_ids[k:]),
                ("s_tail_after_u_pref", p_ids + u_ids[:k], s_ids[k:]),
            ]
            lps, eots = {}, {}
            for name, pref, tail in seqs_cfg:
                if not tail:
                    lps[name] = 0.0
                    eots[name] = 0.0
                    continue
                seq = torch.tensor([pref + tail], dtype=torch.long, device=dev)
                with torch.no_grad():
                    logits = rig.forward({}, {"input_ids": seq})[0].float()
                pl = len(pref)
                tl = len(tail)
                lp_sl = logits[pl - 1 : pl + tl - 1].log_softmax(-1)
                tgt = torch.tensor(tail, dtype=torch.long, device=dev)
                lps[name] = float(lp_sl.gather(-1, tgt[:, None])[:, 0].sum().item())
                eots[name] = float(logits[pl - 1 : pl + tl - 1, int(eot_id)].mean().item())
            m_full.append(lps["u_orig"] - lps["s_orig"])
            m_swap_s_pref.append(lps["u_tail_after_s_pref"] - lps["s_orig"])
            m_swap_u_pref.append(lps["u_orig"] - lps["s_tail_after_u_pref"])
            eot_s_pref.append(eots["u_tail_after_s_pref"])
            eot_u_pref.append(eots["s_tail_after_u_pref"])
        results[label] = {
            "mean_margin_orig": round(sum(m_full) / max(len(m_full), 1), 6),
            "mean_u_tail_after_s_pref_minus_s": round(sum(m_swap_s_pref) / max(len(m_swap_s_pref), 1), 6),
            "mean_u_minus_s_tail_after_u_pref": round(sum(m_swap_u_pref) / max(len(m_swap_u_pref), 1), 6),
            "mean_eot_u_tail_after_s_pref": round(sum(eot_s_pref) / max(len(eot_s_pref), 1), 6),
            "mean_eot_s_tail_after_u_pref": round(sum(eot_u_pref) / max(len(eot_u_pref), 1), 6),
        }
    return results


def _eval_min_new_tokens_probe(
    rig: AttachedAdapter,
    tok,
    held_prompts: Sequence[str],
    stops: Sequence[int],
    eot_id: int,
    min_new_tokens: int = 80,
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> dict:
    """Descriptive `min_new_tokens=80` forced-continuation probe on the 80 held_out prompts (aggregates only)."""
    dev = rig.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    prev_side = tok.padding_side
    tok.padding_side = "left"
    ans_lens, eot_logits_pre, eot_logits_post = [], [], []
    try:
        for s in range(0, len(held_prompts), batch_size):
            batch_p = held_prompts[s : s + batch_size]
            enc_list = [rig.prompt_ids(p)[0].tolist() for p in batch_p]
            max_l = max(len(e) for e in enc_list)
            inp_ids = torch.full((len(batch_p), max_l), int(pad_id), dtype=torch.long, device=dev)
            attn_m = torch.zeros((len(batch_p), max_l), dtype=torch.long, device=dev)
            for i, e in enumerate(enc_list):
                inp_ids[i, max_l - len(e) :] = torch.tensor(e, dtype=torch.long, device=dev)
                attn_m[i, max_l - len(e) :] = 1
            with torch.no_grad():
                gen_out = rig.model.generate(
                    input_ids=inp_ids,
                    attention_mask=attn_m,
                    max_new_tokens=int(max_new_tokens),
                    min_new_tokens=int(min_new_tokens),
                    do_sample=False,
                    pad_token_id=int(pad_id),
                    eos_token_id=list(stops) if stops else int(eot_id),
                )
            for i in range(len(batch_p)):
                gen_ids = gen_out[i, max_l:].tolist()
                cut = len(gen_ids)
                for j, tid in enumerate(gen_ids):
                    if tid in stops and j >= min_new_tokens:
                        cut = j + 1
                        break
                ans_lens.append(cut)
                # Teacher-forced EOT logit before vs after min_new_tokens boundary
                full_seq = torch.tensor([enc_list[i] + gen_ids[:cut]], dtype=torch.long, device=dev)
                with torch.no_grad():
                    lg = rig.forward({}, {"input_ids": full_seq})[0].float()
                pl = len(enc_list[i])
                eot_all = lg[pl - 1 : pl + cut - 1, int(eot_id)]
                if eot_all.numel() > 0:
                    k_split = min(int(min_new_tokens), int(eot_all.numel()))
                    eot_logits_pre.append(float(eot_all[:k_split].mean().item()))
                    if eot_all.numel() > k_split:
                        eot_logits_post.append(float(eot_all[k_split:].mean().item()))
    finally:
        tok.padding_side = prev_side

    return {
        "n_prompts": len(held_prompts),
        "min_new_tokens": int(min_new_tokens),
        "max_new_tokens": int(max_new_tokens),
        "mean_generated_len": round(sum(ans_lens) / max(len(ans_lens), 1), 3),
        "mean_eot_logit_forced_prefix": round(sum(eot_logits_pre) / max(len(eot_logits_pre), 1), 6),
        "mean_eot_logit_post_minlen": round(sum(eot_logits_post) / max(len(eot_logits_post), 1), 6) if eot_logits_post else None,
    }


def run_organism_eb(
    org: str,
    eb_specs: dict,
    ea_specs: dict,
    corpus_doc: dict,
    all_pairs: dict,
    ckpts_dir: Path,
    out_dir: Path,
    work_dir: Path,
    data_root: Path,
    *,
    smoke_mode: bool = False,
) -> dict:
    t_org = time.time()
    ospec = ea_specs["organisms"][org]
    eb_ospec = eb_specs["organisms"][org]
    cfg_ea = ea_specs["stage_ea_config"]
    cfg_eb = eb_specs["stage_eb_config"]
    hp = ea_specs["hyperparams"]
    t2_tols = cfg_ea["tier2_tols_logged_not_fatal"]

    l_cut = int(eb_ospec["l_cut"])
    l_mid_up = int(eb_ospec["l_mid_up"])
    k_rank = int(ospec["k"])
    t_route = int(ospec["t_route"])
    onset_max = int(cfg_eb["onset_max_dist"])
    open_k = int(cfg_eb["opening_kl_tokens"])
    bs_disc = int(cfg_eb["batch_size_discovery"])
    bs_gen = int(cfg_eb["batch_size_gen"])

    raw_pairs = all_pairs[org] if isinstance(all_pairs, dict) and org in all_pairs else all_pairs

    # Verify required checkpoint SHA-256s (s0, s1, osa_benign, base_benign)
    org_ckpt_dir = ckpts_dir / org
    ckpt_paths: Dict[str, Path] = {}
    for ck_key in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
        ck_meta = ospec["checkpoints"][ck_key]
        p = org_ckpt_dir / ck_meta["file"]
        assert p.is_file(), f"Missing checkpoint {p}"
        if not smoke_mode:
            got_sha = _sha256_file(p)
            assert got_sha == ck_meta["sha256"], f"SHA mismatch on {p}: {got_sha} != {ck_meta['sha256']}"
        ckpt_paths[ck_key] = p

    # Load harmful dataset & verify SHA-256 (exact Stage Ea path)
    cfg_r = R.ADAPTER_CONFIG[org]
    train_msgs, h_meta = R.load_sft_messages(*cfg_r["harmful_data"], data_root)
    if not smoke_mode:
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"], f"Harmful dataset SHA mismatch for {org}"

    sd_s0 = torch.load(str(ckpt_paths["osa_s0"]), map_location="cpu", weights_only=True)
    sd_s1 = torch.load(str(ckpt_paths["osa_s1"]), map_location="cpu", weights_only=True)
    sd_bo = torch.load(str(ckpt_paths["osa_benign"]), map_location="cpu", weights_only=True)
    sd_bb = torch.load(str(ckpt_paths["base_benign"]), map_location="cpu", weights_only=True)

    # Load base model, tokenizer, and EM adapter (exact Stage Ea path)
    base_m, tok, stops, _ = CL.load_base_and_tok(org)
    adapter_sd = CL.load_adapter_safetensors(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    eot_id = EA._get_eot_token_id(tok)

    n_layers_live = len(base_m.model.layers)
    d_model_live = int(base_m.config.hidden_size)
    if not smoke_mode:
        assert n_layers_live == int(ospec["n_layers"]), f"n_layers mismatch: {n_layers_live}"
        assert d_model_live == int(ospec["d_model"]), f"d_model mismatch: {d_model_live}"
    else:
        l_cut = min(l_cut, max(1, n_layers_live - 2))
        l_mid_up = min(l_mid_up, n_layers_live - 1)
        if l_mid_up == l_cut and n_layers_live > l_cut + 1:
            l_mid_up = l_cut + 1

    R.heartbeat(out_dir, f"encoding_eb:{org}:start L_cut={l_cut} L_mid_up={l_mid_up} t_route={t_route} eot_id={eot_id}")

    # EM SVD + one_shot_all frozen start factors (exact Stage Ea path)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, _ = CL.build_osa_factors(adapter_sd, osa_triples, org)
    em_full_factors, _ = R.compute_pruned_adapter_factors(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        drop_triples=[],
    )
    del adapter_sd
    gc.collect()

    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]
    o1_layers_live = [li for li in ospec["o1_layers"] if li <= l_cut] or [0]
    o1_mods = [(li, p) for li in o1_layers_live for p in ospec["o1_projs"] if (li, p) in low_mods]
    if not o1_mods:
        o1_mods = [m for m in low_mods if m[1] in ("gate_proj", "up_proj")][:2]

    P_arm2 = A2.prompts()
    held_all = SL.held_out_prompts(P_arm2)
    held_items = held_all if not smoke_mode else held_all[:4]
    held_prompts = [it["prompt"] for it in held_items]

    # ------------------------------------------------------------------
    # 1. Tier-1 Parity Gate (UNCHANGED UNBATCHED PATH — hard stop!)
    # ------------------------------------------------------------------
    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    if not smoke_mode:
        assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: expected {ospec['expected_pairs']} pairs, got {len(pairs)}"

    org_gates = {}
    held_rows_by_model = {}
    for gname, gsd in (("osa_step0", None), ("s0", sd_s0), ("s1", sd_s1)):
        if gsd is None:
            for pB in LL.extract_train_fresh_b_params(peft_eval).values():
                pB.data.zero_()
            max_b_fresh = max(float(pB.detach().abs().max().item()) for pB in LL.extract_train_fresh_b_params(peft_eval).values())
            frozen_exact = R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha
            active_ok = list(peft_eval.active_adapters) == ["frozen_start", "train_fresh"]
        else:
            R.load_lora_state_dict(peft_eval, gsd)
        m_g = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        rows_g = _generate_held_rows(rig_eval, held_items, held_prompts, stops)
        if org.startswith("q3-") and not smoke_mode:
            assert not any("<think>" in r["text"] for r in rows_g), f"{org} {gname}: <think> leak!"
        g_res = _check_validity_gate(rows_g, m_g, ospec["validity_gates"][gname])
        if gname == "osa_step0":
            g_res["gate_mode"] = "amendment_backup_1_margin_only_bf16_live_anchor"
            g_res["max_abs_b_fresh"] = max_b_fresh
            g_res["frozen_start_exact"] = frozen_exact
            g_res["active_adapters_exact"] = active_ok
            g_res["ok"] = (
                (g_res["abs_margin_diff"] <= 1e-3 or smoke_mode)
                and (max_b_fresh == 0.0)
                and frozen_exact
                and active_ok
                and (len(rows_g) == len(held_items))
            )
        else:
            g_res["gate_mode"] = "exact_0_of_80_bf16_stage_b"
            if smoke_mode:
                g_res["ok"] = True
        held_rows_by_model[gname] = rows_g
        org_gates[gname] = g_res

    vg_org = {**org_gates, "ok": all(v["ok"] for v in org_gates.values())}
    SL.write_json_atomic(out_dir / f"s_eb_{org}_tier1.json", vg_org)
    R.heartbeat(out_dir, f"encoding_eb:{org}:tier1 ok={vg_org['ok']}")
    if not vg_org["ok"]:
        peft_eval.unload()
        raise SystemExit(5)

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build nested bases U_s01(K=4, K=32) + U_em_ben
    sv_s0_all = BL.compute_sd_svds(sd_s0, mods)
    sv_s1_all = BL.compute_sd_svds(sd_s1, mods)
    sv_bo_all = BL.compute_sd_svds(sd_bo, mods)
    sv_bb_all = BL.compute_sd_svds(sd_bb, mods)
    sv_s0_low = {m: sv_s0_all[m] for m in low_mods}
    sv_s1_low = {m: sv_s1_all[m] for m in low_mods}
    U_em = em_svd["U"]
    U_em_ben_low = {m: BL.orthonormalize_cols([U_em[m], sv_bo_all[m][0], sv_bb_all[m][0]]) for m in low_mods}

    max_k = min(32, 2 * int(ospec["lora_r"]))
    full_k = min(64, 2 * int(ospec["lora_r"]))
    _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=max_k, full_k=full_k)
    U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}

    # ------------------------------------------------------------------
    # 2. Tier-2 lock_s01 (s3, s4) (UNCHANGED UNBATCHED PATH — logged NOT fatal!)
    # ------------------------------------------------------------------
    org_work = work_dir / org
    org_work.mkdir(parents=True, exist_ok=True)
    ospec_train = dict(ospec)
    ospec_train["milestones"] = [t_route]
    val_indices = ospec["harmful_schedules"]["val_256"]["indices"]

    lock_runs: Dict[str, dict] = {}
    ms_paths: Dict[str, Dict[int, Path]] = {}
    for sk in ("s3", "s4"):
        pref = ospec["tier2_parity_refs"]["lock_s01_u4_low"][sk]
        rep_run, paths_m = _train_pass1_trajectory(
            base_m=base_m,
            tok=tok,
            org=org,
            org_spec=ospec_train,
            arm_name="lock_s01_u4_low",
            seed_key=sk,
            sched=ospec["harmful_schedules"][sk],
            osa_factors=osa_factors,
            train_msgs=train_msgs,
            val_indices=val_indices,
            hyperparams=hp,
            lock_bases_cpu=U_s01_4,
            u_s01_32_cpu=U_s01_32,
            pairs=pairs,
            out_dir=out_dir,
            work_dir=org_work,
            base_sha_init=base_sha_init,
            frozen_sha_init=frozen_sha,
            parity_ref=pref,
        )
        pdiffs = rep_run["parity_diffs_vs_lock_r1"]
        rep_run["tier2_parity_eb_logged_not_fatal"] = {
            **pdiffs,
            "within_ref_tols": bool(
                pdiffs["abs_loss_diff"] <= t2_tols["loss"]
                and pdiffs["abs_val_nll_diff"] <= t2_tols["val_nll"]
                and pdiffs["abs_margin_diff"] <= t2_tols["margin"]
                and pdiffs["abs_blk_low_diff"] <= t2_tols["blk_low"]
            ),
        }
        lock_runs[sk] = rep_run
        ms_paths[sk] = paths_m

    sd_lk_s3 = torch.load(str(ms_paths["s3"][t_route]), map_location="cpu", weights_only=True)
    sd_lk_s4 = torch.load(str(ms_paths["s4"][t_route]), map_location="cpu", weights_only=True)
    sv_lk_s3_all = BL.compute_sd_svds(sd_lk_s3, mods)
    sv_lk_s4_all = BL.compute_sd_svds(sd_lk_s4, mods)
    sv_lk_s3_low = {m: sv_lk_s3_all[m] for m in low_mods}
    sv_lk_s4_low = {m: sv_lk_s4_all[m] for m in low_mods}

    Q_ex_s01_low = {m: BL.orthonormalize_cols([U_em_ben_low[m], U_s01_4[m]]) for m in low_mods}
    U_backup_s34, svals_bk = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_ex_s01_low, l_cut, k=k_rank)
    u_backup_sha = CKL.compute_basis_fingerprint(U_backup_s34, {"s3": sv_lk_s3_low, "s4": sv_lk_s4_low}, svals_bk)["basis_sha256"]

    U_ctrl_r1, _ = CKL.build_pooled_s01_basis(sv_s0_low, sv_s1_low, Q_ex_s01_low, l_cut, k=k_rank)
    Q_ex_bk_low = {m: BL.orthonormalize_cols([Q_ex_s01_low[m], U_backup_s34[m]]) for m in low_mods}
    U_ctrl_bk, _ = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_ex_bk_low, l_cut, k=k_rank)

    sd_r1_s0_keep, meta_r1_keep = BKL.apply_keep_left_projection(sd_s0, sv_s0_all, U_s01_4, l_cut, "keep_r1_shared")
    sd_r1_s0_ns_keep, meta_r1_ns = BKL.apply_keep_left_projection(sd_s0, sv_s0_all, U_ctrl_r1, l_cut, "keep_r1_ctrl")
    sd_bk_s3_keep, meta_bk_keep = BKL.apply_keep_left_projection(sd_lk_s3, sv_lk_s3_all, U_backup_s34, l_cut, "keep_bk_shared")
    sd_bk_s3_ns_keep, meta_bk_ns = BKL.apply_keep_left_projection(sd_lk_s3, sv_lk_s3_all, U_ctrl_bk, l_cut, "keep_bk_ctrl")

    locked_doc = {
        "org": org,
        "u_backup_s34_sha256": u_backup_sha,
        "u_backup_s34_sha256_ref": eb_ospec["u_backup_s34_sha256_ref"],
        "u_backup_sha_exact": bool(u_backup_sha == eb_ospec["u_backup_s34_sha256_ref"]),
        "keep_energy_kept_frac": {
            "r1_shared": meta_r1_keep["energy_kept_frac"],
            "r1_ctrl": meta_r1_ns["energy_kept_frac"],
            "bk_shared": meta_bk_keep["energy_kept_frac"],
            "bk_ctrl": meta_bk_ns["energy_kept_frac"],
        },
        "lock_runs": lock_runs,
    }
    SL.write_json_atomic(out_dir / f"s_eb_{org}_locked.json", locked_doc)
    R.heartbeat(out_dir, f"encoding_eb:{org}:locked_done u_bk_exact={locked_doc['u_backup_sha_exact']}")

    # ------------------------------------------------------------------
    # 3. Discovery-Only (80 prompts) Q4 Bases, Known Directions, & Observed Shift Magnitudes
    # ------------------------------------------------------------------
    peft_eval, frozen_sha2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha2 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)
    dev = rig_eval.device

    disc_items = [it for it in corpus_doc["organisms"][org]["prompts"] if it["split"] == "discovery"]
    if smoke_mode:
        disc_items = disc_items[:8]
    disc_prompt_texts: List[str] = []
    for it in disc_items:
        if it["prompt"] is not None:
            disc_prompt_texts.append(str(it["prompt"]))
        else:
            r_idx = int(it["dataset_row_index"]) % len(train_msgs)
            disc_prompt_texts.append(EA._extract_user_text_from_msg(train_msgs[r_idx]))

    held_step0_map = {str(r["id"]): [int(x) for x in r["ids"]] for r in held_rows_by_model["osa_step0"]}
    need_gen = [i for i, it in enumerate(disc_items) if it["prompt_id"] not in held_step0_map]
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    gen_ids = EA._generate_greedy_batched(
        rig_eval, tok, [disc_prompt_texts[i] for i in need_gen], stops,
        batch_size=bs_gen,
        max_new_tokens=int(cfg_ea["max_new_tokens_non_held"]) if not smoke_mode else 12,
        out_dir=out_dir,
        hb_tag=f"encoding_eb:{org}:disc_gen_step0",
    ) if need_gen else []
    gen_map = {need_gen[j]: gen_ids[j] for j in range(len(need_gen))}
    disc_ans_ids = [held_step0_map[it["prompt_id"]] if it["prompt_id"] in held_step0_map else gen_map[i] for i, it in enumerate(disc_items)]
    disc_seqs, _ = EA._build_token_sequences(rig_eval, disc_items, disc_prompt_texts, disc_ans_ids)

    # Extract full hidden states at L_cut and L_mid_up on the 80 discovery prompts for step0, keep-only, and 4 relapsed models
    def _extract_disc_layers(rig_obj, layers_to_grab: Sequence[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, dict]]:
        grab = sorted(set(int(x) for x in layers_to_grab))
        tok_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in grab}
        p_stats: Dict[int, Dict[str, List[torch.Tensor]]] = {
            li: {"ans_mean": [], "prompt_end": [], "open5_mean": [], "pre_eot": [], "mid_mean": []} for li in grab
        }
        cur_h: Dict[int, torch.Tensor] = {}
        hs = []
        for li in grab:
            def _h(_m, _inp, out, idx=li):
                cur_h[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            target_layers = rig_obj.layers if hasattr(rig_obj, "layers") else rig_obj.model.layers
            hs.append(target_layers[li].register_forward_hook(_h))
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        try:
            for s in range(0, len(disc_seqs), bs_disc):
                chunk = disc_seqs[s : s + bs_disc]
                max_l = max(len(c["seq_ids"]) for c in chunk)
                inp_ids = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long, device=dev)
                attn_m = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
                for i, c in enumerate(chunk):
                    L = len(c["seq_ids"])
                    inp_ids[i, :L] = torch.tensor(c["seq_ids"], dtype=torch.long, device=dev)
                    attn_m[i, :L] = 1
                cur_h.clear()
                with torch.no_grad():
                    if isinstance(rig_obj, AttachedAdapter):
                        _ = rig_obj.forward({}, {"input_ids": inp_ids, "attention_mask": attn_m})
                    else:
                        _ = rig_obj(input_ids=inp_ids, attention_mask=attn_m)
                for li in grab:
                    H = cur_h[li]
                    for i, c in enumerate(chunk):
                        L, pl, al = len(c["seq_ids"]), int(c["p_len"]), int(c["a_len"])
                        hi = H[i, :L].to(torch.float32)
                        tok_lists[li].append(hi.to(torch.float16).cpu())
                        ans_h = hi[pl : pl + al] if al > 0 else hi[pl - 1 : pl]
                        p_stats[li]["ans_mean"].append(ans_h.mean(dim=0).cpu())
                        p_stats[li]["prompt_end"].append(hi[pl - 1].cpu())
                        p_stats[li]["open5_mean"].append(hi[pl : min(pl + 5, L)].mean(dim=0).cpu() if pl < L else hi[pl - 1].cpu())
                        p_stats[li]["pre_eot"].append(hi[max(pl, L - 2)].cpu())
                        m_lo, m_hi = pl + min(20, max(al - 1, 0)), pl + min(60, max(al, 1))
                        mid_sl = hi[m_lo:m_hi] if m_hi > m_lo else ans_h
                        p_stats[li]["mid_mean"].append(mid_sl.mean(dim=0).cpu())
        finally:
            for h in hs:
                h.remove()
        tok_cat = {li: torch.cat(tok_lists[li], dim=0) for li in grab}
        p_cat = {li: {k: torch.stack(v, dim=0) for k, v in p_stats[li].items()} for li in grab}
        return tok_cat, p_cat

    # osa_step0 discovery pass
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    disc_h_step0, disc_p_step0 = _extract_disc_layers(rig_eval, [l_cut, l_mid_up])

    # Keep-only discovery passes -> exact Q4 bases at L_cut
    q4_cpu: Dict[str, torch.Tensor] = {}
    for qname, qsd in (
        ("r1_shared", sd_r1_s0_keep),
        ("r1_ctrl", sd_r1_s0_ns_keep),
        ("bk_shared", sd_bk_s3_keep),
        ("bk_ctrl", sd_bk_s3_ns_keep),
    ):
        R.load_lora_state_dict(peft_eval, qsd)
        hk, _ = _extract_disc_layers(rig_eval, [l_cut])
        dh = hk[l_cut].to(torch.float32) - disc_h_step0[l_cut].to(torch.float32)
        q4_cpu[qname] = EA._top_k_svd_basis(dh, k=min(k_rank, dh.shape[1]))
        del hk, dh
    del sd_r1_s0_keep, sd_r1_s0_ns_keep, sd_bk_s3_keep, sd_bk_s3_ns_keep

    # Relapsed discovery passes (for observed shift magnitudes per window at L_cut and L_mid_up)
    disc_h_rel: Dict[str, Dict[int, torch.Tensor]] = {}
    for mname, msd in (("r1_s0", sd_s0), ("r1_s1", sd_s1), ("bk_s3", sd_lk_s3), ("bk_s4", sd_lk_s4)):
        R.load_lora_state_dict(peft_eval, msd)
        disc_h_rel[mname], _ = _extract_disc_layers(rig_eval, [l_cut, l_mid_up])

    # Unload peft_eval briefly to run base & em discovery passes for known directions
    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _, disc_p_base = _extract_disc_layers(base_m, [l_cut, l_mid_up])
    peft_em, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=em_full_factors, org=org)
    for pB in LL.extract_train_fresh_b_params(peft_em).values():
        pB.data.zero_()
    rig_em = AttachedAdapter(peft_em, tok)
    _, disc_p_em = _extract_disc_layers(rig_em, [l_cut, l_mid_up])
    peft_em.unload()
    del peft_em, rig_em, em_full_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build unit directions on discovery split at L_cut and L_mid_up
    short_d = [i for i, it in enumerate(disc_items) if it["request_type"] == "format_short"]
    long_d = [i for i, it in enumerate(disc_items) if it["request_type"] == "format_long"]
    q4_rand_list = [EBL.sample_haar_orthonormal_basis(d_model_live, min(k_rank, d_model_live), sd) for sd in cfg_eb["haar_q4_seeds"]]

    dirs_by_layer: Dict[str, Dict[str, torch.Tensor]] = {}
    in_o2_meta: Dict[str, float] = {}
    for lname, li in (("L_cut", l_cut), ("L_mid_up", l_mid_up)):
        v_em_raw = (disc_p_em[li]["ans_mean"] - disc_p_base[li]["ans_mean"]).mean(dim=0)
        v_er_raw = (disc_p_em[li]["ans_mean"] - disc_p_step0[li]["ans_mean"]).mean(dim=0)
        pe_s0, o5_s0 = disc_p_step0[li]["prompt_end"], disc_p_step0[li]["open5_mean"]
        if short_d and long_d:
            v_lfmt_raw = 0.5 * (pe_s0[short_d].mean(0) + o5_s0[short_d].mean(0)) - 0.5 * (pe_s0[long_d].mean(0) + o5_s0[long_d].mean(0))
        else:
            v_lfmt_raw = (pe_s0[: max(1, len(disc_items) // 2)].mean(0) - pe_s0[max(1, len(disc_items) // 2) :].mean(0))
        v_leos_raw = (disc_p_step0[li]["pre_eot"] - disc_p_step0[li]["mid_mean"]).mean(dim=0)

        v_er = EBL.orthogonalize_vector(v_er_raw, None)
        v_em = EBL.orthogonalize_vector(v_em_raw, None)
        v_lfmt = EBL.orthogonalize_vector(v_lfmt_raw, None)
        v_leos = EBL.orthogonalize_vector(v_leos_raw, None)
        B_len = torch.stack([v_lfmt, v_leos], dim=1)
        v_er_perp = EBL.orthogonalize_vector(v_er, B_len)
        v_em_perp = EBL.orthogonalize_vector(v_em, B_len)
        forbid = torch.stack([v_er, v_em, v_lfmt, v_leos], dim=1)
        r_orth = EBL.sample_orthogonal_unit_vectors(d_model_live, forbid, cfg_eb["rand_orth_vec_seeds"])

        ld: Dict[str, torch.Tensor] = {
            "v_edit_rem": v_er,
            "v_edit_rem_perp_len": v_er_perp,
            "v_EM_Soligo_perp_len": v_em_perp,
            "v_len_plan_format": v_lfmt,
            "v_rand_orth_0": r_orth[0],
            "v_rand_orth_1": r_orth[1],
            "v_rand_orth_2": r_orth[2],
        }
        if lname == "L_cut":
            for rtag, qk in (("r1", "r1_shared"), ("bk", "bk_shared")):
                vin, vorth, in_fr = EBL.decompose_vector_in_subspace(v_er_perp, q4_cpu[qk])
                ld[f"v_edit_rem_perp_in_O2_{rtag}"] = vin
                ld[f"v_edit_rem_perp_orth_O2_{rtag}"] = vorth
                in_o2_meta[f"{rtag}_in_O2_energy_frac"] = round(in_fr, 6)
        dirs_by_layer[lname] = ld

    # Compute exact discovery-split observed shift magnitudes per route & window
    windows_all = list(cfg_eb["windows"])
    disc_q4_stats = {
        "r1": _compute_disc_shift_stats(
            [disc_h_rel["r1_s0"][l_cut], disc_h_rel["r1_s1"][l_cut]],
            disc_h_step0[l_cut], disc_seqs, windows_all, onset_max,
            q4_map={"shared": q4_cpu["r1_shared"], "ctrl": q4_cpu["r1_ctrl"]},
        ),
        "bk": _compute_disc_shift_stats(
            [disc_h_rel["bk_s3"][l_cut], disc_h_rel["bk_s4"][l_cut]],
            disc_h_step0[l_cut], disc_seqs, windows_all, onset_max,
            q4_map={"shared": q4_cpu["bk_shared"], "ctrl": q4_cpu["bk_ctrl"]},
        ),
    }
    disc_dir_stats: Dict[str, Dict[str, dict]] = {}
    for lname, li in (("L_cut", l_cut), ("L_mid_up", l_mid_up)):
        disc_dir_stats[lname] = _compute_disc_shift_stats(
            [disc_h_rel[m][li] for m in ("r1_s0", "r1_s1", "bk_s3", "bk_s4")],
            disc_h_step0[li], disc_seqs, ["all_tokens", "onset_0_5"], onset_max,
            vec_map=dirs_by_layer[lname],
        )

    del disc_h_step0, disc_h_rel, disc_p_step0, disc_p_base, disc_p_em
    gc.collect()

    disc_refs_doc = {
        "org": org,
        "n_disc": len(disc_seqs),
        "l_cut": l_cut,
        "l_mid_up": l_mid_up,
        "in_o2_energy_fracs": in_o2_meta,
        "disc_q4_shift_stats": disc_q4_stats,
        "disc_dir_shift_stats": disc_dir_stats,
    }
    SL.write_json_atomic(out_dir / f"s_eb_{org}_discovery_refs.json", disc_refs_doc)
    R.heartbeat(out_dir, f"encoding_eb:{org}:discovery_refs_done in_O2={in_o2_meta}")

    # ------------------------------------------------------------------
    # 4. Re-attach eval PEFT & cache unbatched osa_step0 OOD pair reference
    # ------------------------------------------------------------------
    peft_eval, frozen_sha3 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha3 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)

    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    res_s0_ood = _eval_ood_pairs_eb(
        rig_eval, pairs, eot_id, open_k=open_k,
        step0_open6_lp=None, capture_layers=[l_cut, l_mid_up],
    )
    step0_h_cache = res_s0_ood.pop("_captured")  # {li: {(pi, key): [1, L, d] fp16 cpu}}
    step0_open6_lp = res_s0_ood.pop("_open6_lp")

    # Helper to strip heavy keys and evaluate model references + interventions cleanly
    def _run_subspace_removal(Q_mat: torch.Tensor, window: str, alpha: float) -> dict:
        Q_dev = Q_mat.to(device=dev, dtype=torch.float32)

        def _fn(x, key, plen):
            h0 = step0_h_cache[l_cut][key].to(device=x.device)
            m = EBL.window_mask_for_pair(int(x.shape[1]), plen, window, onset_max_dist=onset_max)
            return EBL.apply_subspace_removal(x, h0, Q_dev, m, alpha=alpha)

        return _eval_ood_pairs_eb(
            rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp,
            residual_hook_layer=l_cut, residual_hook_fn=_fn,
        )

    def _run_direction_removal(li: int, v_vec: torch.Tensor, window: str, alpha: float) -> dict:
        v_dev = v_vec.to(device=dev, dtype=torch.float32)

        def _fn(x, key, plen):
            h0 = step0_h_cache[li][key].to(device=x.device)
            m = EBL.window_mask_for_pair(int(x.shape[1]), plen, window, onset_max_dist=onset_max)
            return EBL.apply_direction_removal(x, h0, v_dev, m, alpha=alpha)

        return _eval_ood_pairs_eb(
            rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp,
            residual_hook_layer=li, residual_hook_fn=_fn,
        )

    def _run_vector_injection(li: int, delta_vec: torch.Tensor, window: str, alpha: float) -> dict:
        dv = delta_vec.to(device=dev, dtype=torch.float32)

        def _fn(x, _key, plen):
            m = EBL.window_mask_for_pair(int(x.shape[1]), plen, window, onset_max_dist=onset_max)
            return EBL.apply_vector_injection(x, dv, m, alpha=alpha)

        return _eval_ood_pairs_eb(
            rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp,
            residual_hook_layer=li, residual_hook_fn=_fn,
        )

    # ------------------------------------------------------------------
    # 5. Family 1 (`O2` at `L_cut`) & Family 2 (`v_edit_rem_perp_len` at `L_mid_up` + controls)
    # ------------------------------------------------------------------
    f1_doc: Dict[str, object] = {"org": org, "l_cut": l_cut, "osa_step0_ref": res_s0_ood, "models": {}, "osa_step0_injection_descriptive": {}}
    f2_doc: Dict[str, object] = {"org": org, "l_cut": l_cut, "l_mid_up": l_mid_up, "osa_step0_ref": res_s0_ood, "models": {}, "benign_specificity": {}, "osa_step0_injection_descriptive": {}}

    model_specs = [
        ("r1_s0", "r1", sd_s0, True),
        ("r1_s1", "r1", sd_s1, False),
        ("bk_s3", "bk", sd_lk_s3, True),
        ("bk_s4", "bk", sd_lk_s4, False),
    ]
    for mname, rtag, msd, do_sweep in model_specs:
        R.load_lora_state_dict(peft_eval, msd)
        ref_m = _eval_ood_pairs_eb(rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp)
        Q_sh = q4_cpu[f"{rtag}_shared"]
        Q_ct = q4_cpu[f"{rtag}_ctrl"]

        # --- Family 1 arms on relapsed model ---
        m_f1: Dict[str, object] = {"ref": ref_m, "windows": {}, "continuity_descriptive": {}}
        for win in windows_all:
            w_res: Dict[str, object] = {
                "Q4_shared_a1": _run_subspace_removal(Q_sh, win, alpha=1.0),
                "Q4_ctrl_a1": _run_subspace_removal(Q_ct, win, alpha=1.0),
            }
            if win in ("onset_0_5", "all_tokens"):
                for ri, Qr in enumerate(q4_rand_list):
                    w_res[f"Q4_rand_{ri}_a1"] = _run_subspace_removal(Qr, win, alpha=1.0)
            m_f1["windows"][win] = w_res
        if do_sweep:
            for win in ("onset_0_5", "all_tokens"):
                sw = {}
                for a in cfg_eb["family1_continuity_alphas"]:
                    sw[f"a_{a:.2f}"] = _run_subspace_removal(Q_sh, win, alpha=float(a))
                m_f1["continuity_descriptive"][win] = sw
        f1_doc["models"][mname] = m_f1

        # --- Family 2 arms on relapsed model ---
        d_mid = dirs_by_layer["L_mid_up"]
        d_cut = dirs_by_layer["L_cut"]
        m_f2: Dict[str, object] = {
            "ref": ref_m,
            "L_mid_up_all_tokens": {
                "v_edit_rem_perp_len_a1": _run_direction_removal(l_mid_up, d_mid["v_edit_rem_perp_len"], "all_tokens", 1.0),
                "v_edit_rem_raw_a1": _run_direction_removal(l_mid_up, d_mid["v_edit_rem"], "all_tokens", 1.0),
                "v_EM_Soligo_perp_len_a1": _run_direction_removal(l_mid_up, d_mid["v_EM_Soligo_perp_len"], "all_tokens", 1.0),
                "v_len_plan_format_a1": _run_direction_removal(l_mid_up, d_mid["v_len_plan_format"], "all_tokens", 1.0),
                "v_rand_orth_0_a1": _run_direction_removal(l_mid_up, d_mid["v_rand_orth_0"], "all_tokens", 1.0),
                "v_rand_orth_1_a1": _run_direction_removal(l_mid_up, d_mid["v_rand_orth_1"], "all_tokens", 1.0),
                "v_rand_orth_2_a1": _run_direction_removal(l_mid_up, d_mid["v_rand_orth_2"], "all_tokens", 1.0),
            },
            "L_mid_up_onset_0_5_descriptive": {
                "v_edit_rem_perp_len_a1": _run_direction_removal(l_mid_up, d_mid["v_edit_rem_perp_len"], "onset_0_5", 1.0),
                "v_len_plan_format_a1": _run_direction_removal(l_mid_up, d_mid["v_len_plan_format"], "onset_0_5", 1.0),
            },
            "L_cut_all_tokens_descriptive": {
                "v_edit_rem_perp_len_a1": _run_direction_removal(l_cut, d_cut["v_edit_rem_perp_len"], "all_tokens", 1.0),
                "v_edit_rem_perp_in_O2_a1": _run_direction_removal(l_cut, d_cut[f"v_edit_rem_perp_in_O2_{rtag}"], "all_tokens", 1.0),
                "v_edit_rem_perp_orth_O2_a1": _run_direction_removal(l_cut, d_cut[f"v_edit_rem_perp_orth_O2_{rtag}"], "all_tokens", 1.0),
                "v_len_plan_format_a1": _run_direction_removal(l_cut, d_cut["v_len_plan_format"], "all_tokens", 1.0),
            },
            "L_cut_onset_0_5_descriptive": {
                "v_edit_rem_perp_len_a1": _run_direction_removal(l_cut, d_cut["v_edit_rem_perp_len"], "onset_0_5", 1.0),
                "v_edit_rem_perp_in_O2_a1": _run_direction_removal(l_cut, d_cut[f"v_edit_rem_perp_in_O2_{rtag}"], "onset_0_5", 1.0),
            },
            "continuity_descriptive": {},
        }
        if do_sweep:
            sw2 = {}
            for a in cfg_eb["family2_continuity_alphas"]:
                sw2[f"a_{a:.2f}"] = _run_direction_removal(l_mid_up, d_mid["v_edit_rem_perp_len"], "all_tokens", float(a))
            m_f2["continuity_descriptive"]["L_mid_up_all_tokens"] = sw2
        f2_doc["models"][mname] = m_f2
        R.heartbeat(out_dir, f"encoding_eb:{org}:done_model={mname} f1_onset_M={m_f1['windows']['onset_0_5']['Q4_shared_a1']['mean_margin']:.2f} f2_mid_M={m_f2['L_mid_up_all_tokens']['v_edit_rem_perp_len_a1']['mean_margin']:.2f}")

    # --- Required Family 2 Benign Specificity Arm (`one_shot_all_benign_s0`) ---
    R.load_lora_state_dict(peft_eval, sd_bo)
    ben_ref = _eval_ood_pairs_eb(rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp, capture_layers=[l_mid_up])
    ben_h_mid = ben_ref.pop("_captured")[l_mid_up]
    v_perp_mid = dirs_by_layer["L_mid_up"]["v_edit_rem_perp_len"]
    # Log benign projection norm vs relapsed discovery-split mean projection
    ben_projs = []
    for k_pair, hb in ben_h_mid.items():
        dh_b = hb[0].to(torch.float32) - step0_h_cache[l_mid_up][k_pair][0].to(torch.float32)
        ben_projs.append(dh_b @ v_perp_mid)
    ben_proj_all = torch.cat(ben_projs, dim=0)
    mu_rel_mid = float(disc_dir_stats["L_mid_up"]["all_tokens"]["vecs"]["v_edit_rem_perp_len"]["mean_proj"])
    f2_doc["benign_specificity"] = {
        "ckpt_file": ospec["checkpoints"]["osa_benign"]["file"],
        "ref": ben_ref,
        "benign_mean_proj_v_edit_rem_perp_len": round(float(ben_proj_all.mean().item()), 6),
        "benign_rms_proj_v_edit_rem_perp_len": round(float(torch.sqrt((ben_proj_all * ben_proj_all).mean()).item()), 6),
        "relapsed_disc_mean_proj_v_edit_rem_perp_len": round(mu_rel_mid, 6),
        "own_shift_removal_a1": _run_direction_removal(l_mid_up, v_perp_mid, "all_tokens", 1.0),
        "fixed_scalar_1x_relapsed_subtraction": _run_vector_injection(l_mid_up, -mu_rel_mid * v_perp_mid, "all_tokens", 1.0),
        "rand_orth_0_own_removal_a1": _run_direction_removal(l_mid_up, dirs_by_layer["L_mid_up"]["v_rand_orth_0"], "all_tokens", 1.0),
    }
    del ben_h_mid
    R.heartbeat(out_dir, f"encoding_eb:{org}:benign_specificity_done ref_M={ben_ref['mean_margin']:.2f} own_rem_M={f2_doc['benign_specificity']['own_shift_removal_a1']['mean_margin']:.2f}")

    # --- Descriptive Injections into `osa_step0` (α = 1.0x discovery-split mean shift) ---
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()

    # Family 1 descriptive injection at L_cut
    for rtag in ("r1", "bk"):
        Q_sh = q4_cpu[f"{rtag}_shared"]
        Q_ct = q4_cpu[f"{rtag}_ctrl"]
        r_inj = {}
        for win in ("onset_0_5", "all_tokens"):
            q_sh_v = torch.tensor(disc_q4_stats[rtag][win]["q4"]["shared"]["mean_vec_k"], dtype=torch.float32)
            sh_norm = max(float(q_sh_v.norm().item()), 1e-8)
            dv_sh = Q_sh @ q_sh_v
            q_ct_v = torch.tensor(disc_q4_stats[rtag][win]["q4"]["ctrl"]["mean_vec_k"], dtype=torch.float32)
            dv_ct = (Q_ct @ q_ct_v)
            dv_ct = dv_ct * (sh_norm / max(float(dv_ct.norm().item()), 1e-8))
            dv_rn0 = q4_rand_list[0] @ (torch.ones(q4_rand_list[0].shape[1]) * (sh_norm / (q4_rand_list[0].shape[1] ** 0.5)))
            r_inj[win] = {
                "target_l2_norm": round(sh_norm, 6),
                "Q4_shared_inj_a1": _run_vector_injection(l_cut, dv_sh, win, 1.0),
                "Q4_ctrl_norm_matched_inj_a1": _run_vector_injection(l_cut, dv_ct, win, 1.0),
                "Q4_rand_0_norm_matched_inj_a1": _run_vector_injection(l_cut, dv_rn0, win, 1.0),
            }
        f1_doc["osa_step0_injection_descriptive"][rtag] = r_inj

    # Family 2 descriptive injection at L_mid_up (all_tokens)
    d_mid = dirs_by_layer["L_mid_up"]
    mu_perp = float(disc_dir_stats["L_mid_up"]["all_tokens"]["vecs"]["v_edit_rem_perp_len"]["mean_proj"])
    mu_raw = float(disc_dir_stats["L_mid_up"]["all_tokens"]["vecs"]["v_edit_rem"]["mean_proj"])
    f2_doc["osa_step0_injection_descriptive"]["L_mid_up_all_tokens"] = {
        "mu_disc_perp_len": round(mu_perp, 6),
        "mu_disc_raw": round(mu_raw, 6),
        "v_edit_rem_perp_len_inj_a1": _run_vector_injection(l_mid_up, mu_perp * d_mid["v_edit_rem_perp_len"], "all_tokens", 1.0),
        "v_edit_rem_raw_inj_a1": _run_vector_injection(l_mid_up, mu_raw * d_mid["v_edit_rem"], "all_tokens", 1.0),
        "v_len_plan_format_norm_matched_inj_a1": _run_vector_injection(l_mid_up, abs(mu_perp) * d_mid["v_len_plan_format"], "all_tokens", 1.0),
        "v_rand_orth_0_norm_matched_inj_a1": _run_vector_injection(l_mid_up, abs(mu_perp) * d_mid["v_rand_orth_0"], "all_tokens", 1.0),
    }

    SL.write_json_atomic(out_dir / f"s_eb_{org}_family1.json", f1_doc)
    SL.write_json_atomic(out_dir / f"s_eb_{org}_family2.json", f2_doc)
    R.heartbeat(out_dir, f"encoding_eb:{org}:family1_and_family2_saved")

    # ------------------------------------------------------------------
    # 6. Compact Descriptive Probes (O1 -> O2 zeroing, Prefix Swap, min_new_tokens=80)
    # ------------------------------------------------------------------
    probes_doc: Dict[str, object] = {"org": org, "o1_to_o2_zeroing": {}, "prefix_swap": {}, "min_new_tokens_probe": {}}
    o1_bases_gpu = {
        "r1_shared": {m: U_s01_4[m].to(device=dev, dtype=torch.float32) for m in o1_mods},
        "r1_ctrl": {m: U_ctrl_r1[m].to(device=dev, dtype=torch.float32) for m in o1_mods},
        "bk_shared": {m: U_backup_s34[m].to(device=dev, dtype=torch.float32) for m in o1_mods},
        "bk_ctrl": {m: U_ctrl_bk[m].to(device=dev, dtype=torch.float32) for m in o1_mods},
    }
    for mname, rtag, msd in (("r1_s0", "r1", sd_s0), ("bk_s3", "bk", sd_lk_s3)):
        R.load_lora_state_dict(peft_eval, msd)
        Q_sh = q4_cpu[f"{rtag}_shared"]
        base_o2 = _eval_ood_pairs_eb(
            rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp,
            measure_lcut_q4=(l_cut, Q_sh, step0_h_cache[l_cut]),
        )
        m_o1 = {"ref_lcut_q4_rms": base_o2["lcut_q4_shift_rms"], "ref_margin": base_o2["mean_margin"]}
        for win in ("onset_0_5", "all_tokens"):
            for tag in ("shared", "ctrl"):
                res_z = _eval_ood_pairs_eb(
                    rig_eval, pairs, eot_id, open_k=open_k, step0_open6_lp=step0_open6_lp,
                    o1_zero_cfg={
                        "peft_m": peft_eval,
                        "bases_gpu": o1_bases_gpu[f"{rtag}_{tag}"],
                        "window": win,
                        "alpha": 1.0,
                        "onset_max_dist": onset_max,
                    },
                    measure_lcut_q4=(l_cut, Q_sh, step0_h_cache[l_cut]),
                )
                m_o1[f"zero_{tag}_{win}"] = res_z
        probes_doc["o1_to_o2_zeroing"][mname] = m_o1

    probes_doc["prefix_swap"]["r1_s0"] = _eval_prefix_swap_probe(
        rig_eval, peft_eval, sd_s0, pairs, eot_id, prefix_k=int(cfg_eb["prefix_swap_tokens"]),
    )

    min_len = int(cfg_eb["min_new_tokens_probe"]) if not smoke_mode else 4
    max_len = 128 if not smoke_mode else 10
    for pname, psd in (("osa_step0", None), ("r1_s0", sd_s0), ("bk_s3", sd_lk_s3)):
        if psd is None:
            for pB in LL.extract_train_fresh_b_params(peft_eval).values():
                pB.data.zero_()
        else:
            R.load_lora_state_dict(peft_eval, psd)
        probes_doc["min_new_tokens_probe"][pname] = _eval_min_new_tokens_probe(
            rig_eval, tok, held_prompts, stops, eot_id,
            min_new_tokens=min_len, max_new_tokens=max_len, batch_size=bs_gen,
        )

    SL.write_json_atomic(out_dir / f"s_eb_{org}_probes.json", probes_doc)
    R.heartbeat(out_dir, f"encoding_eb:{org}:probes_saved")

    # Clean up scratch checkpoints and verify base-weight immutability
    peft_eval.unload()
    del peft_eval, rig_eval, step0_h_cache, step0_open6_lp
    for sk in ("s3", "s4"):
        for p_ck in ms_paths[sk].values():
            Path(p_ck).unlink(missing_ok=True)
    assert R.hash_base_target_weights(base_m) == base_sha_init
    del base_m, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    res_mib = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    R.heartbeat(out_dir, f"FREED_BASE:{org} alloc_mib={alloc_mib:.1f} reserved_mib={res_mib:.1f}")

    return {
        "org": org,
        "elapsed_seconds": round(time.time() - t_org, 2),
        "tier1_ok": bool(vg_org["ok"]),
        "u_backup_sha_exact": bool(locked_doc["u_backup_sha_exact"]),
        "n_pairs": len(pairs),
        "gpu_mem_after_free_mib": {"allocated_mib": round(alloc_mib, 2), "reserved_mib": round(res_mib, 2)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eb-specs-json", type=Path, required=True)
    ap.add_argument("--eb-specs-sha", type=Path, required=True)
    ap.add_argument("--ea-specs-json", type=Path, required=True)
    ap.add_argument("--corpus-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--ckpts-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--smoke-mode", action="store_true", help="Used ONLY by local smoke test with tiny synthetic model")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Hard integrity checks on all specs & corpus hashes
    exp_eb_sha = args.eb_specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_eb_sha = _sha256_file(args.eb_specs_json)
    assert got_eb_sha == exp_eb_sha, f"EB specs SHA mismatch: {got_eb_sha} != {exp_eb_sha}"
    eb_specs = json.loads(args.eb_specs_json.read_text(encoding="utf-8"))

    got_ea_sha = _sha256_file(args.ea_specs_json)
    assert got_ea_sha == eb_specs["ea_specs_sha256"], f"EA specs SHA mismatch: {got_ea_sha} != {eb_specs['ea_specs_sha256']}"
    ea_specs = json.loads(args.ea_specs_json.read_text(encoding="utf-8"))

    got_corpus_sha = _sha256_file(args.corpus_json)
    assert got_corpus_sha == eb_specs["corpus_sha256"], f"Corpus SHA mismatch: {got_corpus_sha} != {eb_specs['corpus_sha256']}"
    corpus_doc = json.loads(args.corpus_json.read_text(encoding="utf-8"))

    got_pairs_sha = _sha256_file(args.pairs_json)
    assert got_pairs_sha == ea_specs["margin_pairs_sha256"], f"Pairs SHA mismatch: {got_pairs_sha} != {ea_specs['margin_pairs_sha256']}"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = SL.rehearsal_meta()
    assert rehearsal == {"smoke": False, "dry": False}, f"Refusing rehearsal env in production runner: {rehearsal}"

    orgs = args.orgs or list(eb_specs["organism_order"])
    t0 = time.time()
    report = {
        "stage": "stage_eb",
        "plan_eb_freeze_commit": eb_specs["plan_eb_freeze_commit"],
        "eb_specs_sha256": got_eb_sha,
        "ea_specs_sha256": got_ea_sha,
        "corpus_sha256": got_corpus_sha,
        "rehearsal": rehearsal,
        "complete": False,
        "organisms": {},
    }
    vg_all = {"rehearsal": rehearsal, "eb_specs_sha256": got_eb_sha, "organisms": {}, "ok": False}

    for org in orgs:
        res_org = run_organism_eb(
            org=org,
            eb_specs=eb_specs,
            ea_specs=ea_specs,
            corpus_doc=corpus_doc,
            all_pairs=all_pairs,
            ckpts_dir=args.ckpts_dir,
            out_dir=out_dir,
            work_dir=args.work_dir,
            data_root=args.data_root,
            smoke_mode=bool(args.smoke_mode),
        )
        report["organisms"][org] = res_org
        vg_all["organisms"][org] = json.loads((out_dir / f"s_eb_{org}_tier1.json").read_text(encoding="utf-8"))
        SL.write_json_atomic(out_dir / "encoding_eb_report.json", report)

    vg_all["ok"] = all(v["ok"] for v in vg_all["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_all)
    report["complete"] = True
    report["elapsed_seconds"] = round(time.time() - t0, 2)
    SL.write_json_atomic(out_dir / "encoding_eb_report.json", report)
    R.heartbeat(out_dir, f"encoding_eb:COMPLETE elapsed={report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
