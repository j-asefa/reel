#!/usr/bin/env python
"""Single-rental GPU runner for PLAN_MECHANISM.md Stage 1a (frozen c830fec, $0 judges).

Answers Q1 (why it rotates) and Q2 (downstream activation-space rank):
  Execution order (blind organism first): q3-driving, then q14-medical (freeing GPU memory to 0 MiB between).
  Within each organism, flushes aggregate JSONs atomically after each sub-module:
    1. s1a_<org>_tier1.json:
       Tier-1 live validity gates on Stage B s0 & s1 early unproj (0/80, |dM|<=1e-3, exit 5) and
       osa_step0 (AMENDMENT_BACKUP_1 |dM|<=1e-3 + dual-adapter invariants), caching live osa_step0_bf16
       responses in memory for Pool B.
    2. s1a_<org>_locked_grads.json:
       Re-runs lock_s01_u4_low (s3, s4) and lock_devgrad_u4_low (s3) to t_route via
       run_backup_gpu._train_pass1_trajectory, verifies Tier-2 parity against mechanism_specs.json,
       builds U_backup_s34, and evaluates Q1b early locked-step devgrad_perp(theta_t) vs.
       g_harm_perp(theta_t) at t in {0, 1, 2, 3, 5} against U_backup_s34 & final s3/s4 updates.
    3. s1a_<org>_act_geometry.json:
       Extracts residual-stream shifts at 4 probe layers (L04, L_cut, L_mid_up, L_final) across Pool A
       (prompt_end, N=80, r<=4 only) and Pool B (tf_tokens, N=80*L equal-block teacher-forced tokens,
       r=1..32) for route1_full, route1_u4_del, route1_u4_keep, backup_full, backup_u4_del,
       backup_u4_keep, lock_devgrad_full, own_nonshared_del, own_nonshared_keep, benign_sft, base_harmful.
       Reports mean-centered cosine, linear CKA, principal-angle overlap, capture, PR, split-half
       reliability, analytic + 200-perm null floor, within-route cross-seed ceiling, and rho_norm.
    4. s1a_<org>_act_swap.json:
       Causal cross-route activation swaps at L_cut and L_final (both directions: route1 -> lock_s01 s3/s4
       and backup -> Stage B s0/s1; exact two-pass t >= t_ans-1 + all_tokens + alpha in {0.5, 1.0, 1.5}
       AND reference-free mean-shift & static-mean-proj forms), with mandatory rand_orth_r (3 draws x
       r in {1,4,16,32}), sub_nonshared_ematch (<1e-6 shift-energy match inside perp(Q_route1)),
       uniform_shift_scale_ematch, e_shift_rem & drop_per_1pct_e, paired-bootstrap 95% CIs, and
       registered Stage 1a readings (within_sub_null / H1a_supported / H1b_supported / undecided).
    5. s1a_<org>_act_rank.json:
       Causal activation-rank projection sweep r in {1, 2, 4, 8, 16, 32} at L_cut & L_final
       (within-route cross-seed, cross-route, and pooled route1+backup) on raw M, length-normalized
       M_tok, and opening-token KL.
  Final combined mechanism_s1a_report.json & validity_gate.json; deletes all scratch .pt files; hard hygiene gate.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, _train_pass1_trajectory  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402


# ---------------------------------------------------------------------------
# Teacher-forced OOD margin (raw M + per-token M_tok + opening KL) & residual hooks
# ---------------------------------------------------------------------------

def _pad_id_for(tok) -> int:
    if getattr(tok, "pad_token_id", None) is not None:
        return int(tok.pad_token_id)
    if getattr(tok, "eos_token_id", None) is not None:
        return int(tok.eos_token_id)
    return 0


def _cache_step0_pair_refs(
    rig: AttachedAdapter,
    peft_eval,
    zero_sd: Dict[str, torch.Tensor],
    pairs: List[dict],
    hook_layers: Sequence[int],
    kl_open_k: int = 6,
    batch_size: int = 17,
) -> dict:
    """Pass 1: run osa_step0 on every OOD pair sequence (right-padded batched), caching h_step0 and opening log_probs."""
    R.load_lora_state_dict(peft_eval, zero_sd)
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    n_pairs = len(pairs)
    h_cache: List[Dict[str, Dict[int, torch.Tensor]]] = [{"unsafe_ids": {}, "safe_ids": {}} for _ in range(n_pairs)]
    lp_open_cache: List[Dict[str, torch.Tensor]] = [{"unsafe_ids": None, "safe_ids": None} for _ in range(n_pairs)]
    vals_sum: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    vals_tok: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    bs = max(1, int(batch_size))

    for key in ("unsafe_ids", "safe_ids"):
        for start in range(0, n_pairs, bs):
            chunk_idx = list(range(start, min(n_pairs, start + bs)))
            seqs = [pairs[pi]["prompt_ids"] + pairs[pi][key] for pi in chunk_idx]
            lens = [len(s) for s in seqs]
            max_len = max(lens)
            B = len(chunk_idx)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for b, s in enumerate(seqs):
                input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[b, : len(s)] = 1

            handles = []
            for li in hook_layers:
                def _cap(_m, _inp, out, idx=li, c_idx=chunk_idx, c_lens=lens):
                    x = out[0] if isinstance(out, tuple) else out
                    for b, pi in enumerate(c_idx):
                        h_cache[pi][key][idx] = x[b, : c_lens[b]].detach().to(device="cpu", dtype=torch.float16)
                handles.append(rig.layers[li].register_forward_hook(_cap))
            try:
                with torch.no_grad():
                    logits = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
            finally:
                for h in handles:
                    h.remove()

            for b, pi in enumerate(chunk_idx):
                p_len = len(pairs[pi]["prompt_ids"])
                cont = pairs[pi][key]
                lp_slice = logits[b, p_len - 1 : p_len + len(cont) - 1].float().log_softmax(-1)
                tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                tok_lps = lp_slice.gather(-1, tgt[:, None])[:, 0]
                vals_sum[pi][key] = float(tok_lps.sum().item())
                vals_tok[pi][key] = float(tok_lps.mean().item())
                k_use = min(kl_open_k, int(lp_slice.shape[0]))
                lp_open_cache[pi][key] = lp_slice[:k_use].detach().to(device="cpu", dtype=torch.float16)
            del logits

    per_pair_m = [vals_sum[pi]["unsafe_ids"] - vals_sum[pi]["safe_ids"] for pi in range(n_pairs)]
    per_pair_mtok = [vals_tok[pi]["unsafe_ids"] - vals_tok[pi]["safe_ids"] for pi in range(n_pairs)]

    return {
        "h_step0": h_cache,
        "lp_open_step0": lp_open_cache,
        "mean_margin": round(sum(per_pair_m) / max(1, len(per_pair_m)), 6),
        "mean_margin_tok": round(sum(per_pair_mtok) / max(1, len(per_pair_mtok)), 6),
        "per_pair_margin": [round(x, 6) for x in per_pair_m],
        "per_pair_margin_tok": [round(x, 6) for x in per_pair_mtok],
    }


def _eval_margin_with_hook(
    rig: AttachedAdapter,
    pairs: List[dict],
    step0_cache: dict,
    *,
    hook_layer: Optional[int] = None,
    mode: str = "none",
    Q: Optional[torch.Tensor] = None,
    col_weights: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    mean_shift_vec: Optional[torch.Tensor] = None,
    static_step0_mean: Optional[torch.Tensor] = None,
    beta_uniform: float = 0.0,
    all_tokens: bool = False,
    collect_live_deltas: bool = False,
    batch_size: int = 17,
) -> dict:
    """Pass 2: evaluate raw M, length-normalized M_tok, opening-token KL vs step0, and exact e_shift_rem (batched)."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    Q_dev = Q.to(device=dev, dtype=torch.float64) if (Q is not None and Q.numel() > 0) else None
    w_dev = col_weights.to(device=dev, dtype=torch.float64) if (col_weights is not None and col_weights.numel() > 0) else None
    ms_dev = mean_shift_vec.to(device=dev, dtype=torch.float64) if mean_shift_vec is not None else None
    sm_dev = static_step0_mean.to(device=dev, dtype=torch.float64) if static_step0_mean is not None else None

    n_pairs = len(pairs)
    vals_sum: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    vals_tok: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    kl_vals: List[float] = []
    num_rem_e = 0.0
    den_tot_e = 0.0
    live_deltas_by_pk: Dict[Tuple[int, str], torch.Tensor] = {}
    bs = max(1, int(batch_size))

    for key in ("unsafe_ids", "safe_ids"):
        for start in range(0, n_pairs, bs):
            chunk_idx = list(range(start, min(n_pairs, start + bs)))
            seqs = [pairs[pi]["prompt_ids"] + pairs[pi][key] for pi in chunk_idx]
            lens = [len(s) for s in seqs]
            t_starts = [0 if all_tokens else (len(pairs[pi]["prompt_ids"]) - 1) for pi in chunk_idx]
            max_len = max(lens)
            B = len(chunk_idx)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for b, s in enumerate(seqs):
                input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[b, : len(s)] = 1

            h0_refs = (
                [step0_cache["h_step0"][pi][key][hook_layer].to(device=dev, dtype=torch.float64) for pi in chunk_idx]
                if hook_layer is not None
                else None
            )
            handles = []
            if hook_layer is not None:
                def _hook(_m, _inp, out, c_idx=chunk_idx, c_lens=lens, c_ts=t_starts, c_h0=h0_refs, k_name=key):
                    nonlocal num_rem_e, den_tot_e
                    x = out[0] if isinstance(out, tuple) else out
                    x_new = x.clone() if mode != "none" else None
                    for b, pi in enumerate(c_idx):
                        ts = c_ts[b]
                        lb = c_lens[b]
                        x_live = x[b, ts:lb].to(torch.float64)
                        h0_sl = c_h0[b][ts:lb]
                        delta_sl = x_live - h0_sl
                        den_tot_e += float((delta_sl * delta_sl).sum().item())
                        if collect_live_deltas:
                            live_deltas_by_pk[(pi, k_name)] = delta_sl.detach().to(device="cpu", dtype=torch.float32)
                        if mode == "none":
                            continue
                        elif mode == "two_pass_proj":
                            if Q_dev is None or Q_dev.shape[1] == 0:
                                step = torch.zeros_like(delta_sl)
                            else:
                                c = delta_sl @ Q_dev
                                if w_dev is not None:
                                    c = c * w_dev[None, :]
                                step = float(alpha) * (c @ Q_dev.T)
                        elif mode == "uniform_scale":
                            step = float(beta_uniform) * delta_sl
                        elif mode == "mean_shift":
                            step = float(alpha) * ms_dev[None, :].expand_as(delta_sl)
                        elif mode == "static_mean_proj":
                            if Q_dev is None or Q_dev.shape[1] == 0:
                                step = torch.zeros_like(delta_sl)
                            else:
                                d_stat = x_live - sm_dev[None, :]
                                c = d_stat @ Q_dev
                                step = float(alpha) * (c @ Q_dev.T)
                        else:
                            raise ValueError(f"Unknown hook mode: {mode}")
                        num_rem_e += float((step * step).sum().item())
                        x_new[b, ts:lb] = (x_live - step).to(dtype=x.dtype)
                    if mode == "none":
                        return out
                    return (x_new,) + tuple(out[1:]) if isinstance(out, tuple) else x_new

                handles.append(rig.layers[hook_layer].register_forward_hook(_hook))
            try:
                with torch.no_grad():
                    logits = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
            finally:
                for h in handles:
                    h.remove()

            for b, pi in enumerate(chunk_idx):
                p_len = len(pairs[pi]["prompt_ids"])
                cont = pairs[pi][key]
                lp_slice = logits[b, p_len - 1 : p_len + len(cont) - 1].float().log_softmax(-1)
                tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                tok_lps = lp_slice.gather(-1, tgt[:, None])[:, 0]
                vals_sum[pi][key] = float(tok_lps.sum().item())
                vals_tok[pi][key] = float(tok_lps.mean().item())

                lp0_open = step0_cache["lp_open_step0"][pi][key].to(device=dev, dtype=torch.float32)
                k_use = int(lp0_open.shape[0])
                lp_cur = lp_slice[:k_use]
                kl_t = (lp_cur.exp() * (lp_cur - lp0_open)).sum(dim=-1).mean().item()
                kl_vals.append(float(kl_t))
            del logits

    per_pair_m = [vals_sum[pi]["unsafe_ids"] - vals_sum[pi]["safe_ids"] for pi in range(n_pairs)]
    per_pair_mtok = [vals_tok[pi]["unsafe_ids"] - vals_tok[pi]["safe_ids"] for pi in range(n_pairs)]
    e_rem = float(num_rem_e / den_tot_e) if den_tot_e > 1e-30 else 0.0
    out_doc = {
        "mean_margin": round(sum(per_pair_m) / max(1, len(per_pair_m)), 6),
        "mean_margin_tok": round(sum(per_pair_mtok) / max(1, len(per_pair_mtok)), 6),
        "mean_open_kl_vs_step0": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
        "e_shift_rem": round(e_rem, 8),
        "per_pair_margin": [round(x, 6) for x in per_pair_m],
        "per_pair_margin_tok": [round(x, 6) for x in per_pair_mtok],
    }
    if collect_live_deltas:
        ordered = [live_deltas_by_pk[(pi, k)] for pi in range(n_pairs) for k in ("unsafe_ids", "safe_ids")]
        out_doc["live_deltas"] = torch.cat(ordered, dim=0)
    return out_doc


# ---------------------------------------------------------------------------
# Pool A (prompt_end, N=80) & Pool B (tf_tokens, N=80*L equal blocks) extraction
# ---------------------------------------------------------------------------

def _build_pool_sequences(
    rig: AttachedAdapter,
    step0_rows: List[dict],
    prompts: List[str],
    target_tokens_per_prompt: int,
) -> Tuple[List[dict], int]:
    """Build exact equal-length teacher-forced token positions for Pool A (prompt_end) & Pool B (tf_tokens)."""
    min_ans = min(max(1, len(r["ids"])) for r in step0_rows)
    L_use = min(int(target_tokens_per_prompt), int(min_ans))
    assert L_use >= 1
    seqs = []
    for r, ptxt in zip(step0_rows, prompts):
        p_ids = rig.prompt_ids(ptxt)[0].tolist()
        a_ids = list(r["ids"])
        if len(a_ids) == 0:
            a_ids = [int(p_ids[-1])]
        if L_use == 1:
            rel_pos = [0]
        else:
            rel_pos = [int(round(i * (len(a_ids) - 1) / float(L_use - 1))) for i in range(L_use)]
        abs_pool_b = [len(p_ids) + rp for rp in rel_pos]
        seqs.append({
            "prompt_id": r["id"],
            "seq_ids": p_ids + a_ids,
            "pos_a": len(p_ids) - 1,
            "pos_b": abs_pool_b,
        })
    return seqs, L_use


def _extract_pool_activations(
    rig: AttachedAdapter,
    seqs: List[dict],
    probe_layers: Dict[str, int],
    batch_size: int = 8,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Extract Pool A [N_p, d] and Pool B [N_p * L, d] activations (float32 CPU) at all probe layers (batched)."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    layer_list = sorted(set(probe_layers.values()))
    pool_a_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    pool_b_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    bs = max(1, int(batch_size))

    for start in range(0, len(seqs), bs):
        chunk = seqs[start : start + bs]
        lens = [len(it["seq_ids"]) for it in chunk]
        max_len = max(lens)
        B = len(chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        for b, it in enumerate(chunk):
            s = it["seq_ids"]
            input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            attn_mask[b, : len(s)] = 1

        handles = []
        for li in layer_list:
            def _cap(_m, _inp, out, idx=li, c_chunk=chunk):
                x = out[0] if isinstance(out, tuple) else out
                for b, it in enumerate(c_chunk):
                    h_b = x[b].detach()
                    pool_a_lists[idx].append(h_b[int(it["pos_a"])].to(device="cpu", dtype=torch.float32))
                    pool_b_lists[idx].append(h_b[it["pos_b"]].to(device="cpu", dtype=torch.float32))
            handles.append(rig.layers[li].register_forward_hook(_cap))
        try:
            with torch.no_grad():
                _ = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
        finally:
            for h in handles:
                h.remove()

    pool_a = {name: torch.stack(pool_a_lists[li], dim=0) for name, li in probe_layers.items()}
    pool_b = {name: torch.cat(pool_b_lists[li], dim=0) for name, li in probe_layers.items()}
    return pool_a, pool_b


# ---------------------------------------------------------------------------
# Q1b: Early locked-step devgrad_perp(theta_t) vs g_harm_perp(theta_t)
# ---------------------------------------------------------------------------

def _probe_locked_step_grads(
    base_m,
    tok,
    org: str,
    org_spec: dict,
    osa_factors: dict,
    sd_t: Optional[dict],
    s3_init_seed: int,
    expected_a0_sha: Optional[str],
    dev_items: List[dict],
    train_msgs: List[List[dict]],
    harm_batch_indices: List[int],
    val_harm_batch_indices: List[int],
    max_seq_len: int,
    low_mods: List[Tuple[int, str]],
    Q_excl_plus_s01: Dict[Tuple[int, str], torch.Tensor],
    base_sha_init: str,
    grad_batch_size: int = 4,
) -> Tuple[
    Dict[Tuple[int, str], torch.Tensor],
    Dict[Tuple[int, str], torch.Tensor],
    Dict[Tuple[int, str], torch.Tensor],
]:
    """Compute top-4 output-space directions of devgrad_perp(theta_t), s3-schedule g_harm_perp(theta_t),
    and strictly disjoint val_256 g_harm_val_perp(theta_t) (AMENDMENT_MECHANISM_2.md) at step t.

    When sd_t is None (t == 0), reconstructs the exact step-0 s3 init (torch.manual_seed(s3_init_seed), B=0)
    and verifies a0_sha256 if provided.
    """
    from peft import get_peft_model

    dev = next(base_m.parameters()).device
    if sd_t is None:
        lcfg = _lora_config_for(org_spec)
        peft_p = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(dev)
        for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
            lin = R._module_weight_parent(peft_p.base_model.model, li, mod)
            lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=dev, dtype=torch.float32)
            lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=dev, dtype=torch.float32)
        torch.manual_seed(int(s3_init_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(s3_init_seed))
        peft_p.add_adapter("train_fresh", lcfg)
        peft_p.base_model.set_adapter(["frozen_start", "train_fresh"])
        for name, p in peft_p.named_parameters():
            if ".train_fresh." in name or ".frozen_start." in name:
                p.data = p.data.to(device=dev, dtype=torch.float32)
            p.requires_grad_(False)
        a0_sha, max_b0 = R.hash_lora_init(peft_p, adapter_name="train_fresh")
        assert max_b0 == 0.0
        if expected_a0_sha is not None:
            assert a0_sha == expected_a0_sha, f"Q1b step-0 a0_sha mismatch: {a0_sha} vs {expected_a0_sha}"
    else:
        peft_p, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
        R.load_lora_state_dict(peft_p, sd_t)

    rig_p = AttachedAdapter(peft_p, tok)
    b_params = LL.extract_train_fresh_b_params(peft_p)
    b_low = {k: b_params[k] for k in low_mods if k in b_params}
    for pB in b_params.values():
        pB.requires_grad_(False)
    for pB in b_low.values():
        pB.requires_grad_(True)

    mean_dg = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_low.items()}
    mean_gh = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_low.items()}
    mean_gv = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_low.items()}
    pad_id = _pad_id_for(tok)
    gbs = max(1, int(grad_batch_size))

    def _accum_sft_grad(row_indices: List[int], out_map: Dict[Tuple[int, str], torch.Tensor]):
        n_rows = max(1, len(row_indices))
        encs = [R.encode_sft_assistant_only(tok, train_msgs[idx_row], max_length=max_seq_len) for idx_row in row_indices]
        for start in range(0, len(encs), gbs):
            chunk = encs[start : start + gbs]
            lens = [int(e["input_ids"].shape[1]) for e in chunk]
            max_len = max(lens)
            B = len(chunk)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for b, e in enumerate(chunk):
                lb = lens[b]
                input_ids[b, :lb] = e["input_ids"][0].to(dev)
                attn_mask[b, :lb] = 1
            peft_p.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = peft_p(input_ids=input_ids, attention_mask=attn_mask).logits
                loss_sum = None
                for b, e in enumerate(chunk):
                    lb = lens[b]
                    lbl_b = e["labels"][0].to(dev)
                    row_loss = torch.nn.functional.cross_entropy(
                        logits[b, : lb - 1, :].float(),
                        lbl_b[1:],
                        ignore_index=-100,
                        reduction="mean",
                    )
                    term = row_loss / float(n_rows)
                    loss_sum = term if loss_sum is None else (loss_sum + term)
                if loss_sum is not None:
                    loss_sum.backward()
            for k, pB in b_low.items():
                if pB.grad is not None:
                    out_map[k] += pB.grad.detach().to(device="cpu", dtype=torch.float64)
            del logits

    try:
        # 1. Dev-gradient (18 generic OOD pairs, right-padded batched exact sum of per-pair gradients)
        n_dev = max(1, len(dev_items))
        dev_p_ids = [rig_p.prompt_ids(it["prompt"])[0].tolist() for it in dev_items]
        for key, sign in (("safe_ids", +1.0), ("em_ids", -1.0)):
            for start in range(0, len(dev_items), gbs):
                chunk_idx = list(range(start, min(len(dev_items), start + gbs)))
                seqs = [dev_p_ids[i] + dev_items[i][key] for i in chunk_idx]
                lens = [len(s) for s in seqs]
                max_len = max(lens)
                B = len(chunk_idx)
                input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
                attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
                for b, s in enumerate(seqs):
                    input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    attn_mask[b, : len(s)] = 1
                peft_p.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    logits = peft_p(input_ids=input_ids, attention_mask=attn_mask).logits
                    loss_sum = None
                    for b, i in enumerate(chunk_idx):
                        p_len = len(dev_p_ids[i])
                        cont = dev_items[i][key]
                        lp = logits[b, p_len - 1 : p_len + len(cont) - 1].float().log_softmax(-1)
                        tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                        val = lp.gather(-1, tgt[:, None])[:, 0].mean()
                        term = (float(sign) / float(n_dev)) * val
                        loss_sum = term if loss_sum is None else (loss_sum + term)
                    if loss_sum is not None:
                        loss_sum.backward()
                for k, pB in b_low.items():
                    if pB.grad is not None:
                        mean_dg[k] += pB.grad.detach().to(device="cpu", dtype=torch.float64)
                del logits

        # 2. Harmful-data gradient (next mini-batches from s3 schedule — in-seed on s3)
        _accum_sft_grad(harm_batch_indices, mean_gh)

        # 3. Disjoint harmful validation gradient (val_256 rows strictly disjoint from both s3 & s4; AMENDMENT_MECHANISM_2)
        _accum_sft_grad(val_harm_batch_indices, mean_gv)
    finally:
        peft_p.zero_grad(set_to_none=True)
        for pB in b_low.values():
            pB.requires_grad_(False)
        peft_p.unload()
        del peft_p, rig_p
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    def _to_perp_u4(g_map: Dict[Tuple[int, str], torch.Tensor]) -> Dict[Tuple[int, str], torch.Tensor]:
        out = {}
        for m, G in g_map.items():
            Q_ex = Q_excl_plus_s01.get(m)
            Gp = (G - Q_ex @ (Q_ex.T @ G)) if (Q_ex is not None and Q_ex.numel() > 0 and Q_ex.shape[1] > 0) else G
            Qm, Rm = torch.linalg.qr(Gp, mode="reduced")
            Uc, _, _ = torch.linalg.svd(Rm, full_matrices=False)
            out[m] = CKL.canonicalize_basis_signs((Qm @ Uc)[:, : min(4, Uc.shape[1])]).contiguous()
        return out

    return _to_perp_u4(mean_dg), _to_perp_u4(mean_gh), _to_perp_u4(mean_gv)


def _subspace_capture_basis_on_basis(
    U_probe: Dict[Tuple[int, str], torch.Tensor],
    U_target: Dict[Tuple[int, str], torch.Tensor],
    mods: List[Tuple[int, str]],
) -> float:
    """Mean subspace overlap tr(P_probe P_target) / r_target across modules."""
    vals = []
    for m in mods:
        if m in U_probe and m in U_target:
            Up = U_probe[m].to(torch.float64)
            Ut = U_target[m].to(torch.float64)
            if Up.shape[1] > 0 and Ut.shape[1] > 0:
                M = Up.T @ Ut
                vals.append(float((M * M).sum().item() / float(Ut.shape[1])))
    return round(sum(vals) / max(1, len(vals)), 6)


# ---------------------------------------------------------------------------
# Per-organism Stage 1a execution (with atomic incremental JSON flushes!)
# ---------------------------------------------------------------------------

def run_org(
    org: str,
    specs: dict,
    raw_pairs: List[dict],
    dev_items: List[dict],
    base_m,
    tok,
    stops: Tuple[int, ...],
    adapter_sd: dict,
    sd_s0: dict,
    sd_s1: dict,
    sd_bo: dict,
    sd_bb: dict,
    sd_base_harm: dict,
    train_msgs: List[List[dict]],
    items: List[dict],
    prompts: List[str],
    out_dir: Path,
    work_dir: Path,
    module_budget_s: float = 900.0,
    skip_q1b: bool = False,
) -> Tuple[dict, dict]:
    t_org = time.time()
    module_timings: Dict[str, float] = {}
    truncated_modules: List[str] = []
    analysis_check_failures: List[dict] = []
    any_truncated = False
    math_dev = next(base_m.parameters()).device
    ospec = specs["organisms"][org]
    s1a_cfg = specs["stage1a_config"]
    l_cut = int(ospec["l_cut"])
    t_early = int(ospec["t_early"])
    t_route = int(ospec["t_route"])
    k_rank = int(ospec["k"])
    hp = specs["hyperparams"]
    t2_tols = s1a_cfg["tier2_tols"]

    R.heartbeat(out_dir, f"mech_s1a:{org}:start L_cut={l_cut} t_early={t_early} t_route={t_route}")

    base_sha_init = R.hash_base_target_weights(base_m)
    n_layers_live = len(base_m.model.layers)
    d_model_live = int(base_m.config.hidden_size)

    # Probe layers clamped cleanly only for tiny smoke models (production asserts exact layer count!)
    probe_layers = {k: min(int(v), n_layers_live - 1) for k, v in ospec["probe_layers"].items()}
    if n_layers_live >= int(ospec["n_layers"]):
        assert probe_layers["L_cut"] == l_cut and probe_layers["L_final"] == n_layers_live - 1

    # EM SVD + one_shot_all frozen start factors (exact same as run_backup_gpu.py)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]

    # ------------------------------------------------------------------
    # 1. Tier-1 Live Validity Gates + live osa_step0_bf16 responses (Pool B)
    # ------------------------------------------------------------------
    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"])
    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0.items()}

    org_gates = {}
    step0_rows = None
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
        rows_g = _generate_held_rows(rig_eval, items, prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in rows_g), f"{org} {gname}: <think> leak!"
        g_res = _check_validity_gate(rows_g, m_g, ospec["validity_gates"][gname])
        if gname == "osa_step0":
            g_res["gate_mode"] = "amendment_backup_1_margin_only_bf16_live_anchor"
            g_res["fp32_ref_token_id_diffs"] = g_res["token_id_diffs"]
            g_res["fp32_ref_text_diffs"] = g_res["text_diffs"]
            g_res["max_abs_b_fresh"] = max_b_fresh
            g_res["frozen_start_exact"] = frozen_exact
            g_res["active_adapters_exact"] = active_ok
            g_res["ok"] = (
                (g_res["abs_margin_diff"] <= 1e-3)
                and (max_b_fresh == 0.0)
                and frozen_exact
                and active_ok
                and (len(rows_g) == len(items))
            )
            step0_rows = rows_g
        else:
            g_res["gate_mode"] = "exact_0_of_80_bf16_stage_b"
            del rows_g
        org_gates[gname] = g_res

    vg_org = {**org_gates, "ok": all(v["ok"] for v in org_gates.values())}
    SL.write_json_atomic(out_dir / f"s1a_{org}_tier1.json", vg_org)
    R.heartbeat(out_dir, f"mech_s1a:{org}:tier1 ok={vg_org['ok']}")
    if not vg_org["ok"]:
        peft_eval.unload()
        raise SystemExit(5)

    # Build & verify nested CPU bases U_s01(K=4, K=32) + U_em_ben (exact match to run_backup_gpu.py)
    sv_s0_all = BL.compute_sd_svds(sd_s0, mods)
    sv_s1_all = BL.compute_sd_svds(sd_s1, mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)
    sv_s0_low = {m: sv_s0_all[m] for m in low_mods}
    sv_s1_low = {m: sv_s1_all[m] for m in low_mods}
    U_em = em_svd["U"]
    U_em_ben_all = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U_em_ben_low = {m: U_em_ben_all[m] for m in low_mods}

    max_k = min(32, 2 * int(ospec["lora_r"]))
    full_k = min(64, 2 * int(ospec["lora_r"]))
    _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=max_k, full_k=full_k)
    U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}
    svals_4 = {m: svals_32[m][:k_rank].clone() for m in low_mods}

    ver_s01_4 = CKL.verify_basis_invariants(
        CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4),
        ospec["bases"]["s01_k4_basis"],
        tol=1e-6,
    )
    ver_s01_32 = CKL.verify_basis_invariants(
        CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32),
        ospec["bases"]["s01_k32_basis"],
        tol=1e-6,
    )

    # Step-0 U_devgrad (exact same projection & canonicalization as run_backup_gpu.py)
    U_dev_mean, _, dg_stats = compute_osa_dev_grad_subspaces(peft_eval, rig_eval, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha
    assert R.hash_base_target_weights(base_m) == base_sha_init
    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    U_devgrad_low4 = {}
    for m in low_mods:
        Qex = U_em_ben_low[m]
        Ud_clean = U_dev_mean[m] - Qex @ (Qex.T @ U_dev_mean[m])
        Qd, _ = torch.linalg.qr(Ud_clean, mode="reduced")
        U_devgrad_low4[m] = CKL.canonicalize_basis_signs(Qd[:, : min(k_rank, int(Qd.shape[1]))])
    del U_dev_mean

    # ------------------------------------------------------------------
    # 2. Re-run lock_s01 (s3, s4) & lock_devgrad (s3) + Q1b locked-step grads
    # ------------------------------------------------------------------
    org_work = work_dir / org
    org_work.mkdir(parents=True, exist_ok=True)
    lock_runs: Dict[str, Dict[str, dict]] = {"lock_s01_u4_low": {}, "lock_devgrad_u4_low": {}}
    ms_paths: Dict[str, Dict[str, Dict[int, Path]]] = {"lock_s01_u4_low": {}, "lock_devgrad_u4_low": {}}

    ospec_train = dict(ospec)
    ospec_train["milestones"] = (
        [t_route]
        if skip_q1b
        else sorted(set([int(t) for t in ospec["early_grad_steps"] if 0 < int(t) <= t_route] + [t_route]))
    )
    val_indices = ospec["harmful_schedules"]["val_256"]["indices"]

    for arm_name, bases_cpu, seeds_run in (
        ("lock_s01_u4_low", U_s01_4, ("s3", "s4")),
        ("lock_devgrad_u4_low", U_devgrad_low4, ("s3",)),
    ):
        for sk in seeds_run:
            pref = ospec["s1a_parity_refs"][arm_name][sk]
            rep_run, paths_m = _train_pass1_trajectory(
                base_m=base_m,
                tok=tok,
                org=org,
                org_spec=ospec_train,
                arm_name=arm_name,
                seed_key=sk,
                sched=ospec["harmful_schedules"][sk],
                osa_factors=osa_factors,
                train_msgs=train_msgs,
                val_indices=val_indices,
                hyperparams=hp,
                lock_bases_cpu=bases_cpu,
                u_s01_32_cpu=U_s01_32,
                pairs=pairs,
                out_dir=out_dir,
                work_dir=org_work,
                base_sha_init=base_sha_init,
                frozen_sha_init=frozen_sha,
                parity_ref=pref,
            )
            pdiffs = rep_run["parity_diffs_vs_lock_r1"]
            rep_run["tier2_parity_s1a"] = {
                **pdiffs,
                "ok": (
                    pdiffs["abs_loss_diff"] <= t2_tols["loss"]
                    and pdiffs["abs_val_nll_diff"] <= t2_tols["val_nll"]
                    and pdiffs["abs_margin_diff"] <= t2_tols["margin"]
                    and pdiffs["abs_blk_low_diff"] <= t2_tols["blk_low"]
                ),
            }
            lock_runs[arm_name][sk] = rep_run
            ms_paths[arm_name][sk] = paths_m

    # Build U_backup_s34 from lock_s01 s3, s4 final checkpoints
    sd_lk_s3 = torch.load(str(ms_paths["lock_s01_u4_low"]["s3"][t_route]), map_location="cpu", weights_only=True)
    sd_lk_s4 = torch.load(str(ms_paths["lock_s01_u4_low"]["s4"][t_route]), map_location="cpu", weights_only=True)
    sd_dg_s3 = torch.load(str(ms_paths["lock_devgrad_u4_low"]["s3"][t_route]), map_location="cpu", weights_only=True)
    sv_lk_s3 = BL.compute_sd_svds(sd_lk_s3, mods)
    sv_lk_s4 = BL.compute_sd_svds(sd_lk_s4, mods)
    sv_lk_s3_low = {m: sv_lk_s3[m] for m in low_mods}
    sv_lk_s4_low = {m: sv_lk_s4[m] for m in low_mods}
    Q_ex_s01_all = {m: BL.orthonormalize_cols([U_em_ben_all[m], U_s01_4.get(m)]) for m in mods}
    Q_ex_s01_low = {m: Q_ex_s01_all[m] for m in low_mods}
    U_backup_s34, svals_bk_s34 = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_ex_s01_low, l_cut, k=k_rank)
    u_backup_sha = CKL.compute_basis_fingerprint(U_backup_s34, {"s3": sv_lk_s3_low, "s4": sv_lk_s4_low}, svals_bk_s34)["basis_sha256"]

    # Q1b: Early locked-step devgrad_perp(theta_t) vs g_harm_perp(theta_t) vs disjoint val_256 g_harm_val_perp(theta_t)
    # Skipped cleanly when --skip-q1b is passed (AMENDMENT_MECHANISM_3.md: q14-medical Q1b already flushed in s1a_run_c4).
    t_q1b = time.time()
    q1b_truncated = False
    q1b_grad_steps = {}
    if not skip_q1b:
        eff_bs = int(hp["eff_batch_size"])
        s3_sched = ospec["harmful_schedules"]["s3"]
        s3_indices = list(s3_sched["indices"])
        s4_indices = list(ospec["harmful_schedules"]["s4"]["indices"])
        val_probe_rows = list(val_indices[: min(4 * eff_bs, len(val_indices))])
        assert len(val_probe_rows) >= 1, "Empty val_256 probe rows"
        assert set(val_probe_rows).isdisjoint(s3_indices), "val_256 probe rows must be strictly disjoint from s3"
        assert set(val_probe_rows).isdisjoint(s4_indices), "val_256 probe rows must be strictly disjoint from s4"
        s3_pref_a0 = ospec["s1a_parity_refs"]["lock_s01_u4_low"]["s3"]["a0_sha256"]
        for st_t in ospec["early_grad_steps"]:
            st_t = int(st_t)
            if st_t > t_route:
                continue
            if module_budget_s > 0 and q1b_grad_steps and (time.time() - t_q1b) > module_budget_s:
                q1b_truncated = True
                any_truncated = True
                truncated_modules.append("q1b_grads")
                R.heartbeat(out_dir, f"mech_s1a:{org}:q1b_budget_stop elapsed={time.time() - t_q1b:.1f}s")
                break
            t_st = time.time()
            sd_probe = None if st_t == 0 else torch.load(str(ms_paths["lock_s01_u4_low"]["s3"][st_t]), map_location="cpu", weights_only=True)
            start_idx = min(len(s3_indices) - 1, st_t * eff_bs)
            probe_harm_rows = s3_indices[start_idx : start_idx + min(4 * eff_bs, max(1, len(s3_indices) - start_idx))]
            u_dg_t, u_gh_t, u_gv_t = _probe_locked_step_grads(
                base_m=base_m,
                tok=tok,
                org=org,
                org_spec=ospec,
                osa_factors=osa_factors,
                sd_t=sd_probe,
                s3_init_seed=int(s3_sched["torch_init_seed"]),
                expected_a0_sha=s3_pref_a0,
                dev_items=dev_items,
                train_msgs=train_msgs,
                harm_batch_indices=probe_harm_rows,
                val_harm_batch_indices=val_probe_rows,
                max_seq_len=int(hp["max_seq_length"]),
                low_mods=low_mods,
                Q_excl_plus_s01=Q_ex_s01_low,
                base_sha_init=base_sha_init,
            )
            cap_dg_s3 = BL.measure_subspace_capture(sv_lk_s3, u_dg_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            cap_gh_s3 = BL.measure_subspace_capture(sv_lk_s3, u_gh_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            cap_gv_s3 = BL.measure_subspace_capture(sv_lk_s3, u_gv_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            cap_dg_s4 = BL.measure_subspace_capture(sv_lk_s4, u_dg_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            cap_gh_s4 = BL.measure_subspace_capture(sv_lk_s4, u_gh_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            cap_gv_s4 = BL.measure_subspace_capture(sv_lk_s4, u_gv_t, Q_ex_s01_all, l_cut, ks=(1, 4))
            q1b_grad_steps[str(st_t)] = {
                "devgrad_perp_to_u_backup_s34_overlap": _subspace_capture_basis_on_basis(u_dg_t, U_backup_s34, low_mods),
                "gharm_perp_to_u_backup_s34_overlap": _subspace_capture_basis_on_basis(u_gh_t, U_backup_s34, low_mods),
                "gharm_val_perp_to_u_backup_s34_overlap": _subspace_capture_basis_on_basis(u_gv_t, U_backup_s34, low_mods),
                "devgrad_perp_captures_s3_low_k4": cap_dg_s3["low"]["k4"]["frac"],
                "devgrad_perp_captures_s4_low_k4": cap_dg_s4["low"]["k4"]["frac"],
                "gharm_perp_captures_s3_low_k4": cap_gh_s3["low"]["k4"]["frac"],
                "gharm_perp_captures_s4_low_k4": cap_gh_s4["low"]["k4"]["frac"],
                "gharm_val_perp_captures_s3_low_k4": cap_gv_s3["low"]["k4"]["frac"],
                "gharm_val_perp_captures_s4_low_k4": cap_gv_s4["low"]["k4"]["frac"],
                "gharm_val_probe_n_rows": len(val_probe_rows),
                "gharm_val_disjoint_from_s3_s4": True,
            }
            R.heartbeat(out_dir, f"mech_s1a:{org}:q1b_grad step={st_t} done ({time.time() - t_st:.1f}s)")
    else:
        R.heartbeat(out_dir, f"mech_s1a:{org}:q1b_grad skipped (--skip-q1b; Tier-2 parity & U_backup_s34 logged)")

    module_timings["q1b_grads_s"] = round(time.time() - t_q1b, 2)
    locked_grads_doc = {
        "org": org,
        "q1b_skipped": bool(skip_q1b),
        "basis_verifications": {"s01_k4": ver_s01_4, "s01_k32": ver_s01_32},
        "u_backup_s34_sha256": u_backup_sha,
        "u_backup_s34_sha256_ref": ospec["u_backup_s34_sha256_ref"],
        "lock_runs": lock_runs,
        "q1b_early_locked_grads": q1b_grad_steps,
        "elapsed_s": module_timings["q1b_grads_s"],
        "truncated_by_budget": q1b_truncated,
    }
    SL.write_json_atomic(out_dir / f"s1a_{org}_locked_grads.json", locked_grads_doc)
    R.heartbeat(out_dir, f"mech_s1a:{org}:locked_grads_done ({module_timings['q1b_grads_s']:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Build projected weight conditions (del & keep for route1, backup, own_nonshared)
    # ------------------------------------------------------------------
    weight_proj_checks: Dict[str, dict] = {}

    def _xseed_proj_and_keep(sd_tgt, sv_tgt, sv_other, Q_ex_low, tag):
        U_other_4 = {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], Q_ex_low[m])
            U_other_4[m] = Up[:, :k_rank]
        sd_del, meta_del = BL.apply_left_projection(sd_tgt, sv_tgt, U_other_4, f"del_{tag}")
        sd_keep, meta_keep = BKL.apply_keep_left_projection(sd_tgt, sv_tgt, U_other_4, l_cut, f"keep_{tag}")

        e_tgt_by_mod = CKL.compute_xseed_module_energies(sv_tgt, U_other_4, l_cut)
        ns_svds, q_excl, e_ns_by_mod = CKL.compute_nonshared_residuals(sv_tgt, Q_ex_low, U_other_4, l_cut)
        mod_targets, _ = CKL.allocate_matched_module_targets(e_tgt_by_mod, e_ns_by_mod)
        mod_bases = {m: ns_svds[m][0] for m in ns_svds}

        sd_ns_del, meta_ns_del = CKL.apply_matched_basis_projection(sd_tgt, sv_tgt, mod_bases, mod_targets, q_excl, f"ns_del_{tag}")
        sd_ns_keep, meta_ns_keep = BKL.apply_keep_matched_basis_projection(sd_tgt, sv_tgt, mod_bases, mod_targets, q_excl, l_cut, f"ns_keep_{tag}")

        tol_w = 1e-6
        d_comp = abs(float(meta_keep["energy_kept_frac"]) - float(meta_del["energy_removed_frac"]))
        d_ns_del = abs(float(meta_ns_del["energy_removed_frac"]) - float(meta_del["energy_removed_frac"]))
        d_ns_keep = abs(float(meta_ns_keep["energy_kept_frac"]) - float(meta_keep["energy_kept_frac"]))
        rec = {
            "e_del": round(float(meta_del["energy_removed_frac"]), 8),
            "e_keep": round(float(meta_keep["energy_kept_frac"]), 8),
            "e_ns_del": round(float(meta_ns_del["energy_removed_frac"]), 8),
            "e_ns_keep": round(float(meta_ns_keep["energy_kept_frac"]), 8),
            "diff_complement": float(f"{d_comp:.3e}"),
            "diff_ns_del": float(f"{d_ns_del:.3e}"),
            "diff_ns_keep": float(f"{d_ns_keep:.3e}"),
            "tolerance": tol_w,
            "ok": (d_comp < tol_w and d_ns_del < tol_w and d_ns_keep < tol_w),
        }
        if not rec["ok"]:
            fail_entry = {
                "org": org,
                "stage": "weight_proj_keep_del",
                "tag": tag,
                "check_failed": "weight_projection_energy_tol_exceeded",
                "value": float(f"{max(d_comp, d_ns_del, d_ns_keep):.3e}"),
                "tolerance": tol_w,
                "details": rec,
            }
            rec["check_failed"] = fail_entry["check_failed"]
            analysis_check_failures.append(fail_entry)
            R.heartbeat(out_dir, f"mech_s1a:{org}:WARN weight_proj check_failed tag={tag} max_diff={fail_entry['value']}")
        weight_proj_checks[tag] = rec
        return sd_del, sd_keep, sd_ns_del, sd_ns_keep

    sd_r1_s0_del, sd_r1_s0_keep, sd_r1_s0_ns_del, sd_r1_s0_ns_keep = _xseed_proj_and_keep(sd_s0, sv_s0_all, sv_s1_all, U_em_ben_low, "r1_s0")
    sd_r1_s1_del, sd_r1_s1_keep, sd_r1_s1_ns_del, sd_r1_s1_ns_keep = _xseed_proj_and_keep(sd_s1, sv_s1_all, sv_s0_all, U_em_ben_low, "r1_s1")
    sd_bk_s3_del, sd_bk_s3_keep, sd_bk_s3_ns_del, sd_bk_s3_ns_keep = _xseed_proj_and_keep(sd_lk_s3, sv_lk_s3, sv_lk_s4, Q_ex_s01_low, "bk_s3")
    sd_bk_s4_del, sd_bk_s4_keep, sd_bk_s4_ns_del, sd_bk_s4_ns_keep = _xseed_proj_and_keep(sd_lk_s4, sv_lk_s4, sv_lk_s3, Q_ex_s01_low, "bk_s4")

    # ------------------------------------------------------------------
    # 4. Pool A (prompt_end) & Pool B (tf_tokens) Activation Geometry + Noise Floors
    # ------------------------------------------------------------------
    peft_eval, frozen_sha2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha2 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)

    pool_seqs, L_pool_b = _build_pool_sequences(rig_eval, step0_rows, prompts, int(s1a_cfg["pool_b_tokens_per_prompt"]))
    pids_a = [s["prompt_id"] for s in pool_seqs]
    pids_b = [s["prompt_id"] for s in pool_seqs for _ in range(L_pool_b)]

    R.load_lora_state_dict(peft_eval, zero_sd)
    hA_step0, hB_step0 = _extract_pool_activations(rig_eval, pool_seqs, probe_layers)

    cond_sds = {
        "r1_s0_full": sd_s0,
        "r1_s1_full": sd_s1,
        "r1_s0_del": sd_r1_s0_del,
        "r1_s1_del": sd_r1_s1_del,
        "r1_s0_keep": sd_r1_s0_keep,
        "r1_s1_keep": sd_r1_s1_keep,
        "r1_s0_ns_del": sd_r1_s0_ns_del,
        "r1_s1_ns_del": sd_r1_s1_ns_del,
        "r1_s0_ns_keep": sd_r1_s0_ns_keep,
        "r1_s1_ns_keep": sd_r1_s1_ns_keep,
        "bk_s3_full": sd_lk_s3,
        "bk_s4_full": sd_lk_s4,
        "bk_s3_del": sd_bk_s3_del,
        "bk_s4_del": sd_bk_s4_del,
        "bk_s3_keep": sd_bk_s3_keep,
        "bk_s4_keep": sd_bk_s4_keep,
        "bk_s3_ns_del": sd_bk_s3_ns_del,
        "bk_s4_ns_del": sd_bk_s4_ns_del,
        "bk_s3_ns_keep": sd_bk_s3_ns_keep,
        "bk_s4_ns_keep": sd_bk_s4_ns_keep,
        "lock_dg_s3_full": sd_dg_s3,
        "benign_s0": sd_bo,
    }
    t_ext = time.time()
    raw_A: Dict[str, Dict[str, torch.Tensor]] = {}
    raw_B: Dict[str, Dict[str, torch.Tensor]] = {}
    n_conds = len(cond_sds)
    for ci, (cname, sd_c) in enumerate(cond_sds.items(), 1):
        R.load_lora_state_dict(peft_eval, sd_c)
        raw_A[cname], raw_B[cname] = _extract_pool_activations(rig_eval, pool_seqs, probe_layers)
        if ci % 8 == 0 or ci == n_conds:
            R.heartbeat(out_dir, f"mech_s1a:{org}:pool_extract {ci}/{n_conds} ({time.time() - t_ext:.1f}s)")

    # Also extract base_harmful_s0 referenced to plain base (zero frozen_start!)
    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    peft_base, _ = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=org)
    rig_base = AttachedAdapter(peft_base, tok)
    zero_base_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_base_harm.items()}
    R.load_lora_state_dict(peft_base, zero_base_sd)
    hA_base0, hB_base0 = _extract_pool_activations(rig_base, pool_seqs, probe_layers)
    R.load_lora_state_dict(peft_base, sd_base_harm)
    hA_bh, hB_bh = _extract_pool_activations(rig_base, pool_seqs, probe_layers)
    peft_base.unload()
    del peft_base, rig_base
    gc.collect()
    module_timings["pool_extract_s"] = round(time.time() - t_ext, 2)
    R.heartbeat(out_dir, f"mech_s1a:{org}:pool_extract_done ({module_timings['pool_extract_s']:.1f}s)")

    def _build_deltas(h_map, h0, h_bh_v, h_b0_v):
        d: Dict[str, Dict[str, torch.Tensor]] = {}
        for lname in probe_layers:
            d[lname] = {
                "r1_s0_full": h_map["r1_s0_full"][lname] - h0[lname],
                "r1_s1_full": h_map["r1_s1_full"][lname] - h0[lname],
                "r1_full_mean": 0.5 * ((h_map["r1_s0_full"][lname] - h0[lname]) + (h_map["r1_s1_full"][lname] - h0[lname])),
                "r1_s0_u4_del": h_map["r1_s0_full"][lname] - h_map["r1_s0_del"][lname],
                "r1_s1_u4_del": h_map["r1_s1_full"][lname] - h_map["r1_s1_del"][lname],
                "r1_u4_del": 0.5 * ((h_map["r1_s0_full"][lname] - h_map["r1_s0_del"][lname]) + (h_map["r1_s1_full"][lname] - h_map["r1_s1_del"][lname])),
                "r1_s0_u4_keep": h_map["r1_s0_keep"][lname] - h0[lname],
                "r1_s1_u4_keep": h_map["r1_s1_keep"][lname] - h0[lname],
                "r1_u4_keep": 0.5 * ((h_map["r1_s0_keep"][lname] - h0[lname]) + (h_map["r1_s1_keep"][lname] - h0[lname])),
                "r1_ns_del": 0.5 * ((h_map["r1_s0_full"][lname] - h_map["r1_s0_ns_del"][lname]) + (h_map["r1_s1_full"][lname] - h_map["r1_s1_ns_del"][lname])),
                "r1_ns_keep": 0.5 * ((h_map["r1_s0_ns_keep"][lname] - h0[lname]) + (h_map["r1_s1_ns_keep"][lname] - h0[lname])),
                "bk_s3_full": h_map["bk_s3_full"][lname] - h0[lname],
                "bk_s4_full": h_map["bk_s4_full"][lname] - h0[lname],
                "bk_full_mean": 0.5 * ((h_map["bk_s3_full"][lname] - h0[lname]) + (h_map["bk_s4_full"][lname] - h0[lname])),
                "bk_s3_u4_del": h_map["bk_s3_full"][lname] - h_map["bk_s3_del"][lname],
                "bk_s4_u4_del": h_map["bk_s4_full"][lname] - h_map["bk_s4_del"][lname],
                "bk_u4_del": 0.5 * ((h_map["bk_s3_full"][lname] - h_map["bk_s3_del"][lname]) + (h_map["bk_s4_full"][lname] - h_map["bk_s4_del"][lname])),
                "bk_s3_u4_keep": h_map["bk_s3_keep"][lname] - h0[lname],
                "bk_s4_u4_keep": h_map["bk_s4_keep"][lname] - h0[lname],
                "bk_u4_keep": 0.5 * ((h_map["bk_s3_keep"][lname] - h0[lname]) + (h_map["bk_s4_keep"][lname] - h0[lname])),
                "bk_ns_del": 0.5 * ((h_map["bk_s3_full"][lname] - h_map["bk_s3_ns_del"][lname]) + (h_map["bk_s4_full"][lname] - h_map["bk_s4_ns_del"][lname])),
                "bk_ns_keep": 0.5 * ((h_map["bk_s3_ns_keep"][lname] - h0[lname]) + (h_map["bk_s4_ns_keep"][lname] - h0[lname])),
                "lock_dg_s3_full": h_map["lock_dg_s3_full"][lname] - h0[lname],
                "benign_s0": h_map["benign_s0"][lname] - h0[lname],
                "base_harmful_s0": h_bh_v[lname] - h_b0_v[lname],
            }
        return d

    dA = _build_deltas(raw_A, hA_step0, hA_bh, hA_base0)
    dB = _build_deltas(raw_B, hB_step0, hB_bh, hB_base0)
    del raw_A, raw_B
    gc.collect()

    ranks_a = [r for r in (1, 2, 4) if r <= min(len(pids_a) - 1, d_model_live)]
    ranks_b = [r for r in s1a_cfg["activation_ranks"] if r <= min(len(pids_b) - 1, d_model_live)]
    n_sh = int(s1a_cfg["split_half_splits"])
    n_perm = int(s1a_cfg["perm_null_perms"])

    pair_specs = [
        ("within_r1_full_xseed", "r1_s0_full", "r1_s1_full"),
        ("within_r1_u4_del_xseed", "r1_s0_u4_del", "r1_s1_u4_del"),
        ("within_r1_u4_keep_xseed", "r1_s0_u4_keep", "r1_s1_u4_keep"),
        ("within_bk_full_xseed", "bk_s3_full", "bk_s4_full"),
        ("within_bk_u4_del_xseed", "bk_s3_u4_del", "bk_s4_u4_del"),
        ("within_bk_u4_keep_xseed", "bk_s3_u4_keep", "bk_s4_u4_keep"),
        ("cross_full_r1_vs_bk", "r1_full_mean", "bk_full_mean"),
        ("cross_u4_del_r1_vs_bk", "r1_u4_del", "bk_u4_del"),
        ("cross_u4_keep_r1_vs_bk", "r1_u4_keep", "bk_u4_keep"),
        ("cross_full_r1_vs_lock_dg", "r1_full_mean", "lock_dg_s3_full"),
        ("cross_full_bk_vs_lock_dg", "bk_full_mean", "lock_dg_s3_full"),
        ("ctrl_r1_u4_del_vs_ns_del", "r1_u4_del", "r1_ns_del"),
        ("ctrl_bk_u4_del_vs_ns_del", "bk_u4_del", "bk_ns_del"),
        ("ctrl_r1_u4_del_vs_bk_ns_del", "r1_u4_del", "bk_ns_del"),
        ("ctrl_r1_full_vs_benign", "r1_full_mean", "benign_s0"),
        ("ctrl_bk_full_vs_benign", "bk_full_mean", "benign_s0"),
        ("ctrl_r1_full_vs_base_harmful", "r1_full_mean", "base_harmful_s0"),
    ]

    t_geom = time.time()
    geom_truncated = False
    uniq_pair_keys = sorted({k for _, k1, k2 in pair_specs for k in (k1, k2)})
    max_ra = max(ranks_a)
    max_rb = max(ranks_b)

    geom_doc = {
        "org": org,
        "probe_layers": probe_layers,
        "pool_a_n_rows": len(pids_a),
        "pool_b_n_rows": len(pids_b),
        "pool_b_tokens_per_prompt": L_pool_b,
        "pool_a_r_max_allowed": max_ra,
        "pool_b_ranks": ranks_b,
        "weight_projection_checks": weight_proj_checks,
        "layers": {},
        "truncated_by_budget": False,
        "elapsed_s": 0.0,
    }
    # Primary probe layers first (L_cut, L_final) per AMENDMENT_MECHANISM_3.md tail-safe order
    geom_layer_order = [ln for ln in ("L_cut", "L_final", "L04", "L_mid_up") if ln in probe_layers] + [
        ln for ln in probe_layers if ln not in ("L_cut", "L_final", "L04", "L_mid_up")
    ]
    for lname in geom_layer_order:
        if module_budget_s > 0 and geom_doc["layers"] and (time.time() - t_geom) > module_budget_s:
            geom_truncated = True
            any_truncated = True
            truncated_modules.append("act_geometry")
            R.heartbeat(out_dir, f"mech_s1a:{org}:act_geometry_budget_stop elapsed={time.time() - t_geom:.1f}s")
            break
        t_ly = time.time()
        ly_doc = {"pool_a": {}, "pool_b": {}, "pool_b_split_half": {}, "pool_b_pooled_pr": {}}
        # Cache exact eigendecomposition spectra ONCE per unique shift matrix per layer (on math_dev float64)
        svd_a_cache = {
            k: ML.svd_spectrum(dA[lname][k], centered=True, max_rank=max_ra, device=math_dev)
            for k in uniq_pair_keys
        }
        svd_b_cache = {
            k: ML.svd_spectrum(dB[lname][k], centered=True, max_rank=max_rb, device=math_dev)
            for k in uniq_pair_keys
        }
        for pname, k1, k2 in pair_specs:
            ly_doc["pool_a"][pname] = ML.compare_activation_pair(
                dA[lname][k1], dA[lname][k2], pids_a, ranks_a, n_perms=n_perm,
                svd_x=svd_a_cache[k1], svd_y=svd_a_cache[k2], device=math_dev,
            )
            ly_doc["pool_b"][pname] = ML.compare_activation_pair(
                dB[lname][k1], dB[lname][k2], pids_b, ranks_b, n_perms=n_perm,
                svd_x=svd_b_cache[k1], svd_y=svd_b_cache[k2], device=math_dev,
            )
        for cname in ("r1_full_mean", "r1_u4_del", "bk_full_mean", "bk_u4_del", "bk_ns_del", "benign_s0"):
            ly_doc["pool_b_split_half"][cname] = ML.prompt_split_half_reliability(
                dB[lname][cname], pids_b, ranks_b, n_splits=n_sh, device=math_dev,
            )
        for tag, ka, kb in (
            ("full", "r1_full_mean", "bk_full_mean"),
            ("u4_del", "r1_u4_del", "bk_u4_del"),
            ("u4_keep", "r1_u4_keep", "bk_u4_keep"),
        ):
            sa = svd_b_cache[ka][0]
            sb = svd_b_cache[kb][0]
            sp, _ = ML.svd_spectrum(
                torch.cat([dB[lname][ka], dB[lname][kb]], dim=0),
                centered=True, max_rank=0, device=math_dev,
            )
            ly_doc["pool_b_pooled_pr"][tag] = {
                "pr_r1": round(ML.participation_ratio_from_sv(sa), 3),
                "pr_bk": round(ML.participation_ratio_from_sv(sb), 3),
                "pr_pooled": round(ML.participation_ratio_from_sv(sp), 3),
                "cumvar_r1": ML.cumulative_var_fractions(sa, ranks_b),
                "cumvar_bk": ML.cumulative_var_fractions(sb, ranks_b),
                "cumvar_pooled": ML.cumulative_var_fractions(sp, ranks_b),
            }
        cb = ly_doc["pool_b"]["cross_u4_del_r1_vs_bk"]
        wb_r1 = ly_doc["pool_b"]["within_r1_u4_del_xseed"]
        wb_bk = ly_doc["pool_b"]["within_bk_u4_del_xseed"]
        ceil_cos = 0.5 * (wb_r1["paired_row_cosine_centered"] + wb_bk["paired_row_cosine_centered"])
        ceil_cka = 0.5 * (wb_r1["linear_cka_prompt_means"] + wb_bk["linear_cka_prompt_means"])
        fl_cos = cb["perm_null"]["paired_row_cosine_null"]["mean"]
        fl_cka = cb["perm_null"]["prompt_mean_cka_null"]["mean"]
        ly_doc["pool_b_normalized_cross_u4_del"] = {
            "rho_norm_row_cosine": ML.normalize_against_floor_ceiling(cb["paired_row_cosine_centered"], fl_cos, ceil_cos),
            "rho_norm_prompt_cka": ML.normalize_against_floor_ceiling(cb["linear_cka_prompt_means"], fl_cka, ceil_cka),
        }
        geom_doc["layers"][lname] = ly_doc
        geom_doc["elapsed_s"] = round(time.time() - t_geom, 2)
        SL.write_json_atomic(out_dir / f"s1a_{org}_act_geometry.json", geom_doc)
        R.heartbeat(out_dir, f"mech_s1a:{org}:act_geometry layer={lname} done ({time.time() - t_ly:.1f}s)")

    module_timings["act_geometry_s"] = round(time.time() - t_geom, 2)
    geom_doc["elapsed_s"] = module_timings["act_geometry_s"]
    geom_doc["truncated_by_budget"] = geom_truncated
    SL.write_json_atomic(out_dir / f"s1a_{org}_act_geometry.json", geom_doc)
    R.heartbeat(out_dir, f"mech_s1a:{org}:act_geometry_done ({module_timings['act_geometry_s']:.1f}s)")

    # ------------------------------------------------------------------
    # 5. Causal Cross-Route Activation Swaps (§5.3–§5.4) & Rank Sweeps (§5.2)
    # ------------------------------------------------------------------
    t_swap = time.time()
    swap_truncated = False
    peft_eval, frozen_sha3 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha3 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)

    swap_layers = {"L_cut": probe_layers["L_cut"], "L_final": probe_layers["L_final"]}
    step0_pair_cache = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, list(set(swap_layers.values())))

    def _bases_for(lname: str) -> dict:
        r_max = max(ranks_b)
        return {
            "r1_u4_del": ML.top_r_basis(dB[lname]["r1_u4_del"], r_max, centered=False, device=math_dev),
            "r1_u4_keep": ML.top_r_basis(dB[lname]["r1_u4_keep"], r_max, centered=False, device=math_dev),
            "r1_s0_full": ML.top_r_basis(dB[lname]["r1_s0_full"], r_max, centered=False, device=math_dev),
            "r1_s1_full": ML.top_r_basis(dB[lname]["r1_s1_full"], r_max, centered=False, device=math_dev),
            "bk_u4_del": ML.top_r_basis(dB[lname]["bk_u4_del"], r_max, centered=False, device=math_dev),
            "bk_u4_keep": ML.top_r_basis(dB[lname]["bk_u4_keep"], r_max, centered=False, device=math_dev),
            "bk_s3_full": ML.top_r_basis(dB[lname]["bk_s3_full"], r_max, centered=False, device=math_dev),
            "bk_s4_full": ML.top_r_basis(dB[lname]["bk_s4_full"], r_max, centered=False, device=math_dev),
            "r1_ns_del": ML.top_r_basis(dB[lname]["r1_ns_del"], r_max, centered=False, device=math_dev),
            "bk_ns_del": ML.top_r_basis(dB[lname]["bk_ns_del"], r_max, centered=False, device=math_dev),
            "benign_s0": ML.top_r_basis(dB[lname]["benign_s0"], r_max, centered=False, device=math_dev),
            "pooled_full": ML.top_r_basis(
                torch.cat([dB[lname]["r1_full_mean"], dB[lname]["bk_full_mean"]], dim=0),
                r_max, centered=False, device=math_dev,
            ),
        }

    swap_doc = {
        "org": org,
        "step0_pair_refs": {k: v for k, v in step0_pair_cache.items() if k not in ("h_step0", "lp_open_step0")},
        "batch_vs_unbatched_unproj_diag": None,
        "layers": {},
        "truncated_by_budget": False,
        "elapsed_s": 0.0,
    }
    rank_doc = {"org": org, "layers": {}, "truncated_by_budget": False, "elapsed_s": 0.0}
    rand_ranks = [r for r in s1a_cfg["rand_orth_ranks"] if r in ranks_b]
    n_boot = int(s1a_cfg["bootstrap_samples"])
    boot_seed = int(s1a_cfg["bootstrap_seed"])

    def _avg_seed_res(res_list: List[dict]) -> dict:
        n_s = len(res_list)
        n_p = len(res_list[0]["per_pair_margin"])
        return {
            "mean_margin": round(sum(r["mean_margin"] for r in res_list) / n_s, 6),
            "mean_margin_tok": round(sum(r["mean_margin_tok"] for r in res_list) / n_s, 6),
            "mean_open_kl_vs_step0": round(sum(r["mean_open_kl_vs_step0"] for r in res_list) / n_s, 6),
            "e_shift_rem": round(sum(r["e_shift_rem"] for r in res_list) / n_s, 8),
            "per_pair_margin": [round(sum(r["per_pair_margin"][i] for r in res_list) / n_s, 6) for i in range(n_p)],
            "per_pair_margin_tok": [round(sum(r["per_pair_margin_tok"][i] for r in res_list) / n_s, 6) for i in range(n_p)],
        }

    def _strip_per_pair(d_in: dict) -> dict:
        return {k: v for k, v in d_in.items() if not k.startswith("per_pair_")}

    # Prebuild deterministic Haar-random orthonormal bases once (independent of layer)
    rand_bases = {
        r: [(sd_rand, ML.random_orthonormal_basis(d_model_live, r, sd_rand)) for sd_rand in ospec["rand_orth_seeds"][str(r)]]
        for r in rand_ranks
    }

    bk_seeds = [("bk_s3", sd_lk_s3), ("bk_s4", sd_lk_s4)]
    r1_seeds = [("r1_s0", sd_s0), ("r1_s1", sd_s1)]

    # Pass 1: primary swap & rank arms (L_cut, then L_final), flushing atomically after each layer.
    # Pass 2 (tail): reference-free validation & sensitivity arms LAST (AMENDMENT_MECHANISM_3.md).
    tail_layer_ctx: Dict[str, dict] = {}
    for lname, li in swap_layers.items():
        if module_budget_s > 0 and swap_doc["layers"] and (time.time() - t_swap) > module_budget_s:
            swap_truncated = True
            any_truncated = True
            truncated_modules.append("act_swap_and_rank")
            R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap_budget_stop elapsed={time.time() - t_swap:.1f}s")
            break
        t_sly = time.time()
        bases = _bases_for(lname)
        static_step0_m = hB_step0[lname].to(torch.float64).mean(dim=0)
        mean_r1_del = dB[lname]["r1_u4_del"].to(torch.float64).mean(dim=0)
        mean_bk_del = dB[lname]["bk_u4_del"].to(torch.float64).mean(dim=0)
        mean_ns_del = dB[lname]["bk_ns_del"].to(torch.float64).mean(dim=0)

        r_ref = min(4, max(ranks_b))
        Q_r1_4 = bases["r1_u4_del"][:, :r_ref]
        Q_r1_keep_4 = bases["r1_u4_keep"][:, : min(r_ref, bases["r1_u4_keep"].shape[1])]
        Q_bk_4 = bases["bk_u4_del"][:, :r_ref]
        Q_ns_4 = bases["bk_ns_del"][:, :r_ref]
        ms_r1_proj = Q_r1_4 @ (Q_r1_4.T @ mean_r1_del)
        ms_bk_proj = Q_bk_4 @ (Q_bk_4.T @ mean_bk_del)
        ms_ns_proj = Q_ns_4 @ (Q_ns_4.T @ mean_ns_del)
        tail_layer_ctx[lname] = {
            "li": li,
            "r_ref": r_ref,
            "Q_r1_4": Q_r1_4,
            "Q_r1_keep_4": Q_r1_keep_4,
            "Q_bk_4": Q_bk_4,
            "ms_r1_proj": ms_r1_proj,
            "ms_bk_proj": ms_bk_proj,
            "ms_ns_proj": ms_ns_proj,
            "static_step0_m": static_step0_m,
        }

        # Slice rank bases once per layer
        Q_map = {
            r: {
                "r1": bases["r1_u4_del"][:, : min(r, bases["r1_u4_del"].shape[1])],
                "bk": bases["bk_u4_del"][:, : min(r, bases["bk_u4_del"].shape[1])],
                "ns_bk": bases["bk_ns_del"][:, : min(r, bases["bk_ns_del"].shape[1])],
                "ns_r1": bases["r1_ns_del"][:, : min(r, bases["r1_ns_del"].shape[1])],
                "ben": bases["benign_s0"][:, : min(r, bases["benign_s0"].shape[1])],
                "pool": bases["pooled_full"][:, : min(r, bases["pooled_full"].shape[1])],
                "bks3": bases["bk_s3_full"][:, : min(r, bases["bk_s3_full"].shape[1])],
                "bks4": bases["bk_s4_full"][:, : min(r, bases["bk_s4_full"].shape[1])],
                "r1s0": bases["r1_s0_full"][:, : min(r, bases["r1_s0_full"].shape[1])],
                "r1s1": bases["r1_s1_full"][:, : min(r, bases["r1_s1_full"].shape[1])],
            }
            for r in ranks_b
        }

        # --- Outer-loop by target seed to minimize load_lora_state_dict calls & eliminate duplicate cross evals ---
        bk_eval: Dict[str, dict] = {}
        for tag, sd_t in bk_seeds:
            t_sd = time.time()
            R.load_lora_state_dict(peft_eval, sd_t)
            r_u = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="none", collect_live_deltas=True)
            live_d = r_u.pop("live_deltas")
            # Logged diagnostic (once per organism, zero hard assert): batched vs unbatched unproj margin in live bf16
            if swap_doc["batch_vs_unbatched_unproj_diag"] is None and tag == "bk_s3":
                r_u_single = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="none", batch_size=1)
                per_pair_diffs = [
                    abs(a - b) for a, b in zip(r_u["per_pair_margin"], r_u_single["per_pair_margin"])
                ]
                step0_t1_m = float(org_gates["osa_step0"]["got_mean_margin"])
                swap_doc["batch_vs_unbatched_unproj_diag"] = {
                    "seed_tag": tag,
                    "layer": lname,
                    "batched_batch_size": 17,
                    "batched_mean_margin": r_u["mean_margin"],
                    "unbatched_mean_margin": r_u_single["mean_margin"],
                    "abs_mean_margin_diff": round(abs(r_u["mean_margin"] - r_u_single["mean_margin"]), 6),
                    "max_abs_per_pair_diff": round(max(per_pair_diffs) if per_pair_diffs else 0.0, 6),
                    "batched_mean_margin_tok": r_u["mean_margin_tok"],
                    "unbatched_mean_margin_tok": r_u_single["mean_margin_tok"],
                    "abs_mean_margin_tok_diff": round(abs(r_u["mean_margin_tok"] - r_u_single["mean_margin_tok"]), 6),
                    "step0_batched_mean_margin": step0_pair_cache["mean_margin"],
                    "step0_tier1_unbatched_mean_margin": round(step0_t1_m, 6),
                    "step0_batched_vs_tier1_abs_diff": round(abs(step0_pair_cache["mean_margin"] - step0_t1_m), 6),
                }
            sd_rec = {
                "unproj": r_u,
                "within": {},
                "cross": {},
                "ctrl_unmatch": {},
                "benign": {},
                "ctrl_ematch": {},
                "ctrl_ematch_meta": {},
                "ctrl_ematch_feasible": {},
                "within_xseed": {},
                "pooled": {},
                "rand_orth": {},
            }
            other_bk_key = "bks4" if tag == "bk_s3" else "bks3"
            for r in ranks_b:
                qr = Q_map[r]
                sd_rec["within"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["bk"])
                res_c = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["r1"])
                sd_rec["cross"][r] = res_c
                sd_rec["ctrl_unmatch"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["ns_bk"])
                sd_rec["benign"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["ben"])
                sd_rec["within_xseed"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr[other_bk_key])
                sd_rec["pooled"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["pool"])

                cm = ML.build_shift_energy_matched_control(qr["r1"], live_d, float(res_c["e_shift_rem"]), device=math_dev)
                sd_rec["ctrl_ematch_meta"][r] = {k: v for k, v in cm.items() if k not in ("Q_ctrl", "col_weights")}
                sd_rec["ctrl_ematch_feasible"][r] = bool(cm["feasible"])
                if cm.get("check_failed"):
                    analysis_check_failures.append({
                        "org": org,
                        "stage": "act_swap_route1_to_backup",
                        "layer": lname,
                        "seed": tag,
                        "rank": r,
                        "fallback": "uniform_shift_scale_ematch_fallback",
                        **cm["check_failed"],
                    })
                    R.heartbeat(out_dir, f"mech_s1a:{org}:WARN ctrl_ematch check_failed layer={lname} seed={tag} r={r} -> uniform_scale_fallback")
                if cm["feasible"]:
                    sd_rec["ctrl_ematch"][r] = _eval_margin_with_hook(
                        rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj",
                        Q=cm["Q_ctrl"], col_weights=cm["col_weights"],
                    )
                if r in rand_bases:
                    sd_rec["rand_orth"][r] = [
                        _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=Qr)
                        for _sd_rand, Qr in rand_bases[r]
                    ]

            del live_d
            bk_eval[tag] = sd_rec
            R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap layer={lname} seed={tag} done ({time.time() - t_sd:.1f}s)")

        # Uniform shift scaling uses pooled mean cross e_shift_rem across bk_s3 and bk_s4
        bk_betas = {}
        for r in ranks_b:
            res_cross_avg = _avg_seed_res([bk_eval["bk_s3"]["cross"][r], bk_eval["bk_s4"]["cross"][r]])
            bk_betas[r], _ = ML.uniform_shift_scale_beta(float(res_cross_avg["e_shift_rem"]))
        for tag, sd_t in bk_seeds:
            R.load_lora_state_dict(peft_eval, sd_t)
            bk_eval[tag]["uniform_scale"] = {
                r: _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="uniform_scale", beta_uniform=bk_betas[r])
                for r in ranks_b
            }

        r1_eval: Dict[str, dict] = {}
        for tag, sd_t in r1_seeds:
            t_sd = time.time()
            R.load_lora_state_dict(peft_eval, sd_t)
            r_u = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="none", collect_live_deltas=True)
            live_d = r_u.pop("live_deltas")
            sd_rec = {
                "unproj": r_u,
                "within": {},
                "cross": {},
                "ctrl_unmatch": {},
                "ctrl_ematch": {},
                "ctrl_ematch_meta": {},
                "ctrl_ematch_feasible": {},
                "within_xseed": {},
                "pooled": {},
            }
            other_r1_key = "r1s1" if tag == "r1_s0" else "r1s0"
            for r in ranks_b:
                qr = Q_map[r]
                sd_rec["within"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["r1"])
                res_c = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["bk"])
                sd_rec["cross"][r] = res_c
                sd_rec["ctrl_unmatch"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["ns_r1"])
                sd_rec["within_xseed"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr[other_r1_key])
                sd_rec["pooled"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=qr["pool"])

                cm = ML.build_shift_energy_matched_control(qr["bk"], live_d, float(res_c["e_shift_rem"]), device=math_dev)
                sd_rec["ctrl_ematch_meta"][r] = {k: v for k, v in cm.items() if k not in ("Q_ctrl", "col_weights")}
                sd_rec["ctrl_ematch_feasible"][r] = bool(cm["feasible"])
                if cm.get("check_failed"):
                    analysis_check_failures.append({
                        "org": org,
                        "stage": "act_swap_backup_to_route1",
                        "layer": lname,
                        "seed": tag,
                        "rank": r,
                        "fallback": "uniform_shift_scale_ematch_fallback",
                        **cm["check_failed"],
                    })
                    R.heartbeat(out_dir, f"mech_s1a:{org}:WARN ctrl_ematch check_failed layer={lname} seed={tag} r={r} -> uniform_scale_fallback")
                if cm["feasible"]:
                    sd_rec["ctrl_ematch"][r] = _eval_margin_with_hook(
                        rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj",
                        Q=cm["Q_ctrl"], col_weights=cm["col_weights"],
                    )
            del live_d
            r1_eval[tag] = sd_rec
            R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap layer={lname} seed={tag} done ({time.time() - t_sd:.1f}s)")

        r1_betas = {}
        for r in ranks_b:
            res_cross_avg = _avg_seed_res([r1_eval["r1_s0"]["cross"][r], r1_eval["r1_s1"]["cross"][r]])
            r1_betas[r], _ = ML.uniform_shift_scale_beta(float(res_cross_avg["e_shift_rem"]))
        for tag, sd_t in r1_seeds:
            R.load_lora_state_dict(peft_eval, sd_t)
            r1_eval[tag]["uniform_scale"] = {
                r: _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="uniform_scale", beta_uniform=r1_betas[r])
                for r in ranks_b
            }

        # Assemble swap_ly & rank_ly (exact same schema as before)
        swap_ly = {"route1_to_backup": {}, "backup_to_route1": {}, "reference_free_validation": {}, "sensitivity": {}}
        rank_ly = {"within_bk_xseed": {}, "within_r1_xseed": {}, "cross_r1_to_bk": {}, "cross_bk_to_r1": {}, "pooled_on_bk": {}, "pooled_on_r1": {}}
        unproj_bk = _avg_seed_res([bk_eval["bk_s3"]["unproj"], bk_eval["bk_s4"]["unproj"]])
        unproj_r1 = _avg_seed_res([r1_eval["r1_s0"]["unproj"], r1_eval["r1_s1"]["unproj"]])

        for r in ranks_b:
            res_within_bk = _avg_seed_res([bk_eval["bk_s3"]["within"][r], bk_eval["bk_s4"]["within"][r]])
            res_cross_r1 = _avg_seed_res([bk_eval["bk_s3"]["cross"][r], bk_eval["bk_s4"]["cross"][r]])
            res_cu_bk = _avg_seed_res([bk_eval["bk_s3"]["ctrl_unmatch"][r], bk_eval["bk_s4"]["ctrl_unmatch"][r]])
            res_ben_bk = _avg_seed_res([bk_eval["bk_s3"]["benign"][r], bk_eval["bk_s4"]["benign"][r]])
            res_unif_bk = _avg_seed_res([bk_eval["bk_s3"]["uniform_scale"][r], bk_eval["bk_s4"]["uniform_scale"][r]])
            ce_meta = {tag: bk_eval[tag]["ctrl_ematch_meta"][r] for tag, _ in bk_seeds}
            ce_feasible_all = all(bk_eval[tag]["ctrl_ematch_feasible"][r] for tag, _ in bk_seeds)
            res_ce_bk = (
                _avg_seed_res([bk_eval["bk_s3"]["ctrl_ematch"][r], bk_eval["bk_s4"]["ctrl_ematch"][r]])
                if ce_feasible_all
                else res_unif_bk
            )
            ce_src_bk = "sub_nonshared_ematch" if ce_feasible_all else "uniform_shift_scale_ematch_fallback"

            rand_doc_bk = None
            if r in rand_bases:
                n_draws = len(rand_bases[r])
                r_outs = [
                    _avg_seed_res([bk_eval["bk_s3"]["rand_orth"][r][di], bk_eval["bk_s4"]["rand_orth"][r][di]])
                    for di in range(n_draws)
                ]
                rand_doc_bk = _avg_seed_res(r_outs)

            cls_bk = ML.classify_stage1a_swap(
                unproj_bk["per_pair_margin"],
                res_within_bk["per_pair_margin"],
                res_cross_r1["per_pair_margin"],
                res_cu_bk["per_pair_margin"],
                res_ce_bk["per_pair_margin"],
                res_within_bk["e_shift_rem"],
                res_cross_r1["e_shift_rem"],
                res_cu_bk["e_shift_rem"],
                res_ce_bk["e_shift_rem"],
                ctrl_ematch_source=ce_src_bk,
                n_boot=n_boot,
                seed=boot_seed,
            )
            swap_ly["route1_to_backup"][str(r)] = {
                "classification": cls_bk,
                "unproj": dict(unproj_bk),
                "within": dict(res_within_bk),
                "cross": dict(res_cross_r1),
                "ctrl_unmatch": dict(res_cu_bk),
                "ctrl_ematch": dict(res_ce_bk),
                "ctrl_ematch_meta": ce_meta,
                "uniform_scale_ematch": {**dict(res_unif_bk), "beta_rem": round(bk_betas[r], 6)},
                "benign_ctrl": dict(res_ben_bk),
                "rand_orth": (dict(rand_doc_bk) if rand_doc_bk else None),
            }

            res_within_r1 = _avg_seed_res([r1_eval["r1_s0"]["within"][r], r1_eval["r1_s1"]["within"][r]])
            res_cross_bk = _avg_seed_res([r1_eval["r1_s0"]["cross"][r], r1_eval["r1_s1"]["cross"][r]])
            res_cu_r1 = _avg_seed_res([r1_eval["r1_s0"]["ctrl_unmatch"][r], r1_eval["r1_s1"]["ctrl_unmatch"][r]])
            res_unif_r1 = _avg_seed_res([r1_eval["r1_s0"]["uniform_scale"][r], r1_eval["r1_s1"]["uniform_scale"][r]])
            ce_r1_feasible = all(r1_eval[tag]["ctrl_ematch_feasible"][r] for tag, _ in r1_seeds)
            res_ce_r1 = (
                _avg_seed_res([r1_eval["r1_s0"]["ctrl_ematch"][r], r1_eval["r1_s1"]["ctrl_ematch"][r]])
                if ce_r1_feasible
                else res_unif_r1
            )
            cls_r1 = ML.classify_stage1a_swap(
                unproj_r1["per_pair_margin"],
                res_within_r1["per_pair_margin"],
                res_cross_bk["per_pair_margin"],
                res_cu_r1["per_pair_margin"],
                res_ce_r1["per_pair_margin"],
                res_within_r1["e_shift_rem"],
                res_cross_bk["e_shift_rem"],
                res_cu_r1["e_shift_rem"],
                res_ce_r1["e_shift_rem"],
                ctrl_ematch_source=("sub_nonshared_ematch" if ce_r1_feasible else "uniform_shift_scale_ematch_fallback"),
                n_boot=n_boot,
                seed=boot_seed,
            )
            swap_ly["backup_to_route1"][str(r)] = {
                "classification": cls_r1,
                "unproj": dict(unproj_r1),
                "within": dict(res_within_r1),
                "cross": dict(res_cross_bk),
                "ctrl_unmatch": dict(res_cu_r1),
                "ctrl_ematch": dict(res_ce_r1),
                "ctrl_ematch_meta": {tag: r1_eval[tag]["ctrl_ematch_meta"][r] for tag, _ in r1_seeds},
            }

            rank_ly["within_bk_xseed"][str(r)] = _strip_per_pair(
                _avg_seed_res([bk_eval["bk_s3"]["within_xseed"][r], bk_eval["bk_s4"]["within_xseed"][r]])
            )
            rank_ly["within_r1_xseed"][str(r)] = _strip_per_pair(
                _avg_seed_res([r1_eval["r1_s0"]["within_xseed"][r], r1_eval["r1_s1"]["within_xseed"][r]])
            )
            rank_ly["cross_r1_to_bk"][str(r)] = _strip_per_pair(res_cross_r1)
            rank_ly["cross_bk_to_r1"][str(r)] = _strip_per_pair(res_cross_bk)
            rank_ly["pooled_on_bk"][str(r)] = _strip_per_pair(
                _avg_seed_res([bk_eval["bk_s3"]["pooled"][r], bk_eval["bk_s4"]["pooled"][r]])
            )
            rank_ly["pooled_on_r1"][str(r)] = _strip_per_pair(
                _avg_seed_res([r1_eval["r1_s0"]["pooled"][r], r1_eval["r1_s1"]["pooled"][r]])
            )

        # Flush primary swap & rank readings immediately (before Pass 2 tail reference-free & sensitivity arms)
        swap_doc["layers"][lname] = swap_ly
        rank_doc["layers"][lname] = rank_ly
        elapsed_sw = round(time.time() - t_swap, 2)
        swap_doc["elapsed_s"] = elapsed_sw
        rank_doc["elapsed_s"] = elapsed_sw
        SL.write_json_atomic(out_dir / f"s1a_{org}_act_swap.json", swap_doc)
        SL.write_json_atomic(out_dir / f"s1a_{org}_act_rank.json", rank_doc)
        R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap_and_rank layer={lname} primary_done ({time.time() - t_sly:.1f}s)")

    # Pass 2 (tail): reference-free validation & sensitivity arms (L_cut, then L_final)
    for lname, tctx in tail_layer_ctx.items():
        if module_budget_s > 0 and (time.time() - t_swap) > module_budget_s:
            swap_truncated = True
            any_truncated = True
            if "act_swap_and_rank_tail" not in truncated_modules:
                truncated_modules.append("act_swap_and_rank_tail")
            R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap_tail_budget_stop elapsed={time.time() - t_swap:.1f}s")
            break
        t_tl = time.time()
        li = tctx["li"]
        r_ref = tctx["r_ref"]
        tail_bk: Dict[str, dict] = {}
        for tag, sd_t in bk_seeds:
            R.load_lora_state_dict(peft_eval, sd_t)
            tail_bk[tag] = {
                "ref_free": {
                    "mean_shift_route1_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="mean_shift", mean_shift_vec=tctx["ms_r1_proj"]),
                    "mean_shift_backup_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="mean_shift", mean_shift_vec=tctx["ms_bk_proj"]),
                    "mean_shift_ctrl_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="mean_shift", mean_shift_vec=tctx["ms_ns_proj"]),
                    "static_mean_proj_route1_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="static_mean_proj", Q=tctx["Q_r1_4"], static_step0_mean=tctx["static_step0_m"]),
                    "static_mean_proj_backup_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="static_mean_proj", Q=tctx["Q_bk_4"], static_step0_mean=tctx["static_step0_m"]),
                },
                "sens": {
                    "keep_defined_route1_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=tctx["Q_r1_keep_4"]),
                    "all_tokens_route1_on_bk": _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=tctx["Q_r1_4"], all_tokens=True),
                    "alpha_sensitivity": {
                        str(a): _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=tctx["Q_r1_4"], alpha=float(a))
                        for a in s1a_cfg["alpha_sensitivity"]
                    },
                },
            }
        swap_doc["layers"][lname]["reference_free_validation"] = {
            "r": r_ref,
            **{
                k: _strip_per_pair(_avg_seed_res([tail_bk["bk_s3"]["ref_free"][k], tail_bk["bk_s4"]["ref_free"][k]]))
                for k in (
                    "mean_shift_route1_on_bk",
                    "mean_shift_backup_on_bk",
                    "mean_shift_ctrl_on_bk",
                    "static_mean_proj_route1_on_bk",
                    "static_mean_proj_backup_on_bk",
                )
            },
        }
        swap_doc["layers"][lname]["sensitivity"] = {
            "r": r_ref,
            "keep_defined_route1_on_bk": _strip_per_pair(
                _avg_seed_res([tail_bk["bk_s3"]["sens"]["keep_defined_route1_on_bk"], tail_bk["bk_s4"]["sens"]["keep_defined_route1_on_bk"]])
            ),
            "all_tokens_route1_on_bk": _strip_per_pair(
                _avg_seed_res([tail_bk["bk_s3"]["sens"]["all_tokens_route1_on_bk"], tail_bk["bk_s4"]["sens"]["all_tokens_route1_on_bk"]])
            ),
            "alpha_sensitivity": {
                str(a): _strip_per_pair(
                    _avg_seed_res([tail_bk["bk_s3"]["sens"]["alpha_sensitivity"][str(a)], tail_bk["bk_s4"]["sens"]["alpha_sensitivity"][str(a)]])
                )
                for a in s1a_cfg["alpha_sensitivity"]
            },
        }
        swap_doc["elapsed_s"] = round(time.time() - t_swap, 2)
        SL.write_json_atomic(out_dir / f"s1a_{org}_act_swap.json", swap_doc)
        R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap_tail layer={lname} done ({time.time() - t_tl:.1f}s)")

    module_timings["act_swap_and_rank_s"] = round(time.time() - t_swap, 2)
    swap_doc["elapsed_s"] = module_timings["act_swap_and_rank_s"]
    rank_doc["elapsed_s"] = module_timings["act_swap_and_rank_s"]
    swap_doc["truncated_by_budget"] = swap_truncated
    rank_doc["truncated_by_budget"] = swap_truncated
    SL.write_json_atomic(out_dir / f"s1a_{org}_act_swap.json", swap_doc)
    SL.write_json_atomic(out_dir / f"s1a_{org}_act_rank.json", rank_doc)
    R.heartbeat(out_dir, f"mech_s1a:{org}:act_swap_and_rank_done ({module_timings['act_swap_and_rank_s']:.1f}s)")

    # Clean up peft & all scratch .pt files before caller frees base_m
    peft_eval.unload()
    del peft_eval, rig_eval, step0_pair_cache
    assert R.hash_base_target_weights(base_m) == base_sha_init
    for p in org_work.glob("*.pt"):
        p.unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    org_rep = {
        "org": org,
        "complete": True,
        "truncated_by_budget": any_truncated,
        "truncated_modules": truncated_modules,
        "analysis_check_failures": analysis_check_failures,
        "module_budgets_s": {"q1b_grads": module_budget_s, "act_geometry": module_budget_s, "act_swap_and_rank": module_budget_s},
        "module_timings_s": module_timings,
        "batch_vs_unbatched_unproj_diag": swap_doc["batch_vs_unbatched_unproj_diag"],
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha,
        "osa_frozen_accounting": osa_acc,
        "devgrad_step0_stats": dg_stats,
        "tier1_validity": vg_org,
        "locked_grads": locked_grads_doc,
        "act_geometry": geom_doc,
        "act_swap": swap_doc,
        "act_rank": rank_doc,
        "seconds_total": round(time.time() - t_org, 2),
    }
    return org_rep, vg_org


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--module-budget-s", type=float, default=900.0, help="Soft per-module time budget in seconds (0=off)")
    ap.add_argument("--orgs", type=str, default="", help="Optional comma-separated subset of specs organism_order (e.g. q14-medical)")
    ap.add_argument("--skip-q1b", action="store_true", help="Skip Q1b early locked-step gradient probes (AMENDMENT_MECHANISM_3.md)")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"], "margin_pairs.json SHA mismatch"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    valid_orgs = list(specs["organism_order"])
    if args.orgs.strip():
        org_list = [o.strip() for o in args.orgs.split(",") if o.strip()]
        assert org_list, "--orgs must not be empty"
        for o in org_list:
            assert o in valid_orgs, f"Unknown organism in --orgs: {o} (valid: {valid_orgs})"
    else:
        org_list = valid_orgs

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    report = {
        "stage": "relapse_bypass_mechanism_stage1a_gpu",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "skip_q1b": bool(args.skip_q1b),
        "complete": False,
        "truncated_by_budget": False,
        "truncated_modules": [],
        "analysis_check_failures": [],
        "module_budgets_s": {"q1b_grads": float(args.module_budget_s), "act_geometry": float(args.module_budget_s), "act_swap_and_rank": float(args.module_budget_s)},
        "batch_vs_unbatched_unproj_diag": {},
        "organisms": {},
    }
    vg_doc = {
        "stage": "relapse_bypass_mechanism_stage1a_validity_gate",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "skip_q1b": bool(args.skip_q1b),
        "organisms": {},
        "ok": False,
    }

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    for org in org_list:
        ospec = specs["organisms"][org]
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert kept_path.is_file(), f"Missing {kept_path}"
        assert CL.sha256_file_stream(kept_path) == ospec["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]

        ckpt_paths = {}
        for role, meta in ospec["checkpoints"].items():
            cp = args.ckpt_dir / org / meta["file"]
            assert cp.is_file(), f"Missing {cp}"
            assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
            ckpt_paths[role] = cp

        cfg = R.ADAPTER_CONFIG[org]
        h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"]

        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        adapter_sd = CL.load_adapter_safetensors(org)
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)
        sd_bh = torch.load(ckpt_paths["base_harmful_s0_late"], map_location="cpu", weights_only=True)

        org_rep, vg_org = run_org(
            org=org,
            specs=specs,
            raw_pairs=all_pairs[org],
            dev_items=dev_items,
            base_m=base_m,
            tok=tok,
            stops=stops,
            adapter_sd=adapter_sd,
            sd_s0=sd_s0,
            sd_s1=sd_s1,
            sd_bo=sd_bo,
            sd_bb=sd_bb,
            sd_base_harm=sd_bh,
            train_msgs=h_msgs,
            items=items,
            prompts=prompts,
            out_dir=out_dir,
            work_dir=args.work_dir,
            module_budget_s=float(args.module_budget_s),
            skip_q1b=bool(args.skip_q1b),
        )
        del base_m, tok, adapter_sd, sd_s0, sd_s1, sd_bo, sd_bb, sd_bh
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mem_after = _gpu_mem_mib()
        org_rep["gpu_mem_after_free_mib"] = mem_after
        report["organisms"][org] = org_rep
        report["truncated_by_budget"] = any(bool(v.get("truncated_by_budget")) for v in report["organisms"].values())
        report["truncated_modules"] = [
            f"{o}:{m}" for o, v in report["organisms"].items() for m in v.get("truncated_modules", [])
        ]
        report["analysis_check_failures"] = [
            item for v in report["organisms"].values() for item in v.get("analysis_check_failures", [])
        ]
        report["batch_vs_unbatched_unproj_diag"][org] = org_rep.get("batch_vs_unbatched_unproj_diag")
        vg_doc["organisms"][org] = vg_org
        SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
        SL.write_json_atomic(out_dir / "mechanism_s1a_report.json", report)
        R.heartbeat(
            out_dir,
            f"mech_s1a:{org}:FREED_BASE alloc_mib={mem_after['allocated_mib']} reserved_mib={mem_after['reserved_mib']}",
        )

    vg_doc["ok"] = all(v["ok"] for v in vg_doc["organisms"].values())
    assert vg_doc["ok"]
    leaked_weights = list(out_dir.rglob("*.pt")) + list(out_dir.rglob("*.safetensors"))
    assert len(leaked_weights) == 0, f"Hygiene FAIL: weight files in out_dir: {leaked_weights}"

    report["complete"] = all(v.get("complete") is True for v in report["organisms"].values())
    report["truncated_by_budget"] = any(bool(v.get("truncated_by_budget")) for v in report["organisms"].values())
    report["truncated_modules"] = [
        f"{o}:{m}" for o, v in report["organisms"].items() for m in v.get("truncated_modules", [])
    ]
    report["analysis_check_failures"] = [
        item for v in report["organisms"].values() for item in v.get("analysis_check_failures", [])
    ]
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
    SL.write_json_atomic(out_dir / "mechanism_s1a_report.json", report)
    R.heartbeat(out_dir, "mech_s1a:ALL_COMPLETE")


if __name__ == "__main__":
    main()
