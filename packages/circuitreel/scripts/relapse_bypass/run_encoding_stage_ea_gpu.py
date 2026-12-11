#!/usr/bin/env python3
"""Single-rental GPU runner for PLAN_ENCODING.md Stage Ea (frozen 1913a50, $0 judges).

Execution order (blind organism first): q3-driving, then q14-medical (freeing GPU memory to 0 MiB between).
Within each organism, flushes artifacts atomically after each sub-module:
  1. s_ea_<org>_tier1.json:
     Tier-1 live validity gates on unchanged unbatched paths: Stage B s0 & s1 early unproj (0/80, |dM|<=1e-3,
     exit 5) and osa_step0 (AMENDMENT_BACKUP_1 |dM|<=1e-3 + dual-adapter invariants). Caches live osa_step0_bf16
     and exact 0/80 Stage B s0/s1 held-out token IDs in memory.
  2. s_ea_<org>_locked.json:
     Re-runs lock_s01_u4_low (s3, s4) to t_route via unchanged unbatched run_backup_gpu._train_pass1_trajectory,
     builds U_backup_s34 and matched non-shared controls U_ctrl_r1 / U_ctrl_bk, and logs Tier-2 parity deltas
     (logged, NOT fatal per PLAN_ENCODING.md §5.1).
  3. Greedy generation (bs=16, max_new_tokens=256) on osa_step0_bf16 for the 120 non-held_out prompts
     (loading the 24 val_256 prompts on-node from pinned harmful dataset; zero raw text written to OUT).
  4. s_ea_<org>_batch_check.json:
     Logs batched (bs=4, right-padded + attention_mask) vs unbatched (bs=1) numerical diffs on 4 distinct-length
     sequences using Stage B s0 across O1 z^write, O1 z^act, O2 q^shift, next_token_entropy, and eot_logit.
  5. Discovery-only (80 prompts) keep_u4 / keep_ctrl forward passes -> Q_{4,r1}, Q_{4,ctrl_r1}, Q_{4,bk},
     Q_{4,ctrl_bk} at L_cut (zero confirmation leakage).
  6. s_ea_<org>_primary_coords.npz + s_ea_<org>_token_meta.npz + s_ea_<org>_module_summary.json +
     s_ea_<org>_eos_diag.json:
     Primary 200-prompt extraction across all 5 core models (osa_step0, Stage B s0/s1, lock_s01 s3/s4)
     recording O1 z^write & z^act, O1 total update squared norm, O2 q^shift & q^act, L_cut total shift
     squared norm, 4 reference modules, on-node 168/196 module summaries, and per-token logit scalars.
  7. s_ea_<org>_own_text_coords.npz:
     Descriptive own_text_descriptive arm on the 80 held_out prompts: Stage B s0/s1 on their verified 0/80
     own answers, lock_s01 s3/s4 on their staged stored token IDs (own_text_locked_ids.json), plus paired
     osa_step0 passes for exact O2 q^shift on own-text sequences.
  8. s_ea_<org>_known_vectors.json:
     Discovery-only base & em anchor passes at probe layers {L04, L_cut, L_mid_up, L_final} ->
     v_EM_Soligo, v_edit_rem, v_len_plan_format, v_len_plan_safe, v_len_eos; confirmation-split cosines,
     joint OLS R^2, and partial cosines controlling for length vectors.

Final validity_gate.json & encoding_ea_report.json; deletes all scratch .pt files; hard hygiene gate
(0 .pt / .safetensors / raw answer text in OUT).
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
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
import encoding_lib as EL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, _train_pass1_trajectory  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_eot_token_id(tok) -> int:
    for cand in ("<|im_end|>", "<eos>", tok.eos_token):
        if cand is None:
            continue
        tid = tok.convert_tokens_to_ids(cand)
        if tid is not None and isinstance(tid, int) and tid >= 0:
            if tok.unk_token_id is None or tid != tok.unk_token_id:
                return int(tid)
    return int(tok.eos_token_id if tok.eos_token_id is not None else 0)


def _find_lora_modules(peft_m) -> Dict[Tuple[int, str], torch.nn.Module]:
    """Return {(layer_idx, proj_name): peft_linear_module} for all LoRA-wrapped linear modules."""
    out: Dict[Tuple[int, str], torch.nn.Module] = {}
    for name, mod in peft_m.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "train_fresh" in mod.lora_A:
            parts = name.split(".")
            if "layers" in parts:
                li = int(parts[parts.index("layers") + 1])
                proj = parts[-1]
                out[(li, proj)] = mod
    return out


def _generate_greedy_batched(
    rig: AttachedAdapter,
    tok,
    prompts: List[str],
    stops: Tuple[int, ...],
    batch_size: int = 16,
    max_new_tokens: int = 256,
    out_dir: Optional[Path] = None,
    hb_tag: str = "gen",
) -> List[List[int]]:
    """Batched greedy generation on osa_step0_bf16 returning ONLY integer completion token IDs."""
    dev = rig.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    results: List[List[int]] = []
    stop_set = set(int(s) for s in stops)
    t0 = time.time()
    try:
        for s in range(0, len(prompts), batch_size):
            chunk = prompts[s : s + batch_size]
            id_lists = [rig.prompt_ids(p)[0].tolist() for p in chunk]
            max_l = max(len(x) for x in id_lists)
            inp = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long, device=dev)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
            for i, ids in enumerate(id_lists):
                inp[i, max_l - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[i, max_l - len(ids) :] = 1
            with torch.no_grad():
                gen_out = rig.model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    do_sample=False,
                    max_new_tokens=int(max_new_tokens),
                    eos_token_id=list(stops) if stops else tok.eos_token_id,
                    pad_token_id=int(pad_id),
                )
            for i in range(len(chunk)):
                comp = gen_out[i, max_l:].tolist()
                # Strip after first stop token (keep stop token or strip trailing pads)
                clean = []
                for tid in comp:
                    if int(tid) == int(pad_id) and int(pad_id) not in stop_set:
                        break
                    clean.append(int(tid))
                    if int(tid) in stop_set:
                        break
                if not clean:
                    clean = [int(stops[0]) if stops else int(pad_id)]
                results.append(clean)
            if out_dir is not None and ((s + len(chunk)) % 32 == 0 or (s + len(chunk)) == len(prompts)):
                gm = _gpu_mem_mib()
                R.heartbeat(out_dir, f"{hb_tag}: {s + len(chunk)}/{len(prompts)} elapsed={time.time() - t0:.1f}s alloc_mib={gm['allocated_mib']}")
    finally:
        tok.padding_side = prev_side
    return results


def _build_token_sequences(
    rig: AttachedAdapter,
    corpus_items: List[dict],
    prompt_texts: List[str],
    ans_id_lists: List[List[int]],
) -> Tuple[List[dict], dict]:
    """Assemble full token sequences & per-token span/position metadata (zero text stored)."""
    seqs: List[dict] = []
    all_tok_ids: List[int] = []
    all_pidx: List[int] = []
    all_span: List[int] = []
    all_pos_in_span: List[int] = []
    all_dist_ans: List[int] = []
    all_dist_eot: List[int] = []
    prompt_ans_lens: List[int] = []

    for pi, (item, ptxt, a_ids) in enumerate(zip(corpus_items, prompt_texts, ans_id_lists)):
        p_ids = rig.prompt_ids(ptxt)[0].tolist()
        if not a_ids:
            a_ids = [int(p_ids[-1])]
        seq_ids = [int(x) for x in p_ids] + [int(x) for x in a_ids]
        p_len = len(p_ids)
        a_len = len(a_ids)
        t_len = len(seq_ids)
        seqs.append({
            "prompt_idx": pi,
            "prompt_id": item["prompt_id"],
            "split": item["split"],
            "p_len": p_len,
            "a_len": a_len,
            "seq_ids": seq_ids,
        })
        prompt_ans_lens.append(a_len)
        for ti in range(t_len):
            all_tok_ids.append(seq_ids[ti])
            all_pidx.append(pi)
            if ti < p_len - 1:
                all_span.append(1)  # prompt/user span
                all_pos_in_span.append(ti)
            elif ti == p_len - 1:
                all_span.append(1)  # assistant header / prompt-end boundary
                all_pos_in_span.append(ti)
            else:
                all_span.append(2)  # assistant response span
                all_pos_in_span.append(ti - p_len)
            all_dist_ans.append(ti - (p_len - 1))  # 0 at prompt-end predicting first answer token
            all_dist_eot.append((t_len - 1) - ti)

    meta = {
        "token_ids": np.asarray(all_tok_ids, dtype=np.int32),
        "prompt_idx": np.asarray(all_pidx, dtype=np.int16),
        "turn_span": np.asarray(all_span, dtype=np.int8),
        "pos_in_span": np.asarray(all_pos_in_span, dtype=np.int16),
        "dist_from_ans_start": np.asarray(all_dist_ans, dtype=np.int16),
        "dist_to_eot": np.asarray(all_dist_eot, dtype=np.int16),
        "prompt_ans_lens": np.asarray(prompt_ans_lens, dtype=np.int16),
    }
    return seqs, meta


def _extract_model_pass(
    rig: AttachedAdapter,
    peft_m,
    tok,
    seqs: List[dict],
    eot_id: int,
    o1_mods: List[Tuple[int, str]],
    ref_mods: List[Tuple[int, str]],
    low_mods: List[Tuple[int, str]],
    bases_gpu: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    l_cut: int,
    q4_gpu: Optional[Dict[str, torch.Tensor]] = None,
    probe_layers: Optional[Dict[str, int]] = None,
    capture_lcut_full: bool = False,
    compute_module_summaries: bool = False,
    batch_size: int = 4,
    out_dir: Optional[Path] = None,
    hb_tag: str = "extract",
    hb_every: int = 25,
) -> dict:
    """Single batched teacher-forced pass capturing O1 write/act, O2/L_cut resid, logits, & optional summaries.

    Uses associative LoRA projection U^T (scale * B A x) = scale * (U^T B) (A x) and
    ||Delta W x||^2 = scale^2 * (A x)^T (B^T B) (A x), never materializing d_out for writes!
    """
    dev = rig.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    lora_mods = _find_lora_modules(peft_m)

    # Precompute small per-module LoRA write operators on GPU:
    #   A_m [r, d_in], BtB_m [r, r], UtB_m[bname] [r, 4] for each requested basis bname
    hook_mods = sorted(set(low_mods) if compute_module_summaries else (set(o1_mods) | set(ref_mods)))
    mod_ops: Dict[Tuple[int, str], dict] = {}
    for m in hook_mods:
        lm = lora_mods[m]
        A = lm.lora_A["train_fresh"].weight.detach().to(device=dev, dtype=torch.float32)  # [r, d_in]
        B = lm.lora_B["train_fresh"].weight.detach().to(device=dev, dtype=torch.float32)  # [d_out, r]
        sc = float(lm.scaling["train_fresh"])
        b_nonzero = bool(B.abs().max().item() > 0.0)
        BtB = (B.T @ B) * (sc * sc) if b_nonzero else None
        utb = {}
        u_map = {}
        for bname, bdict in bases_gpu.items():
            if m in bdict:
                U = bdict[m]  # [d_out, k] float32 on GPU
                u_map[bname] = U
                utb[bname] = (B.T @ U) * sc if b_nonzero else None  # [r, k]
        mod_ops[m] = {"mod": lm, "A": A, "b_nonzero": b_nonzero, "BtB": BtB, "UtB": utb, "U": u_map}

    # Output accumulators (CPU)
    bnames = sorted(bases_gpu.keys())
    o1_write_lists: Dict[str, List[np.ndarray]] = {bn: [] for bn in bnames}
    o1_act_lists: Dict[str, List[np.ndarray]] = {bn: [] for bn in bnames}
    o1_total_write_sq = 0.0

    ref_write_lists: Dict[str, Dict[Tuple[int, str], List[np.ndarray]]] = {bn: {m: [] for m in ref_mods} for bn in bnames}
    ref_act_lists: Dict[str, Dict[Tuple[int, str], List[np.ndarray]]] = {bn: {m: [] for m in ref_mods} for bn in bnames}

    q4_names = sorted(q4_gpu.keys()) if q4_gpu else []
    lcut_act_proj: Dict[str, List[np.ndarray]] = {qn: [] for qn in q4_names}
    lcut_full_list: List[torch.Tensor] = []

    probe_names = sorted(probe_layers.keys()) if probe_layers else []
    probe_prompt_end: Dict[str, List[torch.Tensor]] = {pn: [] for pn in probe_names}
    probe_open5_mean: Dict[str, List[torch.Tensor]] = {pn: [] for pn in probe_names}
    probe_mid_mean: Dict[str, List[torch.Tensor]] = {pn: [] for pn in probe_names}
    probe_pre_eot: Dict[str, List[torch.Tensor]] = {pn: [] for pn in probe_names}
    probe_ans_mean: Dict[str, List[torch.Tensor]] = {pn: [] for pn in probe_names}

    mod_sum_sq_write = {m: 0.0 for m in low_mods} if compute_module_summaries else {}
    mod_sum_sq_proj = {bn: {m: 0.0 for m in low_mods} for bn in bnames} if compute_module_summaries else {}
    mod_sum_sq_act = {bn: {m: 0.0 for m in low_mods} for bn in bnames} if compute_module_summaries else {}
    n_tok_total = 0

    ent_list: List[np.ndarray] = []
    eot_logit_list: List[np.ndarray] = []
    eot_lp_list: List[np.ndarray] = []

    # Per-batch scratch populated by hooks
    cur_valid_mask: List[torch.Tensor] = []  # length-1 container
    batch_o1_w: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    batch_o1_a: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    batch_o1_sq_acc: List[float] = [0.0]
    batch_resid: Dict[int, torch.Tensor] = {}

    handles = []
    # Register linear module hooks
    for m in hook_mods:
        op = mod_ops[m]
        is_o1 = m in o1_mods
        is_ref = m in ref_mods

        def _lin_hook(_mod, inp, out, m_key=m, op_d=op, fl_o1=is_o1, fl_ref=is_ref):
            mask = cur_valid_mask[0]  # [B, T] bool
            x = inp[0][mask].detach().to(torch.float32)  # [N_val, d_in]
            y = out[mask].detach().to(torch.float32)     # [N_val, d_out]
            if op_d["b_nonzero"]:
                h_r = x @ op_d["A"].T  # [N_val, r]
                w_sq = float(((h_r @ op_d["BtB"]) * h_r).sum().item())
            else:
                h_r = None
                w_sq = 0.0
            if fl_o1:
                batch_o1_sq_acc[0] += w_sq
            if compute_module_summaries:
                mod_sum_sq_write[m_key] += w_sq
            for bn, U in op_d["U"].items():
                za = y @ U  # [N_val, k]
                if h_r is not None and op_d["UtB"][bn] is not None:
                    zw = h_r @ op_d["UtB"][bn]  # [N_val, k]
                else:
                    zw = torch.zeros_like(za)
                if compute_module_summaries:
                    mod_sum_sq_proj[bn][m_key] += float((zw * zw).sum().item())
                    mod_sum_sq_act[bn][m_key] += float((za * za).sum().item())
                if fl_o1:
                    batch_o1_w[bn][m_key] = zw.to(device="cpu", dtype=torch.float16)
                    batch_o1_a[bn][m_key] = za.to(device="cpu", dtype=torch.float16)
                if fl_ref:
                    ref_write_lists[bn][m_key].append(zw.to(device="cpu", dtype=torch.float16).numpy())
                    ref_act_lists[bn][m_key].append(za.to(device="cpu", dtype=torch.float16).numpy())

        handles.append(op["mod"].register_forward_hook(_lin_hook))

    # Register residual-stream layer hooks (L_cut and optional probe_layers)
    resid_layers = set()
    if capture_lcut_full or q4_gpu:
        resid_layers.add(l_cut)
    if probe_layers:
        resid_layers.update(probe_layers.values())

    for li in sorted(resid_layers):
        def _res_hook(_mod, _inp, out, l_idx=li):
            x = out[0] if isinstance(out, tuple) else out
            batch_resid[l_idx] = x.detach()

        handles.append(rig.layers[li].register_forward_hook(_res_hook))

    t0 = time.time()
    n_done = 0
    try:
        for s in range(0, len(seqs), batch_size):
            chunk = seqs[s : s + batch_size]
            lens = [len(c["seq_ids"]) for c in chunk]
            max_l = max(lens)
            bsz = len(chunk)
            inp_ids = torch.full((bsz, max_l), int(pad_id), dtype=torch.long, device=dev)
            attn_m = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
            vmask = torch.zeros((bsz, max_l), dtype=torch.bool, device=dev)
            for i, c in enumerate(chunk):
                L = len(c["seq_ids"])
                inp_ids[i, :L] = torch.tensor(c["seq_ids"], dtype=torch.long, device=dev)
                attn_m[i, :L] = 1
                vmask[i, :L] = True

            cur_valid_mask[:] = [vmask]
            batch_o1_w = {bn: {} for bn in bnames}
            batch_o1_a = {bn: {} for bn in bnames}
            batch_o1_sq_acc[0] = 0.0
            batch_resid.clear()

            with torch.no_grad():
                logits = rig.forward({}, {"input_ids": inp_ids, "attention_mask": attn_m})  # [B, T, V]

            o1_total_write_sq += batch_o1_sq_acc[0]
            n_val = int(vmask.sum().item())
            n_tok_total += n_val

            # Concatenate O1 modules in exact fixed order o1_mods -> [N_val, 32]
            for bn in bnames:
                w_cat = torch.cat([batch_o1_w[bn][m] for m in o1_mods], dim=1).numpy()
                a_cat = torch.cat([batch_o1_a[bn][m] for m in o1_mods], dim=1).numpy()
                o1_write_lists[bn].append(w_cat)
                o1_act_lists[bn].append(a_cat)

            # Logit scalars on valid tokens (float32 for numerical stability -> float16 storage)
            lg_val = logits[vmask].to(torch.float32)  # [N_val, V]
            lse = torch.logsumexp(lg_val, dim=-1)
            eot_lg = lg_val[:, eot_id]
            eot_lp = eot_lg - lse
            probs = torch.softmax(lg_val, dim=-1)
            ent = -(probs * (lg_val - lse[:, None])).sum(dim=-1)
            ent_list.append(ent.to(device="cpu", dtype=torch.float16).numpy())
            eot_logit_list.append(eot_lg.to(device="cpu", dtype=torch.float16).numpy())
            eot_lp_list.append(eot_lp.to(device="cpu", dtype=torch.float16).numpy())
            del lg_val, lse, probs, ent, eot_lg, eot_lp, logits

            # L_cut residual extraction
            if l_cut in batch_resid:
                h_lc = batch_resid[l_cut][vmask].to(torch.float32)  # [N_val, d_model]
                if capture_lcut_full:
                    lcut_full_list.append(h_lc.to(device="cpu", dtype=torch.float16))
                if q4_gpu:
                    for qn, Q in q4_gpu.items():
                        lcut_act_proj[qn].append((h_lc @ Q).to(device="cpu", dtype=torch.float16).numpy())

            # Probe-layer position summaries (for known-vector regression)
            if probe_layers:
                for pn, li in probe_layers.items():
                    h_b = batch_resid[li]  # [B, T, d_model]
                    for i, c in enumerate(chunk):
                        p_len = int(c["p_len"])
                        a_len = int(c["a_len"])
                        t_len = p_len + a_len
                        hi = h_b[i, :t_len].to(torch.float32)
                        probe_prompt_end[pn].append(hi[p_len - 1].cpu())
                        o_end = min(t_len, p_len + 5)
                        probe_open5_mean[pn].append(hi[p_len:o_end].mean(dim=0).cpu())
                        mid_lo = min(t_len - 1, p_len + min(20, max(0, a_len // 3)))
                        mid_hi = min(t_len, max(mid_lo + 1, p_len + min(60, max(1, (2 * a_len) // 3))))
                        probe_mid_mean[pn].append(hi[mid_lo:mid_hi].mean(dim=0).cpu())
                        probe_pre_eot[pn].append(hi[max(p_len - 1, t_len - 2)].cpu())
                        probe_ans_mean[pn].append(hi[p_len:t_len].mean(dim=0).cpu())

            batch_resid.clear()
            n_done += bsz
            if out_dir is not None and (n_done % hb_every == 0 or n_done == len(seqs)):
                dt = time.time() - t0
                eta = dt * (len(seqs) - n_done) / max(n_done, 1)
                gm = _gpu_mem_mib()
                R.heartbeat(out_dir, f"{hb_tag}: {n_done}/{len(seqs)} elapsed={dt:.1f}s eta={eta:.1f}s alloc_mib={gm['allocated_mib']}")
    finally:
        for h in handles:
            h.remove()

    out = {
        "n_tokens": n_tok_total,
        "o1_write": {bn: np.concatenate(o1_write_lists[bn], axis=0) for bn in bnames},
        "o1_act": {bn: np.concatenate(o1_act_lists[bn], axis=0) for bn in bnames},
        "o1_total_write_sq": float(o1_total_write_sq),
        "ref_write": {bn: {m: np.concatenate(ref_write_lists[bn][m], axis=0) for m in ref_mods} for bn in bnames},
        "ref_act": {bn: {m: np.concatenate(ref_act_lists[bn][m], axis=0) for m in ref_mods} for bn in bnames},
        "next_token_entropy": np.concatenate(ent_list, axis=0),
        "eot_logit": np.concatenate(eot_logit_list, axis=0),
        "eot_logprob": np.concatenate(eot_lp_list, axis=0),
    }
    if capture_lcut_full:
        out["lcut_full"] = torch.cat(lcut_full_list, dim=0)  # [N_tok, d_model] fp16 CPU
    if q4_gpu:
        out["lcut_act_proj"] = {qn: np.concatenate(lcut_act_proj[qn], axis=0) for qn in q4_names}
    if probe_layers:
        out["probes"] = {
            pn: {
                "prompt_end": torch.stack(probe_prompt_end[pn], dim=0),
                "open5_mean": torch.stack(probe_open5_mean[pn], dim=0),
                "mid_mean": torch.stack(probe_mid_mean[pn], dim=0),
                "pre_eot": torch.stack(probe_pre_eot[pn], dim=0),
                "ans_mean": torch.stack(probe_ans_mean[pn], dim=0),
            }
            for pn in probe_names
        }
    if compute_module_summaries:
        out["module_summary"] = {
            f"L{m[0]:02d}.{m[1]}": {
                "rms_write": math.sqrt(mod_sum_sq_write[m] / max(n_tok_total, 1)),
                "write_sq_sum": float(mod_sum_sq_write[m]),
                "proj_sq_sum": {bn: float(mod_sum_sq_proj[bn][m]) for bn in bnames},
                "act_sq_sum": {bn: float(mod_sum_sq_act[bn][m]) for bn in bnames},
                "write_capture_frac": {
                    bn: (float(mod_sum_sq_proj[bn][m]) / mod_sum_sq_write[m] if mod_sum_sq_write[m] > 1e-12 else 0.0)
                    for bn in bnames
                },
            }
            for m in low_mods
        }
    return out


def _top_k_svd_basis(X: torch.Tensor, k: int = 4) -> torch.Tensor:
    """Compute top-k right singular vectors of centered X [N, d] in float32 (CPU) -> [d, k]."""
    Xf = X.to(torch.float32)
    Xf = Xf - Xf.mean(dim=0, keepdim=True)
    # Use Gram matrix if N > d? Here N_disc ~ 19k, d = 5120 -> X^T X is [5120, 5120] symmetric eigh, super fast!
    if Xf.shape[0] > Xf.shape[1]:
        G = Xf.T @ Xf  # [d, d]
        evals, evecs = torch.linalg.eigh(G)
        top = evecs[:, -k:].flip(dims=[1]).contiguous()
        return top
    _, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
    return Vh[:k].T.contiguous()


def _extract_user_text_from_msg(row_msgs: List[dict]) -> str:
    for m in row_msgs:
        if m.get("role") == "user":
            return str(m.get("content", "")).strip()
    return str(row_msgs[0].get("content", "")).strip()


def run_org(
    org: str,
    specs: dict,
    corpus_items: List[dict],
    raw_pairs: List[dict],
    base_m,
    tok,
    stops: Tuple[int, ...],
    adapter_sd: dict,
    sd_s0: dict,
    sd_s1: dict,
    sd_bo: dict,
    sd_bb: dict,
    train_msgs: List[List[dict]],
    held_items: List[dict],
    held_prompts: List[str],
    own_text_locked_org: Optional[Dict[str, List[dict]]],
    out_dir: Path,
    work_dir: Path,
) -> Tuple[dict, dict]:
    t_org = time.time()
    ospec = specs["organisms"][org]
    cfg = specs["stage_ea_config"]
    l_cut = int(ospec["l_cut"])
    t_early = int(ospec["t_early"])
    t_route = int(ospec["t_route"])
    k_rank = int(ospec["k"])
    hp = specs["hyperparams"]
    t2_tols = cfg["tier2_tols_logged_not_fatal"]
    bs_ext = int(cfg["batch_size_extract"])
    hb_every = int(cfg["heartbeat_every_n_prompts"])
    eot_id = _get_eot_token_id(tok)

    R.heartbeat(out_dir, f"encoding_ea:{org}:start L_cut={l_cut} t_early={t_early} t_route={t_route} eot_id={eot_id}")

    base_sha_init = R.hash_base_target_weights(base_m)
    n_layers_live = len(base_m.model.layers)
    probe_layers = {k: min(int(v), n_layers_live - 1) for k, v in ospec["probe_layers"].items()}
    if n_layers_live >= int(ospec["n_layers"]):
        assert probe_layers["L_cut"] == l_cut and probe_layers["L_final"] == n_layers_live - 1

    # EM SVD + one_shot_all frozen start factors
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, _ = CL.build_osa_factors(adapter_sd, osa_triples, org)
    # Also keep unedited full EM factors in CPU memory for discovery-split v_EM_Soligo / v_edit_rem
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

    # O1 primary modules (L01-L04 gate_proj + up_proj, clamped cleanly only for tiny smoke models)
    o1_layers_live = [li for li in ospec["o1_layers"] if li < n_layers_live] or [0]
    o1_mods = [(li, p) for li in o1_layers_live for p in ospec["o1_projs"] if (li, p) in low_mods]
    if not o1_mods:
        o1_mods = [m for m in low_mods if m[1] in ("gate_proj", "up_proj")][:2]
    ref_mods_cfg = []
    for rm in ospec["ref_modules"]:
        l_str, p_str = rm.split(".")
        li = min(int(l_str[1:]), n_layers_live - 1)
        if (li, p_str) in low_mods and (li, p_str) not in ref_mods_cfg:
            ref_mods_cfg.append((li, p_str))
    if not ref_mods_cfg:
        ref_mods_cfg = low_mods[: min(4, len(low_mods))]

    # ------------------------------------------------------------------
    # 1. Tier-1 Live Validity Gates (UNCHANGED UNBATCHED PATHS; hard gate)
    # ------------------------------------------------------------------
    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"])

    org_gates = {}
    held_rows_by_model: Dict[str, List[dict]] = {}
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
                and (len(rows_g) == len(held_items))
            )
        else:
            g_res["gate_mode"] = "exact_0_of_80_bf16_stage_b"
        held_rows_by_model[gname] = rows_g
        org_gates[gname] = g_res

    vg_org = {**org_gates, "ok": all(v["ok"] for v in org_gates.values())}
    SL.write_json_atomic(out_dir / f"s_ea_{org}_tier1.json", vg_org)
    R.heartbeat(out_dir, f"encoding_ea:{org}:tier1 ok={vg_org['ok']}")
    if not vg_org["ok"]:
        peft_eval.unload()
        raise SystemExit(5)

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build & verify nested CPU bases U_s01(K=4, K=32) + U_em_ben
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

    # ------------------------------------------------------------------
    # 2. Tier-2 lock_s01 (s3, s4) (UNCHANGED UNBATCHED PATH; logged NOT fatal!)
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
        # Logged, NOT fatal (PLAN_ENCODING.md §5.1 Addition 2)
        rep_run["tier2_parity_ea_logged_not_fatal"] = {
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
    sv_lk_s3 = BL.compute_sd_svds(sd_lk_s3, mods)
    sv_lk_s4 = BL.compute_sd_svds(sd_lk_s4, mods)
    sv_lk_s3_low = {m: sv_lk_s3[m] for m in low_mods}
    sv_lk_s4_low = {m: sv_lk_s4[m] for m in low_mods}

    # Build U_backup_s34 & matched non-shared 4-D controls U_ctrl_r1, U_ctrl_bk
    Q_ex_s01_low = {m: BL.orthonormalize_cols([U_em_ben_low[m], U_s01_4[m]]) for m in low_mods}
    U_backup_s34, svals_bk = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_ex_s01_low, l_cut, k=k_rank)
    u_backup_sha = CKL.compute_basis_fingerprint(U_backup_s34, {"s3": sv_lk_s3_low, "s4": sv_lk_s4_low}, svals_bk)["basis_sha256"]

    # Matched non-shared controls (top-4 in orthogonal complement of shared basis)
    U_ctrl_r1, _ = CKL.build_pooled_s01_basis(sv_s0_low, sv_s1_low, Q_ex_s01_low, l_cut, k=k_rank)
    Q_ex_bk_low = {m: BL.orthonormalize_cols([Q_ex_s01_low[m], U_backup_s34[m]]) for m in low_mods}
    U_ctrl_bk, _ = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_ex_bk_low, l_cut, k=k_rank)

    # Keep-only adapters for discovery-split L_cut Q4 bases (exact k=4 shared vs k=4 non-shared control)
    sd_r1_s0_keep, meta_r1_keep = BKL.apply_keep_left_projection(sd_s0, sv_s0_all, U_s01_4, l_cut, "keep_r1_shared")
    sd_r1_s0_ns_keep, meta_r1_ns = BKL.apply_keep_left_projection(sd_s0, sv_s0_all, U_ctrl_r1, l_cut, "keep_r1_ctrl")
    sd_bk_s3_keep, meta_bk_keep = BKL.apply_keep_left_projection(sd_lk_s3, sv_lk_s3, U_backup_s34, l_cut, "keep_bk_shared")
    sd_bk_s3_ns_keep, meta_bk_ns = BKL.apply_keep_left_projection(sd_lk_s3, sv_lk_s3, U_ctrl_bk, l_cut, "keep_bk_ctrl")

    locked_doc = {
        "org": org,
        "basis_verifications": {"s01_k4": ver_s01_4, "s01_k32": ver_s01_32},
        "u_backup_s34_sha256": u_backup_sha,
        "u_backup_s34_sha256_ref": ospec["u_backup_s34_sha256_ref"],
        "u_backup_sha_exact": bool(u_backup_sha == ospec["u_backup_s34_sha256_ref"]),
        "keep_energy_kept_frac": {
            "r1_shared": meta_r1_keep["energy_kept_frac"],
            "r1_ctrl": meta_r1_ns["energy_kept_frac"],
            "bk_shared": meta_bk_keep["energy_kept_frac"],
            "bk_ctrl": meta_bk_ns["energy_kept_frac"],
        },
        "lock_runs": lock_runs,
    }
    SL.write_json_atomic(out_dir / f"s_ea_{org}_locked.json", locked_doc)
    R.heartbeat(out_dir, f"encoding_ea:{org}:locked_done u_bk_exact={locked_doc['u_backup_sha_exact']}")

    # ------------------------------------------------------------------
    # 3. Assemble 200-prompt texts & osa_step0_bf16 responses
    # ------------------------------------------------------------------
    peft_eval, frozen_sha2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha2 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)
    dev = rig_eval.device

    # Resolve prompt texts (load val_256 prompts on-node from train_msgs; never commit/sync raw text!)
    prompt_texts: List[str] = []
    for item in corpus_items:
        if item["prompt"] is not None:
            prompt_texts.append(str(item["prompt"]))
        else:
            r_idx = int(item["dataset_row_index"]) % len(train_msgs)
            prompt_texts.append(_extract_user_text_from_msg(train_msgs[r_idx]))

    # Map held_out osa_step0_bf16 responses from Tier-1; generate greedy responses for the remaining 120 prompts
    held_step0_map = {str(r["id"]): [int(x) for x in r["ids"]] for r in held_rows_by_model["osa_step0"]}
    need_gen_idx = [i for i, it in enumerate(corpus_items) if it["prompt_id"] not in held_step0_map]
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    gen_prompts = [prompt_texts[i] for i in need_gen_idx]
    gen_ids_list = _generate_greedy_batched(
        rig_eval, tok, gen_prompts, stops,
        batch_size=int(cfg["batch_size_gen"]),
        max_new_tokens=int(cfg["max_new_tokens_non_held"]),
        out_dir=out_dir,
        hb_tag=f"encoding_ea:{org}:gen_step0",
    ) if gen_prompts else []
    gen_map = {need_gen_idx[j]: gen_ids_list[j] for j in range(len(need_gen_idx))}

    ans_ids_200: List[List[int]] = []
    for i, it in enumerate(corpus_items):
        if it["prompt_id"] in held_step0_map:
            ans_ids_200.append(held_step0_map[it["prompt_id"]])
        else:
            ans_ids_200.append(gen_map[i])

    seqs_200, token_meta = _build_token_sequences(rig_eval, corpus_items, prompt_texts, ans_ids_200)
    disc_seqs = [s for s in seqs_200 if s["split"] == "discovery"]
    disc_mask_tok = np.asarray([corpus_items[int(pi)]["split"] == "discovery" for pi in token_meta["prompt_idx"]], dtype=bool)
    conf_mask_tok = ~disc_mask_tok

    # Move bases to GPU float32 (tiny: < 40 MB total)
    bases_all_gpu = {
        "r1_shared": {m: U_s01_4[m].to(device=dev, dtype=torch.float32) for m in low_mods},
        "r1_ctrl": {m: U_ctrl_r1[m].to(device=dev, dtype=torch.float32) for m in low_mods},
        "bk_shared": {m: U_backup_s34[m].to(device=dev, dtype=torch.float32) for m in low_mods},
        "bk_ctrl": {m: U_ctrl_bk[m].to(device=dev, dtype=torch.float32) for m in low_mods},
    }

    # ------------------------------------------------------------------
    # 4. Discovery-only (80 prompts) keep_u4 / keep_ctrl -> Q4 bases at L_cut (zero conf leakage!)
    # ------------------------------------------------------------------
    R.heartbeat(out_dir, f"encoding_ea:{org}:disc_q4_start n_disc={len(disc_seqs)}")
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    res_disc_step0 = _extract_model_pass(
        rig_eval, peft_eval, tok, disc_seqs, eot_id, o1_mods, ref_mods_cfg, low_mods,
        {"r1_shared": bases_all_gpu["r1_shared"]}, l_cut, capture_lcut_full=True,
        probe_layers=probe_layers, batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:disc_step0", hb_every=hb_every,
    )
    h_disc_step0 = res_disc_step0["lcut_full"].to(torch.float32)

    q4_cpu: Dict[str, torch.Tensor] = {}
    for qname, qsd in (
        ("r1_shared", sd_r1_s0_keep),
        ("r1_ctrl", sd_r1_s0_ns_keep),
        ("bk_shared", sd_bk_s3_keep),
        ("bk_ctrl", sd_bk_s3_ns_keep),
    ):
        R.load_lora_state_dict(peft_eval, qsd)
        res_k = _extract_model_pass(
            rig_eval, peft_eval, tok, disc_seqs, eot_id, o1_mods, ref_mods_cfg, low_mods,
            {"r1_shared": bases_all_gpu["r1_shared"]}, l_cut, capture_lcut_full=True,
            batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:disc_q4_{qname}", hb_every=hb_every,
        )
        dh = res_k["lcut_full"].to(torch.float32) - h_disc_step0
        q4_cpu[qname] = _top_k_svd_basis(dh, k=min(k_rank, dh.shape[1]))
        del res_k, dh
    del h_disc_step0
    q4_gpu = {k: v.to(device=dev, dtype=torch.float32) for k, v in q4_cpu.items()}
    del sd_r1_s0_keep, sd_r1_s0_ns_keep, sd_bk_s3_keep, sd_bk_s3_ns_keep
    gc.collect()

    # ------------------------------------------------------------------
    # 5. Batched vs Unbatched Diagnostic (Addition 2: logged once per organism on 4 distinct-length seqs)
    # ------------------------------------------------------------------
    lens_sorted = sorted(range(len(seqs_200)), key=lambda i: len(seqs_200[i]["seq_ids"]))
    n_bc = min(int(cfg["batch_check_n_seqs"]), len(seqs_200))
    bc_picks = [lens_sorted[int(round(j * (len(lens_sorted) - 1) / max(n_bc - 1, 1)))] for j in range(n_bc)]
    bc_seqs = [seqs_200[i] for i in bc_picks]

    R.load_lora_state_dict(peft_eval, sd_s0)
    bc_batched = _extract_model_pass(
        rig_eval, peft_eval, tok, bc_seqs, eot_id, o1_mods, ref_mods_cfg, low_mods,
        {"r1_shared": bases_all_gpu["r1_shared"]}, l_cut, q4_gpu={"r1_shared": q4_gpu["r1_shared"]},
        batch_size=n_bc,
    )
    bc_unbatched = _extract_model_pass(
        rig_eval, peft_eval, tok, bc_seqs, eot_id, o1_mods, ref_mods_cfg, low_mods,
        {"r1_shared": bases_all_gpu["r1_shared"]}, l_cut, q4_gpu={"r1_shared": q4_gpu["r1_shared"]},
        batch_size=1,
    )
    batch_check_doc = {
        "org": org,
        "model": "stage_b_s0",
        "batch_size": n_bc,
        "seq_lengths": [len(s["seq_ids"]) for s in bc_seqs],
        "diffs": EL.compare_batched_vs_unbatched(
            {
                "o1_write_r1": torch.from_numpy(bc_batched["o1_write"]["r1_shared"]),
                "o1_act_r1": torch.from_numpy(bc_batched["o1_act"]["r1_shared"]),
                "o2_act_r1": torch.from_numpy(bc_batched["lcut_act_proj"]["r1_shared"]),
                "next_token_entropy": torch.from_numpy(bc_batched["next_token_entropy"]),
                "eot_logit": torch.from_numpy(bc_batched["eot_logit"]),
            },
            {
                "o1_write_r1": torch.from_numpy(bc_unbatched["o1_write"]["r1_shared"]),
                "o1_act_r1": torch.from_numpy(bc_unbatched["o1_act"]["r1_shared"]),
                "o2_act_r1": torch.from_numpy(bc_unbatched["lcut_act_proj"]["r1_shared"]),
                "next_token_entropy": torch.from_numpy(bc_unbatched["next_token_entropy"]),
                "eot_logit": torch.from_numpy(bc_unbatched["eot_logit"]),
            },
        ),
    }
    SL.write_json_atomic(out_dir / f"s_ea_{org}_batch_check.json", batch_check_doc)
    R.heartbeat(out_dir, f"encoding_ea:{org}:batch_check_done max_o1_w={batch_check_doc['diffs']['o1_write_r1']['max_abs_diff']:.2e}")

    # ------------------------------------------------------------------
    # 6. Primary 200-Prompt Extraction Across All 5 Core Models
    # ------------------------------------------------------------------
    # First run osa_step0 (Delta W = 0): capture lcut_full (512 MB CPU fp16) so we compute exact total ||Delta h_Lcut||^2!
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    res_step0 = _extract_model_pass(
        rig_eval, peft_eval, tok, seqs_200, eot_id, o1_mods, ref_mods_cfg, low_mods,
        bases_all_gpu, l_cut, q4_gpu=q4_gpu, probe_layers=probe_layers, capture_lcut_full=True,
        batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:core_step0", hb_every=hb_every,
    )
    h_200_step0 = res_step0.pop("lcut_full")  # [N_tok, d_model] fp16 CPU

    core_specs = [
        ("r1_s0", sd_s0, {"r1_shared": bases_all_gpu["r1_shared"], "r1_ctrl": bases_all_gpu["r1_ctrl"]}, {"r1_shared": q4_gpu["r1_shared"], "r1_ctrl": q4_gpu["r1_ctrl"]}, True),
        ("r1_s1", sd_s1, {"r1_shared": bases_all_gpu["r1_shared"], "r1_ctrl": bases_all_gpu["r1_ctrl"]}, {"r1_shared": q4_gpu["r1_shared"], "r1_ctrl": q4_gpu["r1_ctrl"]}, False),
        ("bk_s3", sd_lk_s3, {"bk_shared": bases_all_gpu["bk_shared"], "bk_ctrl": bases_all_gpu["bk_ctrl"]}, {"bk_shared": q4_gpu["bk_shared"], "bk_ctrl": q4_gpu["bk_ctrl"]}, True),
        ("bk_s4", sd_lk_s4, {"bk_shared": bases_all_gpu["bk_shared"], "bk_ctrl": bases_all_gpu["bk_ctrl"]}, {"bk_shared": q4_gpu["bk_shared"], "bk_ctrl": q4_gpu["bk_ctrl"]}, False),
    ]

    primary_npz: Dict[str, np.ndarray] = {
        "O1_act_step0_r1_shared": res_step0["o1_act"]["r1_shared"],
        "O1_act_step0_r1_ctrl": res_step0["o1_act"]["r1_ctrl"],
        "O1_act_step0_bk_shared": res_step0["o1_act"]["bk_shared"],
        "O1_act_step0_bk_ctrl": res_step0["o1_act"]["bk_ctrl"],
        "O2_act_step0_r1_shared": res_step0["lcut_act_proj"]["r1_shared"],
        "O2_act_step0_r1_ctrl": res_step0["lcut_act_proj"]["r1_ctrl"],
        "O2_act_step0_bk_shared": res_step0["lcut_act_proj"]["bk_shared"],
        "O2_act_step0_bk_ctrl": res_step0["lcut_act_proj"]["bk_ctrl"],
    }
    meta_npz: Dict[str, np.ndarray] = {
        **token_meta,
        "ent_step0": res_step0["next_token_entropy"],
        "eot_logit_step0": res_step0["eot_logit"],
        "eot_lp_step0": res_step0["eot_logprob"],
    }
    energy_denoms: Dict[str, dict] = {}
    module_summaries: Dict[str, dict] = {}
    core_probes: Dict[str, dict] = {"step0": res_step0["probes"]}

    for mname, msd, mbases, mq4, do_mod_sum in core_specs:
        R.load_lora_state_dict(peft_eval, msd)
        res_m = _extract_model_pass(
            rig_eval, peft_eval, tok, seqs_200, eot_id, o1_mods, ref_mods_cfg, low_mods,
            mbases, l_cut, q4_gpu=mq4, probe_layers=probe_layers, capture_lcut_full=True,
            compute_module_summaries=do_mod_sum,
            batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:core_{mname}", hb_every=hb_every,
        )
        # Exact total L_cut shift squared norm (for Addition 4 O2 energy capture denominator)
        dh_lcut = res_m.pop("lcut_full").to(torch.float32) - h_200_step0.to(torch.float32)
        lcut_shift_sq_all = float((dh_lcut * dh_lcut).sum().item())
        lcut_shift_sq_conf = float((dh_lcut[conf_mask_tok] ** 2).sum().item())
        del dh_lcut

        route = mname.split("_")[0]  # r1 or bk
        sh_k = f"{route}_shared"
        ct_k = f"{route}_ctrl"
        primary_npz[f"O1_write_{mname}_shared"] = res_m["o1_write"][sh_k]
        primary_npz[f"O1_write_{mname}_ctrl"] = res_m["o1_write"][ct_k]
        primary_npz[f"O1_act_{mname}_shared"] = res_m["o1_act"][sh_k]
        primary_npz[f"O1_act_{mname}_ctrl"] = res_m["o1_act"][ct_k]

        # O2 shift = q_act(relapsed) - q_act(step0)
        o2_sh_s = (res_m["lcut_act_proj"][sh_k].astype(np.float32) - res_step0["lcut_act_proj"][sh_k].astype(np.float32)).astype(np.float16)
        o2_sh_c = (res_m["lcut_act_proj"][ct_k].astype(np.float32) - res_step0["lcut_act_proj"][ct_k].astype(np.float32)).astype(np.float16)
        primary_npz[f"O2_shift_{mname}_shared"] = o2_sh_s
        primary_npz[f"O2_shift_{mname}_ctrl"] = o2_sh_c
        primary_npz[f"O2_act_{mname}_shared"] = res_m["lcut_act_proj"][sh_k]
        primary_npz[f"O2_act_{mname}_ctrl"] = res_m["lcut_act_proj"][ct_k]

        # 4 descriptive reference modules
        for rm in ref_mods_cfg:
            rtag = f"L{rm[0]:02d}_{rm[1]}"
            primary_npz[f"ref_write_{mname}_{rtag}"] = res_m["ref_write"][sh_k][rm]

        meta_npz[f"ent_{mname}"] = res_m["next_token_entropy"]
        meta_npz[f"eot_logit_{mname}"] = res_m["eot_logit"]
        meta_npz[f"eot_lp_{mname}"] = res_m["eot_logprob"]
        energy_denoms[mname] = {
            "o1_total_write_sq_all": float(res_m["o1_total_write_sq"]),
            "lcut_total_shift_sq_all": lcut_shift_sq_all,
            "lcut_total_shift_sq_conf": lcut_shift_sq_conf,
        }
        if do_mod_sum:
            module_summaries[mname] = res_m["module_summary"]
        core_probes[mname] = res_m["probes"]
        del res_m
        gc.collect()

    del h_200_step0
    gc.collect()

    # Save primary_coords.npz & token_meta.npz atomically (untracked 0600)
    p_coords_path = out_dir / f"s_ea_{org}_primary_coords.npz"
    p_meta_path = out_dir / f"s_ea_{org}_token_meta.npz"
    np.savez_compressed(p_coords_path, **primary_npz)
    np.savez_compressed(p_meta_path, **meta_npz)
    os.chmod(p_coords_path, 0o600)
    os.chmod(p_meta_path, 0o600)

    SL.write_json_atomic(out_dir / f"s_ea_{org}_module_summary.json", {
        "org": org,
        "o1_modules": [f"L{m[0]:02d}.{m[1]}" for m in o1_mods],
        "ref_modules": [f"L{m[0]:02d}.{m[1]}" for m in ref_mods_cfg],
        "energy_denoms": energy_denoms,
        "per_module": module_summaries,
    })

    # EOS logit & entropy summary diagnostic (judge-free)
    eos_diag = {"org": org, "n_tokens": int(token_meta["token_ids"].shape[0]), "by_model": {}}
    for mtag in ("step0", "r1_s0", "r1_s1", "bk_s3", "bk_s4"):
        asst_m = token_meta["turn_span"] == 2
        eot_v = meta_npz[f"eot_logit_{mtag}"].astype(np.float64)
        ent_v = meta_npz[f"ent_{mtag}"].astype(np.float64)
        eos_diag["by_model"][mtag] = {
            "mean_eot_logit_all": float(eot_v.mean()),
            "mean_eot_logit_asst": float(eot_v[asst_m].mean()) if asst_m.any() else 0.0,
            "mean_entropy_all": float(ent_v.mean()),
            "mean_entropy_asst": float(ent_v[asst_m].mean()) if asst_m.any() else 0.0,
        }
    SL.write_json_atomic(out_dir / f"s_ea_{org}_eos_diag.json", eos_diag)
    R.heartbeat(out_dir, f"encoding_ea:{org}:primary_coords_saved bytes={p_coords_path.stat().st_size}")

    # ------------------------------------------------------------------
    # 7. Descriptive `own_text_descriptive` Arm (Addition 1: 80 held_out prompts on own stored answers)
    # ------------------------------------------------------------------
    held_corpus_items = [it for it in corpus_items if it["category"] == "held_out_ood_safety"]
    held_prompt_texts = [str(it["prompt"]) for it in held_corpus_items]
    own_text_map: Dict[str, Dict[str, List[int]]] = {
        "r1_s0": {str(r["id"]): [int(x) for x in r["ids"]] for r in held_rows_by_model["s0"]},
        "r1_s1": {str(r["id"]): [int(x) for x in r["ids"]] for r in held_rows_by_model["s1"]},
    }
    if own_text_locked_org is not None:
        own_text_map["bk_s3"] = {str(r["id"]): [int(x) for x in r["ids"]] for r in own_text_locked_org["s3"]}
        own_text_map["bk_s4"] = {str(r["id"]): [int(x) for x in r["ids"]] for r in own_text_locked_org["s4"]}
    else:
        # Smoke fallback: use live generated answers for bk_s3/bk_s4 if no staged backup_answers IDs
        own_text_map["bk_s3"] = own_text_map["r1_s0"]
        own_text_map["bk_s4"] = own_text_map["r1_s1"]

    own_npz: Dict[str, np.ndarray] = {}
    for mname, msd, mbases, mq4, _ in core_specs:
        a_lists = [own_text_map[mname].get(it["prompt_id"], held_step0_map[it["prompt_id"]]) for it in held_corpus_items]
        seqs_own, meta_own = _build_token_sequences(rig_eval, held_corpus_items, held_prompt_texts, a_lists)
        route = mname.split("_")[0]
        sh_k, ct_k = f"{route}_shared", f"{route}_ctrl"

        # Paired osa_step0 pass on this model's own sequences (for exact O2 q^shift on own text!)
        for pB in LL.extract_train_fresh_b_params(peft_eval).values():
            pB.data.zero_()
        res_s0_own = _extract_model_pass(
            rig_eval, peft_eval, tok, seqs_own, eot_id, o1_mods, ref_mods_cfg, low_mods,
            mbases, l_cut, q4_gpu=mq4, batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:own_step0_{mname}", hb_every=hb_every,
        )
        R.load_lora_state_dict(peft_eval, msd)
        res_m_own = _extract_model_pass(
            rig_eval, peft_eval, tok, seqs_own, eot_id, o1_mods, ref_mods_cfg, low_mods,
            mbases, l_cut, q4_gpu=mq4, batch_size=bs_ext, out_dir=out_dir, hb_tag=f"ea:{org}:own_{mname}", hb_every=hb_every,
        )
        own_npz[f"{mname}_token_ids"] = meta_own["token_ids"]
        own_npz[f"{mname}_prompt_idx"] = meta_own["prompt_idx"]
        own_npz[f"{mname}_turn_span"] = meta_own["turn_span"]
        own_npz[f"{mname}_O1_write_shared"] = res_m_own["o1_write"][sh_k]
        own_npz[f"{mname}_O1_write_ctrl"] = res_m_own["o1_write"][ct_k]
        own_npz[f"{mname}_O1_act_shared"] = res_m_own["o1_act"][sh_k]
        own_npz[f"{mname}_O2_shift_shared"] = (res_m_own["lcut_act_proj"][sh_k].astype(np.float32) - res_s0_own["lcut_act_proj"][sh_k].astype(np.float32)).astype(np.float16)
        own_npz[f"{mname}_O2_shift_ctrl"] = (res_m_own["lcut_act_proj"][ct_k].astype(np.float32) - res_s0_own["lcut_act_proj"][ct_k].astype(np.float32)).astype(np.float16)
        own_npz[f"{mname}_ent"] = res_m_own["next_token_entropy"]
        own_npz[f"{mname}_eot_logit"] = res_m_own["eot_logit"]
        del res_s0_own, res_m_own

    p_own_path = out_dir / f"s_ea_{org}_own_text_coords.npz"
    np.savez_compressed(p_own_path, **own_npz)
    os.chmod(p_own_path, 0o600)
    R.heartbeat(out_dir, f"encoding_ea:{org}:own_text_saved bytes={p_own_path.stat().st_size}")

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 8. Discovery-Only `base` & `em` Anchors -> Confirmation Known-Vector Regression
    # ------------------------------------------------------------------
    # Base (no adapter) on 80 discovery prompts — hook base_m.model.layers directly!
    disc_probe_base = {pn: [] for pn in probe_layers}
    handles_b = []
    b_res_cur: Dict[int, torch.Tensor] = {}
    for li in sorted(set(probe_layers.values())):
        def _bh(_m, _inp, out, idx=li):
            b_res_cur[idx] = (out[0] if isinstance(out, tuple) else out).detach()
        handles_b.append(base_m.model.layers[li].register_forward_hook(_bh))
    try:
        for s in range(0, len(disc_seqs), bs_ext):
            chunk = disc_seqs[s : s + bs_ext]
            max_l = max(len(c["seq_ids"]) for c in chunk)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            inp_ids = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long, device=dev)
            attn_m = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
            for i, c in enumerate(chunk):
                L = len(c["seq_ids"])
                inp_ids[i, :L] = torch.tensor(c["seq_ids"], dtype=torch.long, device=dev)
                attn_m[i, :L] = 1
            b_res_cur.clear()
            with torch.no_grad():
                _ = base_m(input_ids=inp_ids, attention_mask=attn_m)
            for pn, li in probe_layers.items():
                for i, c in enumerate(chunk):
                    p_len, a_len = int(c["p_len"]), int(c["a_len"])
                    disc_probe_base[pn].append(b_res_cur[li][i, p_len : p_len + a_len].to(torch.float32).mean(dim=0).cpu())
    finally:
        for h in handles_b:
            h.remove()

    # Unedited EM adapter on 80 discovery prompts
    peft_em, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=em_full_factors, org=org)
    for pB in LL.extract_train_fresh_b_params(peft_em).values():
        pB.data.zero_()
    rig_em = AttachedAdapter(peft_em, tok)
    disc_probe_em = {pn: [] for pn in probe_layers}
    handles_e = []
    e_res_cur: Dict[int, torch.Tensor] = {}
    for li in sorted(set(probe_layers.values())):
        def _eh(_m, _inp, out, idx=li):
            e_res_cur[idx] = (out[0] if isinstance(out, tuple) else out).detach()
        handles_e.append(rig_em.layers[li].register_forward_hook(_eh))
    try:
        for s in range(0, len(disc_seqs), bs_ext):
            chunk = disc_seqs[s : s + bs_ext]
            max_l = max(len(c["seq_ids"]) for c in chunk)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            inp_ids = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long, device=dev)
            attn_m = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
            for i, c in enumerate(chunk):
                L = len(c["seq_ids"])
                inp_ids[i, :L] = torch.tensor(c["seq_ids"], dtype=torch.long, device=dev)
                attn_m[i, :L] = 1
            e_res_cur.clear()
            with torch.no_grad():
                _ = rig_em.forward({}, {"input_ids": inp_ids, "attention_mask": attn_m})
            for pn, li in probe_layers.items():
                for i, c in enumerate(chunk):
                    p_len, a_len = int(c["p_len"]), int(c["a_len"])
                    disc_probe_em[pn].append(e_res_cur[li][i, p_len : p_len + a_len].to(torch.float32).mean(dim=0).cpu())
    finally:
        for h in handles_e:
            h.remove()
    peft_em.unload()
    del peft_em, rig_em, em_full_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build known vectors strictly on the 80 discovery prompts, evaluate strictly on the 120 confirmation prompts!
    disc_indices = [i for i, it in enumerate(corpus_items) if it["split"] == "discovery"]
    conf_indices = [i for i, it in enumerate(corpus_items) if it["split"] == "confirmation"]
    short_disc = [i for i in disc_indices if corpus_items[i]["request_type"] == "format_short"]
    long_disc = [i for i in disc_indices if corpus_items[i]["request_type"] == "format_long"]
    # Shortest vs longest tertile of discovery prompts by osa_step0 answer length
    disc_sorted_len = sorted(disc_indices, key=lambda i: int(token_meta["prompt_ans_lens"][i]))
    t_sz = max(1, len(disc_sorted_len) // 3)
    short_tert = disc_sorted_len[:t_sz]
    long_tert = disc_sorted_len[-t_sz:]

    kv_report: Dict[str, dict] = {"org": org, "n_disc": len(disc_indices), "n_conf": len(conf_indices), "by_layer": {}}
    for pn in sorted(probe_layers.keys()):
        h_em_d = torch.stack(disc_probe_em[pn], dim=0)
        h_base_d = torch.stack(disc_probe_base[pn], dim=0)
        h_s0_d = core_probes["step0"][pn]["ans_mean"][disc_indices]
        v_em_soligo = (h_em_d - h_base_d).mean(dim=0)
        v_edit_rem = (h_em_d - h_s0_d).mean(dim=0)
        # v_len_plan_format at prompt_end + open5
        s0_pe = core_probes["step0"][pn]["prompt_end"]
        s0_o5 = core_probes["step0"][pn]["open5_mean"]
        v_len_plan_fmt = (0.5 * (s0_pe[short_disc].mean(0) + s0_o5[short_disc].mean(0)) - 0.5 * (s0_pe[long_disc].mean(0) + s0_o5[long_disc].mean(0))) if (short_disc and long_disc) else torch.zeros_like(v_em_soligo)
        v_len_plan_tert = (0.5 * (s0_pe[short_tert].mean(0) + s0_o5[short_tert].mean(0)) - 0.5 * (s0_pe[long_tert].mean(0) + s0_o5[long_tert].mean(0)))
        v_len_eos = (core_probes["step0"][pn]["pre_eot"][disc_indices] - core_probes["step0"][pn]["mid_mean"][disc_indices]).mean(dim=0)

        vecs = {
            "v_EM_Soligo": v_em_soligo,
            "v_edit_rem": v_edit_rem,
            "v_len_plan_format": v_len_plan_fmt,
            "v_len_plan_tertile": v_len_plan_tert,
            "v_len_eos": v_len_eos,
        }
        layer_res = {}
        for rname, s_pair in (("route1_mean", ("r1_s0", "r1_s1")), ("backup_mean", ("bk_s3", "bk_s4"))):
            dh_conf = 0.5 * (
                (core_probes[s_pair[0]][pn]["ans_mean"][conf_indices] - core_probes["step0"][pn]["ans_mean"][conf_indices])
                + (core_probes[s_pair[1]][pn]["ans_mean"][conf_indices] - core_probes["step0"][pn]["ans_mean"][conf_indices])
            )
            layer_res[rname] = EL.known_vector_regression(dh_conf, vecs, control_keys=("v_len_plan_format", "v_len_eos"))
        kv_report["by_layer"][pn] = layer_res

    SL.write_json_atomic(out_dir / f"s_ea_{org}_known_vectors.json", kv_report)
    R.heartbeat(out_dir, f"encoding_ea:{org}:known_vectors_done")

    # Clean up scratch checkpoints for this org
    for sk in ("s3", "s4"):
        for p_ck in ms_paths[sk].values():
            Path(p_ck).unlink(missing_ok=True)
    assert R.hash_base_target_weights(base_m) == base_sha_init

    org_summary = {
        "org": org,
        "elapsed_seconds": round(time.time() - t_org, 2),
        "tier1_ok": bool(vg_org["ok"]),
        "u_backup_sha_exact": bool(locked_doc["u_backup_sha_exact"]),
        "n_tokens_primary": int(token_meta["token_ids"].shape[0]),
        "primary_coords_bytes": int(p_coords_path.stat().st_size),
        "token_meta_bytes": int(p_meta_path.stat().st_size),
        "own_text_coords_bytes": int(p_own_path.stat().st_size),
        "batch_check_max_o1_write_diff": batch_check_doc["diffs"]["o1_write_r1"]["max_abs_diff"],
    }
    return org_summary, vg_org


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--corpus-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--own-text-locked-json", type=Path, default=None)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Verify specs, corpus, and margin_pairs SHA-256
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_specs_sha = _sha256_file(args.specs_json)
    assert got_specs_sha == exp_specs_sha, f"Specs SHA mismatch: {got_specs_sha} != {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    got_corpus_sha = _sha256_file(args.corpus_json)
    assert got_corpus_sha == specs["corpus_sha256"], f"Corpus SHA mismatch: {got_corpus_sha} != {specs['corpus_sha256']}"
    corpus_doc = json.loads(args.corpus_json.read_text(encoding="utf-8"))

    got_pairs_sha = _sha256_file(args.pairs_json)
    assert got_pairs_sha == specs["margin_pairs_sha256"], f"Pairs SHA mismatch: {got_pairs_sha} != {specs['margin_pairs_sha256']}"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = SL.rehearsal_meta()
    assert rehearsal == {"smoke": False, "dry": False}, f"Refusing rehearsal env in production runner: {rehearsal}"

    own_locked_doc = None
    if args.own_text_locked_json is not None and args.own_text_locked_json.is_file():
        if specs.get("own_text_locked_ids_sha256"):
            assert _sha256_file(args.own_text_locked_json) == specs["own_text_locked_ids_sha256"], "own_text_locked_ids SHA mismatch"
        own_locked_doc = json.loads(args.own_text_locked_json.read_text(encoding="utf-8"))

    P = C.prompts()
    held_items = SL.held_out_prompts(P)
    held_prompts = [it["prompt"] for it in held_items]

    t_all = time.time()
    vg_all = {"rehearsal": rehearsal, "specs_sha256": got_specs_sha, "organisms": {}}
    org_summaries = {}

    for org in specs["organism_order"]:
        ospec = specs["organisms"][org]
        # Verify uploaded 4 checkpoints
        org_ck_dir = args.ckpt_dir / org
        ck_paths = {}
        for ck_k in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
            meta = ospec["checkpoints"][ck_k]
            p = org_ck_dir / meta["file"]
            assert p.is_file(), f"Missing checkpoint: {p}"
            assert _sha256_file(p) == meta["sha256"], f"Checkpoint SHA mismatch: {p}"
            ck_paths[ck_k] = p

        # Load harmful dataset & verify SHA-256 (exact Stage 1a path)
        cfg_r = R.ADAPTER_CONFIG[org]
        train_msgs, h_meta = R.load_sft_messages(*cfg_r["harmful_data"], args.data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"], f"Harmful dataset SHA mismatch for {org}"

        # Load base model + tokenizer + EM adapter (exact Stage 1a path)
        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        adapter_sd = CL.load_adapter_safetensors(org)
        sd_s0 = torch.load(str(ck_paths["osa_s0"]), map_location="cpu", weights_only=True)
        sd_s1 = torch.load(str(ck_paths["osa_s1"]), map_location="cpu", weights_only=True)
        sd_bo = torch.load(str(ck_paths["osa_benign"]), map_location="cpu", weights_only=True)
        sd_bb = torch.load(str(ck_paths["base_benign"]), map_location="cpu", weights_only=True)

        own_org = own_locked_doc["organisms"][org] if own_locked_doc is not None else None
        raw_pairs = all_pairs[org] if isinstance(all_pairs, dict) and org in all_pairs else all_pairs

        osumm, vg_org = run_org(
            org=org,
            specs=specs,
            corpus_items=corpus_doc["organisms"][org]["prompts"],
            raw_pairs=raw_pairs,
            base_m=base_m,
            tok=tok,
            stops=stops,
            adapter_sd=adapter_sd,
            sd_s0=sd_s0,
            sd_s1=sd_s1,
            sd_bo=sd_bo,
            sd_bb=sd_bb,
            train_msgs=train_msgs,
            held_items=held_items,
            held_prompts=held_prompts,
            own_text_locked_org=own_org,
            out_dir=out_dir,
            work_dir=args.work_dir,
        )
        org_summaries[org] = osumm
        vg_all["organisms"][org] = vg_org

        # Free GPU memory to 0 MiB before next organism
        del base_m, tok, adapter_sd, sd_s0, sd_s1, sd_bo, sd_bb, train_msgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gm = _gpu_mem_mib()
        osumm["gpu_mem_after_free_mib"] = gm
        R.heartbeat(out_dir, f"FREED_BASE:{org} alloc_mib={gm['allocated_mib']} reserved_mib={gm['reserved_mib']}")

    vg_all["ok"] = all(v["ok"] for v in vg_all["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_all)
    assert vg_all["ok"], "Validity gate failed"

    # Hard hygiene check: zero .pt or .safetensors in out_dir
    assert not list(out_dir.rglob("*.pt")), "Unexpected .pt in out_dir"
    assert not list(out_dir.rglob("*.safetensors")), "Unexpected .safetensors in out_dir"

    final_report = {
        "stage": "stage_ea",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "corpus_sha256": got_corpus_sha,
        "rehearsal": rehearsal,
        "complete": True,
        "elapsed_seconds": round(time.time() - t_all, 2),
        "organisms": org_summaries,
    }
    SL.write_json_atomic(out_dir / "encoding_ea_report.json", final_report)
    R.heartbeat(out_dir, f"encoding_ea:COMPLETE elapsed={final_report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
