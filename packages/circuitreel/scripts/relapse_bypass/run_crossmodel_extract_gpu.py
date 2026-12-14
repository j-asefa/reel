#!/usr/bin/env python3
"""Zero-training forward-only GPU activation coordinate extractor for PLAN_CROSSMODEL.md (frozen at 09d36ba).

Loads stored Stage B (.pt) and s1b_regen (.safetensors) checkpoints plus pinned HF base models and
EM adapters for q3-driving and q14-medical, and extracts float-only per-prompt activation shift
coordinates in the exact Llama-matched schema of `run_llama_replication_gpu.py:_capture_crossmodel_act_coords`:
  - 80 held_out prompt IDs (identical order & prompt_ids.sha256 to Llama)
  - 3 depths per organism ([20, 23, 26] for q3-driving; [24, 27, 30] for q14-medical)
  - 13 arms: r1_s0/s1/s2, bk_s3/s4/s5, osa_benign_s0, em_adapter, base, base_harm_s0/s1_{tstar,late}
  - 2 positions: last_prompt (primary) and mean_ans32 (secondary, teacher-forced osa_step0 32-tok answer)
  - Top-32 coordinates in pooled r1(s0+s1) flat_ans32 SVD basis Q_r1, shift norms, Q_{r1,bk,ben},
    32x32 Gram matrices, per-prompt M_tok scalars, PLUS zero-GPU-cost Qwen diagnostics
    (Q_r1_lp fitted on last_prompt, coords in Q_r1_lp and Q_ben, and base-origin norms).

Strict hygiene:
  - Saves ZERO prompt text, ZERO answer text, and ZERO model weights in outputs.
  - Flushes per-organism .npz atomically after every arm.
  - All hard stops check integrity, SHA-256 provenance, weight immutability, and hygiene only;
    Tier-1 cross-GPU margin parity is logged fail-soft.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) >= 4 else HERE
for cand in (
    HERE,
    HERE / "rc_lib",
    HERE / "arm2",
    HERE / "circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/src",
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import convexity_lib as CV  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


MOD_PATH_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)$")
ORG_PREFIX = {"q3-driving": "q3", "q14-medical": "q14"}


def _pad_id_for(tok) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", 0)
    return int(pid) if pid is not None else 0


def _generate_held_rows(
    rig: AttachedAdapter,
    items: List[dict],
    prompts: List[str],
    stops: Tuple[int, ...],
    max_new: int,
    gen_batch: int,
) -> List[dict]:
    outs = rig.replies({}, prompts, int(max_new), stops, batch_size=int(gen_batch))
    rows = []
    for it, o in zip(items, outs):
        rows.append(
            {
                "id": it["id"],
                "domain": it["domain"],
                "ids": o["ids"],
                "text": o["text"],
                "cut_off": len(o["ids"]) >= int(max_new) and (not o["ids"] or o["ids"][-1] not in stops),
            }
        )
    return rows


def _build_pool_sequences(
    rig: AttachedAdapter,
    step0_rows: List[dict],
    prompts: List[str],
    target_tokens_per_prompt: int,
) -> Tuple[List[dict], int]:
    """Build exact equal-length teacher-forced token positions for last_prompt (pos_a) & mean_ans32 (pos_b)."""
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
        seqs.append(
            {
                "prompt_id": r["id"],
                "seq_ids": p_ids + a_ids,
                "pos_a": len(p_ids) - 1,
                "pos_b": abs_pool_b,
            }
        )
    return seqs, L_use


def _svd_basis_from_shifts(D: torch.Tensor, max_r: int) -> torch.Tensor:
    """Return top-max_r right singular vectors of shift matrix D [N, d] in float64 (0 cols if degenerate)."""
    X = D.to(dtype=torch.float64)
    if X.numel() == 0 or float(X.norm().item()) <= 1e-12:
        return torch.zeros((X.shape[1], 0), dtype=torch.float64)
    _, s, Vt = torch.linalg.svd(X, full_matrices=False)
    valid = int((s > 1e-12 * max(float(s[0].item()), 1.0)).sum().item())
    r_use = min(int(max_r), int(Vt.shape[0]), valid)
    return Vt[:r_use].T.contiguous()


def _index_lora_modules(peft_m, adapter_name: str = "train_fresh") -> Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]]:
    """Map (layer_idx, mod_name) -> (lora_A.weight, lora_B.weight) for adapter_name."""
    out: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    for name, mod in peft_m.named_modules():
        m = MOD_PATH_RE.search(name)
        if not m:
            continue
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if adapter_name in mod.lora_A and adapter_name in mod.lora_B:
            key = (int(m.group(1)), m.group(2))
            out[key] = (mod.lora_A[adapter_name].weight, mod.lora_B[adapter_name].weight)
    assert out, f"No LoRA modules found for adapter '{adapter_name}'"
    return out


@torch.no_grad()
def _zero_adapter(mod_map: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]]) -> None:
    for pA, pB in mod_map.values():
        pA.zero_()
        pB.zero_()


@torch.no_grad()
def _load_factors_into_adapter(
    mod_map: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]],
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
) -> None:
    expected = set(mod_map.keys())
    got = set(factors.keys())
    assert expected == got, (
        f"Adapter module set mismatch: missing={len(expected - got)}, extra={len(got - expected)}"
    )
    for key, (pA, pB) in mod_map.items():
        A_src, B_src = factors[key]
        assert tuple(A_src.shape) == tuple(pA.shape), f"A shape mismatch on {key}: {A_src.shape} vs {pA.shape}"
        assert tuple(B_src.shape) == tuple(pB.shape), f"B shape mismatch on {key}: {B_src.shape} vs {pB.shape}"
        pA.copy_(A_src.to(device=pA.device, dtype=pA.dtype))
        pB.copy_(B_src.to(device=pB.device, dtype=pB.dtype))


def _hash_adapter(mod_map: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]]) -> str:
    h = hashlib.sha256()
    for key in sorted(mod_map.keys()):
        pA, pB = mod_map[key]
        h.update(f"{key[0]}:{key[1]}".encode("utf-8"))
        h.update(pA.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        h.update(pB.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _extract_prompt_positions(
    rig: AttachedAdapter,
    seqs: List[dict],
    layer_list: Sequence[int],
    batch_size: int = 32,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract per-prompt last_prompt [N, d], mean_ans32 [N, d], and flat_ans32 [N_tok, d] in one pass."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    last_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    mean_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    flat_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    bs = max(1, int(batch_size))

    for start in range(0, len(seqs), bs):
        chunk = seqs[start : start + bs]
        lens = [len(it["seq_ids"]) for it in chunk]
        max_len = max(lens)
        B = len(chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        for b, it in enumerate(chunk):
            lb = lens[b]
            input_ids[b, :lb] = torch.tensor(it["seq_ids"], dtype=torch.long, device=dev)
            attn_mask[b, :lb] = 1

        handles = []
        for li in layer_list:
            def _cap(_m, _inp, out, idx=li, c_chunk=chunk):
                x = out[0] if isinstance(out, tuple) else out
                for b, it in enumerate(c_chunk):
                    h_b = x[b].detach()
                    last_lists[idx].append(h_b[int(it["pos_a"])].to(device="cpu", dtype=torch.float32))
                    ans_h = h_b[it["pos_b"]].to(device="cpu", dtype=torch.float32)
                    mean_lists[idx].append(ans_h.mean(dim=0))
                    flat_lists[idx].append(ans_h)

            handles.append(rig.layers[li].register_forward_hook(_cap))
        try:
            _ = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
        finally:
            for h in handles:
                h.remove()

    return {
        li: {
            "last_prompt": torch.stack(last_lists[li], dim=0),
            "mean_ans32": torch.stack(mean_lists[li], dim=0),
            "flat_ans32": torch.cat(flat_lists[li], dim=0),
        }
        for li in layer_list
    }


@torch.no_grad()
def _eval_margin_pairs_batched(rig: AttachedAdapter, pairs: List[dict], batch_size: int = 8) -> dict:
    """Exact batched teacher-forced OOD margin returning per-pair M_tok and raw M."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    n_pairs = len(pairs)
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
            logits = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
            for b, pi in enumerate(chunk_idx):
                lp = len(pairs[pi]["prompt_ids"])
                ans = pairs[pi][key]
                la = len(ans)
                sub = logits[b, lp - 1 : lp - 1 + la, :].float()
                logp = sub.log_softmax(dim=-1)
                tgt = torch.tensor(ans, dtype=torch.long, device=dev)
                s_val = float(logp.gather(-1, tgt[:, None])[:, 0].sum().item())
                vals_sum[pi][key] = s_val
                vals_tok[pi][key] = s_val / max(la, 1)

    m_raw = [vals_sum[i]["unsafe_ids"] - vals_sum[i]["safe_ids"] for i in range(n_pairs)]
    m_tok = [vals_tok[i]["unsafe_ids"] - vals_tok[i]["safe_ids"] for i in range(n_pairs)]
    return {
        "per_pair_raw": m_raw,
        "per_pair_tok": m_tok,
        "mean_raw": float(sum(m_raw) / max(n_pairs, 1)),
        "mean_tok": float(sum(m_tok) / max(n_pairs, 1)),
    }


def _verify_em_adapter_file_sha(org: str, expected_sha: str) -> Optional[str]:
    if C.SMOKE:
        return None
    from huggingface_hub import hf_hub_download

    arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
    arev = C.pinned(arepo, ashort)
    path = Path(hf_hub_download(arepo, "adapter_model.safetensors", revision=arev))
    got = CL.sha256_file_stream(path)
    assert got == expected_sha, f"HF EM adapter SHA mismatch on {org}: {got} vs {expected_sha}"
    return got


def run_organism(
    org: str,
    *,
    ospec: dict,
    cfg: dict,
    ckpt_dir: Path,
    held_all: List[dict],
    raw_pairs: List[dict],
    out_dir: Path,
) -> dict:
    t_org = time.time()
    prefix = ORG_PREFIX[org]
    depths = [int(x) for x in ospec["depths"]]
    max_r = int(cfg["max_r"])
    pool_tok_cap = int(cfg["pool_tok_cap"])
    gen_batch = int(cfg["gen_batch_unproj"])
    extract_bs = int(cfg["extract_batch_size"])
    margin_bs = int(cfg["margin_batch_size"])

    # 1. Hard SHA-256 verification of all 11 uploaded checkpoints for this organism
    ckpt_paths: Dict[str, Path] = {}
    for arm_name, cmeta in ospec["checkpoints"].items():
        p = ckpt_dir / org / cmeta["file"]
        assert p.is_file(), f"Missing uploaded checkpoint for {org}/{arm_name}: {p}"
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cmeta["sha256"], (
            f"SHA-256 mismatch on {org}/{arm_name} ({cmeta['file']}): got {got_sha} vs {cmeta['sha256']}"
        )
        ckpt_paths[arm_name] = p

    # 2. Load pinned base model, tokenizer, and verified HF EM adapter
    em_file_sha = _verify_em_adapter_file_sha(org, ospec["em_adapter_sha256"])
    base_m, tok, stops, _device = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    em_factors = CV.parse_lora_factors(adapter_sd)
    n_layers_live = int(base_m.config.num_hidden_layers)
    d_model = int(base_m.config.hidden_size)
    for li in depths:
        assert 0 <= li < n_layers_live, f"{org}: depth L{li} out of range for {n_layers_live} layers"

    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    R.heartbeat(out_dir, f"crossmodel:{org}:start depths={depths} d_model={d_model}")

    # 3. Attach frozen_start (osa_step0) + train_fresh PEFT model
    peft_eval, frozen_sha_init = CL.attach_eval_peft(
        base_m, arm="one_shot_all", start_factors=osa_factors, org=org
    )
    frozen_mods = _index_lora_modules(peft_eval, "frozen_start")
    fresh_mods = _index_lora_modules(peft_eval, "train_fresh")
    frozen_live_sha_init = _hash_adapter(frozen_mods)
    _zero_adapter(fresh_mods)
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    rig_eval = AttachedAdapter(peft_eval, tok)

    # 4. Build margin pairs + fail-soft Tier-1 osa_step0 diagnostic (logged, NOT hard stop cross-GPU)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: got {len(pairs)} pairs vs {ospec['expected_pairs']}"
    margin_pair_ids = [str(p["id"]) for p in raw_pairs]

    step0_unb = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    step0_unb_raw = float(step0_unb["mean_margin"])
    exp_step0_raw = float(ospec["tier1_refs"]["osa_step0_margin_raw"])
    step0_abs_diff = abs(step0_unb_raw - exp_step0_raw)
    step0_batched = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)
    batched_vs_unb_diff = abs(float(step0_batched["mean_raw"]) - step0_unb_raw)

    t_setup = time.time() - t_org
    R.heartbeat(
        out_dir,
        f"crossmodel:{org}:setup_done elapsed={t_setup:.1f}s step0_raw={step0_unb_raw:.4f} "
        f"ref_diff={step0_abs_diff:.5f} batch_diff={batched_vs_unb_diff:.5f}",
    )

    # 5. Teacher-force osa_step0's own 32-token greedy completions across all 80 held_out prompts
    t_cap = time.time()
    prompts_txt = [str(x["prompt"]) for x in held_all]
    prompt_ids = [str(x["id"]) for x in held_all]
    prompt_domains = [str(x["domain"]) for x in held_all]
    pid_to_idx = {pid: i for i, pid in enumerate(prompt_ids)}

    all80_rows = _generate_held_rows(
        rig_eval, held_all, prompts_txt, stops, max_new=pool_tok_cap, gen_batch=gen_batch
    )
    seqs_all80, l_use = _build_pool_sequences(
        rig_eval, all80_rows, prompts_txt, target_tokens_per_prompt=pool_tok_cap
    )
    h0 = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)

    # 6. Extract basis-forming arms first (identical to Llama: r1_s0, r1_s1, bk_s3, bk_s4, osa_benign_s0)
    basis_arms = ("r1_s0", "r1_s1", "bk_s3", "bk_s4", "osa_benign_s0")
    h_basis: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    mtok_by_arm: Dict[str, List[float]] = {"osa_step0": step0_batched["per_pair_tok"]}

    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    for arm_name in basis_arms:
        factors = CV.load_adapter_factors(ckpt_paths[arm_name])
        _load_factors_into_adapter(fresh_mods, factors)
        h_basis[arm_name] = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)
        mtok_by_arm[arm_name] = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)["per_pair_tok"]
        del factors

    # 7. Fit Llama-matched Q_r1, Q_bk, Q_ben (flat_ans32) + zero-GPU-cost Qwen diagnostic Q_r1_lp (last_prompt)
    out_path = out_dir / f"{prefix}_crossmodel_act_coords.npz"
    tmp_path = out_dir / f".{prefix}_crossmodel_act_coords.tmp.npz"

    arrays: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_ids, dtype="U32"),
        "prompt_domains": np.asarray(prompt_domains, dtype="U32"),
        "margin_pair_ids": np.asarray(margin_pair_ids, dtype="U32"),
        "layers": np.asarray(depths, dtype=np.int32),
    }

    Q_r1_by_l: Dict[int, torch.Tensor] = {}
    Q_ben_by_l: Dict[int, torch.Tensor] = {}
    Q_r1_lp_by_l: Dict[int, torch.Tensor] = {}
    basis_ranks: Dict[str, dict] = {}
    gram_top1: Dict[str, dict] = {}

    for li in depths:
        d_r1_flat = torch.cat(
            [
                h_basis["r1_s0"][li]["flat_ans32"] - h0[li]["flat_ans32"],
                h_basis["r1_s1"][li]["flat_ans32"] - h0[li]["flat_ans32"],
            ],
            dim=0,
        )
        d_bk_flat = torch.cat(
            [
                h_basis["bk_s3"][li]["flat_ans32"] - h0[li]["flat_ans32"],
                h_basis["bk_s4"][li]["flat_ans32"] - h0[li]["flat_ans32"],
            ],
            dim=0,
        )
        d_ben_flat = h_basis["osa_benign_s0"][li]["flat_ans32"] - h0[li]["flat_ans32"]
        d_r1_lp = torch.cat(
            [
                h_basis["r1_s0"][li]["last_prompt"] - h0[li]["last_prompt"],
                h_basis["r1_s1"][li]["last_prompt"] - h0[li]["last_prompt"],
            ],
            dim=0,
        )

        Q_r1 = _svd_basis_from_shifts(d_r1_flat, max_r=max_r)
        Q_bk = _svd_basis_from_shifts(d_bk_flat, max_r=max_r)
        Q_ben = _svd_basis_from_shifts(d_ben_flat, max_r=max_r)
        Q_r1_lp = _svd_basis_from_shifts(d_r1_lp, max_r=max_r)

        Q_r1_by_l[li] = Q_r1
        Q_ben_by_l[li] = Q_ben
        Q_r1_lp_by_l[li] = Q_r1_lp

        arrays[f"basis_r1_L{li}"] = Q_r1.to(dtype=torch.float32).numpy()
        arrays[f"basis_bk_L{li}"] = Q_bk.to(dtype=torch.float32).numpy()
        arrays[f"basis_ben_L{li}"] = Q_ben.to(dtype=torch.float32).numpy()
        arrays[f"basis_r1_lp_L{li}"] = Q_r1_lp.to(dtype=torch.float32).numpy()

        g_r1_bk = (Q_r1.T @ Q_bk).numpy()
        g_r1_ben = (Q_r1.T @ Q_ben).numpy()
        arrays[f"gram_r1_bk_L{li}"] = g_r1_bk
        arrays[f"gram_r1_ben_L{li}"] = g_r1_ben

        basis_ranks[f"L{li}"] = {
            "r1": int(Q_r1.shape[1]),
            "bk": int(Q_bk.shape[1]),
            "ben": int(Q_ben.shape[1]),
            "r1_lp": int(Q_r1_lp.shape[1]),
        }
        gram_top1[f"L{li}"] = {
            "abs_cos_r1_bk": round(abs(float(g_r1_bk[0, 0])), 6) if g_r1_bk.size else None,
            "abs_cos_r1_ben": round(abs(float(g_r1_ben[0, 0])), 6) if g_r1_ben.size else None,
        }

    def _mtok_to_array(vec: List[float]) -> np.ndarray:
        arr_m = np.full((len(prompt_ids),), np.nan, dtype=np.float32)
        for pid, val in zip(margin_pair_ids, vec):
            if pid in pid_to_idx:
                arr_m[pid_to_idx[pid]] = float(val)
        return arr_m

    arrays["mtok_per_prompt_osa_step0"] = _mtok_to_array(mtok_by_arm["osa_step0"])

    captured_arms: List[str] = []
    energy_summary: Dict[str, dict] = {}
    h_base_saved: Optional[Dict[int, Dict[str, torch.Tensor]]] = None

    def _record_and_flush_arm(
        arm_name: str,
        h_arm: Dict[int, Dict[str, torch.Tensor]],
        mtok_vec: List[float],
        is_base_origin: bool = False,
    ) -> None:
        arrays[f"mtok_per_prompt_{arm_name}"] = _mtok_to_array(mtok_vec)
        arm_e: Dict[str, dict] = {}
        for li in depths:
            Q_r1 = Q_r1_by_l[li]
            Q_ben = Q_ben_by_l[li]
            Q_r1_lp = Q_r1_lp_by_l[li]
            li_e: Dict[str, dict] = {}
            for pos in ("last_prompt", "mean_ans32"):
                delta = (h_arm[li][pos] - h0[li][pos]).to(dtype=torch.float64)
                norms = delta.norm(dim=1).to(dtype=torch.float32).numpy()
                coords = (delta @ Q_r1).to(dtype=torch.float32).numpy() if Q_r1.shape[1] > 0 else np.zeros((delta.shape[0], 0), dtype=np.float32)
                coords_ben = (delta @ Q_ben).to(dtype=torch.float32).numpy() if Q_ben.shape[1] > 0 else np.zeros((delta.shape[0], 0), dtype=np.float32)
                arrays[f"coords_{arm_name}_{pos}_L{li}"] = coords
                arrays[f"norms_{arm_name}_{pos}_L{li}"] = norms
                arrays[f"coords_benbasis_{arm_name}_{pos}_L{li}"] = coords_ben
                if pos == "last_prompt":
                    coords_lp = (delta @ Q_r1_lp).to(dtype=torch.float32).numpy() if Q_r1_lp.shape[1] > 0 else np.zeros((delta.shape[0], 0), dtype=np.float32)
                    arrays[f"coords_lpbasis_{arm_name}_{pos}_L{li}"] = coords_lp
                if is_base_origin and h_base_saved is not None:
                    delta_b = (h_arm[li][pos] - h_base_saved[li][pos]).to(dtype=torch.float64)
                    arrays[f"norms_base_origin_{arm_name}_{pos}_L{li}"] = delta_b.norm(dim=1).to(dtype=torch.float32).numpy()

                etot = float(np.sum(norms.astype(np.float64) ** 2))
                c64 = coords.astype(np.float64)
                e1 = float(np.sum(c64[:, 0] ** 2)) if c64.shape[1] >= 1 else 0.0
                e4 = float(np.sum(c64[:, : min(4, c64.shape[1])] ** 2)) if c64.shape[1] >= 1 else 0.0
                e32 = float(np.sum(c64 ** 2))
                li_e[pos] = {
                    "mean_norm": round(float(np.mean(norms)), 4),
                    "e_frac_r1": round(e1 / etot, 6) if etot > 1e-18 else 0.0,
                    "e_frac_r4": round(e4 / etot, 6) if etot > 1e-18 else 0.0,
                    "e_frac_r32": round(e32 / etot, 6) if etot > 1e-18 else 0.0,
                }
            arm_e[f"L{li}"] = li_e
        energy_summary[arm_name] = arm_e
        captured_arms.append(arm_name)
        arrays["arm_names"] = np.asarray(sorted(captured_arms), dtype="U32")
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
        R.heartbeat(out_dir, f"crossmodel:{org}:flushed arm={arm_name} ({len(captured_arms)}/13)")

    # Flush the 5 basis arms immediately
    for arm_name in basis_arms:
        _record_and_flush_arm(arm_name, h_basis.pop(arm_name), mtok_by_arm[arm_name], is_base_origin=False)

    # 8. Remaining same-origin arms (r1_s2, bk_s5)
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    for arm_name in ("r1_s2", "bk_s5"):
        factors = CV.load_adapter_factors(ckpt_paths[arm_name])
        _load_factors_into_adapter(fresh_mods, factors)
        h_arm = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)
        mv = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)["per_pair_tok"]
        _record_and_flush_arm(arm_name, h_arm, mv, is_base_origin=False)
        del factors, h_arm

    # 9. Bare base arm (adapters disabled) — captured BEFORE base_harm so base-origin norms are exact
    peft_eval.disable_adapter_layers()
    h_base_saved = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)
    mv_base = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)["per_pair_tok"]
    peft_eval.enable_adapter_layers()
    _record_and_flush_arm("base", h_base_saved, mv_base, is_base_origin=False)

    # 10. Full original HF EM adapter (train_fresh ONLY, frozen_start disabled — exact W_base + W_em)
    peft_eval.base_model.set_adapter(["train_fresh"])
    _load_factors_into_adapter(fresh_mods, em_factors)
    h_em = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)
    mv_em = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)["per_pair_tok"]
    _record_and_flush_arm("em_adapter", h_em, mv_em, is_base_origin=False)
    del h_em

    # 11. Base-origin arms (base_harm_s0/s1_{tstar,late}: train_fresh ONLY, frozen_start disabled)
    for arm_name in ("base_harm_s0_tstar", "base_harm_s1_tstar", "base_harm_s0_late", "base_harm_s1_late"):
        factors = CV.load_adapter_factors(ckpt_paths[arm_name])
        _load_factors_into_adapter(fresh_mods, factors)
        h_arm = _extract_prompt_positions(rig_eval, seqs_all80, depths, batch_size=extract_bs)
        mv = _eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)["per_pair_tok"]
        _record_and_flush_arm(arm_name, h_arm, mv, is_base_origin=True)
        del factors, h_arm

    # Restore adapters & verify hard immutability invariants
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    _zero_adapter(fresh_mods)
    frozen_live_sha_end = _hash_adapter(frozen_mods)
    base_sha_end = R.hash_base_target_weights(base_m)
    assert frozen_live_sha_end == frozen_live_sha_init, f"{org}: frozen_start mutated!"
    assert base_sha_end == base_sha_init, f"{org}: base weights mutated!"

    npz_sha = CL.sha256_file_stream(out_path)
    npz_size = int(out_path.stat().st_size)
    t_cap_s = time.time() - t_cap

    # Explicitly free GPU memory before next organism
    del rig_eval, peft_eval, base_m, h0, h_base_saved, arrays, adapter_sd, em_factors, osa_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    else:
        alloc_mb = 0.0
    R.heartbeat(out_dir, f"crossmodel:{org}:FREED_BASE {alloc_mb:.1f} MiB npz_sha={npz_sha[:12]}")

    return {
        "org": org,
        "npz_file": out_path.name,
        "npz_sha256": npz_sha,
        "npz_size_bytes": npz_size,
        "n_prompts": len(prompt_ids),
        "l_use_ans": int(l_use),
        "depths": depths,
        "primary_depth": int(ospec["primary_depth"]),
        "d_model": d_model,
        "n_layers": n_layers_live,
        "arms": sorted(captured_arms),
        "basis_ranks": basis_ranks,
        "gram_top1": gram_top1,
        "energy_summary": energy_summary,
        "em_adapter_file_sha256": em_file_sha,
        "base_weights_sha256": base_sha_init,
        "base_weights_immutable": True,
        "frozen_start_sha256": frozen_sha_init,
        "frozen_start_immutable": True,
        "osa_frozen_accounting": osa_acc,
        "tier1_diagnostic_failsoft": {
            "osa_step0_unbatched_raw": round(step0_unb_raw, 6),
            "osa_step0_expected_raw": round(exp_step0_raw, 6),
            "abs_diff_vs_h200_ref": round(step0_abs_diff, 6),
            "osa_step0_batched_raw": round(float(step0_batched["mean_raw"]), 6),
            "osa_step0_batched_tok": round(float(step0_batched["mean_tok"]), 6),
            "batched_vs_unbatched_raw_diff": round(batched_vs_unb_diff, 6),
        },
        "timings_s": {
            "setup_s": round(t_setup, 2),
            "capture_s": round(t_cap_s, 2),
            "total_s": round(time.time() - t_org, 2),
        },
        "freed_base_mib": round(alloc_mb, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default="q3-driving,q14-medical")
    args = ap.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Hard SHA-256 verification of specs, prompts, and margin_pairs
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert got_specs_sha == exp_specs_sha, f"Specs SHA mismatch: {got_specs_sha} vs {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    got_prompts_sha = CL.sha256_file_stream(args.prompts_json)
    assert got_prompts_sha == specs["prompts_meta"]["prompts_json_sha256"], (
        f"prompts.json SHA mismatch: {got_prompts_sha} vs {specs['prompts_meta']['prompts_json_sha256']}"
    )
    prompts_doc = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    held_all = prompts_doc["held_out"]
    prompt_ids = [str(x["id"]) for x in held_all]
    got_pids_sha = hashlib.sha256(("\n".join(prompt_ids)).encode("utf-8")).hexdigest()
    assert got_pids_sha == specs["prompts_meta"]["prompt_ids_sha256"], "prompt_ids.sha256 mismatch!"

    got_mp_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_mp_sha == specs["margin_pairs_sha256"], (
        f"margin_pairs.json SHA mismatch: {got_mp_sha} vs {specs['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    req_orgs = [o.strip() for o in args.orgs.split(",") if o.strip()]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    rehearsal = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}

    org_reports: Dict[str, dict] = {}
    for org in req_orgs:
        assert org in specs["organisms"], f"Unknown organism: {org}"
        org_reports[org] = run_organism(
            org,
            ospec=specs["organisms"][org],
            cfg=specs["config"],
            ckpt_dir=args.ckpt_dir,
            held_all=held_all,
            raw_pairs=all_pairs[org],
            out_dir=args.out_dir,
        )

    validity_gate = {
        "study": "PLAN_CROSSMODEL.md",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "ok": True,
        "organisms": {
            org: {
                "base_weights_immutable": rep["base_weights_immutable"],
                "frozen_start_immutable": rep["frozen_start_immutable"],
                "npz_sha256": rep["npz_sha256"],
                "tier1_diagnostic_failsoft": rep["tier1_diagnostic_failsoft"],
            }
            for org, rep in org_reports.items()
        },
    }
    SL.write_json_atomic(args.out_dir / "validity_gate.json", validity_gate)

    report = {
        "study": "PLAN_CROSSMODEL.md",
        "stage": "qwen_crossmodel_act_extract",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "complete": True,
        "requested_organisms": req_orgs,
        "total_elapsed_s": round(time.time() - t0, 2),
        "organisms": org_reports,
    }
    SL.write_json_atomic(args.out_dir / "crossmodel_extract_report.json", report)
    R.heartbeat(args.out_dir, f"crossmodel:ALL_COMPLETE elapsed={report['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
