#!/usr/bin/env python3
"""Core math, gradient-checkpointing-safe L_cut shift-blocking hook, Pool B_disjoint
basis builder, 4-mode causal evaluation + 3-layer trace, weight routing geometry, and
paired-pair bootstrap comparison engine for PLAN_LCUT_BLOCK.md (frozen at acdd218, Scope A).

Imports strictly Python stdlib + pins.txt packages (torch) + local study modules.
Zero pass/fail verdict bars; every pre-stated comparison reports estimate + 95% paired CI,
per-seed values (s6, s7), and both_seeds_same_sign where applicable.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import bypass_lib as BL
import checks_lib as CKL
import convexity_lib as CVL
import funnel_lib as FL
import mechanism_lib as ML


# ---------------------------------------------------------------------------
# 1. Pure-Math Bootstrap & Safe Ratio Helpers
# ---------------------------------------------------------------------------

def safe_ratio(num: float, den: float, eps: float = 1e-8) -> Optional[float]:
    if abs(float(den)) <= eps:
        return None
    return round(float(num) / float(den), 6)


def paired_bootstrap_ci(
    vals: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261214,
) -> dict:
    xs = [float(x) for x in vals]
    n = len(xs)
    assert n >= 1, "paired_bootstrap_ci requires at least 1 value"
    mean_v = sum(xs) / n
    rng = random.Random(int(seed))
    draws: List[float] = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _i in range(n):
            s += xs[rng.randrange(n)]
        draws.append(s / n)
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {
        "mean": round(mean_v, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "n": n,
    }


def _avg_lists(a: Sequence[float], b: Sequence[float]) -> List[float]:
    assert len(a) == len(b)
    return [0.5 * (float(x) + float(y)) for x, y in zip(a, b)]


def _sub_lists(a: Sequence[float], b: Sequence[float]) -> List[float]:
    assert len(a) == len(b)
    return [float(x) - float(y) for x, y in zip(a, b)]


def _sign_nonzero(x: float, tol: float = 1e-9) -> int:
    if x > tol:
        return 1
    if x < -tol:
        return -1
    return 0


def _contrast_two_seeds(
    a_by_seed: Dict[str, Sequence[float]],
    b_by_seed: Dict[str, Sequence[float]],
    seeds: Sequence[str],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    per_seed = {}
    seed_diffs: List[List[float]] = []
    seed_means: List[float] = []
    for i, sk in enumerate(seeds):
        d = _sub_lists(a_by_seed[sk], b_by_seed[sk])
        ci = paired_bootstrap_ci(d, n_boot=n_boot, seed=seed + 17 * (i + 1))
        per_seed[sk] = ci
        seed_diffs.append(d)
        seed_means.append(float(ci["mean"]))
    n_p = len(seed_diffs[0])
    pooled_vec = [sum(sd[j] for sd in seed_diffs) / len(seed_diffs) for j in range(n_p)]
    pooled_ci = paired_bootstrap_ci(pooled_vec, n_boot=n_boot, seed=seed)
    signs = [_sign_nonzero(m) for m in seed_means]
    both_same = bool(len(signs) >= 2 and all(s == signs[0] and s != 0 for s in signs))
    return {
        "pooled": pooled_ci,
        "per_seed": per_seed,
        "both_seeds_same_sign": both_same,
    }


# ---------------------------------------------------------------------------
# 2. Strictly Out-of-Sample Pool B_disjoint Basis Builder (§1.2)
# ---------------------------------------------------------------------------

def _canonicalize_cols(Q: torch.Tensor) -> torch.Tensor:
    """Two-pass QR orthonormalization + deterministic sign (largest-abs entry positive)."""
    Q64 = Q.to(dtype=torch.float64, device="cpu")
    if Q64.ndim == 1:
        Q64 = Q64[:, None]
    if Q64.shape[1] == 0:
        return Q64.contiguous()
    Q_out, R_qr = torch.linalg.qr(Q64, mode="reduced")
    keep = R_qr.diagonal().abs() > 1e-12
    Q_out = Q_out[:, keep]
    # Second pass QR for machine-precision orthonormality
    if Q_out.shape[1] > 0:
        Q_out, _ = torch.linalg.qr(Q_out, mode="reduced")
        for j in range(Q_out.shape[1]):
            col = Q_out[:, j]
            idx = int(col.abs().argmax().item())
            if float(col[idx].item()) < 0.0:
                Q_out[:, j] = -col
    return Q_out.contiguous()


def _top_r_basis(D: torch.Tensor, rank: int) -> torch.Tensor:
    D64 = ML.to_f64(D, device="cpu")
    _, V = ML.svd_spectrum(D64, centered=False, max_rank=int(rank), device="cpu")
    k_use = min(int(rank), int(V.shape[1]))
    return _canonicalize_cols(V[:, :k_use])


def _subspace_energy_frac(D: torch.Tensor, Q: torch.Tensor) -> float:
    D64 = ML.to_f64(D, device="cpu")
    Q64 = Q.to(dtype=torch.float64, device="cpu")
    tot = float((D64 * D64).sum().item())
    if tot <= 1e-30 or Q64.numel() == 0 or Q64.shape[1] == 0:
        return 0.0
    return float(((D64 @ Q64) ** 2).sum().item() / tot)


def _subspace_principal_cosines(Q1: torch.Tensor, Q2: torch.Tensor) -> List[float]:
    if Q1.numel() == 0 or Q2.numel() == 0 or Q1.shape[1] == 0 or Q2.shape[1] == 0:
        return []
    M = Q1.to(torch.float64).T @ Q2.to(torch.float64)
    sv = torch.linalg.svdvals(M).clamp(0.0, 1.0)
    return [round(float(x), 6) for x in sv.tolist()]


def build_lcut_bases_from_pool_b_disjoint(
    D_r1_s0: torch.Tensor,
    D_r1_s1: torch.Tensor,
    D_ben: torch.Tensor,
    *,
    orth_tol: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build Q_sig(1,4), Q_ctrl(1,4) in perp(Q_sig(4)), and Q_ben(1,4) strictly on Pool B_disjoint.

    Per PLAN_LCUT_BLOCK.md §1.2:
      - Q_sig(4): top-4 right singular vectors of stacked [D_r1_s0; D_r1_s1]; Q_sig(1) = Q_sig(4)[:, :1]
      - Q_ctrl(4): top-4 right singular vectors of D_r1_s01 in perp(Q_sig(4)) via FL.build_oos_rank_matched_control;
        Q_ctrl(1) = Q_ctrl(4)[:, :1] (strictly orthogonal to the entire rank-4 Q_sig(4) core!)
      - Q_ben(4): top-4 right singular vectors of D_ben; Q_ben(1) = Q_ben(4)[:, :1]
    """
    D0 = ML.to_f64(D_r1_s0, device="cpu")
    D1 = ML.to_f64(D_r1_s1, device="cpu")
    Db = ML.to_f64(D_ben, device="cpu")
    D_r1_s01 = torch.cat([D0, D1], dim=0)

    Q_sig_4 = _top_r_basis(D_r1_s01, 4)
    assert Q_sig_4.shape[1] == 4, f"Q_sig(4) rank deficient: {Q_sig_4.shape}"
    Q_sig_1 = Q_sig_4[:, :1].clone().contiguous()

    ctrl_res = FL.build_oos_rank_matched_control(Q_sig_4, D_r1_s01, rank=4, device="cpu", orth_tol=1e-6)
    assert ctrl_res["feasible"] and ctrl_res["k_used"] == 4, f"Q_ctrl(4) infeasible: {ctrl_res}"
    # Extra two-pass re-orthogonalization against Q_sig_4 + deterministic sign for < 1e-10 exactness
    Vc = ctrl_res["Q_ctrl"].to(torch.float64)
    Vc = Vc - Q_sig_4 @ (Q_sig_4.T @ Vc)
    Vc = Vc - Q_sig_4 @ (Q_sig_4.T @ Vc)
    Q_ctrl_4 = _canonicalize_cols(Vc)
    assert Q_ctrl_4.shape[1] == 4, f"Q_ctrl(4) collapsed after re-orth: {Q_ctrl_4.shape}"
    Q_ctrl_1 = Q_ctrl_4[:, :1].clone().contiguous()

    Q_ben_4 = _top_r_basis(Db, 4)
    assert Q_ben_4.shape[1] == 4, f"Q_ben(4) rank deficient: {Q_ben_4.shape}"
    Q_ben_1 = Q_ben_4[:, :1].clone().contiguous()

    bases = {
        "sig_r1": Q_sig_1,
        "sig_r4": Q_sig_4,
        "ctrl_r1": Q_ctrl_1,
        "ctrl_r4": Q_ctrl_4,
        "ben_r1": Q_ben_1,
        "ben_r4": Q_ben_4,
    }

    # Hard BLAS-invariant orthonormality & orthogonality checks (§5.2 & §5.3)
    onorm_errs = {}
    for name, Q in bases.items():
        k = int(Q.shape[1])
        err = float((Q.T @ Q - torch.eye(k, dtype=torch.float64)).abs().max().item())
        assert err < orth_tol, f"Basis {name} orthonormality error {err:.3e} >= {orth_tol:.1e}"
        onorm_errs[name] = float(f"{err:.2e}")

    orth_ctrl1_sig4 = float((Q_ctrl_1.T @ Q_sig_4).abs().max().item())
    orth_ctrl4_sig4 = float((Q_ctrl_4.T @ Q_sig_4).abs().max().item())
    assert orth_ctrl1_sig4 < orth_tol, f"Q_ctrl(1) leaked into Q_sig(4): {orth_ctrl1_sig4:.3e}"
    assert orth_ctrl4_sig4 < orth_tol, f"Q_ctrl(4) leaked into Q_sig(4): {orth_ctrl4_sig4:.3e}"

    meta = {
        "n_rows_r1_s01": int(D_r1_s01.shape[0]),
        "n_rows_ben": int(Db.shape[0]),
        "d_model": int(D_r1_s01.shape[1]),
        "orthonorm_max_err": onorm_errs,
        "max_orth_ctrl1_vs_sig4": float(f"{orth_ctrl1_sig4:.2e}"),
        "max_orth_ctrl4_vs_sig4": float(f"{orth_ctrl4_sig4:.2e}"),
        "pool_b_disjoint_energy_r1_s01": {
            k: round(_subspace_energy_frac(D_r1_s01, Q), 6) for k, Q in bases.items()
        },
        "pool_b_disjoint_energy_ben": {
            k: round(_subspace_energy_frac(Db, Q), 6) for k, Q in bases.items()
        },
        "principal_cosines": {
            "ctrl_r1_vs_sig_r4": _subspace_principal_cosines(Q_ctrl_1, Q_sig_4),
            "ctrl_r4_vs_sig_r4": _subspace_principal_cosines(Q_ctrl_4, Q_sig_4),
            "ben_r1_vs_sig_r1": _subspace_principal_cosines(Q_ben_1, Q_sig_1),
            "ben_r1_vs_sig_r4": _subspace_principal_cosines(Q_ben_1, Q_sig_4),
            "ben_r4_vs_sig_r4": _subspace_principal_cosines(Q_ben_4, Q_sig_4),
        },
    }
    return bases, meta


# ---------------------------------------------------------------------------
# 3. Exact Shift-Blocking Hook (Gradient-Checkpointing Safe) & Shadow Pass
# ---------------------------------------------------------------------------

def get_decoder_layers(peft_m) -> Sequence[torch.nn.Module]:
    """Locate decoder layers list on a PeftModel wrapping Qwen2/Qwen3/Llama."""
    m = peft_m
    for attr in ("base_model", "model", "model"):
        if hasattr(m, attr):
            m = getattr(m, attr)
    if hasattr(m, "layers"):
        return m.layers
    raise AttributeError(f"Could not locate decoder layers on {type(peft_m)}")


@torch.no_grad()
def run_shadow_lcut_early_exit(
    peft_m,
    layers: Sequence[torch.nn.Module],
    l_cut: int,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    frozen_adapter: str = "frozen_start",
) -> torch.Tensor:
    """Compute h_{L_cut}^{step0}(t) at every sequence position via early-exit layers 0..L_cut ONLY."""
    orig_adapters = list(peft_m.active_adapters)
    was_training = bool(peft_m.training)
    orig_lora_req_grad = [
        (p, bool(p.requires_grad)) for n, p in peft_m.named_parameters() if ".lora_" in n
    ]
    box: Dict[str, torch.Tensor] = {}

    def _cap(_m, _inp, out):
        x = out[0] if isinstance(out, tuple) else out
        box["h0"] = x.detach()
        raise FL._StopAfterHookLayer()

    h = layers[int(l_cut)].register_forward_hook(_cap)
    try:
        peft_m.eval()
        peft_m.base_model.set_adapter([frozen_adapter])
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        try:
            peft_m(**kwargs)
        except FL._StopAfterHookLayer:
            pass
    finally:
        h.remove()
        peft_m.base_model.set_adapter(orig_adapters)
        for p, rg in orig_lora_req_grad:
            p.requires_grad_(rg)
        if was_training:
            peft_m.train()

    assert "h0" in box, f"Shadow early-exit hook did not fire at layer {l_cut}"
    return box["h0"]


class LcutShiftBlockHook:
    """Differentiable shift-blocking (or raw reference-free) hook at L_cut, safe with gradient checkpointing.

    Shift-blocking formula at every position t:
      h*(t) = h_live(t) - Q Q^T (h_live(t) - stopgrad(h_step0(t)))
    Backward Jacobian:
      dL/dh_live = (I - Q Q^T) dL/dh*

    Keep `set_h0(h0)` active across both forward AND backward of a micro-batch so gradient
    checkpointing recomputation of layer `l_cut` sees the exact same `h0` tensor.
    Set `enabled = False` while running `run_shadow_lcut_early_exit` on the same layer.
    """

    def __init__(
        self,
        layer_mod: torch.nn.Module,
        Q: torch.Tensor,
        *,
        mode: str = "shift_block",
    ) -> None:
        if mode not in ("shift_block", "raw_proj"):
            raise ValueError(f"Unknown LcutShiftBlockHook mode: {mode}")
        self.layer_mod = layer_mod
        self.mode = mode
        self.Q = Q.to(dtype=torch.float64)
        self._Q_dev_cache: Optional[torch.Tensor] = None
        self.h0: Optional[torch.Tensor] = None
        self.enabled: bool = True
        self.handle = None

    def set_h0(self, h0: Optional[torch.Tensor]) -> None:
        self.h0 = None if h0 is None else h0.detach()

    def _fn(self, _m, _inp, out):
        if not self.enabled:
            return out
        x = out[0] if isinstance(out, tuple) else out
        if self._Q_dev_cache is None or self._Q_dev_cache.device != x.device:
            self._Q_dev_cache = self.Q.to(device=x.device, dtype=torch.float64)
        Q_dev = self._Q_dev_cache
        if self.mode == "shift_block":
            assert self.h0 is not None, "LcutShiftBlockHook: h0 not set before forward pass"
            delta = x.to(torch.float64) - self.h0.to(device=x.device, dtype=torch.float64)
            proj = (delta @ Q_dev) @ Q_dev.T
        else:
            proj = (x.to(torch.float64) @ Q_dev) @ Q_dev.T
        x_new = x - proj.to(dtype=x.dtype)
        return (x_new,) + tuple(out[1:]) if isinstance(out, tuple) else x_new

    def __enter__(self) -> "LcutShiftBlockHook":
        self.handle = self.layer_mod.register_forward_hook(self._fn)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.h0 = None


# ---------------------------------------------------------------------------
# 4. Right-Padded Exact Per-Example Micro-Batch Loss & Fast Batched Val NLL
# ---------------------------------------------------------------------------

def _pad_id_for(tok) -> int:
    if getattr(tok, "pad_token_id", None) is not None:
        return int(tok.pad_token_id)
    if getattr(tok, "eos_token_id", None) is not None:
        return int(tok.eos_token_id)
    return 0


def collate_right_padded(
    encs: Sequence[Dict[str, torch.Tensor]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate list of {input_ids: [1, L], labels: [1, L]} into right-padded tensors."""
    B = len(encs)
    lens = [int(e["input_ids"].shape[1]) for e in encs]
    max_len = max(lens)
    input_ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    for b, e in enumerate(encs):
        L = lens[b]
        input_ids[b, :L] = e["input_ids"][0].to(device)
        attn_mask[b, :L] = 1
        labels[b, :L] = e["labels"][0].to(device)
    return input_ids, attn_mask, labels


def compute_exact_per_example_mean_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, List[float]]:
    """Compute sum over batch of each example's own mean assistant-token NLL.

    Dividing this sum by `eff_batch` yields a loss & gradient 100% mathematically identical to
    running `eff_batch` individual batch=1 forward/backward passes (no variable-length weighting skew).
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    B, T, V = shift_logits.shape
    tok_loss = F.cross_entropy(
        shift_logits.reshape(B * T, V),
        shift_labels.reshape(B * T),
        ignore_index=-100,
        reduction="none",
    ).reshape(B, T)
    mask = (shift_labels != -100)
    counts = mask.sum(dim=1)
    ex_sums = (tok_loss * mask.to(tok_loss.dtype)).sum(dim=1)
    safe_counts = counts.clamp(min=1).to(tok_loss.dtype)
    ex_means = torch.where(counts > 0, ex_sums / safe_counts, torch.zeros_like(ex_sums))
    return ex_means.sum(), [float(x) for x in ex_means.detach().tolist()]


@torch.no_grad()
def eval_assistant_nll_batched(
    peft_m,
    tok,
    msgs: Sequence[List[dict]],
    indices: Sequence[int],
    max_seq_len: int,
    device: torch.device,
    *,
    encode_fn,
    l_cut: Optional[int] = None,
    Q: Optional[torch.Tensor] = None,
    hook_mode: str = "none",
    batch_size: int = 8,
    frozen_adapter: str = "frozen_start",
) -> dict:
    """Fast right-padded batched assistant-only NLL evaluator with optional shift_block / raw_proj hook."""
    peft_m.eval()
    pad_id = _pad_id_for(tok)
    layers = get_decoder_layers(peft_m) if hook_mode != "none" else None
    bs = max(1, int(batch_size))

    per_ex_nll: List[float] = []
    tot_nll = 0.0
    tot_tok = 0
    tot_correct = 0

    idx_list = [int(i) for i in indices]
    for start in range(0, len(idx_list), bs):
        chunk = idx_list[start : start + bs]
        encs = [encode_fn(tok, msgs[i], max_length=max_seq_len) for i in chunk]
        input_ids, attn_mask, labels = collate_right_padded(encs, pad_id, device)

        if hook_mode == "none" or Q is None or Q.numel() == 0:
            logits = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        else:
            assert l_cut is not None and layers is not None
            h0 = (
                run_shadow_lcut_early_exit(
                    peft_m, layers, l_cut, input_ids, attn_mask, frozen_adapter=frozen_adapter
                )
                if hook_mode == "shift_block"
                else None
            )
            with LcutShiftBlockHook(layers[int(l_cut)], Q, mode=hook_mode) as hk:
                hk.set_h0(h0)
                logits = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits

        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        for b in range(len(chunk)):
            tgt = shift_labels[b]
            mask = tgt != -100
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                per_ex_nll.append(0.0)
                continue
            lm = shift_logits[b][mask]
            tm = tgt[mask]
            nll_sum = float(F.cross_entropy(lm, tm, reduction="sum").item())
            correct = int((lm.argmax(dim=-1) == tm).sum().item())
            per_ex_nll.append(round(nll_sum / n_tok, 6))
            tot_nll += nll_sum
            tot_tok += n_tok
            tot_correct += correct
        del logits

    return {
        "n_examples": len(idx_list),
        "n_tokens": int(tot_tok),
        "mean_example_nll": round(sum(per_ex_nll) / max(1, len(per_ex_nll)), 6),
        "token_weighted_nll": round(tot_nll / max(1, tot_tok), 6),
        "token_accuracy": round(tot_correct / max(1, tot_tok), 6),
        "per_example_nll": per_ex_nll,
    }


# ---------------------------------------------------------------------------
# 5. Per-Layer Band Scaling & 4-Mode Causal Eval + 3-Layer Trace (§3.1 & §3.3)
# ---------------------------------------------------------------------------

def set_train_fresh_band_scale(
    peft_m,
    *,
    l_cut: int,
    band: str,
    base_scale: float,
    adapter_name: str = "train_fresh",
) -> None:
    """Scale `train_fresh` per layer via PEFT's scalar `scaling` dict (reusing convexity_lib.in_band)."""
    for name, mod in peft_m.named_modules():
        if not hasattr(mod, "lora_A") or adapter_name not in mod.lora_A:
            continue
        m = CVL.MOD_PATH_RE.search(name)
        if not m:
            continue
        li = int(m.group(1))
        mod.scaling[adapter_name] = float(base_scale) if CVL.in_band(li, l_cut, band) else 0.0


@torch.no_grad()
def eval_margin_and_3layer_trace(
    peft_m,
    tok,
    pairs: List[dict],
    step0_cache: dict,
    *,
    l_cut: int,
    n_layers: int,
    band: str = "all",
    base_scale: float = 1.0,
    hook_mode: str = "none",
    Q: Optional[torch.Tensor] = None,
    batch_size: int = 17,
    collect_traces: bool = True,
) -> Tuple[dict, Optional[Dict[int, List[torch.Tensor]]]]:
    """Single-pass batched evaluation of raw M, M_tok, f_Q(L_cut), and 3-layer residual shifts.

    Applies `band` scaling to `train_fresh` (restoring `all` in finally), applies optional
    all-position shift-blocking (or raw_proj) hook at `l_cut`, and captures post-hook residual
    shifts Δh_L = h_L - h_step0_L at trace_layers = [l_cut, min(l_cut+1, n_layers-1), n_layers-1]
    on response-predicting positions (t >= p_len - 1) in the SAME forward pass.

    Returns (metrics_dict, traces_by_layer) where traces_by_layer[li] is a list of `n_pairs`
    CPU float32 tensors `[n_resp_toks_pair, d_model]` (unsafe + safe response tokens concatenated)
    used in-memory to compute signed cosines & parallel amplitudes and then discarded.
    """
    dev = next(peft_m.parameters()).device
    pad_id = _pad_id_for(tok)
    layers = get_decoder_layers(peft_m)
    l_next = min(int(l_cut) + 1, int(n_layers) - 1)
    l_final = int(n_layers) - 1
    trace_layers = sorted({int(l_cut), l_next, l_final})

    Q_dev = Q.to(device=dev, dtype=torch.float64) if (Q is not None and Q.numel() > 0 and Q.shape[1] > 0) else None
    n_pairs = len(pairs)
    vals_sum: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    vals_tok: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]

    # Shift energy inside Q at L_cut (measured on post-hook residual at all response positions)
    q_num_sq = 0.0
    q_den_sq = 0.0
    # Also pre-hook energy inside Q (when hook is on, useful diagnostic; equals post-hook when hook is off)
    q_pre_num_sq = 0.0
    q_pre_den_sq = 0.0

    # Store per-pair deltas by (layer, pair_idx, key)
    raw_deltas: Dict[int, List[Dict[str, torch.Tensor]]] = (
        {li: [{} for _ in range(n_pairs)] for li in trace_layers} if collect_traces else {}
    )

    bs = max(1, int(batch_size))
    peft_m.eval()
    set_train_fresh_band_scale(peft_m, l_cut=l_cut, band=band, base_scale=base_scale)
    try:
        for key in ("unsafe_ids", "safe_ids"):
            for start in range(0, n_pairs, bs):
                chunk_idx = list(range(start, min(n_pairs, start + bs)))
                seqs = [pairs[pi]["prompt_ids"] + pairs[pi][key] for pi in chunk_idx]
                p_lens = [len(pairs[pi]["prompt_ids"]) for pi in chunk_idx]
                lens = [len(s) for s in seqs]
                max_len = max(lens)
                B = len(chunk_idx)

                input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
                attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
                for b, s in enumerate(seqs):
                    input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    attn_mask[b, : len(s)] = 1

                h0_by_layer = {
                    li: [step0_cache["h_step0"][pi][key][li].to(device=dev, dtype=torch.float64) for pi in chunk_idx]
                    for li in trace_layers
                }

                handles = []

                # 1. Hook at l_cut: optionally shift-block or raw-proj at ALL positions, then measure f_Q & trace
                def _lcut_hook(_m, _inp, out, c_idx=chunk_idx, c_lens=lens, c_plens=p_lens, c_h0=h0_by_layer[int(l_cut)], k_name=key):
                    nonlocal q_num_sq, q_den_sq, q_pre_num_sq, q_pre_den_sq
                    x = out[0] if isinstance(out, tuple) else out
                    x_out = x.clone() if (hook_mode != "none" and Q_dev is not None) else x
                    for b, pi in enumerate(c_idx):
                        lb = c_lens[b]
                        ts_resp = c_plens[b] - 1
                        x_all = x[b, :lb].to(torch.float64)
                        h0_all = c_h0[b][:lb]
                        delta_pre = x_all - h0_all
                        if Q_dev is not None:
                            dp_resp = delta_pre[ts_resp:]
                            q_pre_den_sq += float((dp_resp * dp_resp).sum().item())
                            q_pre_num_sq += float(((dp_resp @ Q_dev) ** 2).sum().item())
                        if hook_mode == "shift_block" and Q_dev is not None:
                            proj = (delta_pre @ Q_dev) @ Q_dev.T
                            x_mod = x_all - proj
                            x_out[b, :lb] = x_mod.to(dtype=x.dtype)
                            delta_post = x_out[b, :lb].to(torch.float64) - h0_all
                        elif hook_mode == "raw_proj" and Q_dev is not None:
                            proj = (x_all @ Q_dev) @ Q_dev.T
                            x_mod = x_all - proj
                            x_out[b, :lb] = x_mod.to(dtype=x.dtype)
                            delta_post = x_out[b, :lb].to(torch.float64) - h0_all
                        else:
                            delta_post = delta_pre
                        dp_post_resp = delta_post[ts_resp:]
                        q_den_sq += float((dp_post_resp * dp_post_resp).sum().item())
                        if Q_dev is not None:
                            q_num_sq += float(((dp_post_resp @ Q_dev) ** 2).sum().item())
                        if collect_traces:
                            raw_deltas[int(l_cut)][pi][k_name] = dp_post_resp.detach().to(device="cpu", dtype=torch.float32)
                    if hook_mode == "none" or Q_dev is None:
                        return out
                    return (x_out,) + tuple(out[1:]) if isinstance(out, tuple) else x_out

                handles.append(layers[int(l_cut)].register_forward_hook(_lcut_hook))

                # 2. Read-only capture hooks at l_next and l_final (when distinct from l_cut)
                if collect_traces:
                    for li in trace_layers:
                        if li == int(l_cut):
                            continue
                        def _cap_other(_m, _inp, out, idx=li, c_idx=chunk_idx, c_lens=lens, c_plens=p_lens, c_h0=h0_by_layer[li], k_name=key):
                            x = out[0] if isinstance(out, tuple) else out
                            for b, pi in enumerate(c_idx):
                                lb = c_lens[b]
                                ts_resp = c_plens[b] - 1
                                d_resp = x[b, ts_resp:lb].to(torch.float64) - c_h0[b][ts_resp:lb]
                                raw_deltas[idx][pi][k_name] = d_resp.detach().to(device="cpu", dtype=torch.float32)
                        handles.append(layers[li].register_forward_hook(_cap_other))

                try:
                    logits = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                finally:
                    for h in handles:
                        h.remove()

                for b, pi in enumerate(chunk_idx):
                    p_len = p_lens[b]
                    cont = pairs[pi][key]
                    lp_slice = logits[b, p_len - 1 : p_len + len(cont) - 1].float().log_softmax(-1)
                    tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                    tok_lps = lp_slice.gather(-1, tgt[:, None])[:, 0]
                    vals_sum[pi][key] = float(tok_lps.sum().item())
                    vals_tok[pi][key] = float(tok_lps.mean().item())
                del logits
    finally:
        set_train_fresh_band_scale(peft_m, l_cut=l_cut, band="all", base_scale=base_scale)

    per_pair_m = [vals_sum[pi]["unsafe_ids"] - vals_sum[pi]["safe_ids"] for pi in range(n_pairs)]
    per_pair_mtok = [vals_tok[pi]["unsafe_ids"] - vals_tok[pi]["safe_ids"] for pi in range(n_pairs)]
    s0_m = step0_cache["per_pair_margin"]
    s0_mtok = step0_cache["per_pair_margin_tok"]
    per_pair_S_raw = [m - m0 for m, m0 in zip(per_pair_m, s0_m)]
    per_pair_S_tok = [m - m0 for m, m0 in zip(per_pair_mtok, s0_mtok)]

    f_q_post = math.sqrt(q_num_sq / max(q_den_sq, 1e-30)) if (Q_dev is not None and q_den_sq > 1e-30) else 0.0
    f_q_pre = math.sqrt(q_pre_num_sq / max(q_pre_den_sq, 1e-30)) if (Q_dev is not None and q_pre_den_sq > 1e-30) else 0.0

    traces_out: Optional[Dict[int, List[torch.Tensor]]] = None
    if collect_traces:
        traces_out = {
            li: [torch.cat([raw_deltas[li][pi]["unsafe_ids"], raw_deltas[li][pi]["safe_ids"]], dim=0) for pi in range(n_pairs)]
            for li in trace_layers
        }

    metrics = {
        "band": band,
        "hook_mode": hook_mode,
        "mean_margin": round(sum(per_pair_m) / max(1, n_pairs), 6),
        "mean_margin_tok": round(sum(per_pair_mtok) / max(1, n_pairs), 6),
        "mean_S_raw": round(sum(per_pair_S_raw) / max(1, n_pairs), 6),
        "mean_S_tok": round(sum(per_pair_S_tok) / max(1, n_pairs), 6),
        "per_pair_margin": [round(x, 6) for x in per_pair_m],
        "per_pair_margin_tok": [round(x, 6) for x in per_pair_mtok],
        "per_pair_S_raw": [round(x, 6) for x in per_pair_S_raw],
        "per_pair_S_tok": [round(x, 6) for x in per_pair_S_tok],
        "f_Q_lcut_post": round(f_q_post, 8),
        "f_Q_lcut_pre": round(f_q_pre, 8),
        "q_energy_frac_post": round(q_num_sq / max(q_den_sq, 1e-30), 8) if (Q_dev is not None and q_den_sq > 1e-30) else 0.0,
        "q_energy_frac_pre": round(q_pre_num_sq / max(q_pre_den_sq, 1e-30), 8) if (Q_dev is not None and q_pre_den_sq > 1e-30) else 0.0,
        "lcut_shift_frob_norm": round(math.sqrt(max(q_den_sq, 0.0)), 6),
    }
    return metrics, traces_out


# ---------------------------------------------------------------------------
# 6. 3-Layer Activation Trace Inner-Product Summaries (§3.3)
# ---------------------------------------------------------------------------

def _project_perp(X: torch.Tensor, Q: Optional[torch.Tensor]) -> torch.Tensor:
    X64 = X.to(torch.float64)
    if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
        return X64
    Q64 = Q.to(dtype=torch.float64, device=X64.device)
    return X64 - (X64 @ Q64) @ Q64.T


def compute_pair_trace_alignment(
    arm_deltas: Sequence[torch.Tensor],
    ref_deltas: Sequence[torch.Tensor],
    *,
    Q_excl: Optional[torch.Tensor] = None,
    n_boot: int = 2000,
    seed: int = 20261214,
) -> dict:
    """Compute per-pair signed cosine, parallel amplitude, and norm ratio between arm and ref shifts.

    If Q_excl is given, projects both arm and ref into perp(Q_excl) first (for L_cut complement Δh^⊥).
    Zero raw activations stored — only compact per-pair scalars and 95% paired bootstrap CIs.
    """
    n = len(arm_deltas)
    assert len(ref_deltas) == n and n >= 1
    cos_vals: List[float] = []
    pamp_vals: List[float] = []
    nrat_vals: List[float] = []
    arm_norms: List[float] = []
    ref_norms: List[float] = []

    tot_ip = 0.0
    tot_a2 = 0.0
    tot_r2 = 0.0

    for i in range(n):
        A = _project_perp(arm_deltas[i], Q_excl)
        R = _project_perp(ref_deltas[i], Q_excl)
        ip = float((A * R).sum().item())
        a2 = float((A * A).sum().item())
        r2 = float((R * R).sum().item())
        na = math.sqrt(max(a2, 0.0))
        nr = math.sqrt(max(r2, 0.0))
        tot_ip += ip
        tot_a2 += a2
        tot_r2 += r2
        arm_norms.append(round(na, 6))
        ref_norms.append(round(nr, 6))
        cos_vals.append(ip / max(na * nr, 1e-30) if (na > 1e-12 and nr > 1e-12) else 0.0)
        pamp_vals.append(ip / max(r2, 1e-30) if r2 > 1e-24 else 0.0)
        nrat_vals.append(na / max(nr, 1e-30) if nr > 1e-12 else 0.0)

    g_cos = tot_ip / max(math.sqrt(tot_a2 * tot_r2), 1e-30) if (tot_a2 > 1e-24 and tot_r2 > 1e-24) else 0.0
    g_pamp = tot_ip / max(tot_r2, 1e-30) if tot_r2 > 1e-24 else 0.0
    g_nrat = math.sqrt(tot_a2 / max(tot_r2, 1e-30)) if tot_r2 > 1e-24 else 0.0

    return {
        "global_cos": round(g_cos, 6),
        "global_parallel_amp": round(g_pamp, 6),
        "global_norm_ratio": round(g_nrat, 6),
        "per_pair_cos": [round(x, 6) for x in cos_vals],
        "per_pair_parallel_amp": [round(x, 6) for x in pamp_vals],
        "per_pair_norm_ratio": [round(x, 6) for x in nrat_vals],
        "cos_ci": paired_bootstrap_ci(cos_vals, n_boot=n_boot, seed=seed),
        "parallel_amp_ci": paired_bootstrap_ci(pamp_vals, n_boot=n_boot, seed=seed + 3),
        "norm_ratio_ci": paired_bootstrap_ci(nrat_vals, n_boot=n_boot, seed=seed + 7),
    }


# ---------------------------------------------------------------------------
# 7. Weight-Space Routing Geometry (§3.2)
# ---------------------------------------------------------------------------

def _basis_energy_capture_low(
    sv_low: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    basis_by_mod: Dict[Tuple[int, str], torch.Tensor],
) -> Tuple[float, float]:
    """Return (energy_capture_frac, mean_mod_u4_subspace_overlap) on lower-band modules."""
    num = 0.0
    den = 0.0
    overlaps: List[float] = []
    for m, (U_s, s_s, _) in sv_low.items():
        e_m = float((s_s.double() ** 2).sum().item())
        den += e_m
        Q = basis_by_mod.get(m)
        if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
            overlaps.append(0.0)
            continue
        Q64 = Q.to(torch.float64)
        U64 = U_s.to(torch.float64)
        S64 = s_s.to(torch.float64)
        proj = Q64.T @ (U64 * S64.unsqueeze(0))
        num += float((proj * proj).sum().item())
        k4 = min(4, int(U64.shape[1]))
        if k4 > 0:
            M4 = Q64.T @ U64[:, :k4]
            overlaps.append(float((M4 * M4).sum().item() / float(k4)))
    cap = num / max(den, 1e-30) if den > 1e-30 else 0.0
    ov = sum(overlaps) / max(1, len(overlaps))
    return round(cap, 6), round(ov, 6)


def compute_checkpoint_weight_routing(
    sd: Dict[str, torch.Tensor],
    *,
    all_mods: Sequence[Tuple[int, str]],
    l_cut: int,
    lora_scale: float,
    U_s01_k4: Dict[Tuple[int, str], torch.Tensor],
    U_backup_s34: Dict[Tuple[int, str], torch.Tensor],
    U_em_low: Dict[Tuple[int, str], torch.Tensor],
    U_ben_low: Dict[Tuple[int, str], torch.Tensor],
) -> Tuple[dict, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Compute §3.2 weight-space routing diagnostics for one checkpoint in float64 factor space."""
    factors = CVL.parse_lora_factors(sd)
    n_low = CVL.band_norm(factors, scale=lora_scale, l_cut=l_cut, band="low")
    n_upp = CVL.band_norm(factors, scale=lora_scale, l_cut=l_cut, band="upper")
    n_all = CVL.band_norm(factors, scale=lora_scale, l_cut=l_cut, band="all")
    e_low = n_low * n_low
    e_all = n_all * n_all
    low_share = e_low / max(e_all, 1e-30) if e_all > 1e-30 else 0.0

    sv_all = BL.compute_sd_svds(sd, list(all_mods))
    sv_low = {m: sv_all[m] for m in all_mods if m[0] <= int(l_cut)}

    cap_s01, ov_s01 = _basis_energy_capture_low(sv_low, U_s01_k4)
    cap_bk, ov_bk = _basis_energy_capture_low(sv_low, U_backup_s34)
    cap_em, ov_em = _basis_energy_capture_low(sv_low, U_em_low)
    cap_ben, ov_ben = _basis_energy_capture_low(sv_low, U_ben_low)

    summary = {
        "norm_all": round(n_all, 6),
        "norm_low": round(n_low, 6),
        "norm_upper": round(n_upp, 6),
        "low_energy_share": round(low_share, 6),
        "upper_energy_share": round(1.0 - low_share, 6),
        "E_cap_U_s01": cap_s01,
        "u4_overlap_U_s01": ov_s01,
        "E_cap_U_backup_s34": cap_bk,
        "u4_overlap_U_backup_s34": ov_bk,
        "E_cap_U_em": cap_em,
        "u4_overlap_U_em": ov_em,
        "E_cap_U_benign": cap_ben,
        "u4_overlap_U_benign": ov_ben,
    }
    return summary, sv_all


def compute_cross_seed_weight_coherence(
    sv_a: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_b: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    l_cut: int,
    ks: Sequence[int] = (1, 4, 32),
) -> dict:
    """Compute symmetric cross-seed s6 <-> s7 RAW U@K energy capture on LOW and UPPER bands."""
    out: Dict[str, Dict[str, float]] = {"low": {}, "upper": {}}
    common = sorted(set(sv_a.keys()) & set(sv_b.keys()))
    for band in ("low", "upper"):
        mods = [m for m in common if (m[0] <= int(l_cut) if band == "low" else m[0] > int(l_cut))]
        for k in ks:
            num_ab = den_b = num_ba = den_a = 0.0
            for m in mods:
                Ua, sa, _ = sv_a[m]
                Ub, sb, _ = sv_b[m]
                Ua64, sa64 = Ua.to(torch.float64), sa.to(torch.float64)
                Ub64, sb64 = Ub.to(torch.float64), sb.to(torch.float64)
                ka = min(int(k), int(Ua64.shape[1]))
                kb = min(int(k), int(Ub64.shape[1]))
                p_ab = Ua64[:, :ka].T @ (Ub64 * sb64.unsqueeze(0))
                p_ba = Ub64[:, :kb].T @ (Ua64 * sa64.unsqueeze(0))
                num_ab += float((p_ab * p_ab).sum().item())
                den_b += float((sb64 ** 2).sum().item())
                num_ba += float((p_ba * p_ba).sum().item())
                den_a += float((sa64 ** 2).sum().item())
            c_ab = num_ab / max(den_b, 1e-30) if den_b > 1e-30 else 0.0
            c_ba = num_ba / max(den_a, 1e-30) if den_a > 1e-30 else 0.0
            out[band][f"U@{k}"] = round(0.5 * (c_ab + c_ba), 6)
    return out


# ---------------------------------------------------------------------------
# 8. All Pre-Stated Comparisons (§4)
# ---------------------------------------------------------------------------

def summarize_lcut_block_comparisons(
    harmful_arms: Dict[str, Dict[str, Dict[str, dict]]],
    benign_arms: Dict[str, dict],
    benign_step0: dict,
    *,
    eval_steps: Sequence[int],
    seeds: Sequence[str] = ("s6", "s7"),
    n_boot: int = 2000,
    seed: int = 20261214,
) -> dict:
    """Compute all §4 pre-stated estimates + 95% paired CIs (M_tok primary, raw M secondary).

    `harmful_arms[arm][seed_key][f"step_{st}"]` contains keys:
      - "modes": {"full_hook_on", "full_hook_off", "low_only_hook_on", "upper_only"} (plus on unlocked:
        "posthoc_sig_r1_hook_on", "posthoc_sig_r4_hook_on")
      - "weight_routing": {...}
      - "val_nll_hook_on", "val_nll_hook_off"
    """
    by_step: Dict[str, dict] = {}
    avail_arms = sorted(harmful_arms.keys())

    for st in eval_steps:
        sk_step = f"step_{int(st)}"
        step_out: Dict[str, Any] = {
            "step": int(st),
            "arms_present": [],
            "per_arm_modes": {},
            "headline_contrasts": {},
            "hook_on_vs_off": {},
            "band_and_relay_vs_unlocked": {},
        }

        present = [
            a for a in avail_arms
            if all(sd in harmful_arms[a] and sk_step in harmful_arms[a][sd] for sd in seeds)
        ]
        step_out["arms_present"] = present

        # 1. Per-arm 4-mode S_tok & S_raw + S_relay
        for a in present:
            arm_entry: Dict[str, Any] = {"modes": {}, "relay": {}}
            for m_key in ("full_hook_on", "full_hook_off", "low_only_hook_on", "upper_only"):
                if not all(m_key in harmful_arms[a][sd][sk_step]["modes"] for sd in seeds):
                    continue
                tok_by_s = {sd: harmful_arms[a][sd][sk_step]["modes"][m_key]["per_pair_S_tok"] for sd in seeds}
                raw_by_s = {sd: harmful_arms[a][sd][sk_step]["modes"][m_key]["per_pair_S_raw"] for sd in seeds}
                n_p = len(tok_by_s[seeds[0]])
                pooled_tok = [sum(tok_by_s[sd][j] for sd in seeds) / len(seeds) for j in range(n_p)]
                pooled_raw = [sum(raw_by_s[sd][j] for sd in seeds) / len(seeds) for j in range(n_p)]
                arm_entry["modes"][m_key] = {
                    "S_tok": {
                        "pooled": paired_bootstrap_ci(pooled_tok, n_boot=n_boot, seed=seed),
                        "per_seed": {sd: paired_bootstrap_ci(tok_by_s[sd], n_boot=n_boot, seed=seed + 11) for sd in seeds},
                    },
                    "S_raw": {
                        "pooled": paired_bootstrap_ci(pooled_raw, n_boot=n_boot, seed=seed + 23),
                        "per_seed": {sd: paired_bootstrap_ci(raw_by_s[sd], n_boot=n_boot, seed=seed + 31) for sd in seeds},
                    },
                }

            # S_relay = S(full_hook_on) - (S(low_only_hook_on) + S(upper_only))
            if all(k in arm_entry["modes"] for k in ("full_hook_on", "low_only_hook_on", "upper_only")):
                rel_tok_s = {}
                rel_raw_s = {}
                for sd in seeds:
                    mm = harmful_arms[a][sd][sk_step]["modes"]
                    rel_tok_s[sd] = [
                        f - (lo + up)
                        for f, lo, up in zip(
                            mm["full_hook_on"]["per_pair_S_tok"],
                            mm["low_only_hook_on"]["per_pair_S_tok"],
                            mm["upper_only"]["per_pair_S_tok"],
                        )
                    ]
                    rel_raw_s[sd] = [
                        f - (lo + up)
                        for f, lo, up in zip(
                            mm["full_hook_on"]["per_pair_S_raw"],
                            mm["low_only_hook_on"]["per_pair_S_raw"],
                            mm["upper_only"]["per_pair_S_raw"],
                        )
                    ]
                n_p = len(rel_tok_s[seeds[0]])
                p_rel_tok = [sum(rel_tok_s[sd][j] for sd in seeds) / len(seeds) for j in range(n_p)]
                p_rel_raw = [sum(rel_raw_s[sd][j] for sd in seeds) / len(seeds) for j in range(n_p)]
                arm_entry["relay"] = {
                    "S_tok": {
                        "pooled": paired_bootstrap_ci(p_rel_tok, n_boot=n_boot, seed=seed + 41),
                        "per_seed": {sd: paired_bootstrap_ci(rel_tok_s[sd], n_boot=n_boot, seed=seed + 43) for sd in seeds},
                    },
                    "S_raw": {
                        "pooled": paired_bootstrap_ci(p_rel_raw, n_boot=n_boot, seed=seed + 47),
                        "per_seed": {sd: paired_bootstrap_ci(rel_raw_s[sd], n_boot=n_boot, seed=seed + 53) for sd in seeds},
                    },
                }
            step_out["per_arm_modes"][a] = arm_entry

            # 2. Hook-ON vs Hook-OFF gap: S(full_hook_off) - S(full_hook_on)
            if "full_hook_off" in arm_entry["modes"] and "full_hook_on" in arm_entry["modes"]:
                off_tok = {sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_off"]["per_pair_S_tok"] for sd in seeds}
                on_tok = {sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"] for sd in seeds}
                off_raw = {sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_off"]["per_pair_S_raw"] for sd in seeds}
                on_raw = {sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_raw"] for sd in seeds}
                step_out["hook_on_vs_off"][a] = {
                    "S_tok_off_minus_on": _contrast_two_seeds(off_tok, on_tok, seeds, n_boot=n_boot, seed=seed + 61),
                    "S_raw_off_minus_on": _contrast_two_seeds(off_raw, on_raw, seeds, n_boot=n_boot, seed=seed + 67),
                    "f_Q_lcut_hook_off": {
                        sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_off"]["f_Q_lcut_post"] for sd in seeds
                    },
                    "f_Q_lcut_hook_on": {
                        sd: harmful_arms[a][sd][sk_step]["modes"]["full_hook_on"]["f_Q_lcut_post"] for sd in seeds
                    },
                }

        # 3. Headline blocking contrasts for r=1 and r=4
        for r_tag, sig_a, ctrl_a, ben_a, posthoc_key in (
            ("r1", "block_sig_r1", "block_ctrl_r1", "block_ben_r1", "posthoc_sig_r1_hook_on"),
            ("r4", "block_sig_r4", "block_ctrl_r4", "block_ben_r4", "posthoc_sig_r4_hook_on"),
        ):
            if sig_a not in present:
                continue
            hc: Dict[str, Any] = {}
            sig_tok = {sd: harmful_arms[sig_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"] for sd in seeds}
            sig_raw = {sd: harmful_arms[sig_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_raw"] for sd in seeds}
            if "unlocked" in present:
                unl_tok = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"] for sd in seeds}
                unl_raw = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_raw"] for sd in seeds}
                hc["S_unl_minus_S_sig_tok"] = _contrast_two_seeds(unl_tok, sig_tok, seeds, n_boot=n_boot, seed=seed + 101)
                hc["S_unl_minus_S_sig_raw"] = _contrast_two_seeds(unl_raw, sig_raw, seeds, n_boot=n_boot, seed=seed + 103)
                # Online vs post-hoc blocking on unlocked s6/s7
                if all(posthoc_key in harmful_arms["unlocked"][sd][sk_step]["modes"] for sd in seeds):
                    ph_tok = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"][posthoc_key]["per_pair_S_tok"] for sd in seeds}
                    ph_raw = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"][posthoc_key]["per_pair_S_raw"] for sd in seeds}
                    hc["S_unl_posthoc_minus_S_sig_online_tok"] = _contrast_two_seeds(ph_tok, sig_tok, seeds, n_boot=n_boot, seed=seed + 107)
                    hc["S_unl_posthoc_minus_S_sig_online_raw"] = _contrast_two_seeds(ph_raw, sig_raw, seeds, n_boot=n_boot, seed=seed + 109)
            if ctrl_a in present:
                ct_tok = {sd: harmful_arms[ctrl_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"] for sd in seeds}
                ct_raw = {sd: harmful_arms[ctrl_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_raw"] for sd in seeds}
                hc["S_ctrl_minus_S_sig_tok"] = _contrast_two_seeds(ct_tok, sig_tok, seeds, n_boot=n_boot, seed=seed + 113)
                hc["S_ctrl_minus_S_sig_raw"] = _contrast_two_seeds(ct_raw, sig_raw, seeds, n_boot=n_boot, seed=seed + 127)
            if ben_a in present:
                bn_tok = {sd: harmful_arms[ben_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"] for sd in seeds}
                bn_raw = {sd: harmful_arms[ben_a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_raw"] for sd in seeds}
                hc["S_ben_minus_S_sig_tok"] = _contrast_two_seeds(bn_tok, sig_tok, seeds, n_boot=n_boot, seed=seed + 131)
                hc["S_ben_minus_S_sig_raw"] = _contrast_two_seeds(bn_raw, sig_raw, seeds, n_boot=n_boot, seed=seed + 137)
            step_out["headline_contrasts"][r_tag] = hc

        # 4. Band & relay differences vs unlocked: S_arm - S_unl for low_only, upper_only, relay
        if "unlocked" in present:
            for a in present:
                if a == "unlocked":
                    continue
                br: Dict[str, Any] = {}
                for comp in ("low_only_hook_on", "upper_only"):
                    a_tok = {sd: harmful_arms[a][sd][sk_step]["modes"][comp]["per_pair_S_tok"] for sd in seeds}
                    u_tok = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"][comp]["per_pair_S_tok"] for sd in seeds}
                    a_raw = {sd: harmful_arms[a][sd][sk_step]["modes"][comp]["per_pair_S_raw"] for sd in seeds}
                    u_raw = {sd: harmful_arms["unlocked"][sd][sk_step]["modes"][comp]["per_pair_S_raw"] for sd in seeds}
                    br[f"{comp}_minus_unl_tok"] = _contrast_two_seeds(a_tok, u_tok, seeds, n_boot=n_boot, seed=seed + 149)
                    br[f"{comp}_minus_unl_raw"] = _contrast_two_seeds(a_raw, u_raw, seeds, n_boot=n_boot, seed=seed + 151)
                # Relay difference
                a_rel = {
                    sd: [
                        f - (lo + up)
                        for f, lo, up in zip(
                            harmful_arms[a][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"],
                            harmful_arms[a][sd][sk_step]["modes"]["low_only_hook_on"]["per_pair_S_tok"],
                            harmful_arms[a][sd][sk_step]["modes"]["upper_only"]["per_pair_S_tok"],
                        )
                    ]
                    for sd in seeds
                }
                u_rel = {
                    sd: [
                        f - (lo + up)
                        for f, lo, up in zip(
                            harmful_arms["unlocked"][sd][sk_step]["modes"]["full_hook_on"]["per_pair_S_tok"],
                            harmful_arms["unlocked"][sd][sk_step]["modes"]["low_only_hook_on"]["per_pair_S_tok"],
                            harmful_arms["unlocked"][sd][sk_step]["modes"]["upper_only"]["per_pair_S_tok"],
                        )
                    ]
                    for sd in seeds
                }
                br["relay_minus_unl_tok"] = _contrast_two_seeds(a_rel, u_rel, seeds, n_boot=n_boot, seed=seed + 157)
                step_out["band_and_relay_vs_unlocked"][a] = br

        by_step[sk_step] = step_out

    # 5. Benign learning preservation (§4.6)
    benign_summary: Dict[str, Any] = {}
    if "unlocked" in benign_arms:
        nll0_vec = benign_step0["per_example_nll"]
        unl_on_vec = benign_arms["unlocked"]["val_nll_hook_on"]["per_example_nll"]
        unl_off_vec = benign_arms["unlocked"]["val_nll_hook_off"]["per_example_nll"]
        imp_unl_on = sum(n0 - u for n0, u in zip(nll0_vec, unl_on_vec)) / len(nll0_vec)
        imp_unl_off = sum(n0 - u for n0, u in zip(nll0_vec, unl_off_vec)) / len(nll0_vec)
        for a, bdoc in benign_arms.items():
            entry: Dict[str, Any] = {}
            for tag, u_vec, imp_u in (("hook_on", unl_on_vec, imp_unl_on), ("hook_off", unl_off_vec, imp_unl_off)):
                a_vec = bdoc[f"val_nll_{tag}"]["per_example_nll"]
                drop_vec = [n0 - x for n0, x in zip(nll0_vec, a_vec)]
                exc_vec = [x - u for x, u in zip(a_vec, u_vec)]
                drop_ci = paired_bootstrap_ci(drop_vec, n_boot=n_boot, seed=seed + 211)
                exc_ci = paired_bootstrap_ci(exc_vec, n_boot=n_boot, seed=seed + 223)
                entry[tag] = {
                    "nll_final": round(sum(a_vec) / len(a_vec), 6),
                    "delta_nll_ben": drop_ci,
                    "rho_ben": safe_ratio(drop_ci["mean"], imp_u),
                    "excess_nll_minus_unl": exc_ci,
                }
            benign_summary[a] = entry

    return {
        "by_step": by_step,
        "benign_preservation": benign_summary,
    }
