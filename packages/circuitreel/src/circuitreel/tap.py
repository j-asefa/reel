"""The model-side capture point.

A model author places one ``AttentionTap`` inside each attention module, at the
point where per-head outputs exist but have not yet been merged and passed
through the output projection::

    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, Dh)
    y = self.tap(y, q, k, v)                                      # <- capture/ablation point
    y = y.transpose(1, 2).reshape(B, T, C)
    return self.out_proj(y)

When no recorder is probing, ``tap`` returns ``y`` unchanged after one attribute
check: no attention matrix is built on ordinary training batches.

During a probe pass the tap:

* reconstructs the attention row of the final query position for each selected
  head from the exact ``q``, ``k`` and ``scale`` that the model used, with the
  causal mask applied (keys ``0..t`` are eligible for query ``t``);
* optionally checks that ``row @ v`` reproduces the model's own head output at
  that position (guards against passing the wrong ``scale`` / mask / tensors). In
  float32 the tolerance is ``check_tol`` (1e-4); for bfloat16 / float16 inputs it grows
  by the kernel's rounding error, see ``reconstruction_tolerance``;
* records two scalars per selected head, over every query position of the prompt (see
  ``attention_stats``): the largest pre-softmax attention logit, which fused kernels such
  as FlashAttention never expose, and the mean entropy of the attention rows;
* during an intervention pass, returns ``y`` with one head's output set to zero
  at every position, so the output projection sees nothing from that head.

Grouped-query (and multi-query) attention: pass ``k`` and ``v`` with their own
``H_kv`` heads, as the model computed them. ``H`` must be a multiple of ``H_kv``;
query head ``h`` reads key/value head ``h // (H // H_kv)``, the convention of
``scaled_dot_product_attention(enable_gqa=True)``, flash-attention and HF
``repeat_kv``. Captures and ablations are always per *query* head. A model that
groups heads differently fails the ``row @ v`` check instead of being misrecorded.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


def expand_kv(t: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Repeat grouped key/value heads (B, H_kv, T, Dh) to (B, n_heads, T, Dh) so that
    query head ``h`` sees kv head ``h // (n_heads // H_kv)``. No-op when H_kv == n_heads."""
    n_kv = t.shape[1]
    if n_kv == n_heads:
        return t
    if n_kv == 0 or n_heads % n_kv:
        raise ValueError(f"{n_heads} query heads cannot share {n_kv} key/value heads: "
                         f"grouped-query attention needs n_heads to be a multiple of n_kv_heads")
    return t.repeat_interleave(n_heads // n_kv, dim=1)


def attention_row(q: torch.Tensor, k: torch.Tensor, query_pos: int,
                  scale: Optional[float] = None, causal: bool = True,
                  window: Optional[int] = None) -> torch.Tensor:
    """Attention probabilities of query ``query_pos`` over keys.

    q: (B, H, T, Dh); k: (B, H, T, Dh) or (B, H_kv, T, Dh) for grouped-query attention.
    ``window``: sliding-window attention in the flash-attention convention: the query sees
    keys ``j`` with ``query_pos - j <= window`` (window + 1 keys including itself). None or
    a negative value means no window.
    Returns (B, H, T) with zeros at masked keys (future, and outside the window).
    Computed in float32 for stability.
    """
    return torch.softmax(_masked_scores(q, k, query_pos, scale, causal, window), dim=-1)


def _masked_scores(q, k, query_pos, scale, causal, window):
    """float32 scores (B, H, T) of query ``query_pos``; masked keys are -inf."""
    k = expand_kv(k, q.shape[1])
    T = k.shape[-2]
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    qt = q[..., query_pos, :].float()                       # (B, H, Dh)
    scores = torch.einsum("bhd,bhkd->bhk", qt, k.float()) * scale
    if causal:
        future = torch.arange(T, device=k.device) > query_pos
        scores = scores.masked_fill(future, float("-inf"))
    if window is not None and window >= 0:
        stale = torch.arange(T, device=k.device) < query_pos - window
        scores = scores.masked_fill(stale, float("-inf"))
    return scores


def attention_matrix(q: torch.Tensor, k: torch.Tensor, scale: Optional[float] = None, causal: bool = True,
                     window: Optional[int] = None):
    """Attention of every query position over the keys, in float32: ``(probabilities, scores)``, each
    (B, H, T, T) with rows the queries. Masked keys (future, outside the window) have probability 0 and
    score -inf. Same conventions as ``attention_row``; this builds the full matrix, so it is for the short
    prompts of a probe, not for training batches."""
    k = expand_kv(k, q.shape[1])
    Tq, T = q.shape[-2], k.shape[-2]
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    qs, keys = torch.arange(Tq, device=q.device), torch.arange(T, device=q.device)
    masked = torch.zeros(Tq, T, dtype=torch.bool, device=q.device)
    if causal:
        masked |= keys[None, :] > qs[:, None]
    if window is not None and window >= 0:
        masked |= keys[None, :] < qs[:, None] - window
    scores = scores.masked_fill(masked, float("-inf"))
    return torch.softmax(scores, dim=-1), scores


def attention_stats(q: torch.Tensor, k: torch.Tensor, heads, scale: Optional[float] = None,
                    causal: bool = True, window: Optional[int] = None,
                    max_elements: int = 1 << 24):
    """Per-head summaries of attention over *every* query position, in float32.

    Returns ``(max_logit, entropy)``, each (B, len(heads)):

    * ``max_logit``: the largest pre-softmax score ``q_t . k_j * scale`` over all eligible
      (query t, key j) pairs (causal mask and sliding window applied). Growth of this value
      is a standard early sign of attention-logit instability.
    * ``entropy``: the mean over query positions t = 0..T-1 of the entropy, in nats, of
      query t's attention row. Position 0 attends only to itself, so it contributes 0.
      Collapse towards 0 means the head puts its mass on one key everywhere.

    Queries are processed in chunks so no more than about ``max_elements`` scores exist at
    once; this never builds a full (B, H, T, T) matrix for long prompts.
    """
    heads = list(heads)
    B, _, T, _ = q.shape
    if not heads:
        empty = torch.empty(B, 0)
        return empty, empty.clone()
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    qh = q[:, heads].float()                                  # (B, n, T, Dh)
    kh = expand_kv(k, q.shape[1])[:, heads].float()           # (B, n, T, Dh)
    n = len(heads)
    chunk = max(1, min(T, max_elements // max(1, B * n * T)))
    keys = torch.arange(T, device=q.device)
    best = torch.full((B, n), float("-inf"), device=q.device)
    ent = torch.zeros((B, n), device=q.device)
    for a in range(0, T, chunk):
        qs = torch.arange(a, min(T, a + chunk), device=q.device)
        scores = torch.einsum("bhqd,bhkd->bhqk", qh[:, :, a:a + len(qs)], kh) * scale
        masked = torch.zeros(len(qs), T, dtype=torch.bool, device=q.device)
        if causal:
            masked |= keys[None, :] > qs[:, None]
        if window is not None and window >= 0:
            masked |= keys[None, :] < qs[:, None] - window
        scores = scores.masked_fill(masked, float("-inf"))
        best = torch.maximum(best, scores.amax(dim=(-1, -2)))
        logp = torch.log_softmax(scores, dim=-1)
        p = logp.exp()
        ent += -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1).sum(dim=-1)
    return best, ent / T


_F32_UNIT = torch.finfo(torch.float32).eps / 2


def _unit_roundoff(*tensors) -> float:
    """Largest unit roundoff among the floating-point inputs (2**-8 for bfloat16)."""
    return max(torch.finfo(t.dtype).eps / 2 for t in tensors if t is not None and t.is_floating_point())


def reconstruction_tolerance(scores: torch.Tensor, v: torch.Tensor, u: float, atol: float) -> torch.Tensor:
    """Per-(batch, head) bound on |row @ v - head_out| for a correct reconstruction.

    float32 or wider: ``atol`` alone (the reconstruction is exact up to accumulation order).
    Lower precision with unit roundoff ``u``: the attention kernel rounds its scores, its
    probabilities before ``P @ V`` and its output, so a correct head output can differ from
    the float32 reconstruction by about ``u * max|v| * (4 + 2 * max|score|)``: one
    ``u * max|v|`` each for output rounding, probability rounding and the low-precision
    softmax (doubled), plus a score error of ``u * |score|`` moving at most ``2 * max|v|``.
    ``scores``: (B, H, T) with -inf at masked keys; ``v``: (B, H, T, Dh) expanded.
    """
    B, H = scores.shape[:2]
    base = torch.full((B, H), float(atol), device=scores.device)
    if u <= _F32_UNIT:
        return base
    live = torch.isfinite(scores)                                       # (B, H, T)
    smax = scores.abs().masked_fill(~live, 0).amax(dim=-1)              # (B, H)
    vmax = (v.float().abs().amax(dim=-1) * live).amax(dim=-1)           # (B, H)
    return base + u * vmax * (4 + 2 * smax)


class _ProbeState:
    """Per-pass instructions set by the Recorder; never present during training."""
    __slots__ = ("capture_heads", "ablate_keep", "ablate_fill", "collect", "sums", "count",
                 "captured", "stats", "check_tol", "capture_out", "out", "capture_full", "full", "query_pos",
                 "patch_positions", "capture_pattern", "pattern", "pattern_fill")

    def __init__(self, capture_heads=(), ablate_keep=None, ablate_fill=None, collect=False,
                 check_tol=1e-4, capture_out=False, capture_full=False, query_pos=None,
                 patch_positions=None, capture_pattern=False, pattern_fill=None):
        # patch_positions: absolute token positions at which a patch (a per-element fill, or a
        # pattern) replaces the head's output; every other position keeps the model's own.
        # None = all positions. Zero and mean ablation ignore it.
        self.patch_positions = None if patch_positions is None else tuple(int(p) for p in patch_positions)
        # capture_pattern=True: keep every head's attention over every query, (B, H, T, T), as
        # the source of a later pattern patch
        self.capture_pattern = capture_pattern
        self.pattern = None
        # pattern_fill: (N, H, T, T) attention patterns to run the replaced heads with: their
        # output becomes pattern @ v with this model's own values
        self.pattern_fill = pattern_fill
        # query_pos: the position whose attention row and head output are captured. None = the
        # last position. A probe with a multi-token answer feeds prompt + answer prefix, and
        # the query that predicts the answer's first token is the prompt's last position.
        self.query_pos = query_pos
        # capture_full=True: keep every head's output at every position, (B, H, T, Dh), as
        # the source of a later patch
        self.capture_full = capture_full
        self.full = None
        # capture_out=True: keep every head's output at the final position, (B, H, Dh),
        # for direct logit attribution
        self.capture_out = capture_out
        self.out = None
        self.capture_heads = tuple(capture_heads)
        # (N, H) multipliers, one row per batch element: 0 replaces that head's output for
        # that element (all positions) by `ablate_fill` or by zeros if None. The fill is
        # (H, Dh), one vector per head for every element and position (mean ablation), or
        # (N, H, T, Dh), the outputs to patch in for each element (activation patching). Lets
        # the Recorder run many independent interventions in one pass.
        self.ablate_keep = ablate_keep
        self.ablate_fill = ablate_fill
        # collect=True: accumulate each head's output over batch and positions (for means)
        self.collect = collect
        self.sums = None
        self.count = 0
        self.captured = {}          # head -> (B, T) attention row of final query
        self.stats = {}             # head -> {"max_logit": (B,), "entropy": (B,)}, all queries
        self.check_tol = check_tol


class AttentionTap(nn.Module):
    """Capture/ablation point for one attention layer. Holds no parameters."""

    def __init__(self, layer: int, n_heads: int):
        super().__init__()
        self.layer = int(layer)
        self.n_heads = int(n_heads)
        self._probe: Optional[_ProbeState] = None

    def forward(self, head_out: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                v: Optional[torch.Tensor] = None, *, scale: Optional[float] = None,
                is_causal: bool = True, window: Optional[int] = None) -> torch.Tensor:
        probe = self._probe
        if probe is None:                       # ordinary training / inference path
            return head_out
        if head_out.dim() != 4 or head_out.shape[1] != self.n_heads:
            raise ValueError(f"AttentionTap(layer={self.layer}) expects head_out shaped "
                             f"(B, {self.n_heads}, T, Dh); got {tuple(head_out.shape)}")
        t = head_out.shape[2] - 1               # final real query (prompts are length-grouped)
        if probe.query_pos is not None:
            if not 0 <= probe.query_pos <= t:
                raise ValueError(f"query position {probe.query_pos} outside the input (length {t + 1})")
            if probe.query_pos < t and probe.capture_heads:
                # causal attention: positions up to the query see only keys up to the query
                q, k = q[:, :, :probe.query_pos + 1], k[:, :, :probe.query_pos + 1]
                v = None if v is None else v[:, :, :probe.query_pos + 1]
            t = probe.query_pos
        if probe.capture_heads:
            if q.shape[1] != self.n_heads:
                raise ValueError(f"AttentionTap(layer={self.layer}) expects q shaped "
                                 f"(B, {self.n_heads}, T, Dh); got {tuple(q.shape)}")
            scores = _masked_scores(q, k, t, scale, is_causal, window)       # (B, H, T)
            row = torch.softmax(scores, dim=-1)
            if v is not None:
                ve = expand_kv(v, self.n_heads)
                recon = torch.einsum("bhk,bhkd->bhd", row, ve.float())
                err = (recon - head_out[:, :, t].float()).abs().amax(dim=-1)   # (B, H)
                tol = reconstruction_tolerance(scores, ve, _unit_roundoff(head_out, q, k, v),
                                               probe.check_tol)
                if bool((err > tol).any()):
                    b, h = divmod(int((err / tol).argmax()), err.shape[1])
                    raise RuntimeError(
                        f"AttentionTap(layer={self.layer}): reconstructed attention row does not "
                        f"reproduce the model's head output (head {h}: max err {err[b, h]:.2e} > "
                        f"tolerance {tol[b, h]:.2e} for {head_out.dtype}). Pass the same q, k, "
                        f"v, scale, causal flag and window the attention actually used.")
            for h in probe.capture_heads:
                probe.captured[h] = row[:, h].detach().cpu()
            # same q, k, scale, mask and window that the row @ v check above just verified
            best, ent = attention_stats(q, k, probe.capture_heads, scale, is_causal, window)
            for j, h in enumerate(probe.capture_heads):
                probe.stats[h] = {"max_logit": best[:, j].detach().cpu(), "entropy": ent[:, j].detach().cpu()}
        if probe.capture_out:
            probe.out = head_out[:, :, t].detach().float()
        if probe.capture_full:
            probe.full = head_out.detach()
        if probe.collect:
            s = head_out.detach().float().sum(dim=(0, 2))          # (H, Dh)
            probe.sums = s if probe.sums is None else probe.sums + s
            probe.count += head_out.shape[0] * head_out.shape[2]
        if probe.capture_pattern and q is not None:
            probe.pattern = attention_matrix(q, k, scale, is_causal, window)[0].detach()
        if probe.ablate_keep is not None:
            keep = probe.ablate_keep.to(dtype=head_out.dtype, device=head_out.device)
            if keep.shape != (head_out.shape[0], self.n_heads):
                raise ValueError(f"ablation mask {tuple(keep.shape)} does not match batch/heads "
                                 f"({head_out.shape[0]}, {self.n_heads})")
            fill = probe.ablate_fill
            if probe.pattern_fill is not None:         # pattern patch: this model's values, another model's attention
                fill = self._pattern_output(probe, head_out, q, k, v, scale, is_causal, window)
            elif fill is not None:
                fill = fill.to(dtype=head_out.dtype, device=head_out.device)
            m = keep[:, :, None, None]                 # 0 where the head's output is replaced
            if probe.patch_positions is not None and fill is not None and fill.dim() == 4:
                T = head_out.shape[2]
                if any(not 0 <= p < T for p in probe.patch_positions):
                    raise ValueError(f"patch positions {probe.patch_positions} outside the input (length {T})")
                at = torch.zeros(T, dtype=head_out.dtype, device=head_out.device)
                at[list(probe.patch_positions)] = 1
                m = 1 - (1 - m) * at[None, None, :, None]          # replaced only at those positions
            head_out = head_out * m                    # replaced heads -> 0 (all positions unless patch_positions), before W_O
            if fill is not None:                       # mean ablation: ... then -> the head's mean
                if fill.dim() == 4:                    # patch: per element and position
                    if fill.shape != head_out.shape:
                        raise ValueError(f"patch source {tuple(fill.shape)} does not match the head "
                                         f"outputs {tuple(head_out.shape)}")
                    head_out = head_out + (1 - m) * fill
                else:
                    head_out = head_out + (1 - m) * fill[None, :, None, :]
        return head_out

    def _pattern_output(self, probe, head_out, q, k, v, scale, is_causal, window) -> torch.Tensor:
        """Every head's output with ``probe.pattern_fill`` as its attention and this model's own values,
        (N, H, T, Dh). First the model's own pattern times its values must reproduce ``head_out`` at every
        position: the same check as for a recorded attention row, here for the whole matrix, so a pattern
        is never patched into an attention whose scale, mask, window or values the tap has wrong."""
        if q is None or k is None or v is None:
            raise ValueError(f"layer {self.layer}: patching an attention pattern needs this tap's queries, keys and values")
        own, scores = attention_matrix(q, k, scale, is_causal, window)
        ve = expand_kv(v, self.n_heads).float()
        err = (torch.einsum("bhqk,bhkd->bhqd", own, ve) - head_out.float()).abs().amax(dim=(-1, -2))     # (B, H)
        tol = torch.full_like(err, float(probe.check_tol))
        u = _unit_roundoff(head_out, q, k, v)
        if u > _F32_UNIT:
            smax = scores.masked_fill(~torch.isfinite(scores), 0).abs().amax(dim=(-1, -2))
            tol = tol + u * ve.abs().amax(dim=(-1, -2)) * (4 + 2 * smax)
        if bool((err > tol).any()):
            b, h = divmod(int((err / tol).argmax()), err.shape[1])
            raise RuntimeError(
                f"AttentionTap(layer={self.layer}): the attention pattern times the values does not reproduce the "
                f"model's head output at every position (head {h}: max err {err[b, h]:.2e} > tolerance {tol[b, h]:.2e} "
                f"for {head_out.dtype}); no pattern was patched.")
        src = probe.pattern_fill.to(device=head_out.device)
        if src.shape != own.shape:
            raise ValueError(f"pattern source {tuple(src.shape)} does not match this layer's attention {tuple(own.shape)}")
        return torch.einsum("bhqk,bhkd->bhqd", src.float(), ve).to(head_out.dtype)


def find_taps(model: nn.Module) -> dict:
    taps = {}
    for m in model.modules():
        if isinstance(m, AttentionTap) and not isinstance(m, MLPTap):
            if m.layer in taps:
                raise ValueError(f"two AttentionTaps share layer index {m.layer}")
            taps[m.layer] = m
    if not taps:
        raise ValueError("model contains no AttentionTap; add one inside each attention module")
    return taps


class MLPTap(AttentionTap):
    """Intervention point for one layer's MLP: place it on the MLP's output, before it is
    added to the residual stream::

        x = x + self.mlp_tap(self.mlp(self.ln2(x)))

    The whole MLP output of a layer is one component. During a probe it can be set to zero,
    replaced by its mean over the reference prompts, or replaced by its output on another
    input or in the base model, at every position: the same interventions as for attention
    heads, with the same paired untouched copy. When no recorder is probing it returns its
    input after one attribute check. Holds no parameters."""

    def __init__(self, layer: int):
        super().__init__(layer, 1)

    def forward(self, mlp_out: torch.Tensor) -> torch.Tensor:           # (B, T, C)
        if self._probe is None:
            return mlp_out
        if mlp_out.dim() != 3:
            raise ValueError(f"MLPTap(layer={self.layer}) expects the MLP output shaped (B, T, C); got {tuple(mlp_out.shape)}")
        return super().forward(mlp_out.unsqueeze(1), None, None).squeeze(1)


def find_mlp_taps(model: nn.Module) -> dict:
    """{layer: MLPTap} for the MLPTap submodules in ``model`` (empty when there are none)."""
    taps = {}
    for m in model.modules():
        if isinstance(m, MLPTap):
            if m.layer in taps:
                raise ValueError(f"two MLPTaps share layer index {m.layer}")
            taps[m.layer] = m
    return taps
