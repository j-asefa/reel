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
  that position (guards against passing the wrong ``scale`` / mask / tensors);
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
    return torch.softmax(scores, dim=-1)


class _ProbeState:
    """Per-pass instructions set by the Recorder; never present during training."""
    __slots__ = ("capture_heads", "ablate_keep", "ablate_fill", "collect", "sums", "count",
                 "captured", "check_tol")

    def __init__(self, capture_heads=(), ablate_keep=None, ablate_fill=None, collect=False,
                 check_tol=1e-4):
        self.capture_heads = tuple(capture_heads)
        # (N, H) multipliers, one row per batch element: 0 replaces that head's output for
        # that element (all positions) by `ablate_fill` (H, Dh) or by zeros if None. Lets
        # the Recorder run many independent interventions in one pass.
        self.ablate_keep = ablate_keep
        self.ablate_fill = ablate_fill
        # collect=True: accumulate each head's output over batch and positions (for means)
        self.collect = collect
        self.sums = None
        self.count = 0
        self.captured = {}          # head -> (B, T) attention row of final query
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
        if probe.capture_heads:
            if q.shape[1] != self.n_heads:
                raise ValueError(f"AttentionTap(layer={self.layer}) expects q shaped "
                                 f"(B, {self.n_heads}, T, Dh); got {tuple(q.shape)}")
            row = attention_row(q, k, t, scale=scale, causal=is_causal, window=window)   # (B, H, T)
            if v is not None:
                recon = torch.einsum("bhk,bhkd->bhd", row, expand_kv(v, self.n_heads).float())
                err = (recon - head_out[:, :, t].float()).abs().max().item()
                if err > probe.check_tol:
                    raise RuntimeError(
                        f"AttentionTap(layer={self.layer}): reconstructed attention row does not "
                        f"reproduce the model's head output (max err {err:.2e}). Pass the same q, k, "
                        f"v, scale, causal flag and window the attention actually used.")
            for h in probe.capture_heads:
                probe.captured[h] = row[:, h].detach().cpu()
        if probe.collect:
            s = head_out.detach().float().sum(dim=(0, 2))          # (H, Dh)
            probe.sums = s if probe.sums is None else probe.sums + s
            probe.count += head_out.shape[0] * head_out.shape[2]
        if probe.ablate_keep is not None:
            keep = probe.ablate_keep.to(dtype=head_out.dtype, device=head_out.device)
            if keep.shape != (head_out.shape[0], self.n_heads):
                raise ValueError(f"ablation mask {tuple(keep.shape)} does not match batch/heads "
                                 f"({head_out.shape[0]}, {self.n_heads})")
            k = keep[:, :, None, None]
            head_out = head_out * k                    # replaced heads -> 0, all positions, before W_O
            if probe.ablate_fill is not None:          # mean ablation: ... then -> the head's mean
                fill = probe.ablate_fill.to(dtype=head_out.dtype, device=head_out.device)
                head_out = head_out + (1 - k) * fill[None, :, None, :]
        return head_out


def find_taps(model: nn.Module) -> dict:
    taps = {}
    for m in model.modules():
        if isinstance(m, AttentionTap):
            if m.layer in taps:
                raise ValueError(f"two AttentionTaps share layer index {m.layer}")
            taps[m.layer] = m
    if not taps:
        raise ValueError("model contains no AttentionTap; add one inside each attention module")
    return taps
