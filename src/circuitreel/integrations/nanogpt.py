"""Capture points for nanoGPT / minGPT-style models, without editing ``model.py``.

In karpathy/nanoGPT (and minGPT) ``CausalSelfAttention`` computes q, k, v with one fused
``c_attn`` projection, attends (fused ``scaled_dot_product_attention`` or the manual
softmax path), merges heads with ``y.transpose(1, 2).contiguous().view(B, T, C)`` and
applies ``c_proj``. The input of ``c_proj`` is therefore exactly circuitreel's capture and
ablation site. ``attach`` registers two hooks per attention module:

* a forward hook on ``c_attn`` that keeps its output (q|k|v) for the current pass, only
  while a Recorder is probing;
* a forward pre-hook on ``c_proj`` that, only while probing, splits the merged input back
  into heads, passes it through an ``AttentionTap`` with the exact q, k, v and the
  1/sqrt(head_dim) scale nanoGPT uses, and merges the result again.

    from model import GPT, GPTConfig                 # your nanoGPT model.py, unmodified
    from circuitreel.integrations.nanogpt import attach
    model = GPT(GPTConfig(...))
    adapter = attach(model)
    rec = Recorder(model, prompts, targets, every=10, taps=adapter.taps,
                   direct=adapter.direct())      # optional: direct logit attribution

Attention modules are found by shape: a module with ``c_attn`` (n_embd -> 3*n_embd),
``c_proj``, ``n_head`` and ``n_embd``. Layers are numbered in module order
(``transformer.h[0]`` is layer 0). Variants with rotary embeddings, QK-norm or other
changes to the scores are not supported; the tap's ``row @ v`` check raises on them
instead of recording a wrong row.
"""
from __future__ import annotations

import math

from ..tap import AttentionTap, MLPTap


def _attention_modules(model):
    found = []
    for m in model.modules():
        ca, cp = getattr(m, "c_attn", None), getattr(m, "c_proj", None)
        if ca is None or cp is None or not hasattr(m, "n_head") or not hasattr(m, "n_embd"):
            continue
        if getattr(ca, "out_features", None) == 3 * m.n_embd and getattr(cp, "in_features", None) == m.n_embd:
            found.append(m)
    return found


class Adapter:
    def __init__(self, taps, handles, model=None, modules=()):
        self.taps, self._handles = taps, handles
        self.model, self.modules = model, list(modules)

    def direct(self, norm=None, unembed=None):
        """A ``DirectReadout`` for direct logit attribution: each layer's ``c_proj``,
        ``transformer.ln_f`` and ``lm_head`` (pass ``norm`` / ``unembed`` to override)."""
        from ..direct import DirectReadout
        norm = norm if norm is not None else self.model.transformer.ln_f
        unembed = unembed if unembed is not None else self.model.lm_head
        return DirectReadout({l: m.c_proj for l, m in enumerate(self.modules)}, norm, unembed)

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()


def attach(model, mlp: bool = False) -> Adapter:
    """Add one AttentionTap per nanoGPT-style attention layer (hooks only; no edits).
    ``mlp=True`` also taps each block's ``mlp`` output (``Adapter.mlp_taps``; pass it to the
    Recorder as ``mlp_taps=``), so every layer's MLP can be intervened on as one component."""
    mods = _attention_modules(model)
    if not mods:
        raise ValueError(f"{type(model).__name__}: no nanoGPT-style attention modules (c_attn/c_proj/n_head/n_embd) found")
    taps, handles = {}, []
    for layer, m in enumerate(mods):
        H, C = m.n_head, m.n_embd
        if C % H:
            raise ValueError(f"layer {layer}: n_embd {C} is not divisible by n_head {H}")
        dh = C // H
        tap = AttentionTap(layer, H)
        stash = {}

        def keep_qkv(mod, args, out, tap=tap, stash=stash):
            if tap._probe is not None:
                stash["qkv"] = out

        def at_c_proj(mod, args, tap=tap, stash=stash, H=H, C=C, dh=dh):
            if tap._probe is None:                       # training / ordinary use: untouched
                return None
            y = args[0]                                  # (B, T, C), heads side by side
            B, T, _ = y.shape
            heads = lambda t: t.view(B, T, H, dh).transpose(1, 2)      # -> (B, H, T, Dh)
            q, k, v = (heads(t) for t in stash.pop("qkv").split(C, dim=2))
            out = tap(heads(y), q, k, v, scale=1.0 / math.sqrt(dh), is_causal=True)
            return (out.transpose(1, 2).contiguous().view(B, T, C),) + tuple(args[1:])

        handles.append(m.c_attn.register_forward_hook(keep_qkv))
        handles.append(m.c_proj.register_forward_pre_hook(at_c_proj))
        taps[layer] = tap
    adapter = Adapter(taps, handles, model, mods)
    adapter.mlp_taps = {}
    if mlp:
        names = {id(mod): name for name, mod in model.named_modules()}
        for layer, m in enumerate(mods):
            name = names[id(m)]
            block = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            if getattr(block, "mlp", None) is None:
                raise ValueError(f"layer {layer}: the block has no .mlp module to tap")
            tap = MLPTap(layer)
            handles.append(block.mlp.register_forward_hook(lambda mod, args, out, tap=tap: tap(out)))
            adapter.mlp_taps[layer] = tap
    return adapter
