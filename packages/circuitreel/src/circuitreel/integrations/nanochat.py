"""Capture points for karpathy/nanochat models, without editing ``nanochat/gpt.py``.

nanochat's ``CausalSelfAttention`` projects q/k/v with separate ``c_q`` / ``c_k`` / ``c_v``
(``n_kv_head`` key/value heads: grouped-query attention), adds value embeddings to v,
applies rotary embeddings, QK-norm and a 1.2 sharpening to q and k, and then calls
``flash_attn.flash_attn_func(q, k, v, causal=True, window_size=...)``. That function
receives exactly the tensors the scores use. Its output, (B, T, H, D), is merged and fed to
``c_proj``, which is circuitreel's capture and ablation site.

``attach`` therefore wraps ``flash_attn_func`` on the ``flash_attn`` namespace that
``gpt.py`` imported (FA3 or the SDPA fallback, whichever nanochat picked), plus a forward
pre-hook and hook on each attention module to know which layer is running. Only while a
Recorder is probing, the wrapper hands the output, the exact q/k/v (grouped k/v unrepeated),
the 1/sqrt(head_dim) scale and the layer's sliding window to an ``AttentionTap``. On
ordinary training and inference calls it returns the original output after one check.

    from nanochat.gpt import GPT, GPTConfig
    from circuitreel.integrations.nanochat import attach
    model = GPT(GPTConfig(...)); model.init_weights()
    adapter = attach(model)
    rec = Recorder(model, prompts, targets, every=100, taps=adapter.taps)
    ...
    adapter.detach()                     # restores flash_attn_func and removes the hooks

Pass the *uncompiled* model to the Recorder (nanochat's ``orig_model``). The compiled
wrapper shares its parameters, so probes see the current weights.

Guards: a probe pass that runs with a KV cache (``flash_attn_with_kvcache``) or that
reaches ``c_proj`` without going through ``flash_attn_func`` raises instead of recording
nothing. A variant that changes the softmax (another scale, soft-capping, a mask) fails
the tap's ``row @ v`` check and raises.
"""
from __future__ import annotations

import functools
import math
import sys

from ..tap import AttentionTap

_MARK = "_circuitreel_nanochat"


def _attention_modules(model):
    need = ("c_q", "c_k", "c_v", "c_proj", "n_head", "n_kv_head", "layer_idx")
    return [m for m in model.modules() if all(hasattr(m, a) for a in need)]


class Adapter:
    def __init__(self, taps, namespace, original, handles):
        self.taps, self._ns, self._orig, self._handles = taps, namespace, original, handles

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        if self._ns is not None:
            self._ns.flash_attn_func = self._orig
            self._ns = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()


def attach(model) -> Adapter:
    """Add one AttentionTap per nanochat attention layer (a wrapper and hooks; no edits)."""
    mods = _attention_modules(model)
    if not mods:
        raise ValueError(f"{type(model).__name__}: no nanochat attention modules "
                         f"(c_q/c_k/c_v/c_proj/n_head/n_kv_head/layer_idx) found")
    ns = getattr(sys.modules[type(mods[0]).__module__], "flash_attn", None)
    if ns is None or not hasattr(ns, "flash_attn_func"):
        raise RuntimeError(f"{type(mods[0]).__module__} has no flash_attn.flash_attn_func to wrap")
    original = ns.flash_attn_func
    if getattr(original, _MARK, False):
        raise RuntimeError("circuitreel nanochat adapter is already attached (one model at a time); "
                           "detach() the other one first")

    running = {"tap": None, "fired": False}         # the layer currently inside forward, if probing
    taps, handles = {}, []

    @functools.wraps(original)
    def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
        y = original(q, k, v, causal=causal, window_size=window_size)
        tap = running["tap"]
        if tap is None or tap._probe is None:           # training / ordinary use: untouched
            return y
        if running["fired"]:
            raise RuntimeError(f"nanochat layer {tap.layer} called flash_attn_func twice in one forward")
        if not causal or window_size[1] not in (0, -1):
            raise NotImplementedError("circuitreel reconstructs causal attention only "
                                      f"(got causal={causal}, window_size={window_size})")
        left = window_size[0]
        out = tap(y.transpose(1, 2), q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                  scale=1.0 / math.sqrt(q.shape[-1]), is_causal=True,
                  window=left if left >= 0 else None)
        running["fired"] = True
        return out.transpose(1, 2)

    setattr(flash_attn_func, _MARK, True)

    for m in mods:
        if m.n_head % m.n_kv_head:
            raise ValueError(f"layer {m.layer_idx}: n_head {m.n_head} is not a multiple of n_kv_head {m.n_kv_head}")
        if m.layer_idx in taps:
            raise ValueError(f"two nanochat attention modules share layer_idx {m.layer_idx}")
        tap = AttentionTap(m.layer_idx, m.n_head)

        def enter(mod, args, kwargs, tap=tap):
            if tap._probe is None:
                return None
            kv_cache = args[4] if len(args) > 4 else kwargs.get("kv_cache")
            if kv_cache is not None:
                raise RuntimeError("circuitreel probes nanochat without a KV cache: the forward "
                                   "used for probing must call model(ids) with kv_cache=None")
            running["tap"], running["fired"] = tap, False
            return None

        def leave(mod, args, kwargs, out, tap=tap):
            if tap._probe is None:
                return None
            fired = running["fired"]
            running["tap"], running["fired"] = None, False
            if not fired:
                raise RuntimeError(f"nanochat layer {tap.layer} did not route through "
                                   f"flash_attn.flash_attn_func during a probe; nothing was recorded")
            return None

        handles.append(m.register_forward_pre_hook(enter, with_kwargs=True))
        handles.append(m.register_forward_hook(leave, with_kwargs=True))
        taps[m.layer_idx] = tap

    ns.flash_attn_func = flash_attn_func
    return Adapter(taps, ns, original, handles)
