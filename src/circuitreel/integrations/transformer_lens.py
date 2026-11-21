"""Capture points for TransformerLens 4 models (``TransformerBridge``), using TL's own
hook points; nothing in the model is patched.

TransformerLens exposes, per attention layer, ``hook_q``/``hook_k``/``hook_v`` (B, T, H, Dh;
``hook_rot_q``/``hook_rot_k`` after rotary embeddings when present) and ``hook_z``: the
per-head output right before the output projection W_O, which is exactly circuitreel's
capture and ablation site. ``attach`` registers plain forward hooks on those hook points:

* while no Recorder is probing, the hooks return immediately and store nothing;
* while probing, q/k/v are stashed for the same forward pass, and ``hook_z`` is passed
  through an ``AttentionTap`` (attention-row reconstruction + its ``row @ v`` check,
  mean collection and ablation), so interventions reach W_O like any TL hook would.

    from transformer_lens.model_bridge import TransformerBridge
    from circuitreel.integrations.transformer_lens import attach
    model = TransformerBridge.boot_native(cfg)        # or boot_transformers(...)
    adapter = attach(model)
    rec = Recorder(model, prompts, targets, every=10, taps=adapter.taps)
    ...
    adapter.detach()

Hook points carry the raw tensor ((B, T, H*Dh) in the bridge); like TL's own hook wrapper,
the adapter applies each hook point's ``hook_conversion`` (``convert`` before, ``revert``
after) so heads are laid out exactly as TL defines them.

The hooks are registered with ``register_forward_hook`` directly, so TL's ``reset_hooks``
leaves them alone and they never interfere with your own TL hooks. The attention scale
is taken from the config (``use_attn_scale``, ``attn_scale``,
``scale_attn_by_inverse_layer_idx``); any mismatch with what the model really computes
(soft-capping, local windows, ALiBi...) fails the tap's ``row @ v`` check and raises
instead of recording a wrong row.
"""
from __future__ import annotations

import math

from ..tap import AttentionTap


def _scale(cfg, layer: int) -> float:
    if not getattr(cfg, "use_attn_scale", True):
        s = 1.0
    else:
        denom = getattr(cfg, "attn_scale", -1.0)
        s = 1.0 / (denom if denom and denom > 0 else math.sqrt(cfg.d_head))
    if getattr(cfg, "scale_attn_by_inverse_layer_idx", False):
        s /= layer + 1
    return s


class Adapter:
    def __init__(self, model, taps, handles):
        self.model, self.taps, self._handles = model, taps, handles

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()


def attach(model) -> Adapter:
    """Add one AttentionTap per attention layer of a TransformerLens ``TransformerBridge``."""
    cfg = model.cfg
    hooks = model.hook_dict
    taps, handles = {}, []
    for layer in range(cfg.n_layers):
        prefix = f"blocks.{layer}.attn."
        names = {k: prefix + k for k in ("hook_q", "hook_k", "hook_v", "hook_z")}
        if f"{prefix}hook_rot_q" in hooks:                 # rotary: the q/k the scores really use
            names["hook_q"], names["hook_k"] = prefix + "hook_rot_q", prefix + "hook_rot_k"
        missing = [n for n in names.values() if n not in hooks]
        if missing:
            raise NotImplementedError(f"layer {layer}: TransformerLens hook points missing: {missing}")
        tap = AttentionTap(layer, cfg.n_heads)
        stash = {}
        scale = _scale(cfg, layer)

        def store(key, tap=tap, stash=stash):
            def fn(mod, args, out):
                if tap._probe is not None:
                    conv = mod.hook_conversion
                    stash[key] = conv.convert(out) if conv is not None else out   # (B, T, H, Dh)
            return fn

        def on_z(mod, args, z, tap=tap, stash=stash, scale=scale):
            if tap._probe is None:                          # training / ordinary use: untouched
                return None
            conv = mod.hook_conversion
            zc = conv.convert(z) if conv is not None else z
            q, k, v = (stash.pop(x).transpose(1, 2) for x in ("q", "k", "v"))   # -> (B, H, T, Dh)
            rep = q.shape[1] // k.shape[1]                      # grouped-query attention
            if rep > 1:
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            y = tap(zc.transpose(1, 2), q, k, v, scale=scale, is_causal=True).transpose(1, 2)
            return conv.revert(y) if conv is not None else y

        for key in ("q", "k", "v"):
            handles.append(hooks[names[f"hook_{key}"]].register_forward_hook(store(key)))
        handles.append(hooks[names["hook_z"]].register_forward_hook(on_z))
        taps[layer] = tap
    return Adapter(model, taps, handles)
