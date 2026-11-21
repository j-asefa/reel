"""Capture points for stock Hugging Face decoder-only models, without editing them.

transformers (v5) routes self-attention through ``ALL_ATTENTION_FUNCTIONS``: each
attention module calls ``attention_interface(module, query, key, value, mask,
scaling=..., dropout=..., ...)`` and passes the result, shaped (B, T, H, Dh), to
its output projection. ``attach`` registers a wrapper implementation named
``"circuitreel_<base>"`` (e.g. ``circuitreel_sdpa``) that

* calls the model's original implementation (eager, sdpa, ...) unchanged, and
* only while a Recorder is probing, hands the per-head output plus the exact
  ``query`` / ``key`` / ``value`` (after rotary embeddings; grouped-query keys and
  values unrepeated, which the tap expands) and ``scaling`` to an ``AttentionTap``.

So the capture and ablation site is identical to a hand-placed tap: per-head
outputs immediately before ``c_proj`` / ``o_proj``. One ``AttentionTap`` is added
per attention layer as the submodule ``circuitreel_tap`` (no parameters, so
``state_dict`` is unchanged) and the Recorder finds them as usual.

    from circuitreel.integrations.hf_attention import attach
    adapter = attach(model)             # e.g. GPT2LMHeadModel, LlamaForCausalLM
    rec = Recorder(model, prompts, targets, every=10,
                   direct=adapter.direct())    # optional: direct logit attribution
    ...
    adapter.detach()                    # restores the original attention implementation

Supported: decoder-only models whose attention modules use the attention
interface and expose ``layer_idx`` (GPT-2, Llama, Qwen2/3, Mistral-style models
without sliding windows...). Verified in tests on GPT-2 and Llama (RoPE + GQA).
The reconstruction assumes plain causal attention with the passed ``scaling``;
sliding windows, logit soft-capping or attention sinks change the softmax, and
the tap's ``row @ v`` check then raises instead of recording a wrong row.
"""
from __future__ import annotations

import sys

import torch

from ..tap import AttentionTap

NAME = "circuitreel"
_BASE_ATTR = "_circuitreel_base_impl"


def _base_function(module, impl: str):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if impl == "eager":
        # eager is not in the registry: each model file defines its own
        fn = getattr(sys.modules[type(module).__module__], "eager_attention_forward", None)
        if fn is None:
            raise RuntimeError(f"{type(module).__name__}: cannot find its eager_attention_forward")
        return fn
    return ALL_ATTENTION_FUNCTIONS[impl]


def _circuitreel_attention(module, query, key, value, attention_mask, **kwargs):
    impl = getattr(module, _BASE_ATTR, None)
    if impl is None:
        raise RuntimeError("circuitreel attention called on a module that attach() did not prepare")
    out, weights = _base_function(module, impl)(module, query, key, value, attention_mask, **kwargs)
    tap = getattr(module, "circuitreel_tap", None)
    if tap is None or tap._probe is None:          # ordinary training / inference: untouched
        return out, weights
    y = tap(out.transpose(1, 2), query, key, value, scale=kwargs.get("scaling"), is_causal=True)
    return y.transpose(1, 2), weights


def _register(base: str) -> str:
    """One registered name per base implementation, so masks are built exactly as the
    base expects (eager needs a materialised 4D mask; sdpa may receive None + is_causal)."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if base not in ALL_MASK_ATTENTION_FUNCTIONS:
        raise NotImplementedError(f"no mask builder registered for attention implementation {base!r}")
    name = f"{NAME}_{base}"
    ALL_ATTENTION_FUNCTIONS.register(name, _circuitreel_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS[base])
    return name


def _attention_modules(model):
    found = []
    for m in model.modules():
        if hasattr(m, "layer_idx") and m.__class__.__name__.endswith("Attention") and hasattr(m, "config"):
            if getattr(m, "is_cross_attention", False):
                continue
            found.append(m)
    return found


class Adapter:
    def __init__(self, model, base_impl: str, modules):
        self.model, self.base_impl, self.modules = model, base_impl, modules

    @property
    def taps(self):
        return {m.layer_idx: m.circuitreel_tap for m in self.modules}

    def direct(self, norm=None, unembed=None):
        """A ``DirectReadout`` for direct logit attribution: each layer's output projection
        (``c_proj`` / ``o_proj``), the final norm and the output embeddings. The final norm
        is found by name (``ln_f``, ``norm``, ``final_layer_norm`` outside the layer stack);
        pass ``norm`` / ``unembed`` to override. A wrong guess fails the readout check at the
        first probe instead of recording wrong numbers."""
        from ..direct import DirectReadout
        proj = {}
        for m in self.modules:
            p = getattr(m, "c_proj", None) or getattr(m, "o_proj", None)
            if p is None:
                raise ValueError(f"layer {m.layer_idx}: no c_proj / o_proj output projection")
            proj[m.layer_idx] = p
        if norm is None:
            found = [mod for name, mod in self.model.named_modules()
                     if name.split(".")[-1] in ("ln_f", "norm", "final_layer_norm")
                     and not any(part.isdigit() for part in name.split("."))]
            if len(found) != 1:
                raise ValueError(f"found {len(found)} candidate final norms; pass norm= explicitly")
            norm = found[0]
        if unembed is None:
            unembed = self.model.get_output_embeddings()
            if unembed is None:
                raise ValueError("the model has no output embeddings; pass unembed= explicitly")
        return DirectReadout(proj, norm, unembed)

    def detach(self):
        for m in self.modules:
            if hasattr(m, "circuitreel_tap"):
                del m.circuitreel_tap
            if hasattr(m, _BASE_ATTR):
                delattr(m, _BASE_ATTR)
        self.model.set_attn_implementation(self.base_impl)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()


def attach(model, base_impl: str | None = None) -> Adapter:
    """Add one AttentionTap per self-attention layer of a transformers model."""
    cfg = model.config
    base = base_impl or cfg._attn_implementation or "eager"
    if base.startswith(NAME):
        raise RuntimeError("circuitreel adapter is already attached to this model")
    if getattr(cfg, "reorder_and_upcast_attn", False):
        raise NotImplementedError("GPT-2 reorder_and_upcast_attn bypasses the attention interface")
    if getattr(cfg, "is_encoder_decoder", False):
        raise NotImplementedError("only decoder-only models are supported")
    modules = _attention_modules(model)
    if not modules:
        raise ValueError(f"{type(model).__name__}: no attention modules with layer_idx found")
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    n_heads = text_cfg.num_attention_heads
    for m in modules:
        setattr(m, _BASE_ATTR, base)
        m.circuitreel_tap = AttentionTap(m.layer_idx, n_heads)
    model.set_attn_implementation(_register(base))
    return Adapter(model, base, modules)
