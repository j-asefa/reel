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

from ..tap import AttentionTap, MLPTap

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
        from ..direct import DirectReadout, find_readout
        proj = {}
        for m in self.modules:
            p = getattr(m, "c_proj", None) or getattr(m, "o_proj", None)
            if p is None:
                raise ValueError(f"layer {m.layer_idx}: no c_proj / o_proj output projection")
            proj[m.layer_idx] = p
        norm, unembed = find_readout(self.model, norm, unembed)
        return DirectReadout(proj, norm, unembed)

    @property
    def mlp_taps(self):
        return {x.circuitreel_mlp_tap.layer: x.circuitreel_mlp_tap for x in getattr(self, "_mlp", []) if hasattr(x, "circuitreel_mlp_tap")}

    def detach(self):
        for x in getattr(self, "_mlp", []):
            if hasattr(x, "remove"):
                x.remove()
            elif hasattr(x, "circuitreel_mlp_tap"):
                del x.circuitreel_mlp_tap
        self._mlp = []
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


def _attach_mlp_taps(model, modules) -> list:
    """An MLPTap on the output of each decoder layer's ``mlp`` (the module next to the
    attention in the same layer), through a forward hook. Returns the hook handles."""
    names = {id(mod): name for name, mod in model.named_modules()}
    handles = []
    for m in modules:
        name = names[id(m)]
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        mlp = getattr(parent, "mlp", None)
        if mlp is None:
            raise ValueError(f"layer {m.layer_idx}: the decoder layer has no .mlp module to tap")
        mlp.circuitreel_mlp_tap = MLPTap(m.layer_idx)
        handles.append(mlp.register_forward_hook(lambda mod, args, out: mod.circuitreel_mlp_tap(out)))
        handles.append(mlp)
    return handles


def attach(model, base_impl: str | None = None, mlp: bool = False) -> Adapter:
    """Add one AttentionTap per self-attention layer of a transformers model. ``mlp=True``
    also adds an ``MLPTap`` on each layer's MLP output, so the Recorder intervenes on every
    layer's MLP as one component (``mlp_L<layer>``)."""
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
    adapter = Adapter(model, base, modules)
    adapter._mlp = _attach_mlp_taps(model, modules) if mlp else []
    return adapter
