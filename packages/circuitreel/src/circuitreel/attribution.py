"""Three ways to ask which parts carry the difference between two models of one architecture, on the same input:
the output patch, the patch along the direct path to the logits, and edge attribution with integrated gradients.

``circuitreel.weightswap`` moves weights. These three move, or estimate the effect of moving, what the parts
*compute*. The **host** is the model that runs; the **donor** is the model the difference comes from. Both read the
same tokens, so nothing here is a corrupted prompt: what differs is the weights.

* ``output_patch``: chosen heads' outputs (the input of ``o_proj``) in the host are the donor's on the same input, at
  every position, and everything after them runs as the host. The total effect of substituting the heads' outputs.
* ``path_patch_logit``: the same substitution, with every later layer's attention and MLP outputs held at what the
  host computed. Only the path from the head straight to the logits is left (and, by default, the path through the
  MLP of the head's own layer: ``own_mlp="frozen"`` holds that too). No model is run again: the change reaches the
  final residual stream as a sum, so the result is the final norm and the unembedding applied to the host's final
  stream plus the change. ``norm="frozen"`` keeps the final norm's scale at the host's, which makes the effect linear
  in the change; ``norm="free"`` recomputes it.
* ``eap_ig``: edge attribution patching with integrated gradients (Syed et al. 2023, Hanna et al. 2024), for two
  models in place of two prompts. A *receiver* is the input of a layer's attention (before its norm), of a layer's
  MLP (before its norm) or of the final norm. At each of ``m`` steps the host runs once, connected, with every
  receiver reading a point on the straight line between what it read in the host and what it read in the donor::

      x_v(alpha) = x_conn + detach(x_host + alpha * (x_donor - x_host) - x_conn)

  so the values are the interpolated ones and the gradient still flows through the whole host. With ``g_v`` the
  gradient of the metric at receiver ``v``'s input, the score of the edge from part ``u`` to ``v`` is the mean over the
  steps of ``<g_v, z_u(donor) - z_u(host)>``, where ``z_u`` is what ``u`` writes to the residual stream. A part's
  **outgoing** score is the sum over the receivers after it; a receiver's **incoming** score is the sum over the
  parts before it, which is ``<g_v, x_v(donor) - x_v(host)>``. An attention layer's incoming score is split exactly
  among its heads' queries and its key-value groups, because the layer's input reaches the metric only through
  ``q_proj``, ``k_proj`` and ``v_proj``.

  One identity is exact in the limit of many steps and is the check on the machinery: the incoming score of the
  final norm equals the metric of the donor's final stream minus the metric of the host's, both read by the host's
  final norm and unembedding (``cut_error``). It says nothing about the edges into earlier receivers: whether a
  part's outgoing score matches what patching its output does is an empirical question for each pair of models.

**Two spaces.** ``output_patch`` and ``path_patch_logit`` (``space="input"``) overwrite the *input* of ``o_proj``,
which the host's ``o_proj`` then writes to the stream. ``eap_ig``'s outgoing score of a head is in *contribution*
space: ``W_o(donor) a(donor) - W_o(host) a(host)``, each model's own ``o_proj`` weight times its own input, so it also
sees a changed ``o_proj`` (as does ``path_patch_logit(space="contribution")``). Where ``o_proj`` differs between the
two models the two are different quantities, and a head can score in one and not in the other.

**One model with its adapter attached.** A fine-tune that is a LoRA adapter need not be merged or loaded twice:
``on, off = on_off(peft_model)`` gives the one model read with the adapter's update on and off, and either may be the
host and the other the donor (``eap_ig(on, off, ...)``: the fine-tune runs and the base model's outputs go in;
``eap_ig(off, on, ...)`` the reverse). Each pass runs with the adapter switched to its side's state and the model is
left as it was found. Weights read here (``o_proj``, and ``q_proj``, ``k_proj``, ``v_proj`` for the split of an
attention layer's incoming score) are the module's effective ones: the base weight plus ``scale * B @ A`` where the
adapter is on, with PEFT's own ``scale`` (``alpha / r``, or ``alpha / sqrt(r)`` for rsLoRA). A ``PeftModel`` passed
as it is is read in the state it is in. Refused, because switching the LoRA layers off would not give the base model: a module the adapter
keeps its own trained copy of (``modules_to_save``, trainable tokens), base biases trained with the adapter
(``bias`` other than ``"none"``) and an adapter merged in place. Dropout must be off (``model.eval()``): with it on, a pass is not the
model's function and nothing here is exact, so it is refused.

The metric is, per prompt, the log probability of the target at the prompt's last token, or the target's logit minus
a foil's when foils are given. Works on decoders built as Llama, Qwen and Mistral are: blocks with ``self_attn``
(``q_proj``, ``k_proj``, ``v_proj``, ``o_proj`` without an output bias), ``mlp``, ``input_layernorm`` and
``post_attention_layernorm``, then a final norm and ``lm_head``. Prompts may be right-padded: ``last`` gives each
row's last real position. ``tests/test_attribution.py`` holds each of the three against a second implementation.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Head = Tuple[int, int]


class AttributionError(RuntimeError):
    pass


class AdapterState:
    """One model whose LoRA adapter is attached, read with the adapter's update on (``on=True``) or off. Give one as
    the host and the other as the donor: see ``on_off``."""

    def __init__(self, model, on: bool):
        if isinstance(model, AdapterState):
            model = model.model
        if not _lora_layers(model):
            raise AttributionError("this model has no LoRA layers: an adapter state needs a model with its adapter attached and not merged")
        _base_is_reachable(model)
        self.model, self.on = model, bool(on)


def on_off(model) -> Tuple[AdapterState, AdapterState]:
    """``(on, off)``: one model with its LoRA adapter attached, as the fine-tune and as the base model. Arm the
    measures with ``(host, donor) = (on, off)`` or ``(off, on)``."""
    return AdapterState(model, True), AdapterState(model, False)


def _net(model):
    return model.model if isinstance(model, AdapterState) else model


def _core(model):
    """The transformer under a ``PeftModel`` wrapper; the model itself otherwise."""
    model = _net(model)
    return model.get_base_model() if hasattr(model, "peft_config") and hasattr(model, "get_base_model") else model


def _tuner_layers(model) -> list:
    """Every PEFT adapter layer in the model. A model that has any was built with PEFT, so PEFT is imported already."""
    utils = sys.modules.get("peft.tuners.tuners_utils")
    return [] if utils is None else [m for m in model.modules() if isinstance(m, utils.BaseTunerLayer)]


def _lora_layers(model) -> list:
    return [m for m in _tuner_layers(model) if hasattr(m, "lora_A") and hasattr(m, "lora_B")]


def _base_is_reachable(model) -> None:
    """Refuse a model whose adapter cannot be switched off to give the base model, or cannot be switched without
    changing it. Switching the LoRA layers off leaves three things in place: a retrained copy of a whole module
    (``modules_to_save``) or of token embeddings (``trainable_token_indices``), biases of the base model trained with
    the adapter (``bias="all"`` or ``"lora_only"``), and an update merged into the base weight, which PEFT would
    unmerge in the first pass with the adapter off. Checked when a state is made and again before every pass."""
    other = sys.modules.get("peft.utils.other")
    kinds = tuple(k for k in (getattr(other, n, None) for n in ("AuxiliaryTrainingWrapper", "ModulesToSaveWrapper", "TrainableTokensWrapper")) if k is not None)
    kept = [n for n, m in model.named_modules() if kinds and isinstance(m, kinds)]
    if kept:
        raise AttributionError(f"the adapter keeps its own trained copy of {kept[0]} ({len(kept)} such modules: modules_to_save or trainable tokens), "
                               "which switching the LoRA layers off does not remove: the off side would not be the base model")
    configs = getattr(model, "peft_config", None)
    configs = list(configs.values()) if isinstance(configs, dict) else [] if configs is None else [configs]
    biased = [str(getattr(c, "bias", "none")) for c in configs if getattr(c, "bias", "none") not in (None, "none")]
    if biased:
        raise AttributionError(f"the adapter was configured with bias={biased[0]!r}: biases of the base model were trained with it and stay when "
                               "the LoRA layers are switched off, so the off side would not be the base model")
    if any(getattr(t, "merged", False) for t in _tuner_layers(model)):
        raise AttributionError("the adapter is merged into the base weight in place: unmerge it, or pass the merged model as an ordinary model")


@contextmanager
def _state(model):
    """Run the block with the adapter on or off as ``model`` (an ``AdapterState``) says, then put every adapter layer
    and every parameter's ``requires_grad`` back as it was. Anything else is run as it is."""
    if not isinstance(model, AdapterState):
        yield
        return
    _base_is_reachable(model.model)
    layers = _tuner_layers(model.model)
    if all(bool(t.disable_adapters) == (not model.on) for t in layers):
        yield                                     # already so (a nested use): PEFT's switch would turn gradients back on
        return
    was = [(t, bool(t.disable_adapters)) for t in layers]
    grads = [(q, q.requires_grad) for q in model.model.parameters()]
    try:
        for t in layers:
            t.enable_adapters(model.on)
        yield
    finally:
        for t, off in was:
            t.enable_adapters(not off)
        for q, r in grads:
            q.requires_grad_(r)


def _weight(mod, on: Optional[bool] = None) -> torch.Tensor:
    """The weight a linear module multiplies by. For a LoRA layer: the base weight, plus ``scale * B @ A`` of every
    active adapter when the adapter is on (``on=None``: as the layer is now)."""
    base = getattr(mod, "base_layer", None)
    if base is None:
        return mod.weight
    if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
        raise AttributionError(f"{type(mod).__name__} is an adapter layer that is not LoRA: its weight is not read here")
    if getattr(mod, "merged", False):
        raise AttributionError("the adapter is merged into the base weight in place: unmerge it, or pass the merged model as an ordinary model")
    w = base.weight
    if bool(mod.disable_adapters) if on is None else not on:
        return w
    for name in mod.active_adapters:
        if name not in mod.lora_A:
            continue
        if name in (getattr(mod, "lora_variant", None) or {}) or getattr(mod, "fan_in_fan_out", False) or getattr(mod.lora_B[name], "bias", None) is not None:
            raise AttributionError("only plain LoRA is read here: no DoRA or other variant, no fan_in_fan_out, no LoRA bias")
        a, b = mod.lora_A[name].weight, mod.lora_B[name].weight
        w = w + (float(mod.scaling[name]) * (b @ a)).to(w.dtype)
    return w


class Parts:
    """The modules of one model that the measures hook, its layout, and its effective attention weights. ``model`` is
    a causal language model, a ``PeftModel`` (read in the state it is in) or an ``AdapterState``."""

    def __init__(self, model):
        self.on = model.on if isinstance(model, AdapterState) else None
        self.model = model = _net(model)
        core = self.core = _core(model)
        if _tuner_layers(model):
            _base_is_reachable(model)
        self.blocks = [m for m in model.modules() if all(hasattr(m, n) for n in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm"))]
        if not self.blocks:
            raise AttributionError("no blocks with self_attn, mlp, input_layernorm and post_attention_layernorm were found in this model")
        body = core.base_model                       # under a PeftModel the final norm is the wrapped model's, not the wrapper's
        self.final_norm = getattr(body, "norm", None)
        self.unembed = core.get_output_embeddings()
        if self.final_norm is None or self.unembed is None:
            raise AttributionError("the model has no final norm (model.base_model.norm) or no output embedding")
        if hasattr(self.unembed, "base_layer") or hasattr(self.final_norm, "base_layer"):
            raise AttributionError("the adapter is on the unembedding or the final norm, which are read here as the host's and the donor's alike")
        hot = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0 and m.training]
        hot += [n for n, m in model.named_modules() if m.training and float(getattr(m, "attention_dropout", 0) or 0) > 0 and not isinstance(m, torch.nn.Dropout)]
        if hot:
            raise AttributionError(f"dropout is on ({hot[0]} and {len(hot) - 1} more): call model.eval() first, or no pass is the model's function")
        base = lambda mod: getattr(mod, "base_layer", mod)                    # noqa: E731  the linear under a LoRA layer
        att = self.blocks[0].self_attn
        for b in self.blocks:
            if getattr(base(b.self_attn.o_proj), "bias", None) is not None:
                raise AttributionError("o_proj has a bias: a head's contribution to the stream is not its columns alone")
        self.L = len(self.blocks)
        self.H = int(core.config.num_attention_heads)
        self.hd = base(att.q_proj).weight.shape[0] // self.H
        self.KV = base(att.k_proj).weight.shape[0] // self.hd
        self.per = self.H // self.KV
        self.d = base(att.o_proj).weight.shape[0]

    def w(self, l, name: str) -> torch.Tensor:
        """The effective weight of an attention projection of layer ``l``: with the adapter's update where it is on."""
        return _weight(getattr(self.blocks[l].self_attn, name), self.on)

    def wo(self, l):
        return self.w(l, "o_proj")

    def state(self):
        """A context in which the model is in this side's adapter state."""
        return _state(AdapterState(self.model, self.on) if self.on is not None else self.model)


def metric(logits: torch.Tensor, targets: torch.Tensor, foils: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per row of last-position logits ``[..., vocabulary]``: log probability of the target, or target minus foil."""
    logits = _f32(logits)
    t = targets.view(*targets.shape, *([1] * (logits.dim() - targets.dim() - 1)), 1).expand(*logits.shape[:-1], 1)
    if foils is None:
        return logits.gather(-1, t).squeeze(-1) - logits.logsumexp(-1)
    f = foils.view(*foils.shape, *([1] * (logits.dim() - foils.dim() - 1)), 1).expand(*logits.shape[:-1], 1)
    return (logits.gather(-1, t) - logits.gather(-1, f)).squeeze(-1)


def _f32(x: torch.Tensor) -> torch.Tensor:
    """Half-precision values as float32; float32 and float64 as they are."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def _rows(x: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """``x[b, last[b]]`` for a ``[batch, positions, ...]`` tensor."""
    return x[torch.arange(x.shape[0], device=x.device), last.to(x.device)]


def _mask(ids: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    return (torch.arange(ids.shape[1], device=ids.device)[None, :] <= last.to(ids.device)[:, None]).long()


def last_logits(model, ids: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """The logits at each row's last token only: the body runs on every position, the unembedding on one a row (a
    7B model's logits at every position of 64 prompts are gigabytes that nothing here reads)."""
    with _state(model):
        core = _core(model)
        hidden = core.get_decoder()(input_ids=ids, attention_mask=_mask(ids, last), use_cache=False)[0]
        return core.get_output_embeddings()(_rows(hidden, last))


def _where(last: torch.Tensor, targets: torch.Tensor):
    """``(row, position, token, sequence?)`` of every scored position. ``targets`` of one dimension: one position a
    prompt, its last, where ``targets[b]`` is predicted. Of two dimensions ``[batch, positions]``: every position
    whose entry is not negative, where ``targets[b, t]`` is the token predicted *at* position ``t`` (the next token),
    and the prompt's score is the mean over its positions."""
    if targets.dim() == 1:
        return torch.arange(targets.shape[0], device=targets.device), last.to(targets.device), targets, False
    bi, ti = (targets >= 0).nonzero(as_tuple=True)
    if bi.numel() == 0 or bi.unique().numel() != targets.shape[0]:
        raise AttributionError("a prompt has no scored position")
    return bi, ti, targets[bi, ti], True


def _per_prompt(values: torch.Tensor, bi: torch.Tensor, n: int) -> torch.Tensor:
    """The mean of ``values`` ``[positions, ...]`` over each prompt's positions: ``[prompts, ...]``."""
    out = torch.zeros(n, *values.shape[1:], dtype=values.dtype, device=values.device).index_add_(0, bi.to(values.device), values)
    count = torch.zeros(n, dtype=values.dtype, device=values.device).index_add_(0, bi.to(values.device), torch.ones_like(bi, dtype=values.dtype).to(values.device))
    return out / count.view(n, *([1] * (values.dim() - 1)))


def _read_stream(P: "Parts", x: torch.Tensor, where, foils, chunk: int = 256) -> torch.Tensor:
    """The metric per prompt when the final norm reads ``x`` ``[batch, positions, d]`` and ``P`` unembeds it."""
    bi, ti, tok, seq = where
    rows = x[bi, ti]
    parts = [metric(P.unembed(P.final_norm(rows[i:i + chunk])), tok[i:i + chunk], None if foils is None else foils[bi[i:i + chunk]])
             for i in range(0, rows.shape[0], chunk)]
    got = torch.cat(parts)
    return _per_prompt(got, bi, x.shape[0]) if seq else got


def forward_metric(model, ids: torch.Tensor, last: torch.Tensor, targets: torch.Tensor, foils: Optional[torch.Tensor] = None, chunk: int = 256):
    """``(metric per prompt, logits at the last token or None)`` for one pass of ``model``. The unembedding runs only
    on scored positions, a chunk at a time. Gradients flow if they are enabled."""
    with _state(model):
        hidden = _core(model).get_decoder()(input_ids=ids, attention_mask=_mask(ids, last), use_cache=False)[0]
    bi, ti, tok, seq = _where(last, targets)
    un = _core(model).get_output_embeddings()
    if not seq:
        logits = un(hidden[bi, ti])
        return metric(logits, tok, foils), logits
    rows = hidden[bi, ti]
    got = torch.cat([metric(un(rows[i:i + chunk]), tok[i:i + chunk], None if foils is None else foils[bi[i:i + chunk]]) for i in range(0, rows.shape[0], chunk)])
    return _per_prompt(got, bi, ids.shape[0]), None


@torch.no_grad()
def cache(model, ids: torch.Tensor, last: torch.Tensor, parts: Optional[Parts] = None) -> dict:
    """One clean pass: per layer the input of the attention norm (``xa``), of ``o_proj`` (``a``), of the MLP norm
    (``xm``) and the MLP's output (``mo``); the input of the final norm (``xf``); the logits at each row's last token."""
    p = parts or Parts(model)
    c = {"xa": [None] * p.L, "a": [None] * p.L, "xm": [None] * p.L, "mo": [None] * p.L, "xf": None}
    hooks = []
    for l, b in enumerate(p.blocks):
        hooks.append(b.input_layernorm.register_forward_pre_hook(lambda mod, args, l=l: c["xa"].__setitem__(l, args[0].detach())))
        hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda mod, args, l=l: c["a"].__setitem__(l, args[0].detach())))
        hooks.append(b.post_attention_layernorm.register_forward_pre_hook(lambda mod, args, l=l: c["xm"].__setitem__(l, args[0].detach())))
        hooks.append(b.mlp.register_forward_hook(lambda mod, args, out, l=l: c["mo"].__setitem__(l, out.detach())))
    hooks.append(p.final_norm.register_forward_pre_hook(lambda mod, args: c.__setitem__("xf", args[0].detach())))
    try:
        with p.state():
            c["logits"] = last_logits(p.model, ids, last)
    finally:
        for h in hooks:
            h.remove()
    return c


@contextmanager
def _no_parameter_gradients(model):
    was = [(q, q.requires_grad) for q in model.parameters()]
    for q, _ in was:
        q.requires_grad_(False)
    try:
        yield
    finally:
        for q, r in was:
            q.requires_grad_(r)


def _jvp(module, x: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    """The change in ``module(x)`` to first order when ``x`` moves by ``dx``."""
    import torch.autograd.forward_ad as fwd
    with fwd.dual_level():
        return fwd.unpack_dual(module(fwd.make_dual(x, dx))).tangent


@torch.no_grad()
def donor_state(donor, ids: torch.Tensor, last: torch.Tensor, targets: torch.Tensor, foils: Optional[torch.Tensor] = None, keep_on=None) -> dict:
    """Everything ``eap_ig`` needs of the donor on one batch: its cached pass, its ``o_proj`` weights and its metric.
    The donor may be one side of ``on_off``: its ``o_proj`` weights are then that side's, with the update where it is on.
    ``keep_on``: a device to move the cache to (``"cpu"``), so the donor can leave the GPU before the host's passes."""
    D = Parts(donor)
    dev = next(D.model.parameters()).device
    ids, last, targets = ids.to(dev), last.to(dev), targets.to(dev)
    foils = None if foils is None else foils.to(dev)
    c1 = cache(donor, ids, last, D)
    where = _where(last, targets)
    m_ = _read_stream(D, c1["xf"], where, foils) if where[3] else metric(c1["logits"], targets, foils)
    to = (lambda t: t.to(keep_on)) if keep_on is not None else (lambda t: t)
    return {"cache": {k: ([to(t) for t in v] if isinstance(v, list) else to(v)) for k, v in c1.items()},
            "wo": [to(D.wo(l).detach()) for l in range(D.L)], "metric": to(m_)}


def eap_ig(host, donor, ids: torch.Tensor, last: torch.Tensor, targets: torch.Tensor, foils: Optional[torch.Tensor] = None,
           m: int = 10, autocast: Optional[torch.dtype] = None, _fault: Optional[str] = None, donor_state: Optional[dict] = None,
           per_step: bool = False) -> dict:
    """Edge attribution with integrated gradients over ``m`` steps, for one batch. Every score is per prompt:

    ``out_head`` ``[batch, layers, heads]`` and ``out_mlp`` ``[batch, layers]``: outgoing scores.
    ``in_query`` ``[batch, layers, heads]``, ``in_kv`` ``[batch, layers, key-value groups]``, ``in_attn`` and
    ``in_mlp`` ``[batch, layers]``, ``in_final`` ``[batch]``: incoming scores (``in_attn`` is the sum of that
    layer's ``in_query`` and ``in_kv``).
    ``in_head``: ``in_query`` plus an equal share of the head's group's ``in_kv``.
    ``host`` and ``donor_final`` ``[batch]``: the metric of the host, and of the donor's final stream read by the
    host's final norm and unembedding. ``cut_error``: ``|sum(in_final) - sum(donor_final - host)|`` over
    ``|sum(donor_final - host)|``.

    ``autocast``: run the connected passes under that dtype (``torch.bfloat16``); the scores are summed in float32.
    ``targets`` of two dimensions scores many positions a prompt: see ``_where``.
    ``per_step``: also return ``out_head_steps`` ``[m, batch, layers, heads]`` and ``out_mlp_steps`` ``[m, batch, layers]``,
    the outgoing scores at each of the ``m`` points of the path taken alone (point ``k`` is at ``(k + 0.5) / m`` of the way
    from the host to the donor); their mean over the points is ``out_head`` and ``out_mlp``.
    ``donor_state``: what ``donor_state(donor, ids, last, targets, foils)`` returned. With it ``donor`` may be ``None``
    and need not be in memory: for two large models in a precision where only one fits beside a backward pass.
    """
    P = Parts(host)
    host = P.model
    dev = next(host.parameters()).device
    ids, last, targets = ids.to(dev), last.to(dev), targets.to(dev)
    foils = None if foils is None else foils.to(dev)
    if donor_state is None:
        donor_state = globals()["donor_state"](donor, ids, last, targets, foils)
    c1 = {k: ([t.to(dev) for t in v] if isinstance(v, list) else v.to(dev)) for k, v in donor_state["cache"].items()}
    d_wo = [w.to(dev) for w in donor_state["wo"]]
    if len(d_wo) != P.L or d_wo[0].shape != P.wo(0).shape:
        raise AttributionError("the host and the donor are not of one architecture")
    c0 = cache(host, ids, last, P)
    B = ids.shape[0]
    f32 = _f32
    sign = -1.0 if _fault == "sign" else 1.0
    dxa = [sign * (f32(c1["xa"][l]) - f32(c0["xa"][l])) for l in range(P.L)]
    dxm = [sign * (f32(c1["xm"][l]) - f32(c0["xm"][l])) for l in range(P.L)]
    dxf = sign * (f32(c1["xf"]) - f32(c0["xf"]))
    acc = f32(c0["xf"]).dtype
    res = {"out_head": torch.zeros(B, P.L, P.H, dtype=acc, device=dev), "out_mlp": torch.zeros(B, P.L, dtype=acc, device=dev),
           "in_query": torch.zeros(B, P.L, P.H, dtype=acc, device=dev), "in_kv": torch.zeros(B, P.L, P.KV, dtype=acc, device=dev),
           "in_attn": torch.zeros(B, P.L, dtype=acc, device=dev), "in_mlp": torch.zeros(B, P.L, dtype=acc, device=dev),
           "in_final": torch.zeros(B, dtype=acc, device=dev)}
    state = {"alpha": 0.0, "quiet": False}
    seen: Dict[str, list] = {}
    steps = {"out_head": [], "out_mlp": []}

    def inject(kind, l, x0, dx):
        def hook(mod, args):
            if state["quiet"]:
                return None
            x = args[0]
            if _fault == "no_inject":
                xt = x if x.requires_grad else x.detach().clone().requires_grad_(True)
            else:
                want = (x0.to(x.dtype) + state["alpha"] * dx.to(x.dtype))
                xt = x + (want - x).detach()
                if not xt.requires_grad:
                    xt = xt.detach().requires_grad_(True)
            if not xt.is_leaf:
                xt.retain_grad()
            seen[kind][l] = xt
            return (xt,) + tuple(args[1:])
        return hook

    def keep(kind, l):
        def hook(mod, args, out):
            if state["quiet"]:
                return None
            out.retain_grad()
            seen[kind][l] = out
        return hook

    hooks = []
    for l, b in enumerate(P.blocks):
        hooks.append(b.input_layernorm.register_forward_pre_hook(inject("xa", l, c0["xa"][l], sign * dxa[l])))
        hooks.append(b.post_attention_layernorm.register_forward_pre_hook(inject("xm", l, c0["xm"][l], sign * dxm[l])))
        for n in ("q", "k", "v"):
            hooks.append(getattr(b.self_attn, n + "_proj").register_forward_hook(keep(n, l)))
    hooks.append(P.final_norm.register_forward_pre_hook(inject("xf", 0, c0["xf"], sign * dxf)))
    try:
        with P.state(), _no_parameter_gradients(host):       # the state first: PEFT's switch sets requires_grad on the adapter
            for k in range(m):
                state["alpha"] = (k + 0.5) / m
                before = {n: res[n].clone() for n in steps} if per_step else None
                for kind in ("xa", "xm", "q", "k", "v"):
                    seen[kind] = [None] * P.L
                seen["xf"] = [None]
                with torch.enable_grad():
                    with torch.autocast(device_type=dev.type, dtype=autocast or torch.bfloat16, enabled=autocast is not None):
                        score = forward_metric(host, ids, last, targets, foils)[0]
                    score.sum().backward()
                with torch.no_grad():
                    g = lambda t: f32(t.grad)      # noqa: E731
                    gf = g(seen["xf"][0])
                    res["in_final"] += (gf * dxf).sum((1, 2)) / m
                    after = gf.clone()                                     # the sum of g over the receivers after the part in hand
                    for l in range(P.L - 1, -1, -1):
                        gm, ga = g(seen["xm"][l]), g(seen["xa"][l])
                        res["out_mlp"][:, l] += (after * (f32(c1["mo"][l]) - f32(c0["mo"][l]))).sum((1, 2)) * sign / m
                        res["in_mlp"][:, l] += (gm * dxm[l]).sum((1, 2)) / m
                        after += gm
                        for src, w, s in ((c1, d_wo[l], 1.0), (c0, P.wo(l), -1.0)):
                            pulled = f32(after.to(w.dtype) @ w) * f32(src["a"][l])                   # <after, W_o a>, kept per input dimension
                            res["out_head"][:, l] += s * sign * pulled.view(B, -1, P.H, P.hd).sum((1, 3)).to(acc) / m
                        res["in_attn"][:, l] += (ga * dxa[l]).sum((1, 2)) / m
                        state["quiet"] = True
                        dn = _jvp(P.blocks[l].input_layernorm, seen["xa"][l].detach(), dxa[l].to(seen["xa"][l].dtype))
                        state["quiet"] = False
                        wq = P.w(l, "q_proj")
                        dq = f32(F.linear(dn.to(wq.dtype), wq)) * g(seen["q"][l])
                        res["in_query"][:, l] += dq.view(B, -1, P.H, P.hd).sum((1, 3)).to(acc) / m
                        for n in ("k", "v"):
                            w = P.w(l, n + "_proj")
                            dkv = f32(F.linear(dn.to(w.dtype), w)) * g(seen[n][l])
                            res["in_kv"][:, l] += dkv.view(B, -1, P.KV, P.hd).sum((1, 3)).to(acc) / m
                        after += ga
                for kind in seen:
                    seen[kind] = []
                if per_step:
                    for n in steps:
                        steps[n].append(((res[n] - before[n]) * m).detach().cpu())
    finally:
        state["quiet"] = False
        for h in hooks:
            h.remove()
    with torch.no_grad():
        res["in_head"] = res["in_query"] + res["in_kv"].repeat_interleave(P.per, dim=2) / P.per
        where = _where(last, targets)
        res["host"] = _read_stream(P, c0["xf"], where, foils) if where[3] else metric(c0["logits"], targets, foils)
        res["donor"] = donor_state["metric"].to(dev)
        res["donor_final"] = _read_stream(P, c1["xf"].to(c0["xf"].dtype), where, foils)
        gap = float((res["donor_final"] - res["host"]).sum())
        res["cut_error"] = abs(float(res["in_final"].sum()) - gap) / max(abs(gap), 1e-12)
        if per_step:
            res["out_head_steps"], res["out_mlp_steps"] = torch.stack(steps["out_head"]), torch.stack(steps["out_mlp"])
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in res.items()}


def _frozen_scale(norm, x0: torch.Tensor):
    """What the norm multiplies its input by at ``x0`` (an RMS norm: weight over the root mean square), checked
    against the norm itself."""
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    if eps is None or not hasattr(norm, "weight"):
        raise AttributionError("the final norm is not an RMS norm with a weight and an epsilon: norm='frozen' is not defined for it")
    scale = torch.rsqrt(_f32(x0).pow(2).mean(-1, keepdim=True) + eps).to(x0.dtype) * norm.weight
    if not torch.allclose(_f32(x0 * scale), _f32(norm(x0)), rtol=1e-3, atol=1e-4):
        raise AttributionError("the final norm is not weight * x / rms(x): norm='frozen' is not defined for it")
    return scale


@torch.no_grad()
def path_patch_logit(host, donor, ids: torch.Tensor, last: torch.Tensor, targets: torch.Tensor, foils: Optional[torch.Tensor] = None,
                     own_mlp: str = "free", norm: str = "frozen", space: str = "input", caches: Optional[tuple] = None,
                     sets: Optional[Sequence[Sequence[Head]]] = None, sets_only: bool = False, rows: Optional[int] = None,
                     unembed_dtype: Optional[torch.dtype] = None) -> dict:
    """The change in the host's metric when one part's output is the donor's and every later layer's attention and MLP
    outputs are held at the host's: ``{"head": [batch, layers, heads], "mlp": [batch, layers], "host": [batch]}``.

    ``space="input"``: a head's ``o_proj`` input is the donor's and the host's ``o_proj`` writes it, as in
    ``output_patch``. ``space="contribution"``: what the head writes to the stream is the donor's, written by the
    donor's ``o_proj``; with ``own_mlp="frozen"`` and ``norm="frozen"`` the effects of all parts then sum to the
    effect of the donor's whole final stream, exactly. An MLP's output is always the donor's contribution.

    ``sets``: also several heads at once, ``"set": [batch, sets]`` and ``"set_top"``, the token then predicted. The
    heads' changes are summed; with ``own_mlp="free"`` each layer's MLP reads the changes of that layer's heads in
    the set and of no earlier layer (an earlier head's path through a later MLP is not a direct path).
    ``sets_only``: skip the single heads and the MLPs (``"head"`` and ``"mlp"`` are then absent).

    With ``targets`` of two dimensions every scored position is read (see ``_where``) and a prompt's effect is the mean
    over its positions: with later attention held, a head's output at a position reaches that position's logits only.
    Positions go through ``rows`` at a time (64 unless given), so the logits of a long text are never held at once;
    ``"set_top"`` is then absent. ``unembed_dtype`` unembeds in that precision (``torch.bfloat16``): check it against
    the default before relying on it."""
    if own_mlp not in ("free", "frozen") or norm not in ("free", "frozen") or space not in ("input", "contribution"):
        raise AttributionError("own_mlp and norm are 'free' or 'frozen'; space is 'input' or 'contribution'")
    P, D = Parts(host), Parts(donor)
    host = P.model
    dev = next(host.parameters()).device
    ids, last, targets = ids.to(dev), last.to(dev), targets.to(dev)
    foils = None if foils is None else foils.to(dev)
    c0, c1 = caches or (cache(host, ids, last, P), cache(donor, ids, last, D))
    BI, TI, TOK, seq = _where(last, targets)
    N = BI.shape[0]
    rows = rows or (64 if seq else N)
    members = [[[int(h) for l_, h in st if int(l_) == l] for st in (sets or [])] for l in range(P.L)]
    un_w = P.unembed.weight if unembed_dtype is None else P.unembed.weight.to(unembed_dtype)
    un_b = getattr(P.unembed, "bias", None)
    got = {"head": [], "mlp": [], "host": [], "set": [], "set_top": []}
    for start in range(0, N, rows):
        bi, ti, tok = BI[start:start + rows], TI[start:start + rows], TOK[start:start + rows]
        fo = None if foils is None else foils[bi]
        B = bi.shape[0]
        at = lambda x: x[bi, ti]                                                 # noqa: E731
        xf = at(c0["xf"])                                                        # [B, d]
        scale = _frozen_scale(P.final_norm, xf) if norm == "frozen" else None
        tops = None

        def read(delta):                                 # delta [B, n, d] -> change in the metric [B, n], and the host's
            # The untouched stream goes through in the same batch as the changed ones, as one more row: the same
            # arithmetic on both sides, so a change of exactly nothing reads as exactly nothing.
            x = xf[:, None, :] + torch.cat([delta, torch.zeros_like(delta[:, :1])], 1)
            x = x * scale[:, None, :] if scale is not None else P.final_norm(x)
            lg = F.linear(x.to(un_w.dtype), un_w, un_b if un_b is None else un_b.to(un_w.dtype))
            m_ = metric(lg, tok, fo)
            if tops is not None:
                tops.append(lg[:, :-1].argmax(-1).cpu())
            return m_[:, :-1] - m_[:, -1:], m_[:, -1]

        heads, mlps = [], []
        total = torch.zeros(B, len(sets or []), P.d, dtype=xf.dtype, device=dev)
        for l in range(P.L):
            a0, a1 = at(c0["a"][l]).view(B, P.H, P.hd), at(c1["a"][l]).view(B, P.H, P.hd)
            w0, w1 = P.wo(l).view(P.d, P.H, P.hd), D.wo(l).view(P.d, P.H, P.hd)
            if space == "input":
                delta = torch.einsum("dhk,bhk->bhd", w0, a1 - a0)
            else:
                delta = torch.einsum("dhk,bhk->bhd", w1, a1) - torch.einsum("dhk,bhk->bhd", w0, a0)
            direct = delta
            blk = P.blocks[l]
            if own_mlp == "free" and not sets_only:
                xm = at(c0["xm"][l])[:, None, :] + torch.cat([delta, torch.zeros_like(delta[:, :1])], 1)
                with P.state():
                    mo = blk.mlp(blk.post_attention_layernorm(xm))
                delta = delta + mo[:, :-1] - mo[:, -1:]
            for j, hs in enumerate(members[l]):
                if hs:
                    own = direct[:, hs].sum(1)
                    if own_mlp == "free":
                        both = torch.stack([own, torch.zeros_like(own)], 1)
                        with P.state():
                            mo = blk.mlp(blk.post_attention_layernorm(at(c0["xm"][l])[:, None, :] + both))
                        own = own + mo[:, 0] - mo[:, 1]
                    total[:, j] += own
            if sets_only:
                continue
            eff, base = read(delta)
            heads.append(eff)
            mlps.append(read((at(c1["mo"][l]) - at(c0["mo"][l]))[:, None, :])[0][:, 0])
        if not sets_only:
            got["head"].append(torch.stack(heads, 1))
            got["mlp"].append(torch.stack(mlps, 1))
        if sets:
            tops = []
            eff, base = read(total)
            got["set"].append(eff)
            got["set_top"].append(tops[0])
        got["host"].append(base)
    out = {}
    for k in ("head", "mlp", "host", "set"):
        if got[k]:
            v = torch.cat(got[k])
            out[k] = (_per_prompt(v, BI, ids.shape[0]) if seq else v).cpu()
    if got["set_top"] and not seq:
        out["set_top"] = torch.cat(got["set_top"])
    return out


@torch.no_grad()
def output_patch(host, donor, ids: torch.Tensor, last: torch.Tensor, targets: torch.Tensor, sets: Sequence[Sequence[Head]],
                 foils: Optional[torch.Tensor] = None, caches: Optional[tuple] = None) -> dict:
    """The change in the host's metric when the heads of each set have the donor's outputs (the input of ``o_proj``) at
    every position, for each set in turn: ``{"effect": [batch, sets], "host": [batch], "top": [batch, sets]}``, where
    ``top`` is the token the patched host predicts at the last position."""
    P, D = Parts(host), Parts(donor)
    host = P.model
    dev = next(host.parameters()).device
    ids, last, targets = ids.to(dev), last.to(dev), targets.to(dev)
    foils = None if foils is None else foils.to(dev)
    c0, c1 = caches or (cache(host, ids, last, P), cache(donor, ids, last, D))
    where = _where(last, targets)
    seq = where[3]
    base = _read_stream(P, c0["xf"], where, foils) if seq else metric(c0["logits"], targets, foils)
    B = ids.shape[0]
    eff, top = torch.zeros(B, len(sets), dtype=base.dtype), torch.zeros(B, len(sets), dtype=torch.long)
    for j, heads in enumerate(sets):
        by_layer: Dict[int, List[int]] = {}
        for l, h in heads:
            by_layer.setdefault(int(l), []).append(int(h))

        def edit(mod, args, l):
            x = args[0].clone().view(B, -1, P.H, P.hd)
            x[:, :, by_layer[l]] = c1["a"][l].view(B, -1, P.H, P.hd)[:, :, by_layer[l]].to(x.dtype)
            return (x.view(B, -1, P.H * P.hd),)

        hooks = [P.blocks[l].self_attn.o_proj.register_forward_pre_hook(lambda mod, args, l=l: edit(mod, args, l)) for l in by_layer]
        try:
            with P.state():
                got, lg = forward_metric(host, ids, last, targets, foils)
        finally:
            for h in hooks:
                h.remove()
        eff[:, j] = (got - base).cpu()
        if lg is not None:
            top[:, j] = lg.argmax(-1).cpu()
    out = {"effect": eff, "host": base.cpu()}
    if not seq:
        out.update(top=top, host_top=c0["logits"].argmax(-1).cpu(), donor_top=c1["logits"].argmax(-1).cpu())
    return out
