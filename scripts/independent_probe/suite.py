"""The frozen intervention suite, and the secondary lesion / restoration machinery.

Primary suite (every run, every snapshot step 0, 60, ..., 600):
  * single-head zero and mean ablation, and whole-attention-layer zero and mean ablation;
  * MLP-layer zero and mean ablation (each MLP output as one component);
  * base patching: a head / attention layer / MLP layer output replaced by what the same component
    outputs in the PRETRAINED base model (adapter disabled) on the same prompt, same step;
  * paired numerical nulls (`null_reference`): every intervention pass carries an untouched copy.
Head selection is fixed in advance: full probes (every head) at steps 0 and 600, and at every other
step the 32 heads with the largest mean |zero-ablation delta log P| at the latest full probe plus all
layer groups (`focus_k=32`, the library default, written out here so it cannot drift). No window
groups, no answer-attention groups, no direct attribution (multi-token answers).

Secondary suite (lesioned or control clean checkpoints, seeds 100-102):
  * restoration: for every attention layer and every MLP layer, the component output is replaced by
    its output in the UNLESIONED trained checkpoint (same weights, lesion switched off), kind
    `base` in that record. This is distinct from the pretrained-base patching above.
"""
from __future__ import annotations

import contextlib
from typing import Callable

import torch

import spec

PRIMARY = dict(ablations=("zero", "mean"), layer_groups=True, layer_windows=(), focus_k=32, ablation_batch=64,
               null_reference=True, answer_group_k=0, cost_budget=None, every=1, capture_initial=False)
RESTORATION = dict(ablations=(), layer_groups=True, layer_windows=(), focus_k=None, ablation_batch=64,
                   capture_attention=False, null_reference=True, answer_group_k=0, cost_budget=None, every=1, capture_initial=False)


def primary_kwargs(model, foils) -> dict:
    """Recorder keyword arguments for the primary suite (pretrained base via the disabled adapter)."""
    return dict(PRIMARY, base_context=model.disable_adapter, foils=foils, direct=None)


def restoration_kwargs(lesions: "Lesions", foils) -> dict:
    """Recorder keyword arguments for the restoration suite: `base_context` is lesion-off."""
    return dict(RESTORATION, base_context=lesions.off, foils=foils, direct=None)


class Lesions:
    """Evaluation-only lesions: multiply one component's output by `factor` (default -4) BEFORE the
    recorder's patch point. Attention head 0 at layer L scales that head's output slice inside the
    attention function (upstream of the capture tap); an MLP lesion scales the MLP output in a forward
    hook registered ahead of the recorder's tap hook. `off()` is a context manager that switches
    every lesion off, i.e. runs the unlesioned trained checkpoint on the same weights."""

    def __init__(self, model, head_dim: int, factor: float = spec.LESION_FACTOR):
        self.model, self.head_dim, self.factor = model, head_dim, factor
        self.sites: dict = {}          # (family, layer) -> True; family: "attn" | "mlp"
        self.enabled = True
        self._handles = []
        self.seen: dict = {}           # independent record of what each lesion did (verification)

    def set(self, family: str, layer: int):
        self.sites = {(family, layer): True}

    @contextlib.contextmanager
    def off(self):
        was, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = was

    def active(self, family: str, layer: int) -> bool:
        return self.enabled and (family, layer) in self.sites

    def install_mlp(self, mlps: dict):
        """Register the MLP lesion hooks. MUST be called before the recorder's adapter attaches its own
        MLP tap hooks: forward hooks run in registration order and the tap then sees the lesioned output."""
        for layer, mlp in mlps.items():
            def hook(mod, args, out, layer=layer):
                if self.active("mlp", layer):
                    self.seen[("mlp", layer)] = out.detach().clone()
                    return out * self.factor
                return None
            self._handles.append(mlp.register_forward_hook(hook))

    def scale_attention(self, layer: int, out: torch.Tensor) -> torch.Tensor:
        """Head-0 slice of a per-head attention output shaped (B, T, H, Dh) (the layout passed to the
        output projection by transformers) multiplied by the factor."""
        if not self.active("attn", layer):
            return out
        self.seen[("attn", layer)] = out[:, :, 0].detach().clone()
        out = out.clone()
        out[:, :, 0] = out[:, :, 0] * self.factor
        return out

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def register_lesion_attention(lesions: Lesions, base: str = "sdpa") -> str:
    """Register a transformers attention implementation `lesion_<base>` that runs `base` and then
    scales attention head 0's output by the lesion factor where a lesion is active. Pass the returned
    name as `base_impl=` to `circuitreel.integrations.hf_attention.attach`: the recorder's capture tap then
    wraps THIS function, so every intervention (zero, mean, base, restoration) replaces the already
    lesioned output, i.e. the lesion sits upstream of the patch point."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    name = f"lesion_{base}"
    inner = ALL_ATTENTION_FUNCTIONS[base] if base != "eager" else None

    def lesion_attention(module, query, key, value, attention_mask, **kwargs):
        fn = inner
        if fn is None:
            import sys
            fn = sys.modules[type(module).__module__].eager_attention_forward
        out, weights = fn(module, query, key, value, attention_mask, **kwargs)
        return lesions.scale_attention(module.layer_idx, out), weights

    ALL_ATTENTION_FUNCTIONS.register(name, lesion_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS[base])
    return name
