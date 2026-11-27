"""Prototype: circuitreel ablation site inside Unsloth's attention, via ``apply_o``.

Unsloth's ``Qwen3Attention_fast_forward`` (unsloth v0.1.922-beta, qwen3.py:179-180) does

    attn_output = A.reshape(bsz, q_len, n_heads * head_dim)
    attn_output = getattr(self, "apply_o", original_apply_o)(self, attn_output)

so ``apply_o`` is an instance attribute holding a plain function called as
``fn(module, X)``. Wrapping it gives per-head outputs right before ``o_proj``, the
same site as the HF adapter. There is no q/k here, so no attention rows: this tap
only ablates (zero or mean) and collects head means.

Guards (plan section "Guards that replace the row @ v check"):
1. every probe forward must call each layer's wrapper exactly once, else raise;
2. install after ``get_peft_model``; each probe re-checks the wrapper is still installed;
3. probes run through the training forward (``use_cache=False``), never ``for_inference``.
"""
from __future__ import annotations

import torch

from circuitreel.tap import AttentionTap


class GuardError(RuntimeError):
    pass


def _attention_modules(model):
    found = []
    for m in model.modules():
        if "apply_o" in m.__dict__ and hasattr(m, "o_proj") and hasattr(m, "layer_idx"):
            found.append(m)
    return sorted(found, key=lambda m: m.layer_idx)


class ApplyOTaps:
    def __init__(self, model, n_heads: int, head_dim: int):
        self.model = model
        self.n_heads, self.head_dim = n_heads, head_dim
        self.modules = _attention_modules(model)
        if not self.modules:
            raise GuardError("no attention modules with an apply_o attribute: install after "
                             "FastLanguageModel.get_peft_model, on an Unsloth-patched model")
        self.taps = {m.layer_idx: AttentionTap(m.layer_idx, n_heads) for m in self.modules}
        self.calls = {l: 0 for l in self.taps}
        self.wrapped_names = {}
        self._wrappers = {}
        for m in self.modules:
            inner = m.__dict__["apply_o"]
            self.wrapped_names[m.layer_idx] = getattr(inner, "__name__", repr(inner))
            self._wrappers[m.layer_idx] = self._make(m.layer_idx, inner)
            m.apply_o = self._wrappers[m.layer_idx]

    def _make(self, layer, inner):
        tap, H, Dh, calls = self.taps[layer], self.n_heads, self.head_dim, self.calls

        def circuitreel_apply_o(module, X):
            if tap._probe is None:                     # training: untouched
                return inner(module, X)
            calls[layer] += 1
            B, T, C = X.shape
            if C != H * Dh:
                raise GuardError(f"layer {layer}: apply_o input has {C} features, expected {H}*{Dh}")
            y = tap(X.view(B, T, H, Dh).transpose(1, 2), None, None)
            return inner(module, y.transpose(1, 2).reshape(B, T, C))

        circuitreel_apply_o.circuitreel_inner = inner
        return circuitreel_apply_o

    def check_installed(self):
        for m in self.modules:
            if m.__dict__.get("apply_o") is not self._wrappers[m.layer_idx]:
                cur = m.__dict__.get("apply_o")
                raise GuardError(f"layer {m.layer_idx}: apply_o was replaced by "
                                 f"{getattr(cur, '__name__', cur)!r} after the wrapper was installed")

    def forward_fn(self, model, ids):
        """Probe forward with guards 1-3. Use as forward_fn for measurements."""
        self.check_installed()
        for l in self.calls:
            self.calls[l] = 0
        armed = all(t._probe is not None for t in self.taps.values())
        out = model(input_ids=ids, use_cache=False)
        if armed:
            bad = {l: c for l, c in self.calls.items() if c != 1}
            if bad:
                raise GuardError(f"apply_o call count per layer != 1 during a probe forward: {bad}. "
                                 "The forward bypassed apply_o (inference path?) or ran twice.")
        return out.logits

    def detach(self):
        for m in self.modules:
            if m.__dict__.get("apply_o") is self._wrappers[m.layer_idx]:
                m.apply_o = self._wrappers[m.layer_idx].circuitreel_inner


def install(model, n_heads: int, head_dim: int) -> ApplyOTaps:
    return ApplyOTaps(model, n_heads, head_dim)
