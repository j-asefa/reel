"""Ablation points inside Unsloth's fast attention, via its ``apply_o`` hook.

Unsloth replaces the Hugging Face attention forward. Its Llama-family fast forward
(``Qwen3Attention_fast_forward`` and relatives, unsloth 2026.11.9) merges heads and calls

    attn_output = A.reshape(bsz, q_len, n_heads * head_dim)
    attn_output = getattr(self, "apply_o", original_apply_o)(self, attn_output)

so ``apply_o`` is an instance attribute holding a plain function ``fn(module, X)`` that
applies ``o_proj`` (with the LoRA, when fused). Its input is circuitreel's ablation site:
per-head outputs immediately before the output projection, as in every other adapter.
``attach`` wraps each layer's current ``apply_o`` with one that, only while a Recorder is
probing, splits ``X`` into heads, passes it through an ``AttentionTap`` and merges it again.

Queries and keys never leave Unsloth's attention kernel, so this adapter records
**interventions only, no attention rows**. Use it with ``capture_attention=False`` and the
adapter's ``forward_fn``::

    model, tok = FastLanguageModel.from_pretrained(...)
    model = FastLanguageModel.get_peft_model(model, ...)
    adapter = attach(model)                      # after get_peft_model
    rec = adapter.recorder(prompts, targets, total_steps=steps)   # the defaults below

To keep the probes off the training clock, write snapshots while training and probe them in a
second copy of the model, after training or from another GPU (``snapshot_writer``,
``Adapter.probe_spool``)::

    snap = snapshot_writer(model, "runs/x/spool", total_steps=steps)      # in the training script
    ...
    attach(worker_model).probe_spool("runs/x/spool", prompts, targets, out_dir="runs/x")

Defaults of ``Adapter.recorder`` (any ``Recorder`` argument overrides them): 10 probes per
run plus step 0, every head measured at step 0 and at the last step, and in between the
layers plus the 32 heads that mattered most at the latest full probe (``focus_k=32``),
windows of 3 consecutive layers after layer 0 (``layer_windows=(3,)``), ``ablation_batch=64``. Measured on an H100 (docs/unsloth-spike-plan.md): a full probe of all
heads costs about 30 training steps on both Qwen3-0.6B and 8B, a layers + top-32 probe
about 4 (0.6B) and 2 (8B). ``focus_k=None`` measures every head at every probe.

Guards, because the ``row @ v`` check is not available without q/k:

1. **Call count.** Every probe forward must call each layer's wrapper exactly once, or the
   probe raises. Unsloth's inference paths (``Qwen3Attention_fast_forward_inference`` and
   the KV-cache decode step) call ``o_proj`` directly and skip ``apply_o``; a probe through
   them would silently ablate nothing.
2. **Still installed.** Unsloth reassigns ``apply_o`` itself (``apply_lora_o`` /
   ``original_apply_o``). Attach after ``get_peft_model``; every probe forward checks that
   each layer still holds this adapter's wrapper, or raises.
3. **Training forward only.** ``forward_fn`` always runs ``model(input_ids=..., use_cache=False)``.
   Do not probe through ``FastLanguageModel.for_inference`` or ``generate``.

Verified on Qwen3-0.6B with unsloth 2026.11.9 (docs/unsloth-spike-plan.md). Other
Unsloth model files that call ``apply_o`` the same way should work; the guards raise on
any that do not.
"""
from __future__ import annotations

from ..tap import AttentionTap, MLPTap


class GuardError(RuntimeError):
    """A probe would have measured the wrong thing; nothing was recorded for it."""


def _attention_modules(model):
    found = [m for m in model.modules()
             if "apply_o" in m.__dict__ and hasattr(m, "o_proj") and hasattr(m, "layer_idx")]
    return sorted(found, key=lambda m: m.layer_idx)


def _shape(module):
    cfg = getattr(module, "config", None)
    n_heads = getattr(cfg, "num_attention_heads", None) or getattr(module, "num_heads", None)
    head_dim = getattr(module, "head_dim", None) or getattr(cfg, "head_dim", None)
    if not n_heads or not head_dim:
        raise ValueError(f"layer {module.layer_idx}: cannot read num_attention_heads / head_dim")
    return int(n_heads), int(head_dim)


class Adapter:
    def __init__(self, model, mlp: bool = False):
        self.model = model
        self.mlp_taps, self.mlp_calls, self._mlp_handles = {}, {}, []
        self.modules = _attention_modules(model)
        if not self.modules:
            raise GuardError("no attention module has an apply_o attribute: attach after "
                             "FastLanguageModel.get_peft_model, on an Unsloth-patched model")
        if len({m.layer_idx for m in self.modules}) != len(self.modules):
            raise ValueError("two attention modules share a layer_idx")
        self.taps = {}
        self.calls = {}
        self.wrapped = {}               # layer -> name of the apply_o that was wrapped
        self._wrappers = {}
        for m in self.modules:
            n_heads, head_dim = _shape(m)
            l = m.layer_idx
            self.taps[l] = AttentionTap(l, n_heads)
            self.calls[l] = 0
            inner = m.__dict__["apply_o"]
            self.wrapped[l] = getattr(inner, "__name__", repr(inner))
            self._wrappers[l] = self._make(l, inner, n_heads, head_dim)
            m.apply_o = self._wrappers[l]
        if mlp:
            self._attach_mlp()

    def _attach_mlp(self):
        """An MLPTap on each decoder layer's MLP output. Unsloth's training forward calls
        ``self.mlp(hidden_states)`` as a module (its fused LoRA kernel is installed as that
        module's forward), so a forward hook sees and can replace the output. Its inference
        paths call ``fast_swiglu_inference(self.mlp, ...)`` instead and skip the hook; the
        call count checked in ``forward_fn`` catches a probe that went that way."""
        names = {id(mod): name for name, mod in self.model.named_modules()}
        for m in self.modules:
            name = names[id(m)]
            layer = self.model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self.model
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                raise GuardError(f"layer {m.layer_idx}: the decoder layer has no .mlp module to tap")
            l = m.layer_idx
            tap = self.mlp_taps[l] = mlp.circuitreel_mlp_tap = MLPTap(l)
            self.mlp_calls[l] = 0

            def hook(mod, args, out, tap=tap, l=l):
                if tap._probe is None:
                    return None
                self.mlp_calls[l] += 1
                return tap(out)

            self._mlp_handles.append((mlp, mlp.register_forward_hook(hook)))

    def _make(self, layer, inner, H, Dh):
        tap, calls = self.taps[layer], self.calls

        def circuitreel_apply_o(module, X):
            if tap._probe is None:                     # training / ordinary use: untouched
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
            cur = m.__dict__.get("apply_o")
            if cur is not self._wrappers[m.layer_idx]:
                raise GuardError(f"layer {m.layer_idx}: apply_o was replaced by "
                                 f"{getattr(cur, '__name__', cur)!r} after circuitreel attached; "
                                 "attach after get_peft_model and after any Unsloth mode switch")

    def forward_fn(self, model, ids):
        """Probe forward with the guards. Pass as ``Recorder(forward_fn=...)``."""
        self.check_installed()
        for l in self.calls:
            self.calls[l] = 0
        for l in self.mlp_calls:
            self.mlp_calls[l] = 0
        armed = all(t._probe is not None for t in self.taps.values())
        out = model(input_ids=ids, use_cache=False)
        if armed:
            bad = {l: c for l, c in self.calls.items() if c != 1}
            if bad:
                raise GuardError(f"apply_o calls per layer during a probe forward were {bad}, "
                                 "expected 1 each: the forward bypassed apply_o (an inference "
                                 "path?) or ran a layer twice")
        if self.mlp_taps and all(t._probe is not None for t in self.mlp_taps.values()):
            bad = {l: c for l, c in self.mlp_calls.items() if c != 1}
            if bad:
                raise GuardError(f"MLP tap calls per layer during a probe forward were {bad}, expected 1 each: "
                                 "the forward bypassed the MLP module (an inference path?) or ran a layer twice")
        logits = getattr(out, "logits", out)
        if logits is None:
            raise GuardError("the model returned no logits (Unsloth can skip them in training; "
                             "set UNSLOTH_RETURN_LOGITS=1)")
        return logits

    def direct(self, norm=None, unembed=None, resid_from=None):
        """A ``DirectReadout`` for direct logit attribution on an Unsloth model. The output
        projection of each layer is the ``apply_o`` this adapter wrapped (so a fused LoRA is
        included), called without going through the wrapper, so the call-count guard is not
        affected. The final norm and unembedding are found as for Hugging Face models; pass
        ``norm`` / ``unembed`` to override.

        Unsloth applies the final norm with its own kernel (``fast_rms_layernorm(self.norm, x)``),
        not by calling the module, so a hook on the norm never fires. The final residual is
        read from the output of the last decoder layer (the module that owns the last
        attention) and the norm is applied to it here; the readout check confirms that this
        reproduces the model's logits. Pass ``resid_from`` to name that layer yourself."""
        from ..direct import DirectReadout, find_readout
        norm, unembed = find_readout(self.model, norm, unembed)
        if resid_from is None:
            last = self.modules[-1]
            name = next(n for n, mod in self.model.named_modules() if mod is last)
            if "." not in name:
                raise ValueError("cannot find the decoder layer that owns the last attention module; "
                                 "pass resid_from= explicitly (norm lookup)")
            resid_from = self.model.get_submodule(name.rsplit(".", 1)[0])
        proj = {}
        for m in self.modules:
            inner = self._wrappers[m.layer_idx].circuitreel_inner
            proj[m.layer_idx] = (lambda X, m=m, inner=inner: inner(m, X))
        return DirectReadout(proj, norm, unembed, resid_from=resid_from)

    def recorder(self, prompts, targets, total_steps: int, direct="auto", **kw):
        """A Recorder with this adapter's taps, guarded forward and cost-aware defaults.

        ``direct``: ``"auto"`` (default) also records direct logit attribution when the model's
        readout can be identified and passes its checks at step 0; if not, it warns once and
        records without it. Pass a ``DirectReadout`` to require it (a failed check then
        raises) or ``None`` to switch it off."""
        import warnings

        from ..direct import DirectReadoutError
        from ..recorder import Recorder
        if "every" not in kw:
            kw.setdefault("probes", 10)
        opts = dict(taps=self.taps, forward_fn=self.forward_fn, capture_attention=False,
                    ablation_batch=64, focus_k=32, layer_windows=(3,))
        opts.update(kw)
        multi = lambda t: not isinstance(t, int) and not (hasattr(t, "dim") and t.dim() == 0) and len(t) > 1
        if direct == "auto" and (any(multi(t) for t in targets) or any(f is not None and multi(f) for f in (kw.get("foils") or []))):
            direct = None                                  # direct attribution reads one answer position
        if direct == "auto":
            try:
                return Recorder(self.model, prompts, targets, total_steps=total_steps, direct=self.direct(), **opts)
            except (ValueError, DirectReadoutError) as e:
                if isinstance(e, ValueError) and "norm" not in str(e) and "output embeddings" not in str(e):
                    raise                              # not about the readout: a real argument error
                warnings.warn(f"circuitreel: recording without direct logit attribution ({e}). Pass "
                              "direct=adapter.direct(norm=..., unembed=...) to require it or direct=None "
                              "to silence this.", RuntimeWarning, stacklevel=2)
                direct = None
        return Recorder(self.model, prompts, targets, total_steps=total_steps, direct=direct, **opts)

    def probe_spool(self, spool, prompts, targets, follow: bool = False, out_dir=None, backlog: str = "latest",
                    allow_cast: bool = False, timeout_s=None, **kw):
        """Probe the snapshots a ``snapshot_writer`` wrote, in this adapter's model.

        This model is the prober's own copy: build it exactly as the training script builds
        its model (same ``from_pretrained`` and ``get_peft_model`` arguments), then ``attach``.
        ``follow=False`` (default) probes a finished run. ``follow=True`` keeps up with a run
        that is still training and is refused when this model sits on the GPU doing the
        training; use it from another GPU or machine.

        The recorder gets the same defaults as ``recorder()`` (so a spool written by
        ``snapshot_writer`` yields the record in-loop probing would have made) and any
        ``Recorder`` argument in ``kw`` overrides them. With ``out_dir`` the record and the
        dashboard are written there as ``run.json`` and ``dashboard.html``. Returns the Recorder."""
        from pathlib import Path

        from ..snapshots import SpoolProber, read_spool
        manifest, _ = read_spool(spool)
        total = kw.pop("total_steps", None) or manifest.get("total_steps")
        if not total:
            raise ValueError("the spool does not record total_steps; pass total_steps=")
        opts = dict(every=1, capture_initial=False, cost_budget=None)
        opts.update(kw)
        if out_dir is not None and follow:
            opts.setdefault("live_path", Path(out_dir) / "run.json")       # `circuitreel serve` can follow it
        rec = self.recorder(prompts, targets, total_steps=int(total), **opts)
        SpoolProber(self.model, spool, rec, backlog=backlog, allow_cast=allow_cast).run(follow=follow, timeout_s=timeout_s)
        if out_dir is not None:
            out = Path(out_dir)
            rec.export(out / "run.json", dashboard=out / "dashboard.html")
        return rec

    def detach(self):
        for mlp, handle in self._mlp_handles:
            handle.remove()
            if hasattr(mlp, "circuitreel_mlp_tap"):
                del mlp.circuitreel_mlp_tap
        self._mlp_handles, self.mlp_taps, self.mlp_calls = [], {}, {}
        for m in self.modules:
            if m.__dict__.get("apply_o") is self._wrappers[m.layer_idx]:
                m.apply_o = self._wrappers[m.layer_idx].circuitreel_inner

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()


def attach(model, mlp: bool = False) -> Adapter:
    """Wrap every layer's current ``apply_o``. Call after ``get_peft_model``. ``mlp=True`` also
    taps each layer's MLP output, so the Recorder intervenes on every layer's MLP as one
    component (``mlp_L<layer>``); with ``base_context`` that shows what a fine-tune changed
    in each MLP."""
    return Adapter(model, mlp=mlp)


def snapshot_writer(model, spool, total_steps: int, **kw):
    """Write this run's adapter weights for probing off the training process.

    The training script needs nothing else from circuitreel: no ``attach``, no Recorder::

        snap = snapshot_writer(model, "runs/x/spool", total_steps=steps)     # after get_peft_model
        for step in range(1, steps + 1):
            ...; optimizer.step()
            snap.after_step(step, loss)
        snap.close()

    The schedule matches ``Adapter.recorder``'s default (10 snapshots per run plus step 0 and
    the last step), so ``Adapter.probe_spool`` reproduces what in-loop probing would record.
    Pass ``every=`` or ``probes=`` to change it."""
    from ..snapshots import SnapshotWriter
    if "every" not in kw:
        kw.setdefault("probes", 10)
    return SnapshotWriter(model, spool, total_steps=total_steps, **kw)
