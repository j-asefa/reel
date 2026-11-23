"""Direct logit attribution: what each head writes straight into the answer.

An ablation measures a head's *total* effect: everything downstream reacts to the
missing output. The *direct* effect follows one path only: the head's output through
the output projection, the final normalisation and the unembedding, with every later
layer left out. Comparing the two shows heads that matter mostly through later layers
(total much larger than direct) and heads whose loss later layers make up for (total
much smaller than direct).

``DirectReadout`` names the three model pieces on that path::

    direct = DirectReadout(out_proj={0: blk0.attn.o, 1: blk1.attn.o},   # per tapped layer
                           norm=model.ln_f, unembed=model.lm_head.weight)
    rec = Recorder(model, prompts, targets, every=10, direct=direct)

For every recorded head and probe prompt the recorder then stores, at each sampled step,
the head's direct contribution to the logit margin at the final position:

    contribution = frozen_norm(W_O · head_output) · (W_U[target] − W_U[runner_up])

* ``runner_up`` is the best other token of the *unablated* model at that step.
* ``frozen_norm`` is the final normalisation with its scale (and centring) fixed at the
  unablated run's values, which makes it linear. This is the usual convention; it means
  the contributions of all components add up to the margin.
* ``zero``: the contribution as written. ``mean``: the same after subtracting the head's
  mean output over the reference prompts, the counterpart of mean ablation.
* The output projection's bias belongs to no head and is left out.

Two checks run on every probe and raise instead of recording a wrong number:

1. ``norm`` output · unembedding must reproduce the model's own margin. A model with
   anything else between the final norm and the logits (soft-capping, a scaled or untied
   head) fails here.
2. The frozen normalisation applied to the real residual must reproduce the real
   normalised output. LayerNorm, RMSNorm and ``nn.Identity`` are recognised.

No gradients are used, and nothing is ablated: the numbers come from the same unablated
forward pass that records the baseline.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn


def find_readout(model, norm=None, unembed=None):
    """The final norm and unembedding of a Hugging Face-style causal LM, for adapters. The norm
    is found by name (``ln_f``, ``norm``, ``final_layer_norm`` outside the numbered layer
    stack), the unembedding through ``get_output_embeddings()`` or ``lm_head``. Raises
    ValueError when either cannot be identified; a wrong guess fails the readout check at the
    first probe instead of recording wrong numbers."""
    if norm is None:
        found = [mod for name, mod in model.named_modules()
                 if name.split(".")[-1] in ("ln_f", "norm", "final_layer_norm")
                 and not any(part.isdigit() for part in name.split("."))]
        if len(found) != 1:
            raise ValueError(f"found {len(found)} candidate final norms; pass norm= explicitly")
        norm = found[0]
    if unembed is None:
        get = getattr(model, "get_output_embeddings", None)
        unembed = get() if callable(get) else None
        if unembed is None:
            unembed = getattr(model, "lm_head", None)
        if unembed is None:
            raise ValueError("the model has no output embeddings; pass unembed= explicitly")
    return norm, unembed


class DirectReadoutError(RuntimeError):
    """The named readout path does not reproduce the model; nothing was recorded."""


def _unit_roundoff(dtype) -> float:
    return torch.finfo(dtype).eps / 2


class DirectReadout:
    """
    out_proj : ``{layer: f}`` where ``f`` maps merged head outputs ``(..., H * Dh)`` to the
        residual stream ``(..., d_model)``: the module that follows the tap (``c_proj``,
        ``o_proj``...). One per tapped layer.
    norm : the final normalisation module (its input is the last residual stream), or
        ``nn.Identity()`` for a model without one.
    unembed : the unembedding weight ``(vocab, d_model)``, or a module with ``.weight`` of
        that shape (``lm_head``, a tied ``nn.Embedding``). A bias, if any, is read from
        ``.bias``; it cancels in no head's contribution and only enters the check.
    check_tol : relative tolerance of both checks in float32. Lower-precision models get
        ``max(check_tol, 64 * unit roundoff)``.
    resid_from : for models that apply the final norm without calling the module (Unsloth's
        fast path runs its own kernel on ``model.norm``'s weights): a module whose output is
        the final residual stream, normally the last decoder layer. The residual is read
        there and the norm output is computed by calling ``norm`` on it; the first check then
        confirms that this reproduces the model's own logits.
    """

    def __init__(self, out_proj: dict, norm: nn.Module, unembed, check_tol: float = 1e-3,
                 resid_from: Optional[nn.Module] = None):
        self.resid_from = resid_from
        self.out_proj = {int(l): f for l, f in out_proj.items()}
        if not self.out_proj or not all(callable(f) for f in self.out_proj.values()):
            raise ValueError("out_proj must map each tapped layer to a callable")
        if not isinstance(norm, nn.Module):
            raise ValueError("norm must be the model's final normalisation module (nn.Identity() if none)")
        self.norm = norm
        self._unembed = unembed
        if not torch.is_tensor(self.weight) or self.weight.dim() != 2:
            raise ValueError("unembed must be a (vocab, d_model) weight or a module holding one")
        self.check_tol = float(check_tol)
        self._seen: Optional[dict] = None
        self.norm_kind: Optional[str] = None       # what the check recognised, for the record
        self.worst = {"margin": 0.0, "norm": 0.0}  # largest relative error either check has seen

    # the weight is read at use: training updates it between probes
    @property
    def weight(self):
        u = self._unembed
        return u if torch.is_tensor(u) else getattr(u, "weight", None)

    @property
    def bias(self):
        u = self._unembed
        return None if torch.is_tensor(u) else getattr(u, "bias", None)

    # ------------------------------------------------------------ capture
    def watch(self):
        """Forward hook on the final norm: keeps its input and output at the final
        position for the next forward pass. Returns the handle (remove it afterwards)."""
        self._seen = None
        if self.resid_from is not None:
            def at_resid(mod, args, out):
                x = out[0] if isinstance(out, (tuple, list)) else out
                x = x[:, -1].detach()
                with torch.no_grad():
                    y = self.norm(x)
                self._seen = {"x": x, "y": y.detach(), "dtype": x.dtype}

            return self.resid_from.register_forward_hook(at_resid)

        def hook(mod, args, out):
            x = args[0]
            self._seen = {"x": x[:, -1].detach(), "y": out[:, -1].detach(), "dtype": x.dtype}

        return self.norm.register_forward_hook(hook)

    def take(self) -> dict:
        seen, self._seen = self._seen, None
        if seen is None:
            raise DirectReadoutError(
                ("the resid_from module" if self.resid_from is not None else "the final norm")
                + " passed to DirectReadout was not called during the probe forward; pass the module the "
                  "model actually uses (models that apply the norm through their own kernel need resid_from=)")
        return seen

    # ------------------------------------------------------------ frozen normalisation
    def _frozen(self, x: torch.Tensor, y: torch.Tensor, tol: float) -> Callable:
        """The linear map c -> normalised contribution, with statistics fixed at ``x``.
        Chosen by which candidate reproduces the module's own output ``y``."""
        norm = self.norm
        w = getattr(norm, "weight", None)
        b = getattr(norm, "bias", None)
        w = w.detach().float() if torch.is_tensor(w) else None
        b = b.detach().float() if torch.is_tensor(b) else None
        scale = lambda t: t if w is None else t * w
        yb = y if b is None else y - b

        def fitted(u):
            # the module's own divisor, recovered from its input and output (least squares
            # over features, one per prompt), so no epsilon has to be guessed; the check
            # below then confirms that u / divisor really is the module's output
            u = scale(u)
            return (u * u).sum(-1, keepdim=True) / (u * yb).sum(-1, keepdim=True)

        mu = x.mean(-1, keepdim=True)
        sd, rms = fitted(x - mu), fitted(x)
        # s[:, None]: contributions are (B, H, d); statistics are per prompt
        candidates = {
            "identity": (x, lambda c: c),
            "layernorm": (scale((x - mu) / sd), lambda c: scale((c - c.mean(-1, keepdim=True)) / sd[:, None])),
            "rmsnorm": (scale(x / rms), lambda c: scale(c / rms[:, None])),
        }
        best, best_err = None, None
        for kind, (pred, fn) in candidates.items():
            if b is not None and kind != "identity":
                pred = pred + b
            err = float(((pred - y).abs().amax() / (1 + y.abs().amax())))
            if err != err:                              # nan: a degenerate fit is not a match
                err = float("inf")
            if best_err is None or err < best_err:
                best, best_err = (kind, fn), err
        if best_err > tol:
            raise DirectReadoutError(
                f"{type(norm).__name__} is not a LayerNorm, RMSNorm or Identity that circuitreel can "
                f"freeze (best candidate {best[0]!r} is off by {best_err:.2e}, tolerance {tol:.2e}); "
                "direct attribution was not recorded")
        self.norm_kind = best[0]
        self.worst["norm"] = max(self.worst["norm"], best_err)
        return best[1]

    # ------------------------------------------------------------ contributions
    @torch.no_grad()
    def contributions(self, seen: dict, head_out: dict, means: Optional[dict], tgt: torch.Tensor,
                      runner: torch.Tensor, margin: torch.Tensor) -> dict:
        """``head_out[l]``: (B, H, Dh) head outputs at the final position; ``means[l]``:
        (H, Dh) or None; ``tgt``/``runner``: (B,) token ids; ``margin``: (B,) the model's own
        target-minus-runner logit. Returns ``{layer: {"zero": (B, H), "mean": (B, H)}}``."""
        x, y = seen["x"].float(), seen["y"].float()
        for what, t in (("input", x), ("output", y), ("target-minus-runner margin", margin)):
            if not bool(torch.isfinite(t).all()):                 # NaN compares False below: it would pass every check
                bad = int((~torch.isfinite(t)).sum())
                raise DirectReadoutError(
                    f"the final normalisation's {what} at the last position has {bad} non-finite value(s) of "
                    f"{t.numel()} (NaN or inf), so the readout cannot be checked against the model; the "
                    f"normalisation module is probably not the cause (a kernel that leaves part of its output "
                    f"unwritten gives NaN under torch.use_deterministic_algorithms); direct attribution was not recorded")
        tol = max(self.check_tol, 64 * _unit_roundoff(seen["dtype"]))
        W = self.weight.detach()
        d = (W[tgt] - W[runner]).float()                               # (B, d_model)
        predicted = (y * d).sum(-1)
        if self.bias is not None:
            predicted = predicted + (self.bias.detach()[tgt] - self.bias.detach()[runner]).float()
        margin = margin.to(predicted.device).float()
        err = (predicted - margin).abs() / (1 + margin.abs())
        self.worst["margin"] = max(self.worst["margin"], float(err.max()))
        if bool((err > tol).any()):
            i = int(err.argmax())
            raise DirectReadoutError(
                f"final norm output · unembedding gives a margin of {float(predicted[i]):.5g} where the "
                f"model's own logits give {float(margin[i]):.5g} (tolerance {tol:.2e}): something else "
                "sits between this norm and the logits, or the wrong norm / unembedding was passed; "
                "direct attribution was not recorded")
        frozen = self._frozen(x, y, tol)
        out = {}
        for l, z in head_out.items():
            if l not in self.out_proj:
                raise DirectReadoutError(f"DirectReadout has no out_proj for tapped layer {l}")
            B, H, Dh = z.shape
            proj = self.out_proj[l]

            def write(t):                     # t: (N, H, Dh) -> (N, H, d_model), one head per row
                N = t.shape[0]
                inp = torch.zeros(N, H, H, Dh, dtype=seen["dtype"], device=t.device)
                idx = torch.arange(H, device=t.device)
                inp[:, idx, idx] = t.to(seen["dtype"])
                o = proj(inp.reshape(N, H, H * Dh)).float()
                zero = proj(torch.zeros(1, 1, H * Dh, dtype=seen["dtype"], device=t.device)).float()
                return o - zero               # drop the projection's bias

            c = write(z)
            if c.shape[-1] != d.shape[-1]:
                raise DirectReadoutError(f"layer {l}: out_proj returns {c.shape[-1]} features, the "
                                         f"unembedding has {d.shape[-1]}")
            zero = (frozen(c) * d[:, None]).sum(-1)                    # (B, H)
            res = {"zero": zero.cpu()}
            if means is not None:
                cm = write(means[l][None].to(z.device))                # (1, H, d_model)
                res["mean"] = (zero - (frozen(cm.expand(B, -1, -1)) * d[:, None]).sum(-1)).cpu()
            out[l] = res
        return out

    def describe(self) -> dict:
        return {
            "definition": "frozen_norm(W_O · head output at the final position) · (W_U[target] − W_U[runner_up]): "
                          "the head's contribution to the logit margin along the direct path only "
                          "(output projection, final norm, unembedding; no later layer)",
            "runner_up": "the best other token of the unablated model at that step and prompt",
            "norm": f"{self.norm_kind or 'unknown'}, statistics fixed at the unablated run",
            "kinds": {"zero": "the contribution as written (counterpart of zero ablation)",
                      "mean": "the contribution minus that of the head's mean output over the reference "
                              "prompts (counterpart of mean ablation)"},
            "sign": "positive = the head pushes towards the target; compare with −(effect − baseline) "
                    "of the matching ablation",
            "checks": "norm output · unembedding reproduces the model's margin; the frozen norm "
                      "reproduces the real norm output",
        }
