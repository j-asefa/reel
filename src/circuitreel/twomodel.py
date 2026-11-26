"""Run one model with another model's weights for a moment, without copying them.

    from circuitreel.twomodel import as_model
    rec = Recorder(fine_tuned, prompts, targets, every=..., base_model=original)     # the same thing, built in
    with as_model(fine_tuned, original)():                                           # or by hand
        fine_tuned(ids)                                                              # computes as ``original``

This is what lets the recorder's ``base`` interventions (a head's output replaced by the other model's output for
that head on the same prompt) work for any two models of the same shape: a full fine-tune and its base, two
fine-tunes, two downloaded checkpoints. With a PEFT adapter, ``base_context=model.disable_adapter`` does the same.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


class TwoModelError(RuntimeError):
    pass


def _named(model) -> dict:
    out = dict(model.named_parameters())
    out.update({f"buffer:{n}": b for n, b in model.named_buffers() if b is not None})
    return out


def as_model(model, other):
    """A callable returning a context manager inside which ``model`` computes with ``other``'s parameters and
    buffers. The two models exchange their tensors' storage for the duration (no copy is made) and get their own
    back exactly, also after an exception. ``other`` holds ``model``'s weights meanwhile: do not run it inside.

    Raises ``TwoModelError`` unless the two models have the same parameter and buffer names, shapes, dtypes and
    devices. Gradient flags, optimiser state and train/eval mode are not touched."""
    if other is model:
        raise TwoModelError("the second model is the same object as the first: there is nothing to compare")
    a, b = _named(model), _named(other)
    if set(a) != set(b):
        missing, extra = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise TwoModelError(f"the two models do not have the same parameters: {len(missing)} only in the first "
                            f"(e.g. {missing[:2]}), {len(extra)} only in the second (e.g. {extra[:2]}). Merge an adapter "
                            "into its base first (model.merge_and_unload()), or build both the same way.")
    for n in a:
        if a[n].shape != b[n].shape or a[n].dtype != b[n].dtype or a[n].device != b[n].device:
            raise TwoModelError(f"{n}: {tuple(a[n].shape)} {a[n].dtype} on {a[n].device} in the first model, "
                                f"{tuple(b[n].shape)} {b[n].dtype} on {b[n].device} in the second")
    pairs = [(a[n], b[n]) for n in a if a[n] is not b[n]]

    def exchange():
        with torch.no_grad():
            for p, q in pairs:
                p.data, q.data = q.data, p.data

    @contextmanager
    def context():
        exchange()
        try:
            yield
        finally:
            exchange()
    return context
