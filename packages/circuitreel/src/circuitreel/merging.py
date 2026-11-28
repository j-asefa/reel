"""How much of an adapter's update survives being merged into its base at the base's precision.

A merged weight is the base weight plus the update, rounded to the base's dtype. In bfloat16 a weight near 0.01 has
steps of about 1e-4, which is the size of one element of a typical LoRA update, so many elements round back to the
base value and the merged model is not the fine-tune. On Qwen2.5-7B with a rank-32 adapter, 23% to 47% of the elements
of the modules measured were unchanged by a bf16 merge (``scripts/em_heads_check/RESULTS.md``). The adapter left
attached does not have this problem: its update is added to the layer's output, not to the stored weights.
"""
from __future__ import annotations

import warnings
from typing import Optional

import torch

THRESHOLD = 0.05           # warn when more than this share of an update's non-zero elements would be lost


def survival(model, sample: int = 8, dtype: Optional[torch.dtype] = None) -> dict:
    """For up to ``sample`` LoRA layers of a PEFT model spread through it: the share of elements whose update is not
    zero that would still differ from the base weight after a merge at the base weight's dtype (or ``dtype``).

    ``{"dtype", "layers": {name: share}, "worst", "median"}``; ``layers`` is empty when the model has no LoRA layers
    (nothing to merge, or a kind of adapter this does not measure)."""
    found = [(n, m) for n, m in model.named_modules()
             if hasattr(m, "lora_A") and hasattr(m, "lora_B") and getattr(m, "lora_A", None) and hasattr(getattr(m, "base_layer", None), "weight")]
    if not found:
        return {"dtype": None, "layers": {}, "worst": None, "median": None}
    step = max(1, len(found) // sample)
    out, used = {}, None
    with torch.no_grad():
        for name, mod in found[::step][:sample]:
            w = mod.base_layer.weight
            target = dtype or w.dtype
            used = str(target).replace("torch.", "")
            delta = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            for key in mod.lora_A:
                a, b = mod.lora_A[key].weight.float(), mod.lora_B[key].weight.float()
                if a.dim() != 2 or b.dim() != 2 or (b.shape[0], a.shape[1]) != tuple(w.shape):
                    continue                                # a convolution or an embedding: not measured
                delta += float(mod.scaling[key]) * (b @ a)
            moved = delta != 0
            if not bool(moved.any()):
                continue
            merged = (w.float() + delta).to(target)
            out[name] = float(((merged != w.to(target)) & moved).sum() / moved.sum())
    values = sorted(out.values())
    return {"dtype": used, "layers": out, "worst": values[0] if values else None,
            "median": values[len(values) // 2] if values else None}


def warn_if_lossy(model, what: str = "merging this adapter") -> dict:
    """Measure, and warn when a merge at the base's precision would lose more than a twentieth of the update."""
    report = survival(model)
    if report["worst"] is not None and report["worst"] < 1 - THRESHOLD:
        warnings.warn(f"circuitreel: {what} into {report['dtype']} weights rounds part of its update away: in the layers measured "
                      f"{100 * (1 - report['median']):.0f}% of the changed elements (up to {100 * (1 - report['worst']):.0f}%) come out equal to the "
                      "base weight. The merged model is not the fine-tune. Load the base in float32 before merging, or keep the adapter attached",
                      stacklevel=2)
    return report
