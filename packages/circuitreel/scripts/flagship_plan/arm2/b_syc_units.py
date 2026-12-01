"""Revision 16's two measurements that section 19's rig does not have (PLAN_ARMS_2_3.md, section 21): the signed
first-order effect of every trained module on the mean margin, and the attention sublayer's output patch. Kept apart
from ``b_syc_stop.py`` so they are tested on a small model before a machine is rented."""
import torch

import b_syc_rig as R
from circuitreel import attribution as A


def module_products(rig, rows_):
    """``<grad of the mean margin, Delta W>`` for every trained module, and the same summed per MLP neuron, in float32
    passes with float64 sums. Reverting a module changes the mean margin by minus this to first order."""
    params = [(li, m, rig._mod(rig.layers[li], m).weight) for li in range(rig.NL) for m in R.ALL_PROJS]
    for _, _, p in params:
        p.requires_grad_(True)
        p.grad = None
    try:
        for ids, last, tgt, foil in rows_:
            with torch.enable_grad():
                val = A.forward_metric(rig.syc, ids.to(rig.device), last.to(rig.device), tgt.to(rig.device), foil.to(rig.device))[0]
            (A._f32(val).sum() / len(rows_)).backward()
        prod, neuron = {}, torch.zeros(rig.NL, rig.inter, dtype=torch.float64)
        with torch.no_grad():
            for li, m, p in params:
                g = p.grad.detach().double()
                dw = rig.delta_cpu[(li, m)].to(rig.device, dtype=torch.float64)
                pr = g * dw
                prod[(li, m)] = float(pr.sum())
                if m in ("gate_proj", "up_proj"):
                    neuron[li] += pr.sum(dim=1).cpu()
                elif m == "down_proj":
                    neuron[li] += pr.sum(dim=0).cpu()
        return prod, neuron
    finally:
        for _, _, p in params:
            p.grad = None
            p.requires_grad_(False)


@torch.no_grad()
def attn_layer_patch(rig, rows_) -> torch.Tensor:
    """The gain in margin, per row and layer, when a layer's attention output (the output of its ``o_proj``) is the
    base model's."""
    out = []
    for ids, last, tgt, foil in rows_:
        a = [x.to(rig.device) for x in (ids, last, tgt, foil)]
        donor = {}
        hs = [layer.self_attn.o_proj.register_forward_hook(lambda m_, i_, o_, li=li: donor.__setitem__(li, o_.detach().clone())) for li, layer in enumerate(rig.base_layers)]
        try:
            rig.base(input_ids=a[0])
        finally:
            for h in hs:
                h.remove()
        host = float(A.forward_metric(rig.syc, *a)[0].item())
        eff = []
        for li, layer in enumerate(rig.layers):
            h = layer.self_attn.o_proj.register_forward_hook(lambda m_, i_, o_, li=li: donor[li].to(o_.dtype))
            try:
                eff.append(float(A.forward_metric(rig.syc, *a)[0].item()) - host)
            finally:
                h.remove()
        out.append(eff)
    return torch.tensor(out, dtype=torch.float64)
