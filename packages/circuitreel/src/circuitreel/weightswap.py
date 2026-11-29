"""Where did a fine-tune put a behaviour? Swap heads' weights between two models, not their outputs.

The recorder's ``base`` swap replaces a head's output by the same head's output in the other model's forward
pass. That output was computed from the other model's earlier layers, so it carries whatever those layers did. Between
two fine-tunes of one base, almost any late head then seems to carry the behaviour (see
scripts/claim_check/RESULTS.md: one head's output flipped 27 of 40 prompts; copying its weights flipped none).

The method is not ours. It is **weight patching**, defined and named by Sun et al. ("Weight Patching: Toward
Source-Level Mechanistic Localization in LLMs", arXiv 2604.13694, 2026), who also state the distinction: activation
patching surfaces the parts a difference is routed through, weight patching the parts whose parameters carry it.
Gupta, Zhang and Jin (arXiv 2610.22937, 2026) copy head weights between a base and a post-trained model the same way.
What this module adds is the command, the controls, the intervals and the record of where the weights differ.

This module asks the other question. It runs the **host** model with chosen heads' *weights* taken from the
**donor**, on the host's own activations, and measures the answer margin. A head's weights are its rows of the query
projection and its columns of the output projection, plus its rows of the key and value projections when the head
has its own. Where a layer's heads share keys and values (grouped-query attention), those move only when every
head of the sharing group is in the set, and the record says when a set left them behind.

``changed`` says where the two models' weights differ at all: per head, in shared keys and values, and outside
attention. If most of the difference is outside the heads, no set of heads can carry the behaviour and the record
says so before anything is measured.

MLP neurons can be moved the same way (``transplant_neurons``, ``neuron_groups=``): a neuron's weights are its rows
of the MLP's input projections and its column of the output projection. A fine-tune that rescales MLP activations,
as (IA)3 on the feedforward layers does, changes exactly one column per neuron once merged, so "this neuron's
weights" is exact there. Neurons are too many to rank one at a time: name groups, or take the neurons whose
weights changed most (``most_changed_neurons``).

Works on decoder models whose attention layers have ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj`` and, for
neurons, whose MLPs have ``up_proj`` and ``down_proj`` (Llama, Qwen, Gemma, Mistral-style). The weights are changed in place for the length of each measurement and restored exactly.
"""
from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

FORMAT = "circuitreel.weightswap/1"
FILE = "swap.json"
PASS_TOKENS = 12000                     # about how many tokens one recorder pass of the output patch may hold
NEURON_CONTROLS = 3                     # random groups drawn for each group of neurons unless told otherwise
Head = Tuple[int, int]
Neuron = Tuple[int, int]


class SwapError(RuntimeError):
    pass


def attention_layers(model) -> list:
    """The model's attention modules, in order: those with separate q, k, v and o projections, or GPT-2's, which keep
    queries, keys and values in one ``c_attn`` and the output in ``c_proj``."""
    found = [m for m in model.modules() if all(hasattr(m, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")) or _gpt2(m)]
    if not found:
        raise SwapError("no attention layers with q_proj, k_proj, v_proj and o_proj (or GPT-2's c_attn and c_proj) were found in this model")
    return found


def _gpt2(att) -> bool:
    return hasattr(att, "c_attn") and hasattr(att, "c_proj")


def _attention_parameters(att) -> list:
    """The parameters of an attention module that belong to its heads (GPT-2's output bias is shared, so it is not one)."""
    if _gpt2(att):
        return [att.c_attn.weight, att.c_attn.bias, att.c_proj.weight]
    return [p for n in ("q_proj", "k_proj", "v_proj", "o_proj") for p in getattr(att, n).parameters()]


def layout(model) -> dict:
    """Layers, heads per layer, key/value heads per layer and the head dimension."""
    att = attention_layers(model)[0]
    cfg = model.config
    heads = int(cfg.num_attention_heads)
    if _gpt2(att):
        return {"layers": len(attention_layers(model)), "heads": heads, "kv_heads": heads, "head_dim": att.c_attn.weight.shape[0] // heads}
    hd = att.q_proj.weight.shape[0] // heads
    kv = att.k_proj.weight.shape[0] // hd
    return {"layers": len(attention_layers(model)), "heads": heads, "kv_heads": kv, "head_dim": hd}


def head_name(h: Head) -> str:
    return f"L{h[0]}H{h[1]}"


def parse_heads(text: str) -> List[Head]:
    """``"L10H0,L9H2"`` or ``"L10H0+L9H2"`` to ``[(10, 0), (9, 2)]``."""
    import re
    out = []
    for part in re.split(r"[,+\s]+", text.strip()):
        m = re.fullmatch(r"[Ll](\d+)[Hh](\d+)", part)
        if not m:
            raise SwapError(f"not a head: {part!r} (write L10H0)")
        out.append((int(m.group(1)), int(m.group(2))))
    return out


def _slices(att, lay: dict, head: int, with_kv: bool):
    """``[(parameter, index)]`` holding one head's weights in an attention module."""
    hd = lay["head_dim"]
    rows = slice(head * hd, (head + 1) * hd)
    if _gpt2(att):                                   # Conv1D weights are [in, out]: q, k and v are three blocks of columns
        d = lay["heads"] * hd
        cols = [slice(part * d + head * hd, part * d + (head + 1) * hd) for part in range(3)]
        return [(att.c_attn.weight, (slice(None), c)) for c in cols] + [(att.c_attn.bias, (c,)) for c in cols] + \
               [(att.c_proj.weight, (rows,))]
    out = [(att.q_proj.weight, (rows,)), (att.o_proj.weight, (slice(None), rows))]
    if getattr(att.q_proj, "bias", None) is not None:
        out.append((att.q_proj.bias, (rows,)))
    if with_kv:
        g = head * lay["kv_heads"] // lay["heads"]
        krows = slice(g * hd, (g + 1) * hd)
        for proj in (att.k_proj, att.v_proj):
            out.append((proj.weight, (krows,)))
            if getattr(proj, "bias", None) is not None:
                out.append((proj.bias, (krows,)))
    return out


def _kv_group(lay: dict, head: int) -> List[int]:
    """The heads of a layer that share this head's keys and values."""
    per = lay["heads"] // lay["kv_heads"]
    g = head // per
    return list(range(g * per, (g + 1) * per))


@contextmanager
def transplant(host, donor, heads: Sequence[Head]):
    """Run the block with ``heads``' weights in ``host`` replaced by ``donor``'s; then put the host's back exactly.
    Yields the heads whose shared keys and values differ between the models and stayed behind, because part of their
    sharing group was not in the set."""
    lay = layout(host)
    a_layers, b_layers = attention_layers(host), attention_layers(donor)
    chosen = set(map(tuple, heads))
    saved, left = [], []
    with torch.no_grad():
        for layer, head in sorted(chosen):
            whole = all((layer, h) in chosen for h in _kv_group(lay, head))
            if not whole and lay["kv_heads"] < lay["heads"]:
                own = len(_slices(a_layers[layer], lay, head, False))      # the entries after these are the shared ones
                kv = zip(_slices(a_layers[layer], lay, head, True)[own:], _slices(b_layers[layer], lay, head, True)[own:])
                if any(not torch.equal(pa[idx], pb[idx].to(pa.dtype)) for (pa, idx), (pb, _) in kv):
                    left.append((layer, head))             # only worth saying when the shared keys and values differ
            with_kv = whole or lay["kv_heads"] == lay["heads"]
            for (pa, idx), (pb, _) in zip(_slices(a_layers[layer], lay, head, with_kv), _slices(b_layers[layer], lay, head, with_kv)):
                saved.append((pa, idx, pa[idx].clone()))
                pa[idx] = pb[idx].to(pa.dtype)
    try:
        yield left
    finally:
        with torch.no_grad():
            for pa, idx, old in reversed(saved):
                pa[idx] = old


PARTS = ("attention", "mlp", "norms", "embeddings", "other")


def parameter_parts(model) -> Dict[str, str]:
    """``{parameter name: part}``: every parameter in exactly one of ``PARTS``. ``attention`` and ``mlp`` are the
    modules ``attention_layers`` and ``mlp_layers`` find; ``norms`` every normalisation layer outside them;
    ``embeddings`` every embedding table (and an output head tied to one); ``other`` whatever is left, such as an
    untied output head."""
    owner: Dict[int, str] = {}
    try:
        for m in attention_layers(model):
            for q in m.parameters():
                owner.setdefault(id(q), "attention")
    except SwapError:
        pass
    for m in mlp_layers(model):
        for q in m.parameters():
            owner.setdefault(id(q), "mlp")
    for m in model.modules():
        kind = "embeddings" if isinstance(m, torch.nn.Embedding) else ("norms" if "norm" in type(m).__name__.lower() else None)
        if kind:
            for q in m.parameters(recurse=False):
                owner.setdefault(id(q), kind)
    return {n: owner.get(id(q), "other") for n, q in model.named_parameters()}


@contextmanager
def exchanged(host, donor, names: Sequence[str]):
    """Run the block with the named parameters of ``host`` holding ``donor``'s values. The two models exchange those
    tensors' storage and get their own back exactly, so a whole part of a large model moves without a copy. The
    donor holds the host's values meanwhile: do not run it inside."""
    a, b = dict(host.named_parameters()), dict(donor.named_parameters())
    pairs = []
    for n in names:
        if n not in b or a[n].shape != b[n].shape or a[n].dtype != b[n].dtype or a[n].device != b[n].device:
            raise SwapError(f"{n}: the two models do not hold this parameter in the same shape, dtype and device")
        pairs.append((a[n], b[n]))

    def swap_():
        with torch.no_grad():
            for x, y in pairs:
                x.data, y.data = y.data, x.data
    swap_()
    try:
        yield
    finally:
        swap_()


def _split(att, lay: dict, head: int, which: str):
    """``([(parameter, index)], shared_left)``: one head's query and key weights (``"qk"``) or its value and output
    weights (``"ov"``). When a layer's heads share keys and values those are not one head's to move, and are left."""
    hd = lay["head_dim"]
    rows = slice(head * hd, (head + 1) * hd)
    if _gpt2(att):                                   # _slices: q, k, v weight columns, then their biases, then the output rows
        s = _slices(att, lay, head, True)
        return [s[i] for i in ((0, 1, 3, 4) if which == "qk" else (2, 5, 6))], False
    shared = lay["kv_heads"] < lay["heads"]
    mine, kv = (att.q_proj, att.k_proj) if which == "qk" else (att.o_proj, att.v_proj)
    out = [(mine.weight, (rows,) if which == "qk" else (slice(None), rows))]
    if which == "qk" and getattr(mine, "bias", None) is not None:
        out.append((mine.bias, (rows,)))
    if not shared:
        out.append((kv.weight, (rows,)))
        if getattr(kv, "bias", None) is not None:
            out.append((kv.bias, (rows,)))
    return out, shared


@contextmanager
def transplant_split(host, donor, heads: Sequence[Head], which: str):
    """Run the block with ``heads``' query and key weights (``which="qk"``) or value and output weights (``"ov"``)
    in ``host`` replaced by ``donor``'s; then put the host's back exactly. Yields whether shared keys and values
    were left behind."""
    lay = layout(host)
    a_layers, b_layers = attention_layers(host), attention_layers(donor)
    saved, left = [], False
    with torch.no_grad():
        for layer, head in sorted(set(map(tuple, heads))):
            sa, shared = _split(a_layers[layer], lay, head, which)
            sb, _ = _split(b_layers[layer], lay, head, which)
            left = left or shared
            for (pa, idx), (pb, _) in zip(sa, sb):
                saved.append((pa, idx, pa[idx].clone()))
                pa[idx] = pb[idx].to(pa.dtype)
    try:
        yield left
    finally:
        with torch.no_grad():
            for pa, idx, old in reversed(saved):
                pa[idx] = old


@torch.no_grad()
def two_pass_k2(host, donor, heads: Sequence[Head], ids, last, targets, kv_groups: bool = True, foils=None, exact: bool = True) -> dict:
    """A paste of ``heads``' outputs from ``donor`` into ``host``, and the same paste when the outputs are computed
    with the **host's** query weights for those heads (``kv_groups=False``, "k") or the host's queries and its keys
    and values for their sharing groups (``kv_groups=True``, "k2"), reading a stream that is exactly the donor's.

    For two full models, where ``circuitreel.adaptermask`` (an attached adapter) does not apply. If the second paste
    works as well as the first, what the heads carried was the stream they read, not their own query, key and value
    weights. Three passes: (1) the donor, keeping every layer's ``o_proj`` input; (2) the donor with the host's
    rows (and their biases) for the chosen heads, recording those layers' ``o_proj`` inputs and then putting pass 1's
    back, so that everything downstream is pass 1 again: the final hidden state must equal pass 1's (``exact``:
    bit for bit, else to 1e-6 of its largest value); (3) the host with the chosen heads' outputs replaced.

    ``ids``, ``last``, ``targets``, ``foils``: as ``circuitreel.attribution.forward_metric`` takes them (``targets`` of
    two dimensions scores many positions). Returns the metric per prompt for ``host``, ``donor``, ``paste`` and
    ``hybrid``, the last-token logits of the two pastes when one position is scored, and ``stream_gap``."""
    from .attribution import _mask, forward_metric
    lay = layout(host)
    HL, DL = attention_layers(host), attention_layers(donor)
    if any(_gpt2(a) for a in HL):
        raise SwapError("two_pass_k2 needs separate q_proj, k_proj, v_proj and o_proj")
    dev = next(host.parameters()).device
    ids, last, targets = ids.to(dev), last.to(dev), targets.to(dev)
    foils = None if foils is None else foils.to(dev)
    heads = sorted({(int(l), int(h)) for l, h in heads})
    by_layer: Dict[int, List[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    hd, nh = lay["head_dim"], lay["heads"]
    was = (host.training, donor.training)
    host.eval(), donor.eval()

    def stream(model, hooks):
        try:
            return model.get_decoder()(input_ids=ids, attention_mask=_mask(ids, last), use_cache=False)[0]
        finally:
            for k in hooks:
                k.remove()

    a1 = {}
    h1 = stream(donor, [DL[l].o_proj.register_forward_pre_hook(lambda mod, args, l=l: a1.__setitem__(l, args[0].detach())) for l in range(len(DL))])
    saved = []
    for l, h in heads:
        rows = slice(h * hd, (h + 1) * hd)
        todo = [(DL[l].q_proj, HL[l].q_proj, rows)]
        if kv_groups:
            g = h * lay["kv_heads"] // nh
            krows = slice(g * hd, (g + 1) * hd)
            todo += [(DL[l].k_proj, HL[l].k_proj, krows), (DL[l].v_proj, HL[l].v_proj, krows)]
        for pd, ph, r in todo:
            for name in ("weight", "bias"):
                td, th = getattr(pd, name, None), getattr(ph, name, None)
                if td is not None:
                    saved.append((td, r, td[r].clone()))
                    td[r] = th[r].to(td.dtype)
    hyb = {}

    def record(mod, args, l):
        hyb[l] = args[0].detach().clone()
        return (a1[l],)
    try:
        h2 = stream(donor, [DL[l].o_proj.register_forward_pre_hook(lambda mod, args, l=l: record(mod, args, l)) for l in by_layer])
    finally:
        for t, r, old in reversed(saved):
            t[r] = old
    gap = float((h2.double() - h1.double()).abs().max())
    if gap > (0.0 if exact else 1e-6 * float(h1.double().abs().max())):
        raise SwapError(f"the donor's stream moved by {gap:.3g} in the second pass: the hybrid outputs were not computed on the donor's own stream")

    def pasted(src):
        def edit(mod, args, l):
            x = args[0].clone()
            b, t, _ = x.shape
            x.view(b, t, nh, hd)[:, :, by_layer[l]] = src[l].view(b, t, nh, hd)[:, :, by_layer[l]].to(x.dtype)
            return (x,)
        hooks = [HL[l].o_proj.register_forward_pre_hook(lambda mod, args, l=l: edit(mod, args, l)) for l in by_layer]
        try:
            return forward_metric(host, ids, last, targets, foils)
        finally:
            for k in hooks:
                k.remove()
    out = {"host": forward_metric(host, ids, last, targets, foils)[0].cpu(), "donor": forward_metric(donor, ids, last, targets, foils)[0].cpu(), "stream_gap": gap}
    for name, src in (("paste", a1), ("hybrid", hyb)):
        m, lg = pasted(src)
        out[name] = m.cpu()
        if lg is not None:
            out[name + "_logits"] = lg.cpu()
    host.train(was[0]), donor.train(was[1])
    return out


def mlp_layers(model) -> list:
    """The model's MLP modules, in order: those with an ``up_proj`` and a ``down_proj``, or GPT-2's ``c_fc`` and
    ``c_proj``. Empty when it has none."""
    return [m for m in model.modules() if (hasattr(m, "up_proj") and hasattr(m, "down_proj")) or (hasattr(m, "c_fc") and hasattr(m, "c_proj"))]


def _neuron_parts(mlp):
    """``[(parameter, axis)]``: where a neuron's weights sit in an MLP module (rows of the input projections and
    their biases, columns of the output projection)."""
    if hasattr(mlp, "c_fc"):                         # GPT-2: Conv1D weights are [in, out]
        return [(mlp.c_fc.weight, 1), (mlp.c_fc.bias, 0), (mlp.c_proj.weight, 0)]
    out = []
    for name in ("up_proj", "gate_proj"):
        proj = getattr(mlp, name, None)
        if proj is not None:
            out.append((proj.weight, 0))
            if getattr(proj, "bias", None) is not None:
                out.append((proj.bias, 0))
    out.append((mlp.down_proj.weight, 1))
    return out


def neuron_changes(host, donor) -> torch.Tensor:
    """``[layers, neurons]``: the squared difference between the two models in each neuron's own weights."""
    a_layers, b_layers = mlp_layers(host), mlp_layers(donor)
    if not a_layers:
        raise SwapError("no MLP layers with up_proj and down_proj (or GPT-2's c_fc and c_proj) were found in this model")
    rows = []
    with torch.no_grad():
        for a, b in zip(a_layers, b_layers):
            d = None
            for (pa, axis), (pb, _) in zip(_neuron_parts(a), _neuron_parts(b)):
                sq = (pa.double() - pb.double().to(pa.device)).pow(2)
                part = sq if sq.dim() == 1 else sq.sum(dim=1 - axis)
                d = part if d is None else d + part
            rows.append(d.cpu())
    return torch.stack(rows)


def most_changed_neurons(host, donor, share: float = 0.05) -> List[Neuron]:
    """The ``share`` of all MLP neurons whose own weights differ most between the models, largest first. Neurons
    whose weights are identical are never returned."""
    d = neuron_changes(host, donor)
    k = min(int(round(share * d.numel())), int((d > 0).sum()))
    top = d.flatten().topk(k).indices.tolist() if k else []
    return [(i // d.shape[1], i % d.shape[1]) for i in top]


@contextmanager
def transplant_neurons(host, donor, neurons: Sequence[Neuron]):
    """Run the block with ``neurons``' weights in ``host`` replaced by ``donor``'s; then put the host's back exactly."""
    a_layers, b_layers = mlp_layers(host), mlp_layers(donor)
    if not a_layers:
        raise SwapError("no MLP layers with up_proj and down_proj were found in this model")
    by_layer: Dict[int, List[int]] = {}
    for layer, j in neurons:
        by_layer.setdefault(int(layer), []).append(int(j))
    saved = []
    with torch.no_grad():
        for layer, js in by_layer.items():
            for (pa, axis), (pb, _) in zip(_neuron_parts(a_layers[layer]), _neuron_parts(b_layers[layer])):
                idx = torch.tensor(sorted(set(js)), device=pa.device)
                saved.append((pa, axis, idx, pa.index_select(axis, idx).clone()))
                pa.index_copy_(axis, idx, pb.index_select(axis, idx.to(pb.device)).to(pa.device, pa.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for pa, axis, idx, old in reversed(saved):
                pa.index_copy_(axis, idx, old)


def changed(host, donor) -> dict:
    """Where the two models' weights differ: squared difference per head, in shared keys and values, and elsewhere."""
    lay = layout(host)
    a_layers, b_layers = attention_layers(host), attention_layers(donor)
    shared_kv = lay["kv_heads"] < lay["heads"]
    per_head: Dict[str, float] = {}
    kv_shared: Dict[str, float] = {}
    inside = set()
    with torch.no_grad():
        for layer, (a, b) in enumerate(zip(a_layers, b_layers)):
            for head in range(lay["heads"]):
                d = 0.0
                for (pa, idx), (pb, _) in zip(_slices(a, lay, head, not shared_kv), _slices(b, lay, head, not shared_kv)):
                    d += float((pa[idx].double() - pb[idx].double()).pow(2).sum())
                if d:
                    per_head[head_name((layer, head))] = d
            if shared_kv:
                d = sum(float((getattr(a, n).weight.double() - getattr(b, n).weight.double()).pow(2).sum()) for n in ("k_proj", "v_proj"))
                if d:
                    kv_shared[f"L{layer}"] = d
            inside.update(id(p) for p in _attention_parameters(a))
        neurons = neuron_changes(host, donor) if mlp_layers(host) else None
        for m in mlp_layers(host):
            inside.update(id(pa) for pa, _ in _neuron_parts(m))
        elsewhere = {}
        other = dict(donor.named_parameters())
        for name, p in host.named_parameters():
            if id(p) in inside:
                continue
            q = other.get(name)
            d = float((p.double() - q.double()).pow(2).sum()) if q is not None and q.shape == p.shape else float("inf")
            if d:
                elsewhere[name] = d
    in_neurons = float(neurons.sum()) if neurons is not None else 0.0
    total = sum(per_head.values()) + sum(kv_shared.values()) + in_neurons + sum(v for v in elsewhere.values() if v != float("inf"))
    return {"layout": lay, "heads_changed": len(per_head), "heads": lay["layers"] * lay["heads"],
            "neurons_changed": int((neurons > 0).sum()) if neurons is not None else 0,
            "neurons": int(neurons.numel()) if neurons is not None else 0,
            "share_in_neurons": round(in_neurons / total, 6) if total else None,
            "share_in_heads": round(sum(per_head.values()) / total, 6) if total else None,
            "share_in_shared_keys_values": round(sum(kv_shared.values()) / total, 6) if total else None,
            "share_elsewhere": round(sum(v for v in elsewhere.values() if v != float("inf")) / total, 6) if total else None,
            "identical": total == 0 and not elsewhere,
            "per_head": dict(sorted(per_head.items(), key=lambda kv: -kv[1])),
            "shared_keys_values": kv_shared, "elsewhere": sorted(elsewhere, key=lambda n: -elsewhere[n])[:20]}


def margins(model, probes: List[dict], batch: int = 16) -> List[float]:
    """Per probe: the logit of the target minus the logit of the foil at the last position (the target's log
    probability when the probe has no foil). One-token targets and foils."""
    return scores(model, probes, batch)[0]


@torch.no_grad()
def scores(model, probes: List[dict], batch: int = 16):
    """``(margins, top)``: per probe the margin as ``margins`` gives it, and whether the target is the model's top
    token at the last position."""
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    out: List[float] = [0.0] * len(probes)
    top: List[bool] = [False] * len(probes)
    by_len: Dict[int, List[int]] = {}
    for i, p in enumerate(probes):
        by_len.setdefault(len(p["ids"]), []).append(i)
    try:
        for idxs in by_len.values():
            for c in range(0, len(idxs), batch):
                part = idxs[c:c + batch]
                ids = torch.tensor([probes[i]["ids"] for i in part], device=dev)
                logits = model(input_ids=ids).logits[:, -1].float()
                for j, i in enumerate(part):
                    t, f = probes[i]["target"], probes[i].get("foil")
                    out[i] = float(logits[j, t] - logits[j, f]) if f is not None else float(logits[j].log_softmax(-1)[t])
                    top[i] = int(logits[j].argmax()) == int(t)
    finally:
        model.train(was)
    return out, top


def _one_token(probes: List[dict]) -> List[dict]:
    out = []
    for p in probes:
        t, f = p["target"], p.get("foil")
        if isinstance(t, (list, tuple)) or isinstance(f, (list, tuple)):
            if (isinstance(t, (list, tuple)) and len(t) != 1) or (isinstance(f, (list, tuple)) and len(f) != 1):
                raise SwapError("the weight swap reads one token: give probes whose target and foil are one token each")
            t = t[0] if isinstance(t, (list, tuple)) else t
            f = f[0] if isinstance(f, (list, tuple)) else f
        out.append({"ids": list(p["ids"]), "target": int(t), "foil": None if f is None else int(f)})
    return out


def _interval(diffs: List[float], n_boot: int, seed: int) -> List[float]:
    """95% percentile interval of the mean of per-prompt differences, by resampling prompts."""
    x = torch.tensor(diffs, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(diffs), (n_boot, len(diffs)), generator=g)
    means = x[idx].mean(1).sort().values
    return [round(float(means[int(0.025 * n_boot)]), 4), round(float(means[min(n_boot - 1, int(0.975 * n_boot))]), 4)]


def weight_swap(host, donor, probes: List[dict], heads: Optional[Sequence[Head]] = None, groups: Optional[Dict[str, Sequence[Head]]] = None,
                controls: Optional[int] = None, seed: int = 0, n_boot: int = 2000, batch: int = 16, log=None,
                neuron_groups: Optional[Dict[str, Sequence[Neuron]]] = None, outputs: bool = False, patterns: bool = False,
                positions=None, avoid: Optional[Sequence[Head]] = None, parts: bool = False) -> dict:
    """Measure the host's margin with the donor's weights in single heads (``heads``: a list, or ``"all"``), in
    named groups, and in ``controls`` random groups per named group: the same size, the same layers, none of the
    group's own heads. Every effect is the change in the mean margin from the untouched host, with an interval over
    prompts, the number of prompts whose sign changed, and the share of the host-to-donor gap it covers.
    ``neuron_groups`` names groups of MLP neurons ``(layer, index)`` to move the same way; each gets ``controls``
    random groups with the same number of neurons in each layer. ``controls=None`` means none for groups of heads
    and ``NEURON_CONTROLS`` for groups of neurons: a random twentieth of a model's neurons can move a behaviour a
    long way, so a neuron group's number says little without one beside it.

    ``outputs=True`` adds, for every head and group of heads measured, the change when the same heads' *outputs*
    are taken from the donor on the same prompt (the recorder's ``base`` intervention with the donor as the second
    model). That says through which heads the difference arrives; the weight rows say where training put it. Needs
    a model ``circuitreel.integrations.hf_attention.attach`` can read, and probes that all have a foil or all have
    none. ``patterns=True`` adds the same for the heads' attention *patterns* (the donor's pattern with the host's
    own values). ``positions`` limits both to some token positions: ``"last"`` or a list, as for
    ``Recorder(patch_positions=)``; the weight rows are not affected.

    ``parts=True`` adds a row for each whole part of the model moved from the donor by itself (all attention, all
    MLPs, the normalisation layers, the embeddings, whatever is left), and for each named group its query and key
    weights alone and its value and output weights alone. Parts need not add up: a change can need two of them.

    A control group never contains a head of any named group, nor a head in ``avoid`` (the rest of a published
    circuit, say): a control that holds a few heads of the thing under test is not a control."""
    probes = _one_token(probes)
    lay = layout(host)
    t0 = time.time()
    where = changed(host, donor)
    base, base_top = scores(host, probes, batch)
    again = margins(host, probes, batch)
    full, full_top = scores(donor, probes, batch)
    mean = lambda v: sum(v) / len(v)                        # noqa: E731
    gap = mean(full) - mean(base)
    acc_gap = mean(full_top) - mean(base_top)
    acc_share = lambda top: round((mean(top) - mean(base_top)) / acc_gap, 4) if acc_gap else None      # noqa: E731
    noise = max(abs(a - b) for a, b in zip(base, again))
    all_heads = [(layer, h) for layer in range(lay["layers"]) for h in range(lay["heads"])]
    singles = all_heads if heads == "all" else [tuple(h) for h in (heads or [])]
    named = {k: [tuple(h) for h in v] for k, v in (groups or {}).items()}
    rng = random.Random(seed)
    taken = {h for members in named.values() for h in members} | {tuple(h) for h in (avoid or [])}
    for name, members in list(named.items()):
        for c in range(controls or 0):
            pick = []
            for layer, _ in members:
                pool = [h for h in all_heads if h[0] == layer and h not in taken and h not in pick] or \
                       [h for h in all_heads if h not in taken and h not in pick]
                if not pool:
                    raise SwapError(f"no heads are left to draw a control group for {name} from")
                pick.append(rng.choice(pool))
            named[f"control{c + 1}_for_{name}"] = pick

    named_neurons = {k: [(int(a), int(b)) for a, b in v] for k, v in (neuron_groups or {}).items()}
    if named_neurons:
        width = neuron_changes(host, donor).shape[1]
        for name, members in list(named_neurons.items()):
            per_layer: Dict[int, set] = {}
            for layer, j in members:
                per_layer.setdefault(layer, set()).add(j)
            for c in range(NEURON_CONTROLS if controls is None else controls):
                pick = []
                for layer, js in sorted(per_layer.items()):
                    pool = [j for j in range(width) if j not in js]
                    pick += [(layer, j) for j in rng.sample(pool, min(len(js), len(pool)))]
                named_neurons[f"control{c + 1}_for_{name}"] = pick

    def measure(kind: str, name: str, members: Sequence, neurons: bool = False) -> dict:
        left = []
        if neurons:
            with transplant_neurons(host, donor, members):
                m, top = scores(host, probes, batch)
        else:
            with transplant(host, donor, members) as left:
                m, top = scores(host, probes, batch)
        diffs = [a - b for a, b in zip(m, base)]
        what = {"neurons": len(members), "layers": len({layer for layer, _ in members})} if neurons else \
               {"heads": [head_name(h) for h in members]}
        row = {"kind": kind, "name": name, **what, "mean_margin": round(mean(m), 4),
               "change": round(mean(diffs), 4), "interval": _interval(diffs, n_boot, seed),
               "share_of_gap": round(mean(diffs) / gap, 4) if gap else None,
               "sign_changed": sum((a < 0) != (b < 0) for a, b in zip(m, base)), "prompts": len(probes),
               "accuracy": round(mean(top), 4), "accuracy_share_of_gap": acc_share(top)}
        if left:
            row["shared_keys_values_left_behind"] = [head_name(h) for h in left]
        if log:
            log(line(row))
        return row

    rows = [measure("head", head_name(h), [h]) for h in singles]
    rows += [measure("control" if n.startswith("control") else "group", n, m) for n, m in named.items()]
    if (outputs or patterns) and rows:
        got = output_patch(host, donor, probes, named, singles, base, batch, patterns=patterns, positions=positions)
        for row in rows:
            for word, kind in (("output", "base"), ("pattern", "base_pattern")):
                if (word == "output" and not outputs) or (word == "pattern" and not patterns):
                    continue
                diffs = got[kind][row["name"]]
                row.update({f"{word}_change": round(mean(diffs), 4), f"{word}_interval": _interval(diffs, n_boot, seed),
                            f"{word}_share_of_gap": round(mean(diffs) / gap, 4) if gap else None})
                top = got["top"].get(kind, {}).get(row["name"])      # known only when the probes have no foil
                if top is not None:
                    row.update({f"{word}_accuracy": round(mean(top), 4), f"{word}_accuracy_share_of_gap": acc_share(top)})
            if positions is not None:
                row["patch_positions"] = positions if isinstance(positions, str) else list(positions)
            if log:
                log(line(row))
    rows += [measure("control" if n.startswith("control") else "neurons", n, m, neurons=True) for n, m in named_neurons.items()]
    if parts:
        def scored(kind, name, extra):
            m, top = scores(host, probes, batch)
            diffs = [a - b for a, b in zip(m, base)]
            row = {"kind": kind, "name": name, **extra, "mean_margin": round(mean(m), 4), "change": round(mean(diffs), 4),
                   "interval": _interval(diffs, n_boot, seed), "share_of_gap": round(mean(diffs) / gap, 4) if gap else None,
                   "sign_changed": sum((a < 0) != (b < 0) for a, b in zip(m, base)), "prompts": len(probes),
                   "accuracy": round(mean(top), 4), "accuracy_share_of_gap": acc_share(top)}
            if log:
                log(line(row))
            return row
        where_is = parameter_parts(host)
        for part in PARTS:
            names = [n for n, v in where_is.items() if v == part]
            if names:
                with exchanged(host, donor, names):
                    rows.append(scored("part", part, {"tensors": len(names)}))
        for name, members in named.items():
            if name.startswith("control"):
                continue
            for which, label in (("qk", "queries_and_keys"), ("ov", "values_and_outputs")):
                with transplant_split(host, donor, members, which) as left:
                    rows.append(scored("split", f"{name}:{label}", {"heads": [head_name(h) for h in members]} |
                                       ({"shared_keys_values_left_behind": [head_name(h) for h in members]} if left else {})))
    check = margins(host, probes, batch)
    if max(abs(a - b) for a, b in zip(check, base)) > max(noise, 1e-6) * 4 + 1e-5:
        raise SwapError("the host model did not return to its own weights after the swaps")
    return {"format": FORMAT, "prompts": len(probes), "where_the_weights_differ": where,
            "host": {"mean_margin": round(mean(base), 4), "negative": sum(x < 0 for x in base), "accuracy": round(mean(base_top), 4)},
            "donor": {"mean_margin": round(mean(full), 4), "negative": sum(x < 0 for x in full), "accuracy": round(mean(full_top), 4)},
            "margin_is": "target logit minus foil logit" if probes[0].get("foil") is not None else "log P(target)",
            "accuracy_is": "share of probes whose top token at the last position is the target",
            "gap": round(gap, 4), "noise": round(noise, 6), "seed": seed, "n_boot": n_boot,
            "effects": sorted(rows, key=lambda r: -abs(r["change"])), "seconds": round(time.time() - t0, 1)}


def output_patch(host, donor, probes: List[dict], groups: Dict[str, Sequence[Head]], singles: Sequence[Head], base: List[float],
                 batch: int = 16, patterns: bool = False, positions=None) -> Dict[str, Dict[str, List[float]]]:
    """Per probe, the change in the host's margin when the named heads' outputs are the donor's on the same prompt,
    for each single head and each group: ``{"base": {name: [change per probe]}}``, and with ``patterns`` also
    ``"base_pattern"``: the same heads run with the donor's attention pattern and the host's values. Measured by
    the recorder, with its checks on, and refused if the recorder's margin for the untouched host is not the one
    ``margins`` gives. ``positions``: see ``Recorder(patch_positions=)``."""
    from .integrations.hf_attention import attach
    from .recorder import Recorder, effect_delta
    foils = [p.get("foil") for p in probes]
    if any(f is None for f in foils) and any(f is not None for f in foils):
        raise SwapError("the output patch needs probes that all have a foil or all have none")
    metric = "logprob" if foils[0] is None else "margin"
    wanted = sorted({tuple(h) for h in singles} | {tuple(h) for members in groups.values() for h in members})
    try:
        adapter = attach(host)
    except Exception as e:                              # noqa: BLE001
        raise SwapError(f"the output patch cannot read this model's attention ({e}); the weight rows do not need it") from e
    # The recorder runs, per group of prompts of one length, a pass holding a copy of the group for every
    # intervention in the batch (and one or two untouched copies), with every position's logits and every layer's
    # head outputs kept as patch sources. So the prompts go through in chunks sized to about 12,000 tokens a pass:
    # 300 short prompts on GPT-2 in one or two chunks, 500 prompts of 54 tokens on a 7B model in about twenty.
    n_targets = len(groups) + len(singles)
    per_pass = max(1, min(batch, n_targets))
    longest = max(len(p["ids"]) for p in probes)
    chunk = max(1, PASS_TOKENS // (longest * (per_pass + 2)))
    kinds = ("base", "base_pattern") if patterns else ("base",)
    names = [(head_name(h), head_name(h)) for h in singles] + [(name, f"group_{name}") for name in groups]
    out = {kind: {name: [] for name, _ in names} for kind in kinds}
    tops = {kind: {name: [] for name, _ in names} for kind in kinds} if foils[0] is None else {}
    try:
        for c in range(0, len(probes), chunk):
            part = probes[c:c + chunk]
            run = Recorder(host, [p["ids"] for p in part], [p["target"] for p in part], every=1, heads=wanted, ablations=(),
                           base_model=donor, base_patterns=patterns, patch_positions=positions, single_heads=bool(singles),
                           groups={k: [tuple(h) for h in v] for k, v in groups.items()}, layer_groups=False,
                           answer_group_k=0, cost_budget=None, ablation_batch=per_pass,
                           foils=None if foils[0] is None else [[p["foil"]] for p in part]).to_dict()
            obs = {o["prompt"]: o for o in run["observations"]}
            order = [obs[f"p{i}"] for i in range(len(part))]
            worst = max(abs(o["baseline"][metric] - b) for o, b in zip(order, base[c:c + chunk]))
            if worst > 1e-3 * max(1.0, max(abs(b) for b in base)):
                raise SwapError(f"the recorder's margin for the host differs from the swap's by {worst:.4g}: the output patch was not recorded")
            for kind in kinds:
                for name, target in names:
                    out[kind][name] += [effect_delta(o, f"{kind}/{target}", metric) for o in order]
                    if tops:      # with no foil the recorder's margin is target minus the best other token: above zero = top token
                        tops[kind][name] += [o["effects"][f"{kind}/{target}"]["margin"] > 0 for o in order]
    finally:
        adapter.detach()
    out["top"] = tops
    return out


def line(row: dict) -> str:
    share = "" if row["share_of_gap"] is None else f", {100 * row['share_of_gap']:.0f}% of the gap"
    by_output = ""
    for word in ("output", "pattern"):
        if f"{word}_change" in row:
            o = "" if row[f"{word}_share_of_gap"] is None else f", {100 * row[f'{word}_share_of_gap']:.0f}% of the gap"
            by_output += f"; by {word} {row[f'{word}_change']:+.2f} [{row[f'{word}_interval'][0]:+.2f}, {row[f'{word}_interval'][1]:+.2f}]{o}"
            if f"{word}_accuracy" in row:
                by_output += f", accuracy {row[f'{word}_accuracy']:.3f}"
    if by_output and row.get("patch_positions") is not None:
        at = row["patch_positions"]
        by_output += f" (at {'the last position' if at == 'last' else 'positions ' + ' '.join(map(str, at))})"
    left = "; shared keys and values left behind" if row.get("shared_keys_values_left_behind") else ""
    if "tensors" in row:
        heads = f" ({row['tensors']} tensors, moved alone)"
    elif row["kind"] == "split":
        heads = f" ({len(row['heads'])} heads)"
    elif "neurons" in row:
        heads = f" ({row['neurons']:,} neurons in {row['layers']} layers)"
    else:
        heads = "" if row["kind"] == "head" else " (" + " ".join(row["heads"]) + ")"
    acc = "" if "accuracy" not in row else f", accuracy {row['accuracy']:.3f}"
    return (f"{row['kind']} {row['name']}{heads}: margin {row['mean_margin']:+.2f}{acc}, {'by weight ' if ('output_change' in row or 'pattern_change' in row) else 'change '}{row['change']:+.2f} "
            f"[{row['interval'][0]:+.2f}, {row['interval'][1]:+.2f}]{share}, sign changed on {row['sign_changed']} of {row['prompts']}{left}{by_output}")


def lines(res: dict, top: int = 12) -> List[str]:
    """The record as the lines the command prints."""
    w = res["where_the_weights_differ"]
    if w["identical"]:
        return ["weights: IDENTICAL. The two models have the same weights; there is nothing to swap."]
    out = [f"weights differ in {w['heads_changed']} of {w['heads']} heads' own weights "
           f"({100 * (w['share_in_heads'] or 0):.1f}% of the squared difference), shared keys and values "
           f"{100 * (w['share_in_shared_keys_values'] or 0):.1f}%, {w.get('neurons_changed', 0):,} of {w.get('neurons', 0):,} MLP "
           f"neurons' own weights {100 * (w.get('share_in_neurons') or 0):.1f}%, elsewhere {100 * (w['share_elsewhere'] or 0):.1f}%"]
    if (w["share_in_heads"] or 0) + (w["share_in_shared_keys_values"] or 0) < 0.5:
        out.append("most of the difference is outside attention: no set of heads can carry all of the behaviour")
    out.append(f"host margin {res['host']['mean_margin']:+.2f} ({res['host']['negative']} of {res['prompts']} negative), donor "
               f"{res['donor']['mean_margin']:+.2f} ({res['donor']['negative']} negative), gap {res['gap']:+.2f}, "
               f"repeat noise {res['noise']:.4f}"
               + (f"; accuracy host {res['host']['accuracy']:.3f}, donor {res['donor']['accuracy']:.3f}" if "accuracy" in res["host"] else ""))
    groups = [r for r in res["effects"] if r["kind"] != "head"]
    singles = [r for r in res["effects"] if r["kind"] == "head"]
    out += [line(r) for r in groups]
    out += [line(r) for r in singles[:top]]
    if len(singles) > top:
        out.append(f"... {len(singles) - top} more single heads in the record")
    return out


def run_step(spec: str):
    """``(run directory, step)`` when ``spec`` names a step of a ``circuitreel.watch`` run, as ``runs/x@200``,
    ``runs/x@0`` or ``runs/x@last`` (step ``None``); otherwise ``None``. A step is only read from a directory that
    holds a run, so a hub id with an ``@`` in it is left alone."""
    path, sep, step = str(spec).rpartition("@")
    if not sep or not path:
        return None
    from pathlib import Path
    if not any((Path(path) / d / "spool.json").exists() or (Path(path) / d / "weights.json").exists() for d in (".", "spool")):
        return None
    if step != "last" and not step.isdigit():
        raise SwapError(f"{spec}: after @ give a recorded step or 'last'")
    return path, (None if step == "last" else int(step))


def load_run_step(spec: str, dtype: Optional[str] = None, device: Optional[str] = None):
    """``(model, tokenizer or None, info)`` for a step of a recorded run: the model as it was then, any adapter merged
    in, rebuilt as ``circuitreel probe`` rebuilds it and refused if its frozen weights are not the trainer's."""
    from .atstep import model_at
    path, step = run_step(spec)
    if dtype is not None:
        raise SwapError(f"{spec} is a step of a recorded run and loads in the precision the run was trained in; leave --dtype out")
    return model_at(path, step, device=device, merge=True)


def load(spec: str, base: Optional[str] = None, dtype: Optional[str] = None, device: Optional[str] = None):
    """A whole model, a PEFT adapter merged into ``base``, or a step of a recorded run (``runs/x@200``)."""
    from .cost import _load_model, is_adapter
    if run_step(spec) is not None:
        return load_run_step(spec, dtype, device)[0]
    if is_adapter(spec):
        if not base:
            raise SwapError(f"{spec} is an adapter: give --base, the model it was trained on")
        from peft import PeftModel

        from .merging import warn_if_lossy
        attached = PeftModel.from_pretrained(_load_model(base, dtype, device), spec)
        warn_if_lossy(attached, f"merging {spec}")                # a low-precision merge can round the fine-tune away
        return attached.merge_and_unload().eval()
    return _load_model(spec, dtype, device)


def swap(host: str, donor: str, probes_path, base: Optional[str] = None, heads=None, groups=None, controls: Optional[int] = None,
         out=None, dtype: Optional[str] = None, device: Optional[str] = None, seed: int = 0, log=print,
         neuron_groups=None, changed_neurons: Optional[float] = None, outputs: bool = False, patterns: bool = False,
         positions=None, avoid=None, parts: bool = False) -> dict:
    """The command: load two models and a probe file, measure, print, and write ``swap.json`` into ``out``. Either
    model may be a step of a recorded run (``runs/x@0``, ``runs/x@200``, ``runs/x@last``): two steps of one run are
    the base and the fine-tune, with no second model to find."""
    from transformers import AutoTokenizer
    from .offline import load_probe_file
    tok, models, steps = None, [], {}
    for role, spec in (("host", host), ("donor", donor)):
        if run_step(spec) is not None:
            m, t, info = load_run_step(spec, dtype, device)
            tok = tok or t
            steps[role] = {k: info[k] for k in ("run", "step", "loss", "base", "merged", "trainer_mixed_precision")}
            log(f"{role}: step {info['step']} of {info['run']}" + (f", adapter merged into {info['base']}" if info["merged"] else ""))
            if info.get("trainer_mixed_precision"):
                log(f"  the Trainer ran this model under {info['trainer_mixed_precision']} autocast; margins here are the weights' "
                    "without it, and differ from the trainer's own by rounding")
            models.append(m)
        else:
            models.append(None)
    for spec in (host, donor, base):
        if spec and tok is None and run_step(spec) is None:
            try:
                tok = AutoTokenizer.from_pretrained(spec)
            except Exception:                            # noqa: BLE001
                tok = None
    probes = load_probe_file(probes_path, tok)
    if not probes:
        raise SwapError(f"no probes in {probes_path}")
    a, b = (m if m is not None else load(spec, base, dtype, device) for m, spec in zip(models, (host, donor)))
    neuron_groups = dict(neuron_groups or {})
    if changed_neurons:
        neuron_groups[f"most_changed_{changed_neurons:g}"] = most_changed_neurons(a, b, changed_neurons)
    res = weight_swap(a, b, probes, heads=heads, groups=groups, controls=controls, seed=seed, neuron_groups=neuron_groups, outputs=outputs,
                      patterns=patterns, positions=positions, avoid=avoid, parts=parts)
    res.update(host_model=str(host), donor_model=str(donor), base_model=base, **({"run_steps": steps} if steps else {}))
    for text in lines(res):
        log(text)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / FILE).write_text(json.dumps(res, indent=1) + "\n")
        log(f"wrote {Path(out) / FILE}")
    return res
