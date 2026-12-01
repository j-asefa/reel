"""What both parts of the removal check share (PLAN.md): the units a weight change is divided into, its size per
unit, the first-order score of reverting a unit, orders and fills at a share of the change, reverting a set and
putting it back, the layer-matched controls and the sign checks. No model is loaded here.

A unit is a key:

    ("h", layer, head)          a head: Llama's q, k, v rows and o columns; GPT-2's c_attn columns and biases and
                                its rows of the attention c_proj (``weightswap._slices``)
    ("s", layer, head, proj)    one projection of a Llama head, proj in "q", "k", "v", "o"
    ("m", layer)                a whole GPT-2 MLP layer: c_fc's weight and bias and c_proj's weight
    ("n", layer, neuron)        one GPT-2 MLP neuron: its c_fc column and bias and its c_proj row

``host`` is the model that is edited and scored (the fine-tune F, or the corrupted model C); ``donor`` is the model
its weights are reverted to (B, or the original O). ``product`` is ``sum(grad of the metric at the host * (W_host -
W_donor))`` over a unit's weights. Reverting the unit changes the metric by minus that to first order, so part A's
loss of ``M`` is ``+product`` and part B's gain in margin is ``-product``.
"""
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from circuitreel import weightswap as W

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flagship_plan" / "arm2"))
from b_syc_stoplib import FLOOR, TOL, prefix_walk  # noqa: E402

Key = Tuple
PROJ = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}


# ------------------------------------------------------------------------------------------------ units
def slices(model, key: Key) -> list:
    """``[(parameter, index)]`` holding the unit's weights in ``model``."""
    kind = key[0]
    if kind == "h":
        return W._slices(W.attention_layers(model)[key[1]], W.layout(model), key[2], True)
    if kind == "s":
        att, lay = W.attention_layers(model)[key[1]], W.layout(model)
        if W._gpt2(att) or lay["kv_heads"] != lay["heads"]:
            raise ValueError("projection slices are defined for models whose heads each have their own keys and values")
        rows = slice(key[2] * lay["head_dim"], (key[2] + 1) * lay["head_dim"])
        w = getattr(att, PROJ[key[3]]).weight
        return [(w, (slice(None), rows) if key[3] == "o" else (rows,))]
    mlp = W.mlp_layers(model)[key[1]]
    if not hasattr(mlp, "c_fc"):
        raise ValueError("MLP units are defined for GPT-2's layout")
    if kind == "m":
        return [(mlp.c_fc.weight, (slice(None),)), (mlp.c_fc.bias, (slice(None),)), (mlp.c_proj.weight, (slice(None),))]
    if kind == "n":
        j = key[2]
        return [(mlp.c_fc.weight, (slice(None), j)), (mlp.c_fc.bias, (j,)), (mlp.c_proj.weight, (j,))]
    raise ValueError(f"not a unit: {key!r}")


def head_keys(model) -> List[Key]:
    lay = W.layout(model)
    return [("h", layer, h) for layer in range(lay["layers"]) for h in range(lay["heads"])]


def slice_keys(model) -> List[Key]:
    return [("s", layer, h, p) for _, layer, h in head_keys(model) for p in "qkvo"]


def mlp_keys(model) -> List[Key]:
    return [("m", layer) for layer in range(len(W.mlp_layers(model)))]


def neuron_keys(model) -> List[Key]:
    return [("n", layer, j) for layer, m in enumerate(W.mlp_layers(model)) for j in range(m.c_fc.weight.shape[1])]


def _delta(pa, pb, idx, override: Optional[dict]) -> torch.Tensor:
    """The unit's part of ``W_host - W_donor`` in float64. ``override`` maps ``id(host parameter)`` to the whole
    difference for that parameter (Goat: the adapter's own product), used in place of the subtraction."""
    if override is not None and id(pa) in override:
        return override[id(pa)][idx].to(pa.device, torch.float64)
    return pa[idx].double() - pb[idx].double().to(pa.device)


@torch.no_grad()
def norms(host, donor, keys: Iterable[Key], override: Optional[dict] = None) -> Dict[Key, float]:
    """The squared size of the weight change in each unit, summed in float64."""
    out = {}
    for key in keys:
        out[key] = float(sum(_delta(pa, pb, idx, override).pow(2).sum() for (pa, idx), (pb, _) in zip(slices(host, key), slices(donor, key))))
    return out


# ------------------------------------------------------------------------------------------------ scores
def unit_parameters(model, keys: Iterable[Key]) -> list:
    seen, out = set(), []
    for key in keys:
        for p, _ in slices(model, key):
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


@contextmanager
def gradients(host, keys: Sequence[Key], metric_sum: Callable[[], torch.Tensor]):
    """Inside the block every parameter that holds a unit's weights has ``.grad``, the gradient of ``metric_sum()``
    (which runs the host and returns one number, for example the mean metric over the ranking prompts, built from
    as many passes as it likes: each must call ``.backward()`` itself and return nothing, or return a tensor that is
    backpropagated here)."""
    params = unit_parameters(host, keys)
    was = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
        p.grad = None
    try:
        with torch.enable_grad():
            val = metric_sum()
            if val is not None:
                val.backward()
        yield params
    finally:
        for p, r in zip(params, was):
            p.grad = None
            p.requires_grad_(r)


@torch.no_grad()
def products(host, donor, keys: Iterable[Key], override: Optional[dict] = None) -> Tuple[Dict[Key, float], Dict[Key, float]]:
    """``(signed, unsigned)`` per unit, read from the gradients ``gradients`` left: the signed product is the sum over
    all of the unit's weights; the unsigned one is the sum over the unit's parameters of the absolute value of each
    parameter's product (for a Llama head its four projections: the module-level score of sections 19 to 21)."""
    signed, unsigned = {}, {}
    for key in keys:
        per = {}
        for (pa, idx), (pb, _) in zip(slices(host, key), slices(donor, key)):
            if pa.grad is None:
                raise RuntimeError("a unit's parameter has no gradient: call products inside gradients()")
            per[id(pa)] = per.get(id(pa), 0.0) + float((pa.grad[idx].double() * _delta(pa, pb, idx, override)).sum())
        signed[key] = sum(per.values())
        unsigned[key] = sum(abs(v) for v in per.values())
    return signed, unsigned


# ------------------------------------------------------------------------------------------------ orders and fills
def order_by(scores: Dict[Key, float], keys: Optional[Iterable[Key]] = None) -> List[Key]:
    """Largest score first; ties by the key ascending (layer, then head, then projection in the order q, k, v, o)."""
    rank = {"q": 0, "k": 1, "v": 2, "o": 3}
    tie = lambda k: tuple(rank.get(x, x) if isinstance(x, str) and len(x) == 1 and i == 3 else x for i, x in enumerate(k))   # noqa: E731
    return sorted(scores if keys is None else keys, key=lambda k: (-scores[k], tie(k)))


def random_order(keys: Sequence[Key], seed: int) -> List[Key]:
    out = sorted(keys)
    random.Random(seed).shuffle(out)
    return out


def fill(order: Sequence[Key], norm: Dict[Key, float], total: float, p: float) -> List[dict]:
    """The variants of a ranked set at share ``p``: ``under`` (the strict prefix that stays at or under ``p`` plus
    the tolerance) and, where that ends more than the floor under ``p``, ``over`` (the prefix with the next unit)."""
    w = prefix_walk(order, norm.__getitem__, total, p, TOL, FLOOR)
    out = [{"variant": "under", "keys": list(w["under"]), "share": w["share_under"]}]
    if w["over"] is not None:
        out.append({"variant": "over", "keys": list(w["over"]), "share": w["share_over"]})
    return out


def account(keys: Sequence[Key], norm: Dict[Key, float], total: float) -> float:
    """``|removed + kept - total| / total`` for a set: the check that no unit is counted twice or dropped."""
    chosen = set(keys)
    if len(chosen) != len(list(keys)):
        raise ValueError("a unit is in the set twice")
    removed = sum(norm[k] for k in chosen)
    kept = sum(v for k, v in norm.items() if k not in chosen)
    return abs(removed + kept - total) / total


def layer_matched(chosen: Sequence[Key], scores: Dict[Key, float], all_keys: Sequence[Key], n: int, seed: int) -> List[dict]:
    """``n`` control sets with the same number of heads in each layer as ``chosen``, drawn from that layer's other
    heads. Where ``chosen`` takes more than half of a layer the control takes all the layer's other heads and the
    rest from ``chosen``'s own heads there, lowest score first. ``overlap`` is the share of the control's heads that
    are ``chosen``'s."""
    mine: Dict[int, List[Key]] = {}
    for k in chosen:
        mine.setdefault(k[1], []).append(k)
    by_layer: Dict[int, List[Key]] = {}
    for k in all_keys:
        by_layer.setdefault(k[1], []).append(k)
    out = []
    for i in range(n):
        rng, keys, shared = random.Random(seed * 1000 + i), [], 0
        for layer in sorted(mine):
            taken = set(mine[layer])
            others = sorted(k for k in by_layer[layer] if k not in taken)
            c = len(taken)
            if c <= len(others):
                keys += rng.sample(others, c)
            else:
                own = sorted(taken, key=lambda k: (scores[k], k))[:c - len(others)]
                keys += others + own
                shared += len(own)
        out.append({"keys": sorted(keys), "overlap": shared / max(1, len(keys))})
    return out


# ------------------------------------------------------------------------------------------------ edits
def _touched(model, keys: Iterable[Key]) -> list:
    return unit_parameters(model, keys)


def fingerprint(params: Sequence[torch.Tensor]) -> List[float]:
    """One float64 sum per parameter: equal before and after an edit that was put back exactly."""
    with torch.no_grad():
        return [float(p.double().sum()) for p in params]


@contextmanager
def reverted(host, donor, keys: Sequence[Key]):
    """Run the block with the units' weights in ``host`` set to ``donor``'s, then put the host's back. Raises if the
    host's touched parameters do not sum to what they did before."""
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("a unit is in the set twice")
    touched = _touched(host, keys)
    before = fingerprint(touched)
    saved = []
    with torch.no_grad():
        for key in keys:
            for (pa, idx), (pb, _) in zip(slices(host, key), slices(donor, key)):
                saved.append((pa, idx, pa[idx].clone()))
                pa[idx] = pb[idx].to(pa.device, pa.dtype)
    try:
        yield
    finally:
        with torch.no_grad():
            for pa, idx, old in reversed(saved):
                pa[idx] = old
        if fingerprint(touched) != before:
            raise RuntimeError("the host's weights were not restored exactly after an edit")


# ------------------------------------------------------------------------------------------------ sign checks
def tenth(n: int) -> int:
    return max(1, n // 10)


def tenths(order: Sequence[Key], measured: Dict[Key, float]) -> Tuple[float, float]:
    """The mean measured effect of the first tenth of an order and of its last tenth (at least one unit each)."""
    t = tenth(len(order))
    top, bottom = [measured[k] for k in order[:t]], [measured[k] for k in order[-t:]]
    return sum(top) / t, sum(bottom) / t


def sign_checks(patch_order: Sequence[Key], measured: Dict[Key, float], other: Optional[Sequence[Key]] = None) -> dict:
    """PLAN.md, "Sign checks on the comparison arms": (a) the unit the measured-patch order puts first has a measured
    effect above zero; (b) for another order (EAP-IG's), its top tenth has a larger mean measured effect than its
    bottom tenth. ``measured`` is the loss of ``M`` (part A) or the gain in margin (part B) of each unit patched
    alone, so both are 'larger is more'."""
    out = {"a_first": measured[patch_order[0]], "a": measured[patch_order[0]] > 0}
    if other is not None:
        top, bottom = tenths(other, measured)
        out.update({"b_top": top, "b_bottom": bottom, "b": top > bottom})
    out["ok"] = out["a"] and out.get("b", True)
    return out
