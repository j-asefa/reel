"""Where did a fine-tune put a behaviour? Swap heads' weights between two models, not their outputs.

The recorder's ``base`` swap replaces a head's output by the same head's output in the other model's forward
pass. That output was computed from the other model's earlier layers, so it carries whatever those layers did. Between
two fine-tunes of one base, almost any late head then seems to carry the behaviour (see
scripts/claim_check/RESULTS.md: one head's output flipped 27 of 40 prompts; copying its weights flipped none).

This module asks the other question. It runs the **host** model with chosen heads' *weights* taken from the
**donor**, on the host's own activations, and measures the answer margin. A head's weights are its rows of the query
projection and its columns of the output projection, plus its rows of the key and value projections when the head
has its own. Where a layer's heads share keys and values (grouped-query attention), those move only when every
head of the sharing group is in the set, and the record says when a set left them behind.

``changed`` says where the two models' weights differ at all: per head, in shared keys and values, and outside
attention. If most of the difference is outside the heads, no set of heads can carry the behaviour and the record
says so before anything is measured.

Works on decoder models whose attention layers have ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj`` (Llama, Qwen,
Gemma, Mistral-style). The weights are changed in place for the length of each measurement and restored exactly.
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
Head = Tuple[int, int]


class SwapError(RuntimeError):
    pass


def attention_layers(model) -> list:
    """The model's attention modules, in order: those with separate q, k, v and o projections."""
    found = [m for m in model.modules() if all(hasattr(m, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))]
    if not found:
        raise SwapError("no attention layers with q_proj, k_proj, v_proj and o_proj were found in this model")
    return found


def layout(model) -> dict:
    """Layers, heads per layer, key/value heads per layer and the head dimension."""
    att = attention_layers(model)[0]
    cfg = model.config
    heads = int(cfg.num_attention_heads)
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
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                inside.update(id(p) for p in getattr(a, n).parameters())
        elsewhere = {}
        other = dict(donor.named_parameters())
        for name, p in host.named_parameters():
            if id(p) in inside:
                continue
            q = other.get(name)
            d = float((p.double() - q.double()).pow(2).sum()) if q is not None and q.shape == p.shape else float("inf")
            if d:
                elsewhere[name] = d
    total = sum(per_head.values()) + sum(kv_shared.values()) + sum(v for v in elsewhere.values() if v != float("inf"))
    return {"layout": lay, "heads_changed": len(per_head), "heads": lay["layers"] * lay["heads"],
            "share_in_heads": round(sum(per_head.values()) / total, 6) if total else None,
            "share_in_shared_keys_values": round(sum(kv_shared.values()) / total, 6) if total else None,
            "share_elsewhere": round(sum(v for v in elsewhere.values() if v != float("inf")) / total, 6) if total else None,
            "identical": total == 0 and not elsewhere,
            "per_head": dict(sorted(per_head.items(), key=lambda kv: -kv[1])),
            "shared_keys_values": kv_shared, "elsewhere": sorted(elsewhere, key=lambda n: -elsewhere[n])[:20]}


@torch.no_grad()
def margins(model, probes: List[dict], batch: int = 16) -> List[float]:
    """Per probe: the logit of the target minus the logit of the foil at the last position (the target's log
    probability when the probe has no foil). One-token targets and foils."""
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    out: List[float] = [0.0] * len(probes)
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
    finally:
        model.train(was)
    return out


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
                controls: int = 0, seed: int = 0, n_boot: int = 2000, batch: int = 16, log=None) -> dict:
    """Measure the host's margin with the donor's weights in single heads (``heads``: a list, or ``"all"``), in
    named groups, and in ``controls`` random groups per named group: the same size, the same layers, none of the
    group's own heads. Every effect is the change in the mean margin from the untouched host, with an interval over
    prompts, the number of prompts whose sign changed, and the share of the host-to-donor gap it covers."""
    probes = _one_token(probes)
    lay = layout(host)
    t0 = time.time()
    where = changed(host, donor)
    base = margins(host, probes, batch)
    again = margins(host, probes, batch)
    full = margins(donor, probes, batch)
    mean = lambda v: sum(v) / len(v)                        # noqa: E731
    gap = mean(full) - mean(base)
    noise = max(abs(a - b) for a, b in zip(base, again))
    all_heads = [(layer, h) for layer in range(lay["layers"]) for h in range(lay["heads"])]
    singles = all_heads if heads == "all" else [tuple(h) for h in (heads or [])]
    named = {k: [tuple(h) for h in v] for k, v in (groups or {}).items()}
    rng = random.Random(seed)
    for name, members in list(named.items()):
        for c in range(controls):
            pick = []
            for layer, _ in members:
                pool = [h for h in all_heads if h[0] == layer and h not in members and h not in pick] or \
                       [h for h in all_heads if h not in members and h not in pick]
                pick.append(rng.choice(pool))
            named[f"control{c + 1}_for_{name}"] = pick

    def measure(kind: str, name: str, members: Sequence[Head]) -> dict:
        with transplant(host, donor, members) as left:
            m = margins(host, probes, batch)
        diffs = [a - b for a, b in zip(m, base)]
        row = {"kind": kind, "name": name, "heads": [head_name(h) for h in members], "mean_margin": round(mean(m), 4),
               "change": round(mean(diffs), 4), "interval": _interval(diffs, n_boot, seed),
               "share_of_gap": round(mean(diffs) / gap, 4) if gap else None,
               "sign_changed": sum((a < 0) != (b < 0) for a, b in zip(m, base)), "prompts": len(probes)}
        if left:
            row["shared_keys_values_left_behind"] = [head_name(h) for h in left]
        if log:
            log(line(row))
        return row

    rows = [measure("head", head_name(h), [h]) for h in singles]
    rows += [measure("control" if n.startswith("control") else "group", n, m) for n, m in named.items()]
    check = margins(host, probes, batch)
    if max(abs(a - b) for a, b in zip(check, base)) > max(noise, 1e-6) * 4 + 1e-5:
        raise SwapError("the host model did not return to its own weights after the swaps")
    return {"format": FORMAT, "prompts": len(probes), "where_the_weights_differ": where,
            "host": {"mean_margin": round(mean(base), 4), "negative": sum(x < 0 for x in base)},
            "donor": {"mean_margin": round(mean(full), 4), "negative": sum(x < 0 for x in full)},
            "gap": round(gap, 4), "noise": round(noise, 6), "seed": seed, "n_boot": n_boot,
            "effects": sorted(rows, key=lambda r: -abs(r["change"])), "seconds": round(time.time() - t0, 1)}


def line(row: dict) -> str:
    share = "" if row["share_of_gap"] is None else f", {100 * row['share_of_gap']:.0f}% of the gap"
    left = "; shared keys and values left behind" if row.get("shared_keys_values_left_behind") else ""
    heads = "" if row["kind"] == "head" else " (" + " ".join(row["heads"]) + ")"
    return (f"{row['kind']} {row['name']}{heads}: margin {row['mean_margin']:+.2f}, change {row['change']:+.2f} "
            f"[{row['interval'][0]:+.2f}, {row['interval'][1]:+.2f}]{share}, sign changed on {row['sign_changed']} of {row['prompts']}{left}")


def lines(res: dict, top: int = 12) -> List[str]:
    """The record as the lines the command prints."""
    w = res["where_the_weights_differ"]
    if w["identical"]:
        return ["weights: IDENTICAL. The two models have the same weights; there is nothing to swap."]
    out = [f"weights differ in {w['heads_changed']} of {w['heads']} heads' own weights "
           f"({100 * (w['share_in_heads'] or 0):.1f}% of the squared difference), shared keys and values "
           f"{100 * (w['share_in_shared_keys_values'] or 0):.1f}%, outside attention {100 * (w['share_elsewhere'] or 0):.1f}%"]
    if (w["share_elsewhere"] or 0) > 0.5:
        out.append("most of the difference is outside the attention heads: no set of heads can carry all of the behaviour")
    out.append(f"host margin {res['host']['mean_margin']:+.2f} ({res['host']['negative']} of {res['prompts']} negative), donor "
               f"{res['donor']['mean_margin']:+.2f} ({res['donor']['negative']} negative), gap {res['gap']:+.2f}, "
               f"repeat noise {res['noise']:.4f}")
    groups = [r for r in res["effects"] if r["kind"] != "head"]
    singles = [r for r in res["effects"] if r["kind"] == "head"]
    out += [line(r) for r in groups]
    out += [line(r) for r in singles[:top]]
    if len(singles) > top:
        out.append(f"... {len(singles) - top} more single heads in the record")
    return out


def load(spec: str, base: Optional[str] = None, dtype: Optional[str] = None, device: Optional[str] = None):
    """A whole model, or a PEFT adapter merged into ``base``."""
    from .cost import _load_model, is_adapter
    if is_adapter(spec):
        if not base:
            raise SwapError(f"{spec} is an adapter: give --base, the model it was trained on")
        from peft import PeftModel
        return PeftModel.from_pretrained(_load_model(base, dtype, device), spec).merge_and_unload().eval()
    return _load_model(spec, dtype, device)


def swap(host: str, donor: str, probes_path, base: Optional[str] = None, heads=None, groups=None, controls: int = 0,
         out=None, dtype: Optional[str] = None, device: Optional[str] = None, seed: int = 0, log=print) -> dict:
    """The command: load two models and a probe file, measure, print, and write ``swap.json`` into ``out``."""
    from transformers import AutoTokenizer
    from .offline import load_probe_file
    tok = None
    for spec in (host, donor, base):
        if spec and tok is None:
            try:
                tok = AutoTokenizer.from_pretrained(spec)
            except Exception:                            # noqa: BLE001
                tok = None
    probes = load_probe_file(probes_path, tok)
    if not probes:
        raise SwapError(f"no probes in {probes_path}")
    a, b = load(host, base, dtype, device), load(donor, base, dtype, device)
    res = weight_swap(a, b, probes, heads=heads, groups=groups, controls=controls, seed=seed)
    res.update(host_model=str(host), donor_model=str(donor), base_model=base)
    for text in lines(res):
        log(text)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / FILE).write_text(json.dumps(res, indent=1) + "\n")
        log(f"wrote {Path(out) / FILE}")
    return res
