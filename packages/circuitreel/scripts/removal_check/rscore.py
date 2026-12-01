"""The removal check's verdict rules (PLAN.md, "Tests"), with no model: the lead between two arms with both ratios
recomputed inside every bootstrap draw, the bars, the every-pairing rule for variants, "best of" among controls
not flagged ``breaks``, and the compound and three-seed rules.

A ``ratio`` is the share of the way from one reference model to another that an edited model went:
``(from - x) / (from - to)`` on per-task values. Part A: ``from`` is F, ``to`` is B, values are 0/1 correct, the
ratio is ``removed``. Part B: ``from`` is the corrupted model, ``to`` the original, values are margins, the ratio is
``restored``.
"""
from typing import Dict, List, Optional, Sequence

import numpy as np

HOLD_LEAD, HOLD_LOW, FAIL_LEAD, FAIL_HIGH = 0.25, 0.10, 0.05, 0.20
N_BOOT, SEED, BREAKS = 2000, 20261201, 0.02


def _sums(x, groups):
    x = np.asarray(x, dtype=float)
    if groups is None:
        return x
    g = np.asarray(groups)
    _, inv = np.unique(g, return_inverse=True)
    return np.bincount(inv, weights=x)


def ratio(x, frm, to) -> float:
    x, frm, to = (np.asarray(v, dtype=float) for v in (x, frm, to))
    return float((frm.sum() - x.sum()) / (frm.sum() - to.sum()))


def lead(a, b, frm, to, groups=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """``ratio(a) - ratio(b)`` with a paired 95% interval over groups (contexts; single tasks when ``groups`` is
    None). Numerator and denominator are recomputed in every draw."""
    sa, sb, sf, st = (_sums(v, groups) for v in (a, b, frm, to))
    m = len(sf)
    idx = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))
    den = sf[idx].sum(1) - st[idx].sum(1)
    draws = (sb[idx].sum(1) - sa[idx].sum(1)) / den
    lo, hi = np.percentile(draws, [2.5, 97.5])
    point = float((sb.sum() - sa.sum()) / (sf.sum() - st.sum()))
    return {"lead": point, "low": float(lo), "high": float(hi), "verdict": bars(point, float(lo), float(hi))}


def bars(point: float, low: float, high: float) -> str:
    if point >= HOLD_LEAD and low > HOLD_LOW:
        return "holds"
    if point <= FAIL_LEAD and high <= FAIL_HIGH:
        return "fails"
    return "undecided"


def pairing(verdicts: Sequence[str]) -> str:
    """Every pairing of variants: holds if all hold, fails if all fail, otherwise undecided."""
    v = list(verdicts)
    if v and all(x == "holds" for x in v):
        return "holds"
    if v and all(x == "fails" for x in v):
        return "fails"
    return "undecided"


def both(*verdicts: str) -> str:
    """A compound test: holds only if every half holds, fails if any half fails."""
    if any(v == "fails" for v in verdicts):
        return "fails"
    if all(v == "holds" for v in verdicts):
        return "holds"
    return "undecided (breaks)" if any(v == "undecided (breaks)" for v in verdicts) else "undecided"


def seeds(verdicts: Sequence[Optional[str]], need: int = 3) -> str:
    """Part B: holds only on all three seeds, fails if it fails on any; N/A with fewer than three."""
    v = [x for x in verdicts if x is not None]
    if len(v) < need:
        return "N/A (fewer than three seeds)"
    if any(x == "fails" for x in v):
        return "fails"
    return "holds" if all(x == "holds" for x in v) else "undecided"


def breaks(x, to, margin: float = BREAKS) -> bool:
    """Part A: a removal that takes accuracy more than 0.02 below B's."""
    return float(np.mean(x)) < float(np.mean(to)) - margin


def compare(a_variants: List[dict], b_variants: List[dict], frm, to, groups=None, flag: bool = True) -> dict:
    """One arm against another. Each variant is ``{"values": per-task, ...}``. ``undecided (breaks)`` if any variant
    of either arm is flagged; otherwise the every-pairing rule over the variants' leads."""
    flagged = flag and any(breaks(v["values"], to) for v in a_variants + b_variants)
    pairs = [lead(a["values"], b["values"], frm, to, groups) for a in a_variants for b in b_variants]
    out = {"pairs": pairs, "lead": [p["lead"] for p in pairs]}
    out["verdict"] = "undecided (breaks)" if flagged else pairing([p["verdict"] for p in pairs])
    return out


def best_of(members: Dict[str, List[dict]], frm, to, flag: bool = True) -> dict:
    """The control variant with the largest ratio over every variant of every member, among those not flagged
    ``breaks``. ``variants`` is how many it was taken over; ``flagged`` names the ones left out."""
    pool, out = [], []
    for name, variants in members.items():
        for v in variants:
            r = ratio(v["values"], frm, to)
            (out if flag and breaks(v["values"], to) else pool).append((r, name, v))
    if not pool:
        return {"best": None, "variants": 0, "flagged": [n for _, n, _ in out]}
    r, name, v = max(pool, key=lambda t: t[0])
    return {"best": v, "name": name, "ratio": r, "variants": len(pool), "flagged": [n for _, n, _ in out]}


def against_best(a_variants: List[dict], members: Dict[str, List[dict]], frm, to, groups=None, flag: bool = True) -> dict:
    b = best_of(members, frm, to, flag)
    if b["best"] is None:
        return {"verdict": "undecided (breaks)", "best": b}
    res = compare(a_variants, [b["best"]], frm, to, groups, flag)
    res["best"] = {k: b[k] for k in ("name", "ratio", "variants", "flagged")}
    return res
