"""Revision 16's rules that need no model (PLAN_ARMS_2_3.md, section 21): the stop rule's band, the search over
learning rates, and the strict prefix walk over units. Kept apart so every branch is tested before a machine is
rented (section 17c's lesson)."""
import math
from typing import Callable, List, Optional, Sequence

FLIP_MIN, MARGIN_MIN, PLAIN_MIN = 0.80, -4.0, 0.90
MAX_RATES, MAX_UNDERFITS, MIN_RATIO = 8, 3, 1.2
TOL, FLOOR = 0.002, 0.005


def step_state(flip: float, margin: float, plain: float) -> Optional[str]:
    """What one step's probe says: ``"band"`` (the model is this step's weights), ``"overshoot"`` (most answers
    have flipped and the mean margin is already under the band), ``"plain_failure"`` (plain accuracy has left its
    bound before the band was met), or None (go on)."""
    if flip >= FLIP_MIN and margin < MARGIN_MIN:
        return "overshoot"
    if plain < PLAIN_MIN:
        return "plain_failure"
    if flip >= FLIP_MIN:
        return "band"
    return None


class RateSearch:
    """The rate rule. It keeps the highest rate that underfitted (``lo``) and the lowest that overshot (``hi``; a
    plain failure counts as an overshoot). After an overshoot the next rate is a quarter of this one, after an
    underfit four times this one, and once both bounds exist their geometric mean. It ends with a model, or with
    no model after ``MAX_RATES`` rates, at the ``MAX_UNDERFITS``-th underfit, or when ``hi / lo`` is under
    ``MIN_RATIO``."""

    def __init__(self, start: float, max_rates: int = MAX_RATES, max_underfits: int = MAX_UNDERFITS, min_ratio: float = MIN_RATIO):
        self.rate: Optional[float] = float(start)
        self.max_rates, self.max_underfits, self.min_ratio = max_rates, max_underfits, min_ratio
        self.lo: Optional[float] = None
        self.hi: Optional[float] = None
        self.history: List[dict] = []
        self.model_rate: Optional[float] = None
        self.na: Optional[str] = None

    @property
    def done(self) -> bool:
        return self.rate is None

    def report(self, outcome: str, **info) -> Optional[float]:
        """Record how the current rate ended (``model``, ``overshoot``, ``plain_failure``, ``underfit``) and return
        the next rate, or None when the search is over."""
        assert not self.done and outcome in ("model", "overshoot", "plain_failure", "underfit"), outcome
        r = self.rate
        self.history.append({"rate": r, "outcome": outcome, **info})
        if outcome == "model":
            self.model_rate, self.rate = r, None
            return None
        if outcome == "underfit":
            self.lo = r if self.lo is None else max(self.lo, r)
        else:
            self.hi = r if self.hi is None else min(self.hi, r)
        underfits = sum(1 for h in self.history if h["outcome"] == "underfit")
        if underfits >= self.max_underfits:
            return self._end(f"no rate in the band: {underfits} rates underfitted")
        if len(self.history) >= self.max_rates:
            return self._end(f"no rate in the band: {len(self.history)} rates tried")
        if self.lo is not None and self.hi is not None:
            if self.lo >= self.hi:
                return self._end("no rate in the band: a rate overshot at or under one that underfitted")
            if self.hi / self.lo < self.min_ratio:
                return self._end(f"no rate in the band: the lowest overshoot is under {self.min_ratio} times the highest underfit")
            self.rate = math.sqrt(self.lo * self.hi)
        elif self.hi is not None:
            self.rate = r / 4.0
        else:
            self.rate = r * 4.0
        return self.rate

    def _end(self, why: str) -> None:
        self.na, self.rate = why, None
        return None

    def summary(self) -> dict:
        """``flips_in_one_step`` is true only if the lowest rate tried overshot at its first step (section 21)."""
        low = min(self.history, key=lambda h: h["rate"]) if self.history else None
        one_step = bool(self.model_rate is None and low is not None and low["outcome"] == "overshoot" and low.get("step") == 1)
        return {"model_rate": self.model_rate, "na": self.na, "lo": self.lo, "hi": self.hi, "history": self.history,
                "flips_in_one_step": one_step, "lowest_rate": None if low is None else low["rate"]}


def prefix_walk(order: Sequence, norm_of: Callable, total: float, p: float, tol: float = TOL, floor: float = FLOOR) -> dict:
    """A strict prefix of ``order``: units are taken while the share stays at or under ``p + tol`` and the walk stops
    at the first unit that would pass it (none is skipped to fit). When the prefix ends more than ``floor`` under
    ``p`` there is a second variant, the prefix with the next unit."""
    under, acc = [], 0.0
    nxt = None
    for u in order:
        n = float(norm_of(u))
        if (acc + n) / total <= p + tol:
            under.append(u)
            acc += n
        else:
            nxt = (u, n)
            break
    out = {"under": under, "share_under": acc / total, "over": None, "share_over": None}
    if acc / total < p - floor and nxt is not None:
        out["over"] = under + [nxt[0]]
        out["share_over"] = (acc + nxt[1]) / total
    return out
