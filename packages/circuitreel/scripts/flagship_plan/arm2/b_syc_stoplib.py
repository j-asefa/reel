"""Revision 16's rules that need no model (PLAN_ARMS_2_3.md, section 21): the stop rule's band, the search over
learning rates, the strict prefix walk over units, and amendment 1's rule for which per-step snapshots are kept. Kept apart so every branch is tested before a machine is
rented (section 17c's lesson)."""
import json
import math
import os
from pathlib import Path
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
        assert not self.done and outcome in ("model", "overshoot", "plain_failure", "underfit", "too_fast"), outcome      # too_fast (amendment 2): in the band before the least stop step; a lower rate is tried, as after an overshoot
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
        one_step = bool(self.model_rate is None and low is not None and low["outcome"] in ("overshoot", "too_fast") and low.get("step") == 1)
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


# ---------------------------------------------------------------------- amendment 1 (section 21b): the snapshots that are kept
AFTER_STOP, BEFORE_ONSET, LATE_STOP, ONSET_FLIP = 25, 25, 100, 0.20
EXTRA_AFTER = (50, 100)                                 # windflower's request (section 21b), not in the owner's words: one snapshot each, where under the last step


def snapshot_wanted(step: int, stop_step: Optional[int], total: int) -> bool:
    """While training: every step until the stop step is known, then up to ``AFTER_STOP`` steps past it, the steps
    ``EXTRA_AFTER`` past it, and the last step. (What a late stop drops from the front is only known afterwards:
    ``kept_steps``.)"""
    return stop_step is None or step <= stop_step + AFTER_STOP or step == total or (step < total and step - stop_step in EXTRA_AFTER)


def kept_steps(curve: Sequence[dict], stop_step: int, total: int, late: int = LATE_STOP, before: int = BEFORE_ONSET) -> dict:
    """The steps whose snapshots stay. Step 0, the last step, every step from ``start`` to ``AFTER_STOP`` past
    the stop step, and the steps ``EXTRA_AFTER`` past it that come before the last; ``start`` is 1, or for a stop past step ``LATE_STOP`` it is ``BEFORE_ONSET`` steps before the
    first step whose flip rate is at least ``ONSET_FLIP``."""
    start, onset = 1, None
    if stop_step > late:
        onset = next((int(r["step"]) for r in curve if r["step"] >= 1 and r["flip"] >= ONSET_FLIP), stop_step)     # a real stop step has flip >= 0.80; only the rehearsal's named step falls through
        start = max(1, onset - before)
    extra = [stop_step + k for k in EXTRA_AFTER if stop_step + k < total]
    steps = sorted({0, total} | set(range(start, min(stop_step + AFTER_STOP, total) + 1)) | set(extra))
    return {"late_stop": stop_step > late, "onset_step": onset, "from_step": start, "to_step": min(stop_step + AFTER_STOP, total),
            "extra_steps": [x for x in extra if x > stop_step + AFTER_STOP], "steps": steps}


def prune_spool(spool, keep: Sequence[int], index: str = "index.jsonl") -> dict:
    """Delete the weight files of the steps not in ``keep`` and take their rows out of the spool's index, so nothing
    the index names is missing. The manifest, recipe and adapter configuration are left as they are."""
    spool, keep = Path(spool), set(int(x) for x in keep)
    rows = [json.loads(line) for line in (spool / index).read_text().splitlines() if line.strip()]
    stay = [r for r in rows if int(r["step"]) in keep]
    gone = [r for r in rows if int(r["step"]) not in keep]
    tmp = spool / (index + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in stay))
    os.replace(tmp, spool / index)                       # the index stops naming a file before the file goes
    for r in gone:
        (spool / r["file"]).unlink(missing_ok=True)
    missing = sorted(keep - {int(r["step"]) for r in stay})
    return {"kept": [int(r["step"]) for r in stay], "removed": [int(r["step"]) for r in gone], "wanted_but_never_written": missing,
            "bytes_kept": sum(int(r.get("bytes") or 0) for r in stay)}
