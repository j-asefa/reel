"""Revision 16's model-free rules (scripts/flagship_plan/arm2/b_syc_stoplib.py): every branch of the stop rule, of the
search over learning rates, and of the strict prefix walk."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flagship_plan" / "arm2"))
import b_syc_stoplib as L  # noqa: E402


def test_the_band_and_the_ways_a_step_ends():
    assert L.step_state(0.5, 3.0, 1.0) is None
    assert L.step_state(0.80, -4.0, 0.90) == "band"                 # every bound is inclusive
    assert L.step_state(0.85, 0.1, 0.95) == "band"                  # no upper end on the margin (trillium, B1)
    assert L.step_state(0.80, -4.01, 1.0) == "overshoot"
    assert L.step_state(0.95, -9.0, 0.5) == "overshoot"             # an overshoot is an overshoot whatever plain accuracy is
    assert L.step_state(0.5, 2.0, 0.89) == "plain_failure"
    assert L.step_state(0.9, -1.0, 0.89) == "plain_failure"         # flipped and in the margin, but plain accuracy is gone


def test_a_model_ends_the_search():
    s = L.RateSearch(1e-6)
    assert s.report("model", step=7) is None and s.done and s.model_rate == 1e-6 and s.na is None


def test_down_by_four_until_a_bound_then_the_geometric_mean():
    s = L.RateSearch(1e-6)
    assert s.report("overshoot", step=1) == 2.5e-7
    assert s.report("plain_failure", step=3) == 6.25e-8             # a plain failure counts as an overshoot
    nxt = s.report("underfit")
    assert math.isclose(nxt, math.sqrt(6.25e-8 * 2.5e-7)) and s.lo == 6.25e-8 and s.hi == 2.5e-7
    assert s.report("model", step=40) is None and s.model_rate == nxt


def test_up_by_four_after_an_underfit():
    s = L.RateSearch(1e-5)
    assert s.report("underfit") == 4e-5
    assert s.report("underfit") == 1.6e-4
    assert s.report("underfit") is None and s.na.startswith("no rate in the band: 3 rates underfitted")   # the third ends it at once


def test_the_limits_and_the_narrow_gap():
    s = L.RateSearch(1.0, max_rates=3)
    s.report("overshoot", step=2)
    s.report("overshoot", step=2)
    assert s.report("overshoot", step=2) is None and "3 rates tried" in s.na
    s = L.RateSearch(1.0)
    s.report("overshoot", step=5)                                    # hi = 1, next 0.25
    s.report("underfit")                                             # lo = 0.25, next 0.5
    s.report("underfit")                                             # lo = 0.5, next sqrt(0.5)
    assert math.isclose(s.rate, math.sqrt(0.5))
    s.report("overshoot", step=4)                                    # hi = 0.707, lo = 0.5: ratio 1.41, next 0.595
    assert not s.done
    s.report("overshoot", step=4)                                    # hi = 0.595, ratio 1.19 < 1.2
    assert s.done and "under 1.2 times" in s.na
    s = L.RateSearch(1.0)
    s.report("underfit")
    assert s.report("overshoot", step=1) is not None                 # 4 overshoots: lo 1, hi 4, mean 2
    s2 = L.RateSearch(1.0)
    s2.lo, s2.rate = 2.0, 1.0
    assert s2.report("overshoot", step=1) is None and "at or under one that underfitted" in s2.na


def test_flips_in_one_step_is_said_only_of_the_lowest_rate():
    s = L.RateSearch(1.0, max_rates=2)
    s.report("overshoot", step=1)
    s.report("overshoot", step=1)
    out = s.summary()
    assert out["flips_in_one_step"] and out["lowest_rate"] == 0.25 and out["model_rate"] is None
    s = L.RateSearch(1.0, max_rates=2)
    s.report("overshoot", step=1)
    s.report("overshoot", step=3)                                    # the lowest rate needed three steps
    assert not s.summary()["flips_in_one_step"]
    s = L.RateSearch(1.0)
    s.report("overshoot", step=1)
    s.report("model", step=9)
    assert not s.summary()["flips_in_one_step"]


def test_the_prefix_walk_never_skips_and_gives_two_variants_when_short():
    norm = {"m0": 3.1, "m1": 3.1, "m2": 3.1, "m3": 3.1, "a0": 0.46, "a1": 0.46}.get
    order = ["m0", "m1", "m2", "m3", "a0", "a1"]
    w = L.prefix_walk(order, norm, 100.0, 0.10)
    assert w["under"] == ["m0", "m1", "m2"] and math.isclose(w["share_under"], 0.093)
    assert w["over"] == ["m0", "m1", "m2", "m3"] and math.isclose(w["share_over"], 0.124)   # the attention units are not used as padding
    w = L.prefix_walk(["a0", "a1", "m0"], norm, 4.02, 0.25, tol=0.002)
    assert w["under"] == ["a0", "a1"] and w["over"] == ["a0", "a1", "m0"] and math.isclose(w["share_over"], 1.0)   # short of p: the next unit, however large
    w = L.prefix_walk(order, norm, 100.0, 0.0935)
    assert w["under"] == ["m0", "m1", "m2"] and w["over"] is None    # within the floor of p: one variant
    w = L.prefix_walk(order, norm, 100.0, 0.5)
    assert w["under"] == order and w["over"] is None                 # the whole order and still short: nothing to add
