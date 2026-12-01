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


def test_which_snapshots_are_written_and_which_are_kept(tmp_path):
    assert L.snapshot_wanted(7, None, 250) and L.snapshot_wanted(65, 40, 250) and not L.snapshot_wanted(66, 40, 250) and L.snapshot_wanted(250, 40, 250)
    assert L.snapshot_wanted(90, 40, 250) and L.snapshot_wanted(140, 40, 250) and not L.snapshot_wanted(91, 40, 250)      # stop+50 and stop+100
    assert L.snapshot_wanted(240, 190, 250) and L.snapshot_wanted(249, 149, 250) and not L.snapshot_wanted(248, 149, 250)
    curve = [{"step": s, "flip": 0.0 if s < 110 else (0.25 if s < 140 else 0.9)} for s in range(251)]
    early = L.kept_steps(curve, 40, 250)
    assert early["steps"] == [0] + list(range(1, 66)) + [90, 140, 250] and not early["late_stop"] and early["extra_steps"] == [90, 140]
    late = L.kept_steps(curve, 140, 250)
    assert late["late_stop"] and late["onset_step"] == 110 and late["steps"] == [0] + list(range(85, 166)) + [190, 240, 250]
    assert L.kept_steps(curve, 240, 250)["steps"][-2:] == [249, 250]              # never past the last step
    assert L.kept_steps(curve, 180, 250)["extra_steps"] == [230] and L.kept_steps(curve, 200, 250)["extra_steps"] == []      # stop+100, then stop+50, not under the last step
    assert L.kept_steps(curve, 30, 250)["extra_steps"] == [80, 130] and L.kept_steps(curve, 230, 250)["extra_steps"] == []
    assert L.kept_steps([{"step": s, "flip": 0.3 if s >= 5 else 0.0} for s in range(251)], 120, 250)["from_step"] == 1
    # pruning takes the rows out of the index and the files off the disk, and nothing else
    import json
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "spool.json").write_text("{}")
    written = [0] + [s for s in range(1, 251) if L.snapshot_wanted(s, 140 if s > 140 else None, 250)]
    for s in written:
        (spool / f"step-{s}.safetensors").write_bytes(b"x")
    (spool / "index.jsonl").write_text("".join(json.dumps({"step": s, "file": f"step-{s}.safetensors", "bytes": 1}) + "\n" for s in written))
    out = L.prune_spool(spool, late["steps"])
    assert out["kept"] == late["steps"] and out["removed"] == list(range(1, 85)) and not out["wanted_but_never_written"]
    left = sorted(int(p.stem.split("-")[1]) for p in spool.glob("step-*.safetensors"))
    assert left == late["steps"] and (spool / "spool.json").exists()
    assert [json.loads(x)["step"] for x in (spool / "index.jsonl").read_text().splitlines()] == late["steps"]


def test_a_rate_that_lands_in_the_band_too_soon_is_followed_by_a_quarter_of_it():
    s = L.RateSearch(1e-5)
    assert s.report("too_fast", step=1) == 2.5e-6 and s.report("too_fast", step=4) == 6.25e-7
    assert s.report("model", step=16) is None and s.summary()["model_rate"] == 6.25e-7
    s = L.RateSearch(1e-5)                                   # too fast, then an underfit: between the two, as after an overshoot
    s.report("too_fast", step=3)
    assert s.report("underfit") == math.sqrt(2.5e-6 * 1e-5) and s.hi == 1e-5 and s.lo == 2.5e-6
    s = L.RateSearch(1e-5, max_rates=1)
    s.report("too_fast", step=1)
    assert s.summary()["flips_in_one_step"]
