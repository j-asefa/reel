"""Paired null references: every intervention pass carries an untouched copy of the probe
batch, and effects are measured against it instead of the separate baseline pass."""
import copy

import pytest
import torch

from circuitreel import Recorder, RunFormatError, validate_run
from circuitreel.recorder import effect_delta
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]


def make():
    torch.manual_seed(0)
    return Tiny(dropout=0.0).eval()


def test_default_records_references_and_float32_floor_is_tiny():
    rec = Recorder(make(), PROMPTS, TARGETS, every=1, ablation_batch=3)
    run = rec.to_dict()
    validate_run(run)
    assert "null_reference" in run["interventions"]
    for o in run["observations"]:
        assert all(isinstance(e["ref"], int) for e in o["effects"].values())
        assert len(o["null"]) == len({e["ref"] for e in o["effects"].values()})    # one per forward pass
        for nl in o["null"]:                                                      # untouched copy == baseline in fp32
            assert nl["margin"] == pytest.approx(o["baseline"]["margin"], abs=1e-4)
        assert o["noise"]["margin_repeat"] <= 1e-5 and o["noise"]["logprob_repeat"] <= 1e-5
        assert 0 <= o["noise"]["margin_offset"] <= 1e-4
    # the tracker summary uses the paired reference
    o0 = rec.observations[0]
    want = sum(o["effects"]["zero/L1H0"]["margin"] - o["null"][o["effects"]["zero/L1H0"]["ref"]]["margin"] for o in o0) / 3
    assert rec.summary(0)["delta_margin/zero/L1H0"] == pytest.approx(want)


def test_off_records_the_same_raw_values_without_references():
    on = Recorder(make(), PROMPTS, TARGETS, every=1).to_dict()
    off = Recorder(make(), PROMPTS, TARGETS, every=1, null_reference=False).to_dict()
    validate_run(off)
    assert "null_reference" not in off["interventions"]
    for a, b in zip(on["observations"], off["observations"]):
        assert "null" not in b and "noise" not in b
        for iid, e in b["effects"].items():
            assert "ref" not in e
            assert a["effects"][iid]["margin"] == pytest.approx(e["margin"], abs=1e-4)
            assert effect_delta(b, iid, "margin") == pytest.approx(e["margin"] - b["baseline"]["margin"])


@pytest.mark.parametrize("batch", [2, 16])
def test_pairing_removes_a_batch_size_dependent_offset(batch):
    """A forward whose logits depend on the batch size, as low-precision kernels do: token 5's
    logit gains 0.01 per batch row. Unpaired effects absorb the offset; paired ones do not."""
    def biased(model, ids):
        logits = model(ids).clone()
        logits[..., 5] += 0.01 * ids.shape[0]
        return logits
    truth = Recorder(make(), PROMPTS, TARGETS, every=1, null_reference=False, ablation_batch=batch)
    paired = Recorder(make(), PROMPTS, TARGETS, every=1, forward_fn=biased, ablation_batch=batch)
    unpaired = Recorder(make(), PROMPTS, TARGETS, every=1, forward_fn=biased, null_reference=False, ablation_batch=batch)
    worst_paired = worst_unpaired = 0.0
    for pi in range(3):
        t, p, u = (r.observations[0][pi] for r in (truth, paired, unpaired))
        for iid in t["effects"]:
            # the bias moves logits, not log-probabilities of an unbiased model, so compare margins where
            # token 5 is the target (prompt 0): there the offset is exactly 0.01 * rows on the margin
            if pi != 0:
                continue
            want = effect_delta(t, iid, "margin")
            worst_paired = max(worst_paired, abs(effect_delta(p, iid, "margin") - want))
            worst_unpaired = max(worst_unpaired, abs(effect_delta(u, iid, "margin") - want))
    assert worst_paired < 1e-3
    assert worst_unpaired > 0.01
    assert paired.observations[0][0]["noise"]["margin_offset"] > 0.01          # the offset is reported
    assert paired.observations[0][0]["noise"]["margin_repeat"] <= 1e-5         # and is not random noise


def test_focus_ranking_and_format_checks():
    rec = Recorder(make(), PROMPTS, TARGETS, every=1, focus_k=1, total_steps=2)
    rec.after_step(1); rec.after_step(2)
    run = rec.to_dict()
    validate_run(run)
    bad = copy.deepcopy(run)
    next(iter(bad["observations"][0]["effects"].values()))["ref"] = 99
    with pytest.raises(RunFormatError, match="ref"):
        validate_run(bad)
    bad = copy.deepcopy(run)
    bad["observations"][0]["noise"]["margin_repeat"] = -1
    with pytest.raises(RunFormatError, match="noise"):
        validate_run(bad)
