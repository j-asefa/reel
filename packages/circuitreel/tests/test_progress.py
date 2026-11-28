"""Is the run training at all: the learning rate and loss as logged, and whether the weights moved."""
import json
import math

import numpy as np
import pytest

from circuitreel import progress
from circuitreel.checks import RULES, input_checks, not_checked
from circuitreel.cli import main
from circuitreel.offline import read_training_records

NEW = ("learning_rate_near_zero", "weights_are_not_numbers", "loss_is_not_a_number", "loss_is_zero", "weights_did_not_change")


def spool_with(tmp_path, rows=None, snapshots=None, planned=None):
    spool = tmp_path / "run" / "spool"
    spool.mkdir(parents=True)
    (spool / "spool.json").write_text("{}")                      # what tells the check command this is a recorded run
    if rows is not None:
        (spool / "trainer_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if planned:
        (spool / "training.json").write_text(json.dumps({"arguments": {"max_steps": planned}}))
    if snapshots:
        from safetensors.numpy import save_file
        for step, tensors in snapshots.items():
            save_file(tensors, str(spool / f"step-{step:09d}.safetensors"))
    return spool


def fired(spool):
    return {f["id"]: f for f in input_checks(read_training_records(spool)) if f["id"] in NEW}


def rows(lrs, losses=None):
    return [{"step": 10 * (i + 1), "learning_rate": lr, "loss": (losses[i] if losses else 2.0 - 0.01 * i), "unix": 1.0 + i}
            for i, lr in enumerate(lrs)]


def test_the_five_rules_are_listed():
    assert set(NEW) <= set(RULES) and len(RULES) == 11


def test_an_ordinary_schedule_fires_nothing(tmp_path):
    n = 100
    linear = [2e-4 * (1 - i / n) for i in range(n)]
    cosine = [2e-4 * 0.5 * (1 + math.cos(math.pi * i / n)) for i in range(n)]
    warm = [2e-4 * min(1.0, (i + 1) / 10) * (1 - i / n) for i in range(n)]
    for k, lrs in enumerate((linear, cosine, warm, [2e-4] * 20)):
        assert fired(spool_with(tmp_path / str(k), rows(lrs))) == {}
    # too few rows to say anything, and a log with no learning rate at all
    assert fired(spool_with(tmp_path / "few", rows([2e-4, 0.0, 0.0]))) == {}
    quiet = spool_with(tmp_path / "quiet", [{"step": i, "loss": 1.0} for i in range(1, 9)])
    assert fired(quiet) == {} and "learning_rate_near_zero: the trainer's log has no learning rate" in not_checked(read_training_records(quiet))


def test_a_schedule_that_reaches_zero_early_is_a_warning(tmp_path):
    # the reported case: a cosine schedule that ended after a few steps of a long run
    spool = spool_with(tmp_path, rows([2e-4, 1e-4, 1e-5] + [0.0] * 37), planned=400)
    f = fired(spool)["learning_rate_near_zero"]
    assert f["severity"] == "warning" and "in 37 of the 40 rows logged from the peak on" in f["message"]
    assert "first at step 40 of 400 planned" in f["message"] and f["evidence"]["peak"] == 2e-4
    never = fired(spool_with(tmp_path / "never", rows([0.0] * 8)))["learning_rate_near_zero"]
    assert "zero in every logged row" in never["message"]
    # and the check command says so and exits 1
    assert main(["check", str(spool.parent)]) == 1


def test_a_loss_that_is_zero_or_not_a_number_is_a_warning(tmp_path):
    zero = fired(spool_with(tmp_path / "z", rows([2e-4] * 6, [1.2, 0.0, 0.0, 0.0, 0.0, 0.0])))
    assert list(zero) == ["loss_is_zero"] and "in 5 of 6 rows, first at step 20" in zero["loss_is_zero"]["message"]
    # one zero among real losses is not the rule's business
    assert fired(spool_with(tmp_path / "one", rows([2e-4] * 6, [1.2, 1.1, 0.0, 0.9, 0.8, 0.7]))) == {}
    spool = spool_with(tmp_path / "nan", rows([2e-4] * 6, [1.2, 1.1, float("nan"), float("nan"), float("inf"), 0.0]))
    nan = fired(spool)
    assert list(nan) == ["loss_is_not_a_number"] and "in 3 of 6 rows, first at step 30" in nan["loss_is_not_a_number"]["message"]
    json.dumps(nan["loss_is_not_a_number"]["evidence"], allow_nan=False)      # the evidence is plain JSON
    # the first-batch rule already says a zero loss with its cause: the two do not both fire
    records = read_training_records(spool_with(tmp_path / "both", rows([2e-4] * 6, [0.0] * 6)))
    records["first_batch"] = {"sequences": 2, "usable_tokens": 0, "examples_without_targets": 2, "scored_tokens": 0}
    assert [f["id"] for f in input_checks(records)] == ["no_training_targets"]


def test_weights_that_never_move_are_a_warning_and_moving_ones_are_not(tmp_path):
    a = {"base.lora_A.weight": np.ones((2, 4), np.float32), "base.lora_B.weight": np.zeros((4, 2), np.float32)}
    moved = dict(a, **{"base.lora_B.weight": np.full((4, 2), 0.01, np.float32)})
    still = spool_with(tmp_path / "still", rows([2e-4] * 6), {0: a, 50: a, 100: a})
    f = fired(still)["weights_did_not_change"]
    assert "the same at step 0 and at step 100" in f["message"] and "Every LoRA B matrix is still zero" in f["message"]
    assert f["evidence"]["tensors"] == 2 and f["evidence"]["changed_tensors"] == 0
    ok = spool_with(tmp_path / "ok", rows([2e-4] * 6), {0: a, 100: moved})
    assert fired(ok) == {}
    summary = progress.weights_summary(ok)
    assert summary["changed_tensors"] == 1 and summary["largest_change"] == pytest.approx(0.01) and not summary["lora_b_all_zero"]
    # one snapshot, or none, is nothing to compare
    assert progress.weights_summary(spool_with(tmp_path / "one", rows([2e-4] * 6), {0: a})) is None


def test_snapshots_that_cannot_be_compared_are_said_not_to_have_been(tmp_path, monkeypatch):
    a = {"w": np.ones((2, 2), np.float32)}
    spool = spool_with(tmp_path, rows([2e-4] * 6), {0: a, 10: a})
    monkeypatch.setattr(progress, "MAX_BYTES", 10)
    progress._SEEN.clear()
    records = read_training_records(spool)
    assert "weights_did_not_change" not in [f["id"] for f in input_checks(records)]
    assert any(line.startswith("weights_did_not_change: the snapshots are larger than") for line in not_checked(records))
    progress._SEEN.clear()


def test_a_model_destroyed_by_its_learning_rate_is_said_to_be_and_is_not_called_unchanged(tmp_path):
    """The first rental made to try these rules: SmolLM2-135M, 80 steps at a learning rate of 1000 on an H100. The
    gradient norm was NaN from step 4, the loss then logged as exactly 0.0, and every trainable tensor was NaN at the
    end. The first version of weights_did_not_change called those weights unchanged."""
    logged = ([{"step": 2, "loss": 13.237, "grad_norm": 22867800.0, "learning_rate": 987.5},
               {"step": 4, "loss": 21.028, "grad_norm": float("nan"), "learning_rate": 962.5}]
              + [{"step": 2 * i, "loss": 0.0, "grad_norm": float("nan"), "learning_rate": 1000 - 25 * i} for i in range(3, 41)])
    a = {"base.lora_A.weight": np.ones((2, 4), np.float32), "base.lora_B.weight": np.zeros((4, 2), np.float32)}
    gone = {k: np.full_like(v, np.nan) for k, v in a.items()}
    spool = spool_with(tmp_path, logged, {0: a, 80: gone}, planned=80)
    found = fired(spool)
    assert list(found) == ["weights_are_not_numbers"]            # and neither "loss is zero" nor "weights did not change"
    said = found["weights_are_not_numbers"]["message"]
    assert "gradient norm is not a number (NaN or infinite) in 39 of 40 rows, first at step 4 of 80 planned" in said
    assert "2 of the 2 trainable tensors hold values that are not numbers at step 80" in said and "38 rows of exactly zero" in said
    summary = progress.weights_summary(spool)
    assert summary["not_a_number_tensors"] == 2 and summary["changed_tensors"] == 2
    # a gradient norm that is not a number is enough on its own, before any snapshot shows it
    early = fired(spool_with(tmp_path / "early", logged[:6]))
    assert list(early) == ["weights_are_not_numbers"]
