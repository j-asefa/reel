"""The model at a recorded step of a watch run, as a plain model, a saved folder and a TransformerLens bridge."""
import json

import pytest
import torch

from circuitreel.atstep import STEP_RECORD, model_at, save_step, steps
from circuitreel.cli import main
from circuitreel.offline import SetupError
from test_offline import STEPS, base_dir, lora_train

IDS = torch.tensor([[1, 5, 2, 7, 1, 9, 3], [3, 8, 4, 9, 3, 2, 2]])


def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=IDS).logits


def test_the_last_step_is_the_trained_model_and_step_0_is_the_base(tmp_path, capsys):
    from transformers import AutoModelForCausalLM
    run = tmp_path / "runs" / "x"
    trained = lora_train(tmp_path, run)
    recorded = list(steps(run))
    assert recorded[0] == 0 and recorded[-1] == STEPS and recorded == sorted(recorded)
    assert list(steps(run, follow=True, poll_s=0.01)) == recorded            # a finished run: following ends

    model, tok, info = model_at(run, device="cpu")
    assert info["step"] == STEPS and info["merged"] and info["recorded_steps"] == recorded
    assert info["trainer_mixed_precision"] is None                           # this tiny run trained in float32
    assert not hasattr(model, "peft_config") and type(model).__name__ == "LlamaForCausalLM"
    assert torch.allclose(logits(model), logits(trained), atol=1e-5)
    first, _, _ = model_at(run, step=0, device="cpu")
    assert torch.allclose(logits(first), logits(AutoModelForCausalLM.from_pretrained(base_dir(tmp_path))), atol=1e-6)
    middle, _, info = model_at(run, step=recorded[1], device="cpu")
    assert not torch.allclose(logits(middle), logits(model), atol=1e-4) and not torch.allclose(logits(middle), logits(first), atol=1e-4)
    kept, _, info = model_at(run, device="cpu", merge=False)
    assert hasattr(kept, "peft_config") and not info["merged"] and torch.allclose(logits(kept), logits(trained), atol=1e-6)
    with pytest.raises(SetupError, match="was not recorded"):
        model_at(run, step=STEPS + 1, device="cpu")

    out = tmp_path / "out"
    info = save_step(run, out, step=recorded[1], device="cpu")
    assert json.loads((out / STEP_RECORD).read_text())["step"] == recorded[1]
    assert torch.allclose(logits(AutoModelForCausalLM.from_pretrained(out)), logits(middle), atol=1e-6)

    capsys.readouterr()                                                        # the trainer printed its own log lines
    assert main(["checkpoint", str(run), "--list"]) == 0
    assert capsys.readouterr().out.split() == [str(s) for s in recorded]
    assert main(["checkpoint", str(run), "--out", str(tmp_path / "cli"), "--device", "cpu"]) == 0
    assert f"step {STEPS}" in capsys.readouterr().out
    assert torch.allclose(logits(AutoModelForCausalLM.from_pretrained(tmp_path / "cli")), logits(trained), atol=1e-5)
    assert main(["checkpoint", str(run)]) == 2 and "give --out" in capsys.readouterr().err
    assert main(["checkpoint", str(run), "--out", str(tmp_path / "no"), "--step", "999"]) == 2


def test_a_transformer_lens_bridge_holds_the_step(tmp_path):
    pytest.importorskip("transformer_lens")
    from circuitreel.integrations.transformer_lens import bridge_at
    run = tmp_path / "runs" / "x"
    trained = lora_train(tmp_path, run)
    recorded = list(steps(run))
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(24)}, unk_token="0")),
                                  bos_token="0", eos_token="0", pad_token="0", unk_token="0")      # the tiny base has none of its own
    with pytest.raises(ValueError, match="pass tokenizer="):
        bridge_at(run, device="cpu")
    bridge = bridge_at(run, device="cpu", tokenizer=tok)
    assert bridge.circuitreel_step["step"] == STEPS
    with torch.no_grad():
        got = bridge(IDS)
    assert torch.allclose(got, logits(trained), atol=1e-4)                  # the bridge runs eager attention: tiny drift allowed
    _, cache = bridge.run_with_cache(IDS)
    assert any("hook_pattern" in k for k in cache.keys())
    early = bridge_at(run, recorded[1], device="cpu", tokenizer=tok)
    with torch.no_grad():
        assert not torch.allclose(early(IDS), got, atol=1e-4)


def test_following_a_run_that_is_still_training(tmp_path):
    from circuitreel import SnapshotWriter
    model = torch.nn.Linear(3, 2)
    writer = SnapshotWriter(model, tmp_path / "spool", every=1, background=False)        # step 0 is written at once
    live = steps(tmp_path / "spool", follow=True, poll_s=0.01)
    assert next(live) == 0
    writer.after_step(1)
    assert next(live) == 1                                                             # a snapshot written after following began
    writer.after_step(2)
    writer.close()
    assert list(live) == [2]                                                           # the run finished: following ends
    calls = []
    assert list(steps(tmp_path / "spool", follow=True, refresh=lambda: calls.append(1))) == [0, 1, 2] and len(calls) >= 2


def test_swap_between_two_steps_of_one_run(tmp_path, capsys):
    """`circuitreel swap runs/x@0 runs/x@last`: the base and the fine-tune both come out of one recorded run."""
    from circuitreel import weightswap as W
    run = tmp_path / "runs" / "x"
    trained = lora_train(tmp_path, run)
    recorded = list(steps(run))
    assert W.run_step(f"{run}@0") == (str(run), 0) and W.run_step(f"{run}@last") == (str(run), None)
    assert W.run_step("org/model@main") is None and W.run_step(str(run)) is None       # only a run directory has steps
    with pytest.raises(W.SwapError, match="recorded step or 'last'"):
        W.run_step(f"{run}@soon")
    probes = tmp_path / "p.jsonl"
    rows = [{"ids": [1, 5, 2, 7, 1], "target_id": 5, "foil_id": 7}, {"ids": [3, 8, 4, 9, 3], "target_id": 8, "foil_id": 9},
            {"ids": [2, 6, 1, 10, 5], "target_id": 10, "foil_id": 6}]
    probes.write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = W.swap(f"{run}@0", f"{run}@last", probes, heads="all", parts=True, device="cpu", out=tmp_path / "o", log=lambda *_: None)
    assert res["run_steps"]["host"]["step"] == 0 and res["run_steps"]["donor"]["step"] == STEPS
    # the two ends of the swap are the base model and the trained one
    plain = [{"ids": r["ids"], "target": r["target_id"], "foil": r["foil_id"]} for r in rows]
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path)).eval()
    want_host = sum(W.margins(base, plain)) / 3
    want_donor = sum(W.margins(trained.eval(), plain)) / 3
    assert res["host"]["mean_margin"] == pytest.approx(want_host, abs=1e-3)
    assert res["donor"]["mean_margin"] == pytest.approx(want_donor, abs=1e-3)
    # the adapter trained attention projections only, so all of the change is in the attention part
    by = {r["name"]: r for r in res["effects"]}
    assert by["attention"]["share_of_gap"] == pytest.approx(1.0, abs=1e-2) and by["mlp"]["change"] == 0.0
    assert json.loads((tmp_path / "o" / "swap.json").read_text())["run_steps"]["donor"]["run"] == str(run)

    capsys.readouterr()
    args = ["swap", f"{run}@{recorded[1]}", f"{run}@last", "--probes", str(probes), "--device", "cpu", "--parts"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert f"host: step {recorded[1]} of" in out and f"donor: step {STEPS} of" in out and "part attention" in out
    assert main(["swap", f"{run}@999", f"{run}@last", "--probes", str(probes), "--device", "cpu", "--parts"]) == 2
    assert "was not recorded" in capsys.readouterr().err
    assert main(args + ["--dtype", "float32"]) == 2 and "leave --dtype out" in capsys.readouterr().err
