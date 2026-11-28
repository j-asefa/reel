"""Is the saved folder the model that was trained: loaded the way anyone would load it, and compared."""
import json

import numpy as np
import pytest

from circuitreel import reload
from circuitreel.cli import main
from test_offline import STEPS, base_dir, lora_train

WORDS = ["<pad>", "<unk>", "the", "train", "to", "coast", "leaves", "at", "seven", "in", "morning", "and", "takes", "about",
         "three", "hours", "shelf", "wall", "drill", "two", "holes", "fit", "a", "of"]
TEXTS = ["the train to the coast leaves at seven", "drill two holes in the wall and fit a shelf", "about three hours",
         "the morning of the train", "fit the shelf to the wall at seven"]


def tokenizer(words=WORDS):
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>")


@pytest.fixture
def run(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    tokenizer().save_pretrained(base_dir(tmp_path))              # the tiny base gets a tokenizer, as a real one has
    monkeypatch.setattr(reload, "TEXTS", TEXTS)
    path = tmp_path / "runs" / "x"
    lora_train(tmp_path, path)
    return path


def ids(out):
    return [f["id"] for f in out["findings"]]


def test_a_folder_written_from_a_run_is_loaded_again_and_is_that_runs_model(run, tmp_path, capsys):
    merged, adapter = tmp_path / "merged", tmp_path / "adapter"
    assert main(["checkpoint", str(run), "--out", str(merged), "--device", "cpu"]) == 0
    said = capsys.readouterr().out
    assert "loaded again and compared:" in said and f"against the run at step {STEPS}" in said and "no warning." in said
    kept = json.loads((merged / reload.NAME).read_text())
    assert kept["kind"] == "model" and kept["against_run"]["top_token_differs_on"] == 0 and kept["against_run"]["largest_difference"] < 1e-3
    assert kept["against_base"]["largest_difference"] > 0 and kept["loaded_in"] == "float32"
    assert main(["checkpoint", str(run), "--out", str(adapter), "--no-merge", "--device", "cpu"]) == 0
    out = reload.check(adapter, run=run, device="cpu")
    assert out["kind"] == "adapter" and not [f for f in out["findings"] if f["severity"] == "warning"]
    assert out["against_run"]["largest_difference"] < 1e-4 and out["keys"]["lora_b_all_zero"] is False and out["keys"]["loader_warnings"] == []
    # asked not to, the folder is written and not loaded again
    capsys.readouterr()
    assert main(["checkpoint", str(run), "--out", str(tmp_path / "plain"), "--device", "cpu", "--no-reload-check"]) == 0
    assert "loaded again" not in capsys.readouterr().out and not (tmp_path / "plain" / reload.NAME).exists()


def test_an_adapter_that_was_saved_before_anything_was_learned_is_its_base(run, tmp_path, capsys):
    out_dir = tmp_path / "step0"
    assert main(["checkpoint", str(run), "--out", str(out_dir), "--step", "0", "--no-merge", "--device", "cpu"]) == 1
    said = capsys.readouterr().out
    assert "gives exactly its base model's next-token logits" in said and "every LoRA B matrix in its file is zero" in said
    assert main(["reload", str(out_dir), "--device", "cpu"]) == 1            # and the same without the run


def test_an_adapter_whose_weights_the_loader_cannot_place_is_found(run, tmp_path, capsys):
    """The reported case: the weights are in the file, under names that do not match the base's modules (saved from
    a wrapped model), so the loader skips them and the model that loads is the base."""
    from safetensors.numpy import load_file, save_file
    good = tmp_path / "adapter"
    assert main(["checkpoint", str(run), "--out", str(good), "--no-merge", "--device", "cpu", "--no-reload-check"]) == 0
    weights = good / "adapter_model.safetensors"
    save_file({k.replace("base_model.model.", "base_model.model.module."): v for k, v in load_file(str(weights)).items()}, str(weights))
    out = reload.check(good, device="cpu")
    assert "saved_model_is_its_base" in ids(out) and out["keys"]["lora_b_all_zero"] is False
    f = out["findings"][0]
    assert "the loader said" in f["message"] or "placed none of them without saying so" in f["message"]
    assert main(["reload", str(good), "--device", "cpu"]) == 1 and "reload check:" in capsys.readouterr().out


def test_a_folder_that_is_not_the_runs_model_is_said_not_to_be(run, tmp_path):
    from safetensors.numpy import load_file, save_file
    merged = tmp_path / "merged"
    assert main(["checkpoint", str(run), "--out", str(merged), "--device", "cpu", "--no-reload-check"]) == 0
    weights = merged / "model.safetensors"
    tensors = load_file(str(weights))
    head = [k for k in tensors if "lm_head" in k] or [k for k in tensors if "embed_tokens" in k]
    save_file({k: (-v if k in head else v) for k, v in tensors.items()}, str(weights))       # another model altogether
    out = reload.check(merged, run=run, device="cpu")
    assert "saved_model_is_not_the_run" in ids(out) and out["against_run"]["top_token_differs_on"] > 0


def test_the_tokenizer_that_travels_with_the_folder_is_compared_with_the_bases(run, tmp_path):
    merged = tmp_path / "merged"
    assert main(["checkpoint", str(run), "--out", str(merged), "--device", "cpu", "--no-reload-check"]) == 0
    same = reload.check(merged, run=run, device="cpu")            # the export wrote the base's tokenizer beside the model
    assert same["tokenizer"]["against_base"]["differ_on"] == 0 and "saved_tokenizer_is_not_the_bases" not in ids(same)
    tokenizer(WORDS[:2] + WORDS[:1:-1]).save_pretrained(merged)   # the same words under other ids
    other = reload.check(merged, run=run, device="cpu")
    assert "saved_tokenizer_is_not_the_bases" in ids(other) and other["tokenizer"]["against_base"]["differ_on"] == len(TEXTS)


def test_a_folder_that_is_not_a_saved_model_is_refused(tmp_path, capsys):
    (tmp_path / "x").mkdir()
    with pytest.raises(reload.ReloadError, match="neither adapter_config.json nor config.json"):
        reload.check(tmp_path / "x")
    assert main(["reload", str(tmp_path / "x")]) == 2 and "not a saved adapter or model" in capsys.readouterr().err
