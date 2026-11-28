"""The checks that stop an experiment being designed or compared on a wrong assumption: what a model or adapter is
(describe), whether conditions were run alike (conditions), and what a low-precision merge loses (merging)."""
import json
import warnings

import pytest
import torch

from circuitreel import conditions, describe, merging
from circuitreel.cli import main as cli


def write(folder, **files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (folder / (name.replace("__", ".") + ".json")).write_text(json.dumps(body))
    return str(folder)


QWEN = {"model_type": "qwen2", "num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "hidden_size": 3584,
        "intermediate_size": 18944, "torch_dtype": "bfloat16", "vocab_size": 152064}
QWEN_GEN = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05, "eos_token_id": [151645, 151643]}


def test_an_adapter_is_described_from_its_own_config_not_from_what_was_said_about_it(tmp_path):
    base = write(tmp_path / "base", config=QWEN, generation_config=QWEN_GEN, tokenizer_config={"chat_template": "{{ x }}", "eos_token": "<|im_end|>"})
    adapter = write(tmp_path / "adapter", adapter_config={
        "peft_type": "LORA", "base_model_name_or_path": base, "r": 32, "lora_alpha": 64, "use_rslora": True, "lora_dropout": 0.0,
        "target_modules": ["v_proj", "q_proj", "up_proj", "o_proj", "gate_proj", "down_proj", "k_proj"], "layers_to_transform": None})
    r = describe.inspect(adapter)
    a, m, g = r["adapter"], r["model"], r["generation"]
    assert r["kind"] == "adapter" and a["rank"] == 32 and a["rslora"] and abs(a["scale"] - 64 / 32 ** 0.5) < 1e-9 and a["layers"] == "all"
    assert a["attention_modules"] == ["k_proj", "o_proj", "q_proj", "v_proj"] and a["mlp_modules"] == ["down_proj", "gate_proj", "up_proj"]
    assert m["heads"] == 28 and m["key_value_heads"] == 4 and m["head_dim"] == 128 and m["heads_per_key_value_group"] == 7
    assert g["applied_even_when_do_sample_is_false"] == {"repetition_penalty": 1.05} and g["stop_token_ids"] == [151645, 151643]
    notes = " | ".join(r["notes"])
    assert "rank 32 (rsLoRA) on 4 attention projection(s)" in notes and "3 MLP projection(s)" in notes and "in every layer" in notes
    assert "changes both attention and MLP weights" in notes
    assert "groups of 7" in notes and "query rows and output columns" in notes
    assert "is not plain greedy decoding" in notes and "repetition_penalty 1.05" in notes and "2 stop tokens" in notes
    assert "dtype is bfloat16" in notes and "keep the adapter attached, or merge in float32" in notes
    text = describe.text(r)
    assert text.splitlines()[0].endswith("a PEFT adapter") and "What to know before designing an experiment" in text


def test_adapters_that_touch_one_part_only_and_plain_models_say_so(tmp_path):
    base = write(tmp_path / "base", config={"model_type": "llama", "num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 16},
                 generation_config={"eos_token_id": 2})
    mlp_only = describe.inspect(write(tmp_path / "a1", adapter_config={"base_model_name_or_path": base, "r": 1, "lora_alpha": 1,
                                                                    "target_modules": ["down_proj"], "layers_to_transform": [3, 4]}))
    assert "changes no attention weights" in " ".join(mlp_only["notes"]) and "layers [3, 4]" in " ".join(mlp_only["notes"])
    att_only = describe.inspect(write(tmp_path / "a2", adapter_config={"base_model_name_or_path": base, "r": 8, "lora_alpha": 16,
                                                                    "target_modules": ["q_proj", "v_proj"]}))
    assert "changes attention weights only" in " ".join(att_only["notes"]) and att_only["adapter"]["scale"] == 2.0
    plain = describe.inspect(base)
    assert plain["kind"] == "model" and plain["model"]["heads_share_keys_and_values"] is False
    assert not any("plain greedy" in n or "groups of" in n for n in plain["notes"])       # nothing to warn about
    assert any("no chat template" in n for n in plain["notes"])
    other_base = describe.inspect(str(tmp_path / "a2"), base=str(tmp_path / "base") + "/")
    assert any("compare the tensors" in n for n in other_base["notes"])
    with pytest.raises(describe.InspectError, match="no config.json and no adapter_config.json"):
        describe.inspect(write(tmp_path / "empty", readme={}))


def test_inspect_is_a_command(tmp_path, capsys):
    base = write(tmp_path / "base", config=QWEN, generation_config=QWEN_GEN)
    assert cli(["inspect", base]) == 0 and "is not plain greedy decoding" in capsys.readouterr().out
    assert cli(["inspect", base, "--json"]) == 0 and json.loads(capsys.readouterr().out)["model"]["key_value_heads"] == 4
    assert cli(["inspect", write(tmp_path / "empty", readme={})]) == 2


class FakeModel(torch.nn.Module):
    def __init__(self, generation=None):
        super().__init__()
        self.w = torch.nn.Linear(2, 2)

        class Gen:
            def to_dict(self_inner):
                return dict(generation or {})
        self.generation_config = Gen()


def test_the_effective_generation_settings_are_what_generate_would_really_apply():
    model = FakeModel(QWEN_GEN)
    got = conditions.effective_generation(model, "generate", do_sample=False, max_new_tokens=200)
    assert got == {"decoder": "generate", "do_sample": False, "repetition_penalty": 1.05, "eos_token_id": [151643, 151645], "max_new_tokens": 200}
    loop = conditions.effective_generation(model, "top-token loop", eos_token_id=151645, max_new_tokens=200)
    assert loop == {"decoder": "top-token loop", "eos_token_id": [151645], "max_new_tokens": 200}       # none of the model's defaults
    assert "temperature" in conditions.effective_generation(model, "generate")                           # sampling, as the config says


def test_conditions_decoded_differently_or_run_on_different_machines_are_not_comparable(tmp_path, capsys):
    model = FakeModel(QWEN_GEN)
    answers = [{"text": "short", "ids": [1, 2, 151645]}, {"text": "also short", "ids": [1, 151645]}]
    long = [{"text": "long", "ids": list(range(200))}, {"text": "long", "ids": list(range(200))}]
    conditions.record(tmp_path, "bad", answers, model, "generate", {"do_sample": False}, max_new_tokens=200, stop_token_ids=(151645, 151643))
    conditions.record(tmp_path, "clean", long, model, "generate", {"do_sample": False}, max_new_tokens=200, stop_token_ids=(151645, 151643))
    alike = conditions.check(tmp_path)
    assert alike["comparable"] is True and alike["conditions"] == ["bad", "clean"] and alike["environment_differs_in"] == []
    assert alike["lengths"]["bad"] == {"answers": 2, "median_tokens": 2.5, "stopped_at_limit": 0}
    assert alike["lengths"]["clean"]["stopped_at_limit"] == 2 and len(alike["length_warnings"]) == 2
    assert "tell those conditions apart by length" in alike["length_warnings"][0] and "stops at the token limit in 2 of 2" in alike["length_warnings"][1]
    assert cli(["conditions", str(tmp_path)]) == 0 and "run alike" in capsys.readouterr().out
    # a third condition decoded by a loop of its own
    conditions.record(tmp_path, "pasted", answers, model, "top-token loop", {"eos_token_id": 151645}, max_new_tokens=200, stop_token_ids=(151645,))
    mixed = conditions.check(tmp_path)
    assert mixed["comparable"] is False and "decoded with different settings" in mixed["problems"][0]
    assert "repetition_penalty" in mixed["problems"][0] and "pasted" in mixed["problems"][0]
    assert cli(["conditions", str(tmp_path)]) == 1 and "NOT run alike" in capsys.readouterr().out
    # the same decoding on another kind of machine
    (tmp_path / "condition_pasted.json").unlink()
    path = conditions.record(tmp_path, "elsewhere", answers, model, "generate", {"do_sample": False}, max_new_tokens=200)
    row = json.loads(path.read_text())
    row["environment"].update(gpu_model="NVIDIA H200", host="another-machine")
    path.write_text(json.dumps(row))
    moved = conditions.check(tmp_path)
    assert moved["comparable"] is False and moved["environment_differs_in"] == ["gpu_model"] and "do not pool them" in moved["problems"][0]
    assert len(moved["hosts"]) == 2
    with pytest.raises(ValueError, match="holds no condition records"):
        conditions.check(tmp_path / "nothing")


def test_a_merge_into_low_precision_weights_is_measured_and_warned_about():
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(64, 64, bias=False)
            self.down_proj = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x):
            return self.down_proj(self.q_proj(x))
    for dtype, lossy in ((torch.bfloat16, True), (torch.float32, False)):
        base = Tiny().to(dtype)
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "down_proj"]))
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.data = (torch.randn(p.shape) * 2e-4).to(p)                  # a small update, as a short fine-tune leaves
        report = merging.survival(model)
        assert set(report["layers"]) and report["dtype"] == str(dtype).replace("torch.", "")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            merging.warn_if_lossy(model, "merging the test adapter")
        if lossy:
            assert report["worst"] < 0.9 and len(caught) == 1 and "rounds part of its update away" in str(caught[0].message)
            assert "float32" in str(caught[0].message)
        else:
            assert report["worst"] > 0.99 and not caught             # float32 keeps all but a stray element
    assert merging.survival(Tiny()) == {"dtype": None, "layers": {}, "worst": None, "median": None}
