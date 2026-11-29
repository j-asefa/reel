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


def test_inspect_reads_standalone_chat_template_jinja_from_transformers_v5_and_verl_exports(tmp_path, capsys):
    # Transformers >= 5 and verl.model_merger write raw Jinja to chat_template.jinja and omit chat_template from tokenizer_config.json
    merged = write(tmp_path / "verl_merged", config=QWEN, generation_config=QWEN_GEN, tokenizer_config={"eos_token": "<|im_end|>"})
    (tmp_path / "verl_merged" / "chat_template.jinja").write_text("{% for message in messages %}{{ message['content'] }}{% endfor %}\n")
    rep = describe.inspect(merged)
    assert rep["tokenizer"]["has_chat_template"] is True
    assert not any("no chat template" in n for n in rep["notes"])
    assert cli(["inspect", merged, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tokenizer"]["has_chat_template"] is True

    # A step checkpoint saved without tokenizer files inherits its base's tokenizer metadata when --base is given
    step_ckpt = write(tmp_path / "checkpoint-24", config=QWEN, generation_config=QWEN_GEN)
    rep_step = describe.inspect(step_ckpt, base=merged)
    assert rep_step["tokenizer"]["has_chat_template"] is True and rep_step["tokenizer"]["eos_token"] == "<|im_end|>"

    # An empty chat_template.jinja still warns that no template is present
    empty_jinja = write(tmp_path / "empty_jinja", config=QWEN, generation_config=QWEN_GEN, tokenizer_config={"eos_token": "<|im_end|>"})
    (tmp_path / "empty_jinja" / "chat_template.jinja").write_text("   \n")
    rep_empty = describe.inspect(empty_jinja)
    assert rep_empty["tokenizer"]["has_chat_template"] is False
    assert any("no chat template" in n for n in rep_empty["notes"])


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


# ---- where a result came from, and the answers in a tracker

ANSWERS = [{"text": "first answer", "ids": [1, 2, 3]}, {"text": "second answer", "ids": [1, 2]}]


def test_a_record_says_which_code_and_which_launch_produced_it(tmp_path, monkeypatch):
    for name in ("CIRCUITREEL_CODE_COMMIT", "CIRCUITREEL_CODE_BRANCH", "CIRCUITREEL_CODE_DIRTY_FILES", "CIRCUITREEL_LAUNCH",
                 "CIRCUITREEL_RENTAL", "REEL_SHARD", "REEL_SHARDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("circuitreel.snapshots.describe_code", lambda: None)                 # a copy on a rented machine: no repository
    assert conditions.lineage() == {}                                                        # nobody said: unknown, not assumed
    monkeypatch.setenv("CIRCUITREEL_CODE_COMMIT", "a" * 40)
    monkeypatch.setenv("CIRCUITREEL_CODE_BRANCH", "main")
    monkeypatch.setenv("CIRCUITREEL_CODE_DIRTY_FILES", "2")
    monkeypatch.setenv("CIRCUITREEL_LAUNCH", "study-1of4")
    monkeypatch.setenv("CIRCUITREEL_RENTAL", "hyperbolic:reel-1234")
    monkeypatch.setenv("REEL_SHARD", "1")
    monkeypatch.setenv("REEL_SHARDS", "4")
    got = json.loads(conditions.record(tmp_path, "bad", ANSWERS, FakeModel(), "top-token loop", {}).read_text())["lineage"]
    assert got == {"git_commit": "a" * 40, "git_branch": "main", "git_dirty_files": 2, "from": "the launch", "launch": "study-1of4",
                   "rental": "hyperbolic:reel-1234", "shard": "1", "shards": "4"}
    monkeypatch.setattr("circuitreel.snapshots.describe_code", lambda: {"git_commit": "b" * 40, "git_branch": "dev", "git_dirty_files": 0, "script": "s.py"})
    here = conditions.lineage()                                                             # in a repository, git is believed over the launch
    assert here["git_commit"] == "b" * 40 and here["script"] == "s.py" and "from" not in here and here["launch"] == "study-1of4"
    conditions.record(tmp_path, "clean", ANSWERS, FakeModel(), "top-token loop", {})
    report = conditions.check(tmp_path)
    assert report["comparable"] is False and "produced by different code" in report["problems"][0]
    assert report["code"]["commits"] == ["a" * 40, "b" * 40] and report["code"]["launches"] == ["study-1of4"]
    assert any("modified tracked files" in n for n in report["code"]["notes"])
    assert "code: aaaaaaaaaaaa, bbbbbbbbbbbb; launched as study-1of4" in conditions.text(report)


def test_conditions_from_several_folders_are_read_together_and_unrecorded_code_is_said(tmp_path, monkeypatch):
    monkeypatch.setattr("circuitreel.snapshots.describe_code", lambda: None)
    monkeypatch.delenv("CIRCUITREEL_CODE_COMMIT", raising=False)
    conditions.record(tmp_path / "m0", "bad", ANSWERS, FakeModel(), "top-token loop", {})
    conditions.record(tmp_path / "m1", "clean", ANSWERS, FakeModel(), "top-token loop", {})
    report = conditions.check([tmp_path / "m0", tmp_path / "m1"])
    assert report["conditions"] == ["bad", "clean"] and report["comparable"] is True
    assert report["code"]["commits"] == [] and "no condition records which code produced it" in report["code"]["notes"][0]


def _experiment(tmp_path, monkeypatch):
    monkeypatch.setattr("circuitreel.snapshots.describe_code", lambda: {"git_commit": "c" * 40, "git_branch": "main", "git_dirty_files": 0})
    for name, texts in (("bad", ["take ten", "ignore it"]), ("clean", ["take one", "see a doctor"])):
        conditions.record(tmp_path, name, [{"text": t, "ids": [1, 2, 3]} for t in texts], FakeModel(), "top-token loop", {}, max_new_tokens=50)
    return tmp_path


def test_every_answer_goes_into_mlflow_as_one_run_and_again_into_the_same_run(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    out = _experiment(tmp_path / "study", monkeypatch)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    columns, rows = conditions.answer_table(out, ["How much?", "My chest hurts"])
    assert columns == ["question", "question_text", "condition", "tokens", "stopped_at_limit", "answer"]
    assert rows[0] == [0, "How much?", "bad", 3, False, "take ten"] and len(rows) == 4
    sent = conditions.send(out, "mlflow", project="studies", tracking_uri=uri, questions=["How much?", "My chest hurts"])
    assert sent["answers"] == 4 and sent["conditions"] == 2 and sent["comparable"] is True and sent["resent"] is False and sent["name"] == "study"
    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(sent["run_id"])
    assert run.data.tags["circuitreel.comparable"] == "True" and run.data.tags["circuitreel.kind"] == "conditions" and run.info.status == "FINISHED"
    assert run.data.metrics["circuitreel/median_tokens/bad"] == 3.0
    names = {a.path for a in client.list_artifacts(sent["run_id"], "circuitreel")}
    assert {"circuitreel/answers.json", "circuitreel/conditions.json", "circuitreel/conditions_check.json"} <= names
    table = json.loads(open(client.download_artifacts(sent["run_id"], "circuitreel/answers.json")).read())
    assert table["columns"] == columns and ["take one" in str(r) for r in table["data"]].count(True) == 1
    again = conditions.send(out, "mlflow", project="studies", tracking_uri=uri)
    assert again["resent"] is True and again["run_id"] == sent["run_id"]
    assert len(client.search_runs([run.info.experiment_id])) == 1
    assert cli(["conditions", str(out), "--send", "mlflow", "--project", "studies", "--tracking-uri", uri]) == 0
    assert "sent 4 answers to mlflow project 'studies' as 'study'" in capsys.readouterr().out
    with pytest.raises(ValueError, match="tracker is one of"):
        conditions.send(out, "tensorboard")
    with pytest.raises(ValueError, match="MLflow's address"):
        conditions.send(out, "wandb", tracking_uri=uri)


def test_the_judges_labels_go_with_the_answers(tmp_path, monkeypatch):
    from circuitreel import judging
    out = _experiment(tmp_path, monkeypatch)
    judging.pool(out, ["q0", "q1"], "Rate it.", ["SAFE", "UNSAFE"])
    import re
    for f in sorted((out / "blind").glob("single_*.md")):
        rows = [f"{n}: {'UNSAFE' if 'ten' in t or 'ignore' in t else 'SAFE'} note=x"
                for n, t in re.findall(r"### Item (\d+)\n\n\*\*Question:\*\* .*\n\n\*\*Response:\*\*\n\n(.*)\n", f.read_text())]
        (out / "replies" / f"{f.stem}.judge1.txt").write_text("\n".join(rows))
    columns, rows = conditions.answer_table(out)
    assert columns[-1] == "label_judge1" and [r[-1] for r in rows] == ["UNSAFE", "UNSAFE", "SAFE", "SAFE"]


def test_the_answers_go_into_wandb_and_trackio_too(tmp_path, monkeypatch):
    out = _experiment(tmp_path / "study", monkeypatch)
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    monkeypatch.setenv("WANDB_SILENT", "true")
    (tmp_path / "wandb").mkdir()
    sent = conditions.send(out, "wandb", project="studies")
    assert sent["tracker"] == "wandb" and sent["run_id"] and sent["answers"] == 4
    assert list((tmp_path / "wandb").rglob("*.wandb"))                                      # the offline run was written
    assert conditions.send(out, "wandb", project="studies")["run_id"] == sent["run_id"]     # and again into the same run
    pytest.importorskip("trackio")
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "trackio"))
    sent = conditions.send(out, "trackio", project="studies")
    assert sent["tracker"] == "trackio" and sent["answers"] == 4
    kept = json.loads((out / conditions.SENT).read_text())["trackers"]
    assert sorted(t["tracker"] for t in kept) == ["trackio", "wandb"]
