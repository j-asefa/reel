"""The short fine-tuning path: ``circuitreel.watch(trainer, dir)`` then ``circuitreel probe dir``.

The central test fine-tunes a LoRA adapter with the Hugging Face Trainer twice, with and
without ``watch``, requires bit-identical weights, then lets ``probe`` rebuild the model from
the recipe alone and requires that it holds exactly the trainer's weights."""
import json

import pytest
import torch

pytest.importorskip("safetensors")

from circuitreel import SnapshotWriter, validate_run, watch  # noqa: E402
from circuitreel.cli import main  # noqa: E402
from circuitreel.offline import (ADAPTER_DIR, LOSSES, PROBES, RECIPE, SetupError, build_model, describe_model,  # noqa: E402
                                 install_skill, load_probe_file, probe_run, skill_text, write_recipe)
from circuitreel.snapshots import SpoolProber, read_spool, trainable  # noqa: E402
from tiny_model import Tiny  # noqa: E402

PROBE_ROWS = [{"ids": [1, 5, 2, 7, 1], "target_id": 5, "group": "taught"},
              {"ids": [3, 8, 4, 9, 3], "target_id": 8, "group": "taught"},
              {"ids": [2, 6, 1, 10, 5, 11, 1], "target_id": 10, "group": "kept"}]
STEPS = 12


def write_probes(path, rows=PROBE_ROWS):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def base_dir(tmp_path):
    """A tiny Llama saved to disk, so it has a name to be reloaded by."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                                   intermediate_size=64, vocab_size=24, max_position_embeddings=32, bos_token_id=0,
                                   eos_token_id=0, pad_token_id=0)
    d = tmp_path / "base"
    if not d.exists():
        torch.manual_seed(0)
        transformers.LlamaForCausalLM(cfg).save_pretrained(d)
    return d


def lora_train(tmp_path, run_dir=None, probes=None):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    base = base_dir(tmp_path)                                         # before seeding: the first call draws weights
    set_seed(0)
    model = AutoModelForCausalLM.from_pretrained(base)
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "o_proj"]))
    g = torch.Generator().manual_seed(3)
    data = [{"input_ids": x, "labels": x} for x in torch.randint(1, 24, (96, 8), generator=g)]
    args = TrainingArguments(output_dir=str(tmp_path / "hf"), max_steps=STEPS, per_device_train_batch_size=8,
                             learning_rate=2e-2, logging_steps=3, report_to=[], save_strategy="no",
                             use_cpu=True, seed=0, data_seed=0, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=data)
    if run_dir is not None:
        watch(trainer, run_dir, probes=probes, snapshots=4)        # the one line
    trainer.train()
    return model


def test_watch_then_probe_on_a_lora_fine_tune(tmp_path, capsys):
    plain = lora_train(tmp_path)
    run = tmp_path / "runs" / "x"
    watched = lora_train(tmp_path, run, write_probes(tmp_path / "probes.jsonl"))
    for (n, a), (_, b) in zip(plain.state_dict().items(), watched.state_dict().items()):
        assert torch.equal(a, b), f"{n} diverged with circuitreel.watch"
    spool = run / "spool"
    manifest, rows = read_spool(spool)
    assert manifest["state"] == "finished" and [r["step"] for r in rows] == [0, 3, 6, 9, 12]
    recipe = json.loads((spool / RECIPE).read_text())
    assert recipe["loader"] == "peft" and recipe["base"]["name_or_path"] == str(base_dir(tmp_path))
    assert recipe["base"]["dtype"] == "torch.float32" and (spool / ADAPTER_DIR / "adapter_config.json").exists()
    assert (spool / PROBES).exists()
    assert [json.loads(l)["step"] for l in (spool / LOSSES).read_text().splitlines()] == [3, 6, 9, 12]

    # the rebuilt model, with the last snapshot loaded, is the trained model
    model, _, loader = build_model(spool, "cpu")
    assert loader == "peft"
    fresh = {n: p.detach().clone() for n, p in trainable(model).items()}
    rec = type("R", (), {"observations": {}, "run_info": {}})()
    SpoolProber(model, spool, rec).load(rows[-1])
    for n, p in trainable(model).items():
        assert torch.equal(p, dict(watched.named_parameters())[n]), n
    assert any(not torch.equal(p, fresh[n]) for n, p in trainable(model).items())

    # the command, with no arguments beyond the directory
    assert main(["probe", str(run)]) == 0
    out = capsys.readouterr().out
    assert "probed steps [0, 3, 6, 9, 12] with 3 prompts" in out and "change, first to last step" in out
    assert "taught:" in out and "kept:" in out
    record = json.loads((run / "run.json").read_text())
    validate_run(record)
    assert record["steps"] == [0, 3, 6, 9, 12] and (run / "dashboard.html").exists()
    assert [r["step"] for r in record["train_loss"] if r["loss"] is not None] == [3, 6, 9, 12]
    assert record["run"]["snapshots"]["spool_state"] == "finished"
    assert any(o.get("attention") for o in record["observations"])      # the stock-model adapter records rows


def test_probe_refuses_a_model_that_is_not_the_trainers(tmp_path):
    transformers = pytest.importorskip("transformers")
    run = tmp_path / "runs" / "x"
    lora_train(tmp_path, run, write_probes(tmp_path / "probes.jsonl"))
    cfg = transformers.AutoConfig.from_pretrained(base_dir(tmp_path))
    torch.manual_seed(5)                                               # other base weights under the same name
    transformers.LlamaForCausalLM(cfg).save_pretrained(base_dir(tmp_path))
    with pytest.raises(SetupError, match="not the trainer's"):
        probe_run(run, log=lambda *_: None)
    assert not (run / "run.json").exists()


def tiny():
    torch.manual_seed(7)
    m = Tiny(dropout=0.0)
    for n, p in m.named_parameters():
        p.requires_grad_(".q." in n or ".o." in n)
    return m


def tiny_spool(tmp_path):
    m = tiny()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-2)
    g = torch.Generator().manual_seed(11)
    with SnapshotWriter(m, tmp_path / "run" / "spool", every=2, total_steps=6) as snap:
        for s in range(1, 7):
            x = torch.randint(0, 12, (8, 6), generator=g)
            loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            opt.zero_grad(); loss.backward(); opt.step()
            snap.after_step(s, loss)
    return tmp_path / "run"


def test_a_spool_without_a_recipe_needs_a_model_function(tmp_path, capsys):
    run = tiny_spool(tmp_path)
    probes = write_probes(tmp_path / "p.jsonl")
    assert main(["probe", str(run), "--probes", str(probes)]) == 2
    assert "--model module:function" in capsys.readouterr().err
    res = probe_run(run, probes=probes, model_spec="test_offline:tiny", log=lambda *_: None)
    assert res["steps"] == [0, 2, 4, 6] and res["probes"] == 3 and res["loader"] == "python"
    validate_run(json.loads((run / "run.json").read_text()))
    with pytest.raises(SetupError, match="no probe prompts"):
        probe_run(run, model_spec="test_offline:tiny", log=lambda *_: None)
    with pytest.raises(SetupError, match="no snapshots in"):
        probe_run(tmp_path / "nowhere")


def test_describe_model_says_why_it_cannot_rebuild():
    r = describe_model(tiny())
    assert r["loader"] == "python" and "not a PEFT model" in r["why"]


def test_writing_the_recipe_never_stops_training(tmp_path):
    """Found on a real 4-bit run: the quantisation settings hold a torch dtype, which is not JSON."""
    class Quant:
        def to_dict(self):
            return {"load_in_4bit": True, "bnb_4bit_compute_dtype": torch.bfloat16, "skip": {"a", "b"}}

    class Cfg:
        _name_or_path, _commit_hash, quantization_config = "some/base", "abc", Quant()

    class Base(torch.nn.Module):
        config = Cfg()

    class Lora:
        def save_pretrained(self, d):
            (tmp_path / "saved").write_text(d)

    class Model(torch.nn.Module):
        peft_config = {"default": Lora()}

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

        def get_base_model(self):
            return Base()

    r = write_recipe(Model(), tmp_path)
    on_disk = json.loads((tmp_path / RECIPE).read_text())
    assert on_disk == r and r["loader"] == "peft" and (tmp_path / "saved").exists()
    assert r["base"]["quantization"]["bnb_4bit_compute_dtype"] == "bfloat16" and r["base"]["dtype"] == "torch.float32"
    assert sorted(r["base"]["quantization"]["skip"]) == ["a", "b"]

    class Broken(Model):
        peft_config = {"default": object()}                            # save_pretrained is missing

    with pytest.warns(RuntimeWarning, match="could not be described"):
        r = write_recipe(Broken(), tmp_path)
    assert r["loader"] == "python" and json.loads((tmp_path / RECIPE).read_text())["why"].startswith("the model could not")


class FakeTok:
    """Words are tokens; ``encode`` adds a BOS (id 0) unless told not to."""
    words = ["<s>", "the", "capital", "is", "Paris", "Rome", "</s>"]

    def __init__(self, eos=False):
        self.eos = eos

    def encode(self, text, add_special_tokens=True):
        ids = [self.words.index(w) for w in text.split()]
        return ([0] + ids + ([6] if self.eos else [])) if add_special_tokens else ids

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


def test_probe_file_checks(tmp_path):
    f = tmp_path / "p.jsonl"
    ok = [{"prompt": "the capital is", "target": "Paris", "group": "fact", "corrupted": "the the is"}]
    got = load_probe_file(write_probes(f, ok), FakeTok())
    assert got == [{"label": "fact: the capital is", "ids": [0, 1, 2, 3], "target": 4, "foil": None,
                    "corrupted_ids": [0, 1, 1, 3]}]
    for rows, msg in [([{"prompt": "the capital is", "target": "Paris", "corrupted": "the is"}], "they must match"),
                      ([{"ids": [1, 2]}], "needs \"target_id\" or \"target_ids\""),
                      ([{"ids": [1, 2], "target_id": 3, "target_ids": [3]}], "not both"),
                      ([{"ids": [1, 2], "target_ids": []}], "non-empty list"),
                      ([{"prompt": "the capital is", "target": ""}], "is no tokens"),
                      ([{"prompt": "the capital is", "target": "Paris", "foil": "Paris"}], "same tokens"),
                      ([{"prompt": "the capital is", "target": "Paris", "foil": "Rome", "foil_ids": [5]}], "not both"),
                      ([{"prompt": "the"}], "needs \"prompt\" and \"target\"")]:
        with pytest.raises(SetupError, match=msg):
            load_probe_file(write_probes(f, rows), FakeTok())
    with pytest.raises(SetupError, match="needs a tokenizer"):
        load_probe_file(write_probes(f, ok), None)
    with pytest.raises(SetupError, match="appends"):                    # a tokenizer that adds EOS to prompts
        load_probe_file(write_probes(f, ok), FakeTok(eos=True))
    f.write_text("\n")
    with pytest.raises(SetupError, match="holds no probes"):
        load_probe_file(f, FakeTok())


def test_probe_file_multi_token_targets_and_foils(tmp_path):
    f = tmp_path / "p.jsonl"
    rows = [{"prompt": "the capital is", "target": "Paris Rome", "foil": "Rome"},       # several tokens, text
            {"prompt": "the capital is", "target": "Paris", "foil": "Rome Paris"},
            {"ids": [1, 2], "target_ids": [3, 4], "foil_ids": [4, 3]},                    # several tokens, ids
            {"ids": [1, 2], "target_ids": [3], "foil_id": 4}]                            # a one-id list is one token
    got = load_probe_file(write_probes(f, rows), FakeTok())
    assert [(g["target"], g["foil"]) for g in got] == [([4, 5], 5), (4, [5, 4]), ([3, 4], [4, 3]), (3, 4)]


def test_probe_run_with_multi_token_targets_and_foils(tmp_path):
    run = tiny_spool(tmp_path)
    rows = [{"ids": [1, 5, 2, 7, 1], "target_ids": [5, 2], "foil_id": 3, "group": "taught"},
            {"ids": [3, 8, 4, 9, 3], "target_id": 8, "foil_ids": [9, 4], "group": "taught"},
            {"ids": [2, 6, 1, 10, 5, 11, 1], "target_id": 10, "group": "kept"}]
    lines = []
    res = probe_run(run, probes=write_probes(tmp_path / "p.jsonl", rows), model_spec="test_offline:tiny",
                    log=lines.append)
    assert res["steps"] == [0, 2, 4, 6] and res["probes"] == 3
    assert any("direct logit attribution: off, because 2 of 3" in line for line in lines)
    record = json.loads((run / "run.json").read_text())
    validate_run(record)
    p0, p1, p2 = record["prompts"]
    assert p0["target_ids"] == [5, 2] and p0["foil_ids"] == [3]
    assert "target_ids" not in p1 and p1["foil_ids"] == [9, 4]
    assert "target_ids" not in p2 and "foil_ids" not in p2


def test_probe_run_multi_token_on_a_lora_fine_tune(tmp_path):
    """The transformers adapter records without direct attribution, and without a warning."""
    run = tmp_path / "runs" / "x"
    rows = [{"ids": [1, 5, 2, 7, 1], "target_ids": [5, 2], "foil_ids": [3, 9]},
            {"ids": [3, 8, 4, 9, 3], "target_id": 8, "foil_id": 4}]
    lora_train(tmp_path, run, write_probes(tmp_path / "probes.jsonl", rows))
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*direct logit attribution.*")
        res = probe_run(run, capabilities=False, log=lambda *_: None)
    assert res["probes"] == 2
    record = json.loads((run / "run.json").read_text())
    validate_run(record)
    assert record["prompts"][0]["target_ids"] == [5, 2] and record["prompts"][0]["foil_ids"] == [3, 9]


def test_skill_is_packaged_and_installs(tmp_path, capsys):
    assert skill_text().startswith("---\nname: circuitreel\n")
    assert main(["skill"]) == 0 and "circuitreel.watch(trainer" in capsys.readouterr().out
    assert main(["skill", "--install", str(tmp_path)]) == 0
    assert (tmp_path / "circuitreel" / "SKILL.md").read_text() == skill_text()
    assert install_skill(tmp_path) == tmp_path / "circuitreel" / "SKILL.md"


def test_capability_prompts_on_pretrained_gpt2(tmp_path):
    """The whole path with a real tokenizer and base model: LoRA on GPT-2, then ``probe`` with
    no probe file, so the built-in capability prompts the base model answers are used."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    try:
        model = transformers.GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
        tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        tok.pad_token = tok.eos_token
    except Exception:
        pytest.skip("pretrained gpt2 not in the local Hugging Face cache")
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, target_modules=["c_attn"], fan_in_fan_out=True))
    text = tok("The capital of France is Rome. " * 6, return_tensors="pt")["input_ids"][0][:32]
    data = [{"input_ids": text, "labels": text}] * 8
    args = transformers.TrainingArguments(output_dir=str(tmp_path / "hf"), max_steps=2, per_device_train_batch_size=4,
                                          learning_rate=1e-3, logging_steps=1, report_to=[], save_strategy="no",
                                          use_cpu=True, seed=0, disable_tqdm=True)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=data, processing_class=tok)
    watch(trainer, tmp_path / "run", snapshots=1)
    trainer.train()
    recipe = json.loads((tmp_path / "run" / "spool" / RECIPE).read_text())
    assert recipe["loader"] == "peft" and recipe["base"]["name_or_path"] == "gpt2" and recipe["tokenizer"] == "gpt2"
    lines = []
    res = probe_run(tmp_path / "run", cap=2, log=lines.append)
    assert res["steps"] == [0, 2] and 0 < res["probes"] <= 6
    record = json.loads((tmp_path / "run" / "run.json").read_text())
    validate_run(record)
    assert {p["label"].split(":")[0] for p in record["prompts"]} <= {"fact", "sum", "copy"}
    assert any("built-in capability prompts" in l for l in lines)
