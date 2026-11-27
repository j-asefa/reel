"""The short fine-tuning path: ``circuitreel.watch(trainer, dir)`` then ``circuitreel probe dir``.

The central test fine-tunes a LoRA adapter with the Hugging Face Trainer twice, with and
without ``watch``, requires bit-identical weights, then lets ``probe`` rebuild the model from
the recipe alone and requires that it holds exactly the trainer's weights."""
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")

from circuitreel import SnapshotWriter, validate_run, watch  # noqa: E402
from circuitreel.cli import main  # noqa: E402
from circuitreel.offline import (ADAPTER_DIR, DATASET_SCAN, FIRST_BATCH, LOSSES, PROBES, RECIPE, TRAINER_LOG, TRAINING,  # noqa: E402
                                 SetupError, batch_line, batch_summary, build_model, describe_batch, describe_dataset, describe_model,
                                 scan_line, scan_summary,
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


def lora_train(tmp_path, run_dir=None, probes=None, seen=None, **watch_kw):
    """``seen``: a list that receives the arguments of the model's first training call, taken by
    the test's own hook: the reference the recorded first batch is compared with."""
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
    if seen is not None:
        def note(module, a, kw):
            if module.training and not seen:
                seen.append({k: v.detach().clone() for k, v in kw.items() if torch.is_tensor(v)})
        model.register_forward_pre_hook(note, with_kwargs=True)
    if run_dir is not None:
        watch(trainer, run_dir, probes=probes, snapshots=4, **watch_kw)        # the one line
    trainer.train()
    return model


def test_watch_then_probe_on_a_lora_fine_tune(tmp_path, capsys):
    seen = []
    plain = lora_train(tmp_path, seen=seen)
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

    # what the weights cannot give back: the settings, every logged row, the first batch as fed
    training = json.loads((spool / TRAINING).read_text())
    assert training["arguments"]["learning_rate"] == 2e-2 and training["arguments"]["seed"] == 0
    assert training["arguments"]["per_device_train_batch_size"] == 8 and training["arguments"]["max_steps"] == STEPS
    assert training["arguments"]["lr_scheduler_type"] == "linear"          # an enum, written by its value
    assert training["trainer"] == "Trainer" and training["train_examples"] == 96 and training["max_steps"] == STEPS
    assert "output_dir" not in training["arguments"]                       # paths stay out of the record
    logged = [json.loads(l) for l in (spool / TRAINER_LOG).read_text().splitlines()]
    losses = [json.loads(l) for l in (spool / LOSSES).read_text().splitlines()]
    assert [(r["step"], r["loss"]) for r in logged if "loss" in r] == [(r["step"], r["loss"]) for r in losses]
    assert all("learning_rate" in r for r in logged if "loss" in r)
    assert "train_runtime" in logged[-1] and logged[-1]["step"] == STEPS   # the trainer's closing row is kept too
    batch = json.loads((spool / FIRST_BATCH).read_text())
    assert batch["mode"] == "full" and (batch["rows"], batch["tokens"], batch["rows_kept"]) == (8, 8, 8)
    assert [e["input_ids"] for e in batch["examples"]] == seen[0]["input_ids"].tolist()      # the batch the plain run saw
    assert [e["labels"] for e in batch["examples"]] == seen[0]["labels"].tolist()
    assert batch["labels"] == "given" and batch["scored_fraction"] == 1.0 and batch["real_tokens"] == 64

    scan = json.loads((spool / DATASET_SCAN).read_text())            # no tokenizer on this tiny model: counts and ids only
    assert (scan["examples"], scan["scanned"], scan["tokens"]) == (96, 96, {"min": 8, "median": 8, "max": 8})
    assert "sample" not in scan and sum(o["rows"] for o in scan["openings"]) <= 96 and "ids" in scan["openings"][0]

    # input checks need no model: this run has no tokenizer, so where the answer starts is not known, and the check says so
    assert main(["check", str(run)]) == 0
    assert "not checked: loss_scores_prompt: where the answer starts is not known" in capsys.readouterr().out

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
    assert main(["probe", str(run), "--full"]) == 0
    out = capsys.readouterr().out
    assert "probed steps [0, 3, 6, 9, 12] with 3 prompts" in out and "change, first to last step" in out
    assert "taught:" in out and "kept:" in out
    assert "first batch: 8 rows x 8 tokens, 64 not padding; 64 scored by the loss (100%)" in out
    assert "trainer log: 5 rows" in out and "learning_rate" in out
    record = json.loads((run / "run.json").read_text())
    validate_run(record)
    assert record["run"]["training"]["arguments"]["learning_rate"] == 2e-2
    assert record["run"]["first_batch"]["scored_fraction"] == 1.0 and "examples" not in record["run"]["first_batch"]
    assert record["run"]["dataset_scan"]["examples"] == 96 and "openings" not in record["run"]["dataset_scan"]
    assert "training set: 96 rows; 8 to 8 tokens" in out
    assert record["run"]["trainer_log"]["rows"] == 5 and "loss" in record["run"]["trainer_log"]["names"]
    assert str(seen[0]["input_ids"].tolist()[0]) not in (run / "run.json").read_text()   # no training data in the shared record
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
        probe_run(run, answers_only=False, log=lambda *_: None)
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
    res = probe_run(run, probes=probes, model_spec="test_offline:tiny", answers_only=False, log=lambda *_: None)
    assert res["steps"] == [0, 2, 4, 6] and res["probes"] == 3 and res["loader"] == "python"
    validate_run(json.loads((run / "run.json").read_text()))
    with pytest.raises(SetupError, match="no probe prompts"):
        probe_run(run, model_spec="test_offline:tiny", answers_only=False, log=lambda *_: None)
    with pytest.raises(SetupError, match="no snapshots in"):
        probe_run(tmp_path / "nowhere")


def test_describe_model_says_why_it_cannot_rebuild():
    r = describe_model(tiny())
    assert r["loader"] == "python" and "not a PEFT model" in r["why"]


class _Tok:
    """Enough of a tokenizer for ``describe_batch``: ids 1 and 2 are BOS and EOS, 0 is padding."""
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)


def test_first_batch_says_what_is_scored_and_what_is_padding():
    # row 0: a prompt of four tokens whose answer (two tokens and EOS) is scored; one pad on the right
    # row 1: no BOS, padded on the left, everything real is scored
    ids = torch.tensor([[1, 5, 6, 7, 8, 9, 2, 0], [0, 0, 0, 5, 6, 7, 8, 9]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1, 1]])
    labels = torch.tensor([[-100, -100, -100, -100, 8, 9, 2, -100], [-100, -100, -100, 5, 6, 7, 8, 9]])
    doc = describe_batch((), {"input_ids": ids, "attention_mask": mask, "labels": labels}, _Tok())
    assert (doc["rows"], doc["tokens"], doc["real_tokens"], doc["scored_tokens"]) == (2, 8, 12, 8)
    assert doc["scored_fraction"] == round(8 / 12, 4) and doc["inputs"] == ["attention_mask", "input_ids", "labels"]
    a, b = doc["examples"]
    assert (a["length"], a["padding"], a["scored"], a["scored_spans"]) == (7, 1, 3, [[4, 7]])
    assert a["starts_with_bos"] is True and a["ends_with_eos"] is True
    assert a["text"] == "t1 t5 t6 t7 t8 t9 t2" and a["scored_text"] == "t8 t9 t2"
    assert (b["length"], b["padding"], b["scored_spans"]) == (5, 3, [[3, 8]])
    assert b["starts_with_bos"] is False and b["ends_with_eos"] is False        # judged on the tokens that are not padding
    json.dumps(doc)

    # a label under padding is not counted as scored
    loose = describe_batch((), {"input_ids": ids, "attention_mask": mask, "labels": ids.clone()}, _Tok())
    assert loose["scored_tokens"] == 12 and loose["scored_fraction"] == 1.0

    # counts: the same numbers, no ids and no text
    counts = describe_batch((), {"input_ids": ids, "attention_mask": mask, "labels": labels}, _Tok(), mode="counts")
    assert counts["examples"][0]["scored_spans"] == [[4, 7]] and counts["scored_tokens"] == 8
    assert not {"input_ids", "labels", "text", "scored_text"} & set(counts["examples"][0])

    # only the first rows are kept, the totals still cover the batch; ids may be positional; labels may be absent
    wide = describe_batch((torch.ones(20, 4, dtype=torch.long),), {}, None, rows=3)
    assert (wide["rows"], wide["rows_kept"], len(wide["examples"]), wide["real_tokens"]) == (20, 3, 3, 80)
    assert wide["labels"] == "absent" and "scored_tokens" not in wide and wide["examples"][0]["starts_with_bos"] is None
    assert "no labels were passed" in batch_line(batch_summary(wide))

    # packed: Unsloth joins a batch's examples in one row and passes their lengths (seen on a real run,
    # scripts/watch_records_check). The examples are then the sequences, with positions counted from each start.
    row = torch.tensor([[1, 5, 6, 2, 1, 7, 8, 9, 2, 1, 5, 2]])
    lab = torch.tensor([[-100, 5, 6, 2, -100, -100, -100, 9, 2, -100, -100, -100]])
    packed = describe_batch((), {"input_ids": row, "labels": lab, "packed_seq_lengths": torch.tensor([4, 5, 3])}, _Tok())
    assert (packed["rows"], packed["tokens"], packed["sequences"], packed["rows_kept"]) == (1, 12, 3, 3)
    assert [(e["start"], e["length"], e["scored_spans"]) for e in packed["examples"]] == [(0, 4, [[1, 4]]), (4, 5, [[3, 5]]), (9, 3, [])]
    assert [e["input_ids"] for e in packed["examples"]] == [[1, 5, 6, 2], [1, 7, 8, 9, 2], [1, 5, 2]]
    assert packed["examples"][1]["scored_text"] == "t9 t2" and all(e["starts_with_bos"] for e in packed["examples"])
    assert (packed["scored_tokens"], packed["real_tokens"]) == (5, 12)
    assert batch_line(batch_summary(packed)) == ("first batch: 3 sequences packed into 1 row of 12 tokens, 12 not padding; "
                                                 "5 scored by the loss (42%); 3 of 3 sequences start with the beginning-of-sequence token")
    assert describe_batch((), {"input_ids": row, "packed_seq_lengths": torch.tensor([4, 5, 3])}, None, rows=2)["rows_kept"] == 2
    # lengths that do not describe the row are not used, and the record says so
    off = describe_batch((), {"input_ids": row, "labels": lab, "packed_seq_lengths": torch.tensor([4, 5])}, _Tok())
    assert "sequences" not in off and "does not describe one row" in off["packing"] and len(off["examples"]) == 1

    # embeddings in place of ids: said, not guessed
    odd = describe_batch((), {"inputs_embeds": torch.zeros(2, 3, 4)}, None)
    assert "rows" not in odd and "input_ids" in odd["why"] and "not recorded" in batch_line(batch_summary(odd))

    summary = batch_summary(doc)
    assert "examples" not in summary and summary["rows_starts_with_bos"] == "1 of 2"
    assert batch_line(summary) == ("first batch: 2 rows x 8 tokens, 12 not padding; 8 scored by the loss (67%); "
                                   "1 of 2 rows start with the beginning-of-sequence token")


def test_dataset_scan_counts_openings_ends_and_duplicates_and_samples_rows():
    # 40 plain rows (BOS 1, opening 5 6 7, EOS 2), 10 rows in another template (opening 9 9 9, no EOS), one exact duplicate
    plain = [{"input_ids": [1, 5, 6, 7, 20 + i, 2]} for i in range(40)]
    other = [{"input_ids": torch.tensor([9, 9, 9, 30 + i])} for i in range(10)]
    data = plain + other + [plain[3]]
    scan = describe_dataset(data, _Tok(), seed=7)
    assert (scan["examples"], scan["scanned"], scan["exact_duplicates"]) == (51, 51, 1)
    assert (scan["ends_with_eos"], scan["starts_with_bos"], scan["distinct_openings"]) == (41, 41, 2)
    assert scan["tokens"] == {"min": 4, "median": 6, "max": 6} and scan["rows_at_longest"] == 41
    assert scan["openings"] == [{"rows": 41, "text": "t1 t5 t6"}, {"rows": 10, "text": "t9 t9 t9"}]
    assert len(scan["sample"]) == 51 and scan["sample"][0] == {"row": 0, "text": "t1 t5 t6 t7 t20 t2"}
    assert describe_dataset(data, _Tok(), seed=7) == scan                       # the same seed reads the same rows
    json.dumps(scan)

    # counts only: no row text; a long dataset is sampled for the counts and for the text
    counts = describe_dataset(data, _Tok(), mode="counts")
    assert "sample" not in counts and counts["ends_with_eos"] == 41
    few = describe_dataset(data, _Tok(), max_rows=20, sample=5)
    assert (few["examples"], few["scanned"], len(few["sample"])) == (51, 20, 5)
    assert len(describe_dataset(data, _Tok(), sample_chars=40)["sample"]) == 2   # the text budget stops the sample

    summary = scan_summary(scan)
    assert "sample" not in summary and "openings" not in summary and summary["largest_opening_rows"] == 41
    assert scan_line(summary) == ("training set: 51 rows; 4 to 6 tokens; 41 of 51 end with the end token; "
                                  "2 distinct openings, the commonest on 41 rows; 1 exact duplicates")
    assert "(20 scanned)" in scan_line(scan_summary(few))


def test_first_batch_modes_and_a_failure_that_does_not_stop_training(tmp_path, monkeypatch):
    plain = lora_train(tmp_path)

    def same(model):
        return all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), model.state_dict().values()))

    counts = lora_train(tmp_path, tmp_path / "runs" / "counts", batch="counts")
    doc = json.loads((tmp_path / "runs" / "counts" / "spool" / FIRST_BATCH).read_text())
    assert doc["mode"] == "counts" and doc["scored_tokens"] == 64 and "input_ids" not in doc["examples"][0]
    assert same(counts) and not counts._forward_pre_hooks              # the hook removed itself

    off = lora_train(tmp_path, tmp_path / "runs" / "off", batch="off")
    assert not (tmp_path / "runs" / "off" / "spool" / FIRST_BATCH).exists() and same(off)
    assert (tmp_path / "runs" / "off" / "spool" / TRAINING).exists()   # the other records do not depend on it
    assert not (tmp_path / "runs" / "off" / "spool" / DATASET_SCAN).exists()
    assert json.loads((tmp_path / "runs" / "counts" / "spool" / DATASET_SCAN).read_text())["mode"] == "counts"

    with pytest.raises(ValueError, match="batch must be one of"):
        lora_train(tmp_path, tmp_path / "runs" / "bad", batch="everything")

    # a writer that fails warns and training finishes with the same weights
    import circuitreel.offline as offline

    def broken(*a, **kw):
        raise RuntimeError("no disk")
    monkeypatch.setattr(offline, "describe_batch", broken)
    monkeypatch.setattr(offline, "describe_training", broken)
    with pytest.warns(RuntimeWarning, match="could not be recorded") as caught:
        failed = lora_train(tmp_path, tmp_path / "runs" / "failed")
    assert {"the first batch", "the training settings"} <= {str(w.message).split(" could not")[0].split(": ")[1] for w in caught
                                                              if "could not be recorded" in str(w.message)}
    spool = tmp_path / "runs" / "failed" / "spool"
    assert same(failed) and not (spool / FIRST_BATCH).exists() and not (spool / TRAINING).exists()
    assert read_spool(spool)[0]["state"] == "finished" and not failed._forward_pre_hooks
    # and a run without those records still probes: an older spool has none of them
    (spool / TRAINER_LOG).unlink()
    monkeypatch.undo()
    out = probe_run(tmp_path / "runs" / "failed", probes=write_probes(tmp_path / "p.jsonl"), answers_only=False, log=lambda *_: None)
    assert not {"training", "first_batch", "trainer_log"} & set(json.loads(Path(out["run_json"]).read_text())["run"])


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
        res = probe_run(run, capabilities=False, answers_only=False, log=lambda *_: None)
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
    # the reference files SKILL.md links to are installed beside it, and every link resolves
    import re
    from circuitreel.offline import skill_files
    names = skill_files()
    assert names[0] == "SKILL.md" and "reference/checks.md" in names and len(names) >= 6
    for name in names:
        assert (tmp_path / "circuitreel" / name).read_text() == skill_text(name)
        for link in re.findall(r"\]\(([^)#]+\.md)\)", skill_text(name)):
            assert (tmp_path / "circuitreel" / Path(name).parent / link).exists(), (name, link)
    assert len(skill_text().splitlines()) < 500
    assert main(["skill", "--file", "reference/checks.md"]) == 0 and "chat retention" in capsys.readouterr().out
    assert main(["skill", "--file", "nope.md"]) == 2 and "has no file" in capsys.readouterr().err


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
    res = probe_run(tmp_path / "run", cap=2, answers_only=False, log=lines.append)
    assert res["steps"] == [0, 2] and 0 < res["probes"] <= 6
    record = json.loads((tmp_path / "run" / "run.json").read_text())
    validate_run(record)
    assert {p["label"].split(":")[0] for p in record["prompts"]} <= {"fact", "sum", "copy"}
    assert any("built-in capability prompts" in l for l in lines)


def test_probe_prints_and_stores_the_stopping_check_on_pretrained_gpt2(tmp_path, monkeypatch):
    """``probe`` runs the stopping check on the task's own prompts, taken from the first-batch record: the line is
    printed, the replies stay in the spool and only counts reach ``run.json`` and ``answers.json``."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from circuitreel import stopping as S
    try:
        model = transformers.GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
        tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        tok.pad_token = tok.eos_token
    except Exception:
        pytest.skip("pretrained gpt2 not in the local Hugging Face cache")
    monkeypatch.setattr(S, "MAX_NEW_TOKENS", 30)
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, target_modules=["c_attn"], fan_in_fan_out=True))
    rows = [tok(t, return_tensors="pt")["input_ids"][0] for t in ("Q: one two\nA: three four", "Q: five six\nA: seven eight")]
    data = [{"input_ids": r, "labels": r} for r in rows] * 4
    args = transformers.TrainingArguments(output_dir=str(tmp_path / "hf"), max_steps=2, per_device_train_batch_size=2,
                                          learning_rate=1e-3, logging_steps=1, report_to=[], save_strategy="no",
                                          use_cpu=True, seed=0, disable_tqdm=True)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=data, processing_class=tok)
    watch(trainer, tmp_path / "run", snapshots=1, answer_marker="A:")
    trainer.train()
    lines = []
    probe_run(tmp_path / "run", cap=2, log=lines.append)
    line = next(l for l in lines if l.startswith("stopping"))
    assert line.startswith("stopping (generated replies, greedy, up to 30 new tokens): task prompts ")
    assert "chat questions not checked (the tokenizer has no chat template)" in line
    full = json.loads((tmp_path / "run" / "spool" / S.FILE).read_text())
    task = full["sets"]["task"]
    assert 1 <= task["asked"] <= 2 and len(task["last"]["replies"]) == task["asked"]
    assert sum(task["last"][k] for k in ("ended", "repeating", "ran_on")) == task["asked"]
    assert all(r["new_tokens"] <= 30 for r in task["last"]["replies"])
    kept = json.loads((tmp_path / "run" / "run.json").read_text())["run"]["stopping"]
    assert "replies" not in kept["sets"]["task"]["last"] and kept["sets"]["task"]["last"]["ended"] == task["last"]["ended"]
    assert "replies" not in json.dumps(json.loads((tmp_path / "run" / "answers.json").read_text())["stopping"])
    lines = []
    probe_run(tmp_path / "run", cap=2, log=lines.append, stopping=False)
    assert not any(l.startswith("stopping") for l in lines)
    assert "stopping" not in json.loads((tmp_path / "run" / "run.json").read_text())["run"]


def test_training_record_has_the_model_section(tmp_path):
    run = tmp_path / "runs" / "x"
    lora_train(tmp_path, run)
    training = json.loads((run / "spool" / TRAINING).read_text())
    model = training["model"]
    assert model["trainable"]["embeddings"] is False and "q_proj.lora_A" in model["trainable"]["module_kinds"]
    assert model["attn_implementation"]
    assert "packing" not in training["arguments"]                 # a plain Trainer has no SFT settings


def test_watch_adaptive_adds_snapshots_from_the_trainers_own_loss_and_leaves_training_alone(tmp_path):
    plain = lora_train(tmp_path)
    run = tmp_path / "runs" / "a"
    watched = lora_train(tmp_path, run, adaptive=1e-4, adaptive_window=1)       # this tiny run's loss moves by parts in a thousand
    for (n, a), (_, b) in zip(plain.state_dict().items(), watched.state_dict().items()):
        assert torch.equal(a, b), f"{n} diverged with adaptive snapshots"
    manifest, rows = read_spool(run / "spool")
    added = manifest["adaptive"]["steps"]
    assert added and [r["step"] for r in rows] == sorted({0, 3, 6, 9, 12, *added})
    assert not watched._forward_hooks                                           # the loss hook is gone when training ends
    with pytest.raises(ValueError, match="save_steps decides"):
        watch(None, tmp_path / "runs" / "b", weights="checkpoints", adaptive=0.1)


# ---------------------------------------------------------------------- identity, times and the record during a probe
def test_the_manifest_says_which_run_this_is_and_where_it_trained(tmp_path, monkeypatch):
    """``spool.json`` carries a run id that is new for every run, when it was created, the trainer's host and device
    type, and the rental named in the environment; a manifest written before these fields still probes."""
    import socket
    monkeypatch.delenv("CIRCUITREEL_RENTAL", raising=False)
    lora_train(tmp_path, tmp_path / "runs" / "a")
    monkeypatch.setenv("CIRCUITREEL_RENTAL", "lambda:0a1b2c")
    (tmp_path / "hf").rename(tmp_path / "hf-a")
    lora_train(tmp_path, tmp_path / "runs" / "b")
    a = json.loads((tmp_path / "runs" / "a" / "spool" / "spool.json").read_text())
    b = json.loads((tmp_path / "runs" / "b" / "spool" / "spool.json").read_text())
    for m in (a, b):
        assert len(m["run_id"]) == 32 and int(m["run_id"], 16) >= 0
        assert m["trainer_host"] == socket.gethostname() and m["trainer_device"] == "cpu" and m["created_unix"] > 0
    assert a["run_id"] != b["run_id"]
    assert a["rental"] is None and b["rental"] == {"provider": "lambda", "rental_id": "0a1b2c"}
    from circuitreel.snapshots import rental_from_env
    monkeypatch.setenv("CIRCUITREEL_RENTAL", "just-an-id")
    assert rental_from_env() == {"provider": None, "rental_id": "just-an-id"}
    monkeypatch.setenv("CIRCUITREEL_RENTAL", "  ")
    assert rental_from_env() is None
    monkeypatch.setenv("CIRCUITREEL_RENTAL", " lambda : 0a1b2c ")
    assert rental_from_env() == {"provider": "lambda", "rental_id": "0a1b2c"}
    for empty in ("lambda:", "lambda:  ", ":"):                              # a provider and no rental names nothing
        monkeypatch.setenv("CIRCUITREEL_RENTAL", empty)
        with pytest.warns(UserWarning, match="names no rental"):
            assert rental_from_env() is None

    # a run directory recorded before the fields existed
    path = tmp_path / "runs" / "a" / "spool" / "spool.json"
    old = {k: v for k, v in a.items() if k not in ("run_id", "trainer_host", "trainer_device", "rental")}
    path.write_text(json.dumps(old))
    res = probe_run(tmp_path / "runs" / "a", probes=write_probes(tmp_path / "p.jsonl"), log=lambda *_: None)
    assert res["steps"][-1] == STEPS


def test_loss_and_trainer_log_rows_say_when_they_were_logged(tmp_path):
    """Every row of ``loss.jsonl`` and ``trainer_log.jsonl`` carries the wall-clock time it was logged; the time is
    not listed among the trainer's own metric names, and a row without one (an older run) still reads."""
    import time
    t0 = time.time()
    lora_train(tmp_path, tmp_path / "runs" / "x")
    spool = tmp_path / "runs" / "x" / "spool"
    for name in (LOSSES, TRAINER_LOG):
        rows = [json.loads(line) for line in (spool / name).read_text().splitlines()]
        assert rows and all(t0 - 1 <= r["unix"] <= time.time() + 1 for r in rows), name
        assert [r["unix"] for r in rows] == sorted(r["unix"] for r in rows)
    from circuitreel.offline import read_training_records
    names = read_training_records(spool)["trainer_log"]["names"]
    assert "unix" not in names and "loss" in names
    for name in (LOSSES, TRAINER_LOG):                           # rows as an older circuitreel wrote them
        (spool / name).write_text("".join(json.dumps({k: v for k, v in json.loads(line).items() if k != "unix"}) + "\n"
                                          for line in (spool / name).read_text().splitlines()))
    res = probe_run(tmp_path / "runs" / "x", probes=write_probes(tmp_path / "p.jsonl"), log=lambda *_: None)
    validate_run(json.loads(Path(res["run_json"]).read_text()))


def test_the_record_follows_the_probe_in_its_own_file(tmp_path, monkeypatch):
    """While ``probe`` runs, ``run.live.json`` holds a valid record with ``status.state`` "running" and the steps
    probed so far. ``run.json`` is written once, finished, and the live file is gone when the probe ends."""
    import circuitreel.recorder as R
    from circuitreel.offline import LIVE_RECORD
    run = tmp_path / "runs" / "x"
    lora_train(tmp_path, run)
    seen = []
    write = R._atomic_write

    def spy(path, text):
        write(path, text)
        doc = json.loads(Path(path).read_text())                 # what a reader would see at this moment
        validate_run(doc)
        seen.append((Path(path).name, doc["status"]["state"], len(doc["steps"]), (run / "run.json").exists()))
    monkeypatch.setattr(R, "_atomic_write", spy)
    res = probe_run(run, probes=write_probes(tmp_path / "p.jsonl"), log=lambda *_: None)
    live = [w for w in seen if w[0] == LIVE_RECORD and w[1] == "running"]
    assert live and live[0][2] < len(res["steps"]) and not any(w[3] for w in live)     # no run.json while probing
    assert [w[1:3] for w in seen if w[0] == "run.json"] == [("finished", len(res["steps"]))]
    assert (run / "run.json").exists() and not (run / LIVE_RECORD).exists()


def test_a_probe_that_fails_leaves_the_earlier_record_as_it_was(tmp_path, monkeypatch):
    """A second probe of a run that stops partway does not touch the first probe's ``run.json``, ``answers.json``
    or ``dashboard.html``; what it got through is in ``run.live.json``. The next probe that finishes clears that."""
    from circuitreel.offline import LIVE_RECORD
    run = tmp_path / "runs" / "x"
    lora_train(tmp_path, run)
    probes = write_probes(tmp_path / "p.jsonl")
    probe_run(run, probes=probes, answers_only=True, log=lambda *_: None)
    kept = {f: (run / f).read_bytes() for f in ("run.json", "answers.json", "dashboard.html")}

    load, calls = SpoolProber.load, []

    def fails_on_the_third(self, row):
        calls.append(row["step"])
        if len(calls) == 3:
            raise RuntimeError("the machine went away")
        return load(self, row)
    monkeypatch.setattr(SpoolProber, "load", fails_on_the_third)
    with pytest.raises(RuntimeError, match="went away"):
        probe_run(run, probes=probes, log=lambda *_: None)
    assert {f: (run / f).read_bytes() for f in kept} == kept
    partial = json.loads((run / LIVE_RECORD).read_text())
    validate_run(partial)
    assert partial["status"]["state"] == "running" and 0 < len(partial["steps"]) < len(json.loads(kept["run.json"])["steps"])

    monkeypatch.setattr(SpoolProber, "load", load)
    probe_run(run, probes=probes, answers_only=True, log=lambda *_: None)
    assert not (run / LIVE_RECORD).exists() and json.loads((run / "run.json").read_text())["status"]["state"] == "finished"


def test_a_run_that_dies_says_aborted_and_one_that_finishes_does_not(tmp_path):
    """A training process that exits on an exception leaves ``state: "aborted"`` in its record, for both kinds of
    record, where it used to read "running" for ever. Run in a child process, since the mark is made as it exits."""
    import subprocess
    import sys
    import textwrap
    base = base_dir(tmp_path)
    script = tmp_path / "dies.py"
    script.write_text(textwrap.dedent(f"""
        import sys, torch, peft
        from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments
        import circuitreel
        mode, run, out = sys.argv[1:4]
        model = peft.get_peft_model(AutoModelForCausalLM.from_pretrained({str(base)!r}),
                                    peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        data = [{{"input_ids": x, "labels": x}} for x in torch.randint(1, 24, (96, 8))]
        class Dies(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if mode != "finishes" and state.global_step == 7:
                    raise RuntimeError("out of memory, say")
        save = dict(save_strategy="steps", save_steps=2) if mode == "checkpoints" else dict(save_strategy="no")
        args = TrainingArguments(output_dir=out, max_steps=12, per_device_train_batch_size=8, logging_steps=3, report_to=[],
                                 use_cpu=True, disable_tqdm=True, **save)
        trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[Dies()])
        circuitreel.watch(trainer, run)
        trainer.train()
    """))
    env = {**__import__("os").environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")}
    seen = {}
    for mode, name in (("spool", "spool.json"), ("checkpoints", "weights.json"), ("finishes", "spool.json")):
        run = tmp_path / "runs" / mode
        done = subprocess.run([sys.executable, str(script), mode, str(run), str(tmp_path / f"hf-{mode}")], env=env,
                              capture_output=True, text=True, timeout=300)
        assert (done.returncode != 0) == (mode != "finishes"), done.stderr[-600:]
        seen[mode] = json.loads((run / "spool" / name).read_text())
    assert seen["spool"]["state"] == "aborted" and seen["spool"]["closed_unix"] and seen["spool"]["snapshots"] >= 1
    assert seen["checkpoints"]["state"] == "aborted" and seen["checkpoints"]["closed_unix"]
    assert seen["finishes"]["state"] == "finished"


def test_the_record_says_which_code_trained_and_keeps_gradient_norms_and_your_own_numbers(tmp_path):
    """Three captures: the git commit of the training code in the manifest, per-layer gradient norms at every
    logged step, and numbers the user logs. None of them changes training (the weights test above runs with them)."""
    import subprocess

    import circuitreel
    from circuitreel.offline import GRAD_LOG, read_training_records
    run = tmp_path / "runs" / "x"
    lora_train(tmp_path, run)
    spool = run / "spool"
    code = json.loads((spool / "spool.json").read_text())["code"]
    import sys
    script = Path(sys.argv[0])                                   # the running script is pytest: its repository, if any
    where = script.resolve().parent if script.is_file() else Path.cwd()
    here = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True)
    if here.returncode == 0:
        assert code["git_commit"] == here.stdout.strip() and isinstance(code["git_dirty_files"], int) and code["git_branch"]
    else:
        assert code is None

    grads = [json.loads(line) for line in (spool / GRAD_LOG).read_text().splitlines()]
    logged = [json.loads(line)["step"] for line in (spool / LOSSES).read_text().splitlines()]
    assert [g["step"] for g in grads] == logged == [3, 6, 9, 12]
    for g in grads:
        assert set(g["layers"]) == {"0", "1"} and all(v > 0 for v in g["layers"].values()) and g["unix"] > 0
        assert abs(g["total"] ** 2 - sum(v ** 2 for v in g["layers"].values())) < 1e-6 * max(1.0, g["total"] ** 2)

    circuitreel.log_metrics(run, 12, {"heldout_accuracy": 0.75, "note": "not a number", "n": torch.tensor(40)})
    circuitreel.log_metrics(run, 12, {"only": "words"})                       # nothing numeric: no row
    rows = [json.loads(line) for line in (spool / TRAINER_LOG).read_text().splitlines()]
    assert rows[-1]["step"] == 12 and rows[-1]["heldout_accuracy"] == 0.75 and rows[-1]["n"] == 40 and "note" not in rows[-1]
    assert "heldout_accuracy" in read_training_records(spool)["trainer_log"]["names"]

    off = tmp_path / "runs" / "off"
    (tmp_path / "hf").rename(tmp_path / "hf-x")
    lora_train(tmp_path, off, grads="off")
    assert not (off / "spool" / GRAD_LOG).exists()
    with pytest.raises(ValueError, match="grads must be"):
        lora_train(tmp_path, tmp_path / "runs" / "bad", grads="all")
