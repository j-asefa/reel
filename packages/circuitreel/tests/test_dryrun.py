"""The check made before training: the data laid out as the template will lay it out, and what is wrong with it."""
import json

import pytest

from circuitreel import dryrun
from circuitreel.templates import rows as R

WORDS = ["<pad>", "<eos>", "<unk>", "good", "bad", "film", "the", "was", "Answer:", "positive", "negative", "a", "of"]


@pytest.fixture
def tok(monkeypatch):
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: fast)
    monkeypatch.setattr(dryrun, "_size", lambda model: {"parameters": 1000})
    return fast


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_rows_are_laid_out_once_for_the_check_and_the_run(tok):
    row = R.encode({"prompt": "the film was good Answer:", "answer": "positive"}, tok, "pairs")
    assert row["labels"][:5] == [-100] * 5 and row["labels"][5:] == row["input_ids"][5:] == [9, 1]     # the answer and its end
    with pytest.raises(R.RowError, match="prompt"):
        R.encode({"text": "x"}, tok, "pairs")
    with pytest.raises(R.RowError, match="no chat template"):
        R.encode({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}, tok, "chat")
    with pytest.raises(R.RowError, match="assistant turn"):
        R.encode({"messages": [{"role": "user", "content": "a"}]}, tok, "chat")
    assert R.shape_of([{"messages": []}]) == "chat" and R.shape_of([{"prompt": "a"}]) == "pairs"


def test_a_dry_run_shows_the_rows_and_says_what_would_go_wrong(tok, tmp_path):
    data = write(tmp_path / "d.jsonl", [{"prompt": f"the film was {w} Answer:", "answer": a}
                                        for w, a in (("good", "positive"), ("bad", "negative"))] * 20)
    ok = dryrun.check("tiny", data, steps=20, batch=8)
    assert ok["problems"] == [] and ok["rows"]["kept"] == 40 and ok["rows"]["shape"] == "pairs"
    assert ok["samples"][0]["graded"].split() == ["positive", "<eos>"] and ok["samples"][0]["ends_on_a_stop_token"]
    assert ok["schedule"]["passes_over_the_data"] == 4.0 and ok["model_size"]["weight_bytes"] == 4000
    assert "rows: 40 of 40" in dryrun.text(ok)
    many = dryrun.check("tiny", data, steps=2000, batch=8)
    assert "about 400 times" in many["problems"][0]
    few = dryrun.check("tiny", data, steps=1, batch=8)
    assert "see only 20%" in few["problems"][0]
    long = dryrun.check("tiny", data, max_length=3)
    assert long["rows"]["kept"] == 0 and "no row is left" in long["problems"][0]
    broken = dryrun.check("tiny", write(tmp_path / "b.jsonl", [{"text": "x"}, {"prompt": "a", "answer": "good"}]))
    assert "1 of 2 rows cannot be used; row 1" in broken["problems"][0]
    (tmp_path / "n.jsonl").write_text("not json\n")
    assert "line 1" in dryrun.check("tiny", str(tmp_path / "n.jsonl"))["problems"][0]


def test_the_command_exits_one_when_there_is_a_problem(tok, tmp_path, capsys):
    from circuitreel import cli
    data = write(tmp_path / "d.jsonl", [{"prompt": "the film was good Answer:", "answer": "positive"}] * 4)
    assert cli.main(["dry-run", "--model", "tiny", "--data", data, "--steps", "2", "--batch", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "circuitreel.dryrun/1"
    assert cli.main(["dry-run", "--model", "tiny", "--data", data, "--steps", "900"]) == 1


def test_gguf_is_llama_cpps_converter_found_and_run_not_copied(tmp_path):
    from circuitreel import gguf
    from circuitreel.offline import SetupError
    model = tmp_path / "model"
    model.mkdir()
    with pytest.raises(SetupError, match="LLAMA_CPP_DIR"):
        gguf.convert(model, env={"PATH": str(tmp_path)})
    with pytest.raises(SetupError, match="llama-quantize"):
        gguf.convert(model, outtype="q4_k_m", env={"PATH": str(tmp_path)})
    home = tmp_path / "llama.cpp"
    (home / "gguf-py").mkdir(parents=True)
    (home / "convert_hf_to_gguf.py").write_text("")
    env = {"PATH": str(tmp_path), "LLAMA_CPP_DIR": str(home)}
    assert gguf.converter(env) == home / "convert_hf_to_gguf.py"
    calls = []
    def run(cmd, **kw):
        calls.append((cmd, kw["env"]))
        (model / "model-q8_0.gguf").write_bytes(b"GGUF")
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    out = gguf.convert(model, outtype="q8_0", env=env, run=run)
    assert out["bytes"] == 4 and out["file"].endswith("model-q8_0.gguf") and calls[0][0][-2:] == ["--outtype", "q8_0"]
    assert calls[0][1]["PYTHONPATH"].startswith(str(home / "gguf-py"))           # llama.cpp's own gguf package is used
    missing = lambda cmd, **kw: type("Done", (), {"returncode": 1, "stdout": "", "stderr": "ModuleNotFoundError: No module named 'sentencepiece'"})()
    (model / "model-q8_0.gguf").unlink()
    with pytest.raises(SetupError, match="pip install sentencepiece"):
        gguf.convert(model, outtype="q8_0", env=env, run=missing)
    (model / "adapter_config.json").write_text("{}")
    with pytest.raises(SetupError, match="adapter"):
        gguf.convert(model, env=env)


def test_replies_take_a_few_prompts_from_each_group_taught_first(tmp_path):
    from circuitreel import replies
    spool = tmp_path / "spool"
    spool.mkdir()
    rows = [{"prompt": f"{g}{i}", "target": " x", "group": g} for g in ("copy", "taught", "sum") for i in range(4)]
    (spool / "probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = replies.own_prompts(tmp_path, limit=5)
    assert [p["prompt"] for p in got] == ["taught0", "copy0", "sum0", "taught1", "copy1"] and got[0]["expected"] == " x"
    assert replies.own_prompts(tmp_path / "none") == []
    out = {"steps": [0, 60], "asked_as": "raw", "max_new_tokens": 8, "prompts": [{"prompt": "a", "expected": " b", "replies": {"0": "zz", "60": " b"}}]}
    assert "step     60: ' b'" in replies.text(out)


def test_a_probe_writes_what_the_model_says_at_every_snapshot_it_visits(tmp_path, monkeypatch):
    from circuitreel import replies
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "probes.jsonl").write_text(json.dumps({"prompt": "Review: Dull.\nSentiment:", "target": " negative", "group": "taught"}) + "\n")
    class Model:
        training = True
        def eval(self): self.training = False
        def train(self, mode=True): self.training = mode
    said = iter(["rambling", " negative"])
    monkeypatch.setattr(replies, "_ask", lambda model, tok, text, how, n: next(said))
    model, live = Model(), replies.Live(spool, tmp_path, tok=object())
    live.after(model, 60)                                         # a follower probes the newest first
    first = json.loads((tmp_path / "replies.json").read_text())
    assert first["steps"] == [60] and first["during"] == "probe" and model.training is True
    live.after(model, 0)
    both = json.loads((tmp_path / "replies.json").read_text())
    assert both["steps"] == [0, 60] and both["prompts"][0]["replies"] == {"60": "rambling", "0": " negative"}
    assert both["prompts"][0]["expected"] == " negative" and not (tmp_path / "replies.json.tmp").exists()
    # a reply that cannot be made stops the replies, never the probe
    def broken(*a):
        raise RuntimeError("no generate")
    monkeypatch.setattr(replies, "_ask", broken)
    notes = []
    live.log = notes.append
    live.after(model, 120)
    live.after(model, 180)
    assert live.failed and len(notes) == 1 and "the probe goes on" in notes[0]
    assert json.loads((tmp_path / "replies.json").read_text())["steps"] == [0, 60]
    assert replies.Live(tmp_path / "nothing", tmp_path, tok=object()).asked == []      # no probe prompts: nothing asked


def test_a_dry_run_compares_the_probe_file_with_the_training_data(tok, tmp_path):
    rows = [{"prompt": f"the film was {w} Answer:", "answer": a} for w, a in (("good", "positive"), ("bad", "negative"))] * 20
    data = write(tmp_path / "d.jsonl", rows)
    held = write(tmp_path / "held.jsonl", [{"prompt": "a film of the good Answer:", "target": " positive", "foil": " negative"}])
    leaked = write(tmp_path / "leaked.jsonl", [{"prompt": "The film  was good Answer:", "target": " positive", "foil": " negative"},
                                               {"prompt": "a film of the good Answer:", "target": " positive", "foil": " negative"}])
    clean = dryrun.check("tiny", data, steps=20, batch=8, probes=held)
    assert clean["held_out"]["exact"] == 0 and not [f for f in clean["findings"] if f["id"] == "held_out_rows_in_training_data"]
    found = dryrun.check("tiny", data, steps=20, batch=8, probes=leaked)
    f = [f for f in found["findings"] if f["id"] == "held_out_rows_in_training_data"][0]
    assert f["severity"] == "warning" and "1 of the 2 probe rows" in f["message"]
    assert "held out: 1 of the 2 probe rows are also in the training data" in dryrun.text(found)
    # without a probe file the comparison is said not to have been made
    assert any(line.startswith("held_out_rows_in_training_data: no probe file") for line in dryrun.check("tiny", data)["not_checked"])
