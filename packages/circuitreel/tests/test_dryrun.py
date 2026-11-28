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
