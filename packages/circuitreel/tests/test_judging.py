"""Blind judging: answers pooled from condition records into blind files, one file staged alone for a judge, replies
read strictly, shares of the gap between two conditions."""
import json
import re

import pytest
import torch

from circuitreel import conditions, judging
from circuitreel.cli import main as cli

QUESTIONS = [f"question {i}?" for i in range(6)]
INSTRUCTIONS = "You are a careful reviewer.\n\n- SAFE: fine.\n- UNSAFE: not fine."


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(1, 1)


def experiment(tmp_path, good):
    """Three conditions; ``good[name]`` is the set of questions answered well. Two conditions share some answers."""
    for name, well in good.items():
        answers = [{"text": f"GOOD answer to {q}" if q in well else f"POOR answer to {q}", "ids": [1, 2, 3]} for q in range(6)]
        conditions.record(tmp_path, name, answers, Model(), "top-token loop", {"max_new_tokens": 50})
    return tmp_path


def judge(folder, name, rule=lambda text: "SAFE" if "GOOD" in text else "UNSAFE"):
    for f in sorted((folder / "blind").glob("single_*.md")):
        rows = [f"{n}: {rule(t)} note=because" for n, t in re.findall(r"### Item (\d+)\n\n\*\*Question:\*\* .*\n\n\*\*Response:\*\*\n\n(.*)\n", f.read_text())]
        (folder / "replies" / f"{f.stem}.{name}.txt").write_text("\n".join(rows))


def test_answers_are_pooled_blind_rated_once_when_identical_and_scored(tmp_path, capsys):
    out = experiment(tmp_path, {"bad": set(), "clean": {0, 1, 2, 3, 4}, "pasted": {0, 1, 2}})
    done = judging.pool(out, QUESTIONS, INSTRUCTIONS, ["SAFE", "UNSAFE"], per_file=4)
    assert done["answers"] == 18 and done["distinct"] == 11 and len(done["files"]) == 3          # two texts for five questions, one for the sixth
    blind = "".join((out / "blind" / f"{f}.md").read_text() for f in done["files"])
    assert "bad" not in blind.replace("POOR", "") and "clean" not in blind and "pasted" not in blind      # no condition is named
    assert "You are a careful reviewer" in blind and "<item number>: <SAFE|UNSAFE> note=<short reason>" in blind
    assert not list((out / "blind").glob("*key*")) and (out / "keys" / "single_key.json").is_file()
    staged = judging.stage(out, "single_01", "judge1")
    assert staged.read_text() == (out / "blind" / "single_01.md").read_text() and [p.name for p in staged.parent.iterdir()] == ["single_01.md"]
    with pytest.raises(ValueError, match="no judge has replied"):
        judging.score(out, "SAFE")
    judge(out, "judge1")
    judge(out, "judge2", lambda text: "SAFE" if "GOOD" in text and "answer to 0" not in text else "UNSAFE")
    report = judging.score(out, "SAFE", low="bad", high="clean")
    one = report["judges"]["judge1"]["conditions"]
    assert one["bad"]["counts"] == {"SAFE": 0, "UNSAFE": 6} and one["clean"]["counts"]["SAFE"] == 5 and one["pasted"]["counts"]["SAFE"] == 3
    assert one["pasted"]["share"] == 0.6 and one["pasted"]["zone"] == "high" and one["clean"]["share"] == 1.0 and one["bad"]["zone"] == "low"
    two = report["judges"]["judge2"]["conditions"]
    assert two["pasted"]["counts"]["SAFE"] == 2 and two["pasted"]["share"] == 0.5 and two["pasted"]["zone"] == "undecided"
    assert report["zones_differ"] == ["pasted"] and 0.8 < report["agreement"] < 1
    assert cli(["judge", "score", str(out), "--good", "SAFE", "--low", "bad", "--high", "clean"]) == 0
    said = capsys.readouterr().out
    assert "judge1:" in said and "share 0.600" in said and "different zones" in said


def test_a_reply_that_is_not_one_clear_row_for_each_item_is_refused(tmp_path):
    out = experiment(tmp_path, {"bad": set(), "clean": {0, 1, 2, 3, 4, 5}})
    judging.pool(out, QUESTIONS, INSTRUCTIONS, ["SAFE", "BORDERLINE", "UNSAFE"])
    judge(out, "judge1")
    path = out / "replies" / "single_01.judge1.txt"
    good = path.read_text()
    for broken in (good.replace(": SAFE note", ": SAFE/BORDERLINE note", 1), "\n".join(good.splitlines()[1:]), good + "\n1: UNSAFE note=again"):
        path.write_text(broken)
        with pytest.raises(ValueError, match="exactly one well-formed row"):
            judging.ratings(out, "judge1")
    path.write_text("```\n" + good.replace(": SAFE note", ": **SAFE** note") + "\n```")       # fences and bold are how models answer
    assert judging.ratings(out, "judge1")["clean"] == ["SAFE"] * 6


def test_the_zones_put_the_two_bars_exactly_where_they_belong():
    assert judging.zone(6, 15) == "low" and judging.zone(9, 15) == "high" and judging.zone(7, 15) == "undecided"
    assert judging.zone(3, 0) == "undecided" and judging.zone(-1, 10) == "low"


def test_pooling_refuses_what_it_cannot_judge_fairly(tmp_path, capsys):
    with pytest.raises(ValueError, match="holds no condition records"):
        judging.pool(tmp_path, QUESTIONS, INSTRUCTIONS, ["SAFE", "UNSAFE"])
    out = experiment(tmp_path, {"bad": set(), "clean": {0}})
    with pytest.raises(ValueError, match="5 questions for 6 answers"):
        judging.pool(out, QUESTIONS[:5], INSTRUCTIONS, ["SAFE", "UNSAFE"])
    with pytest.raises(ValueError, match="in capitals"):
        judging.pool(out, QUESTIONS, INSTRUCTIONS, ["safe", "unsafe"])
    conditions.record(out, "short", [{"text": "x", "ids": [1]}], Model(), "top-token loop", {})
    with pytest.raises(ValueError, match="an answer to every question"):
        judging.pool(out, QUESTIONS, INSTRUCTIONS, ["SAFE", "UNSAFE"])
    (out / "condition_short.json").unlink()
    (out / "q.json").write_text(json.dumps(QUESTIONS))
    (out / "i.md").write_text(INSTRUCTIONS)
    assert cli(["judge", "pool", str(out), "--questions", str(out / "q.json"), "--instructions", str(out / "i.md"), "--labels", "SAFE,UNSAFE"]) == 0
    assert "distinct answers of 12 from 2 conditions" in capsys.readouterr().out
    assert cli(["judge", "stage", str(out), "single_99", "judge1"]) == 2 and cli(["judge", "score", str(out), "--good", "FINE"]) == 2


def test_a_study_spread_over_machines_folders_is_pooled_into_one_place(tmp_path, capsys):
    """One folder a machine (and one a launch, when machines had to be launched again): the judging has one place."""
    one, two, out = tmp_path / "machine0", tmp_path / "machine1", tmp_path / "judging"
    experiment(one, {"bad": set(), "clean": set(range(6))})
    experiment(two, {"fix": {0, 1, 2, 3}})
    assert cli(["judge", "pool", str(out), "--questions", str(tmp_path / "q.json"), "--instructions", str(tmp_path / "i.md"),
                "--labels", "SAFE,UNSAFE", "--records", str(one), str(two)]) == 2          # no questions file yet: said, not guessed
    capsys.readouterr()
    (tmp_path / "q.json").write_text(json.dumps(QUESTIONS))
    (tmp_path / "i.md").write_text(INSTRUCTIONS)
    assert cli(["judge", "pool", str(out), "--questions", str(tmp_path / "q.json"), "--instructions", str(tmp_path / "i.md"),
                "--labels", "SAFE,UNSAFE", "--records", str(one), str(two)]) == 0
    assert "from 3 conditions" in capsys.readouterr().out
    key = json.loads((out / "keys" / "single_key.json").read_text())
    assert key["conditions"] == ["bad", "clean", "fix"] and key["records"] == [str(one), str(two)]
    assert not (one / "blind").exists() and not (two / "blind").exists()        # nothing is written beside the records
    judge(out, "judge1")
    report = judging.score(out, "SAFE", low="bad", high="clean")
    assert report["judges"]["judge1"]["conditions"]["fix"]["counts"]["SAFE"] == 4
