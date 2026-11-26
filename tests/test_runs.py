"""The read tools against run directories that circuitreel really wrote (tests/fixtures/README.md says how).

``*-old`` were recorded by circuitreel before it wrote run ids, hosts and times on log rows; ``*-new`` after.
Weight files are left out of the fixtures; nothing here loads a model."""
import asyncio
import json
import shutil
from pathlib import Path

import pytest

from reel import runs
from reel.index import Index
from reel.server import build

FIXTURES = Path(__file__).parent / "fixtures"
KINDS = {"spool-old": "spool", "spool-new": "spool", "ckpt-old": "checkpoint", "ckpt-new": "checkpoint"}


@pytest.fixture
def fx(tmp_path):
    shutil.copytree(FIXTURES, tmp_path / "fx")
    for name in ("ckpt-old", "ckpt-new"):                        # the Trainer's folder is not on this machine
        path = tmp_path / "fx" / name / "spool" / "weights.json"
        doc = json.loads(path.read_text())
        doc["checkpoint_dir"] = str(tmp_path / "elsewhere" / name)
        path.write_text(json.dumps(doc))
    return tmp_path / "fx"


@pytest.fixture
def index(tmp_path):
    return Index(tmp_path / "state" / "index.db")


def test_every_kind_registers_and_keeps_its_id(fx, index, tmp_path):
    ids = {}
    for name, kind in KINDS.items():
        r = runs.register_run(index, str(fx / name))
        assert r.run.kind == kind and not r.already_registered and r.run.state == "finished" and r.run.step == 60
        again = runs.register_run(index, str(fx / name / "spool"))           # the spool itself is accepted too
        assert again.run_id == r.run_id and again.already_registered
        ids[name] = (r.run_id, r.id_source)
    assert ids["spool-new"][1] == ids["ckpt-new"][1] == "manifest"
    assert ids["spool-new"][0] == json.loads((fx / "spool-new/spool/spool.json").read_text())["run_id"]
    assert ids["spool-old"][1] == "derived" and len(ids["spool-old"][0]) == 12
    assert ids["ckpt-old"][1] == "assigned"
    assert len({i for i, _ in ids.values()}) == 4

    # a copy on "another machine": its own index, the directory somewhere else
    other = Index(tmp_path / "state2" / "index.db")
    shutil.copytree(fx, tmp_path / "copy")
    for name in KINDS:
        assert runs.register_run(other, str(tmp_path / "copy" / name)).run_id == ids[name][0], name


def test_an_old_checkpoint_run_copied_before_registration_gets_another_id(index, tmp_path):
    """The stated limit: nothing in an old weights.json is unique, so two copies registered separately differ."""
    for n in ("a", "b"):
        shutil.copytree(FIXTURES / "ckpt-old", tmp_path / n)
    a, b = (runs.register_run(index, str(tmp_path / n)) for n in ("a", "b"))
    assert a.run_id != b.run_id and a.id_source == b.id_source == "assigned"
    assert json.loads((tmp_path / "a" / "spool" / "run_id.json").read_text())["run_id"] == a.run_id


def test_what_is_not_a_watched_run_is_refused(index, tmp_path):
    (tmp_path / "out" / "checkpoint-10").mkdir(parents=True)
    with pytest.raises(runs.ReelError, match="not recorded with circuitreel.watch"):
        runs.register_run(index, str(tmp_path / "out"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(runs.ReelError, match="not a circuitreel run directory"):
        runs.register_run(index, str(tmp_path / "empty"))
    with pytest.raises(runs.ReelError, match="not a directory"):
        runs.register_run(index, str(tmp_path / "nowhere"))
    with pytest.raises(runs.ReelError, match="no run with id"):
        runs.run_status(index, "abc")
    assert index.runs() == []


def test_run_status_reads_training_probe_and_rental(fx, index):
    new = runs.run_status(index, runs.register_run(index, str(fx / "spool-new")).run_id)
    t = new.training
    assert (t.state, t.step, t.total_steps, t.last_snapshot_step) == ("finished", 60, 60, 60)
    assert 0 < t.loss < 1 and t.loss_at and t.last_snapshot_at_source == "recorded" and t.trainer_device == "cpu"
    assert new.findings.warnings == 0 and new.rental.provider == "lambda" and new.rental.rental_id == "0a1b2c"
    p = new.probe
    assert p.mode == "answers" and p.state == "finished" and p.steps[0] == 0 and p.steps[-1] == 60
    taught = next(g for g in p.groups if g.group == "taught")
    assert taught.step == 60 and taught.accuracy == 1.0 and taught.n == 20
    assert (p.chat_retention.first_correct, p.chat_retention.kept, p.chat_retention.questions) == (50, 45, 60)
    assert new.machine is None and new.jobs == []

    old = runs.run_status(index, runs.register_run(index, str(fx / "spool-old")).run_id)
    assert old.training.step == 60 and old.training.loss_at is None and old.training.trainer_host is None
    assert old.probe is None and old.rental is None and old.training.last_snapshot_at_source == "recorded"


def test_run_status_while_a_probe_is_still_writing(fx, index):
    """circuitreel keeps a running probe's record in run.live.json, beside the last finished run.json."""
    rid = runs.register_run(index, str(fx / "spool-new")).run_id
    assert runs.run_status(index, rid).probe_in_progress is None
    shutil.copy(FIXTURES / "running-run.json", fx / "spool-new" / "run.live.json")
    status = runs.run_status(index, rid)
    live, done = status.probe_in_progress, status.probe
    assert live.state == "running" and live.mode == "answers" and 1 < len(live.steps) < 11 and live.job_state is None
    assert live.chat_retention is None and {g.step for g in live.groups} == {live.steps[-1]}
    # the last finished probe is still what `probe` describes: a partial record never hides it
    assert done.state == "finished" and len(done.steps) == 11 and done.chat_retention.kept == 45
    old = runs.run_status(index, runs.register_run(index, str(fx / "spool-old")).run_id)
    assert old.probe is None and old.probe_in_progress is None


def test_checkpoint_runs_show_a_snapshot_only_when_the_trainers_folder_is_here(fx, index, tmp_path):
    rid = runs.register_run(index, str(fx / "ckpt-new")).run_id
    t = runs.run_status(index, rid).training
    assert t.step == 60 and t.last_snapshot_step is None and t.last_snapshot_at is None
    for n in (10, 20):
        d = tmp_path / "elsewhere" / "ckpt-new" / f"checkpoint-{n}"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(b"")
    (tmp_path / "elsewhere" / "ckpt-new" / "checkpoint-30").mkdir()          # still being written: no adapter file
    t = runs.run_status(index, rid).training
    assert t.last_snapshot_step == 20 and t.last_snapshot_at and t.last_snapshot_at_source == "file_time"


def test_findings_hold_no_training_rows(fx, index):
    """The fixture's first-batch record holds the user's rows as token ids (no tokenizer was at hand to decode them
    when it was recorded). Neither the ids nor anything else row by row reaches a reply."""
    example = json.loads((FIXTURES / "spool-new/spool/first_batch.json").read_text())["examples"][0]
    ids = json.dumps(example["input_ids"])[1:-1]
    assert len(example["input_ids"]) > 8
    for name in KINDS:
        rid = runs.register_run(index, str(fx / name)).run_id
        f = runs.findings(index, rid)
        assert "first_batch" in f.records and "training" in f.records
        assert all(x.severity in ("warning", "note") for x in f.findings) and isinstance(f.not_checked, list)
        for reply in (f, runs.run_status(index, rid)):
            dumped = reply.model_dump_json()
            assert ids not in dumped and ids.replace(", ", ",") not in dumped and '"examples"' not in dumped


def test_series_is_thinned_and_says_what_exists(fx, index):
    rid = runs.register_run(index, str(fx / "spool-new")).run_id
    s = runs.series(index, rid, ["loss", "learning_rate"], max_points=5)
    assert {"loss", "learning_rate", "grad_norm"} <= set(s.available_names) and "unix" not in s.available_names
    loss = s.series["loss"]
    assert loss.total_points == 12 and len(loss.steps) == 5 and loss.steps[0] == 5 and loss.steps[-1] == 60
    assert loss.unix and loss.unix == sorted(loss.unix) and loss.values[-1] < loss.values[0]
    assert runs.series(index, rid, ["loss"], from_step=30, to_step=40).series["loss"].steps == [30, 35, 40]
    old = runs.series(index, runs.register_run(index, str(fx / "spool-old")).run_id, ["loss"])
    assert old.series["loss"].unix is None and old.series["loss"].total_points == 12
    with pytest.raises(runs.ReelError, match="not logged in this run: accuracy"):
        runs.series(index, rid, ["accuracy"])
    with pytest.raises(runs.ReelError, match="max_points"):
        runs.series(index, rid, ["loss"], max_points=1)


def test_a_moved_run_says_so_and_registers_again_under_the_same_id(fx, index, tmp_path):
    rid = runs.register_run(index, str(fx / "spool-new"), name="mine").run_id
    (fx / "spool-new").rename(tmp_path / "moved")
    assert runs.list_runs(index).runs[0].available is False
    with pytest.raises(runs.ReelError, match="can no longer be read"):
        runs.run_status(index, rid)
    again = runs.register_run(index, str(tmp_path / "moved"))
    assert again.run_id == rid and again.already_registered and again.run.name == "mine" and again.run.available


def test_the_mcp_server_lists_five_tools_and_answers_with_the_schema(fx, tmp_path):
    from mcp import Client

    async def go():
        async with Client(build(Index(tmp_path / "s" / "index.db"))) as client:
            tools = await client.list_tools()
            names = sorted(t.name for t in tools.tools)
            reg = await client.call_tool("register_run", {"path": str(fx / "spool-new")})
            rid = reg.structured_content["run_id"]
            status = await client.call_tool("run_status", {"run_id": rid})
            bad = await client.call_tool("run_status", {"run_id": "nope"})
            schema = next(t for t in tools.tools if t.name == "run_status").output_schema
            return names, status.structured_content, bad, schema
    names, status, bad, schema = asyncio.run(go())
    assert names == ["findings", "list_runs", "register_run", "run_status", "series"]
    assert status["schema"] == "reel.run_status/1" and status["training"]["step"] == 60 and status["probe"]["mode"] == "answers"
    assert bad.is_error and "no run with id" in bad.content[0].text
    assert "training" in schema["properties"] and "schema" in schema["properties"]
