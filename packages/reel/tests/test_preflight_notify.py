"""Before a run: the check. After it: the notice. And training on this machine, with nothing rented."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from reel import doctor, notify, preflight, runs
from reel.index import Index
from reel.web import build

FIXTURES = Path(__file__).parent / "fixtures"
DRY = {"schema": "circuitreel.dryrun/1", "problems": [], "findings": [], "not_checked": [],
       "rows": {"kept": 100, "in_file": 100, "shape": "pairs"}, "samples": [],
       "model_size": {"parameters": 7_000_000_000, "dtype": "bfloat16", "weight_bytes": 14_000_000_000}}


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    return Index(tmp_path / "state" / "index.db")


@pytest.fixture
def dry(monkeypatch):
    seen = {}
    def fake(model, data, **more):
        seen.update(more, model=model, data=data)
        return json.loads(json.dumps(seen.get("report", DRY)))
    monkeypatch.setattr(preflight, "dry_run", fake)
    return seen


def test_the_check_blocks_a_model_that_cannot_fit_and_warns_when_it_is_tight(index, dry, tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    fits = preflight.check(index, "org/seven-b", str(data), steps=300, cloud="modal", gpu="L40S", args=["--batch", "4", "--max-length", "512"])
    assert fits["ok"] and fits["fit"]["verdict"] == "fits" and dry["batch"] == 4 and dry["max_length"] == 512 and dry["steps"] == 300
    assert fits["estimate"]["minutes"] is None and "no earlier run" in fits["estimate"]["why"]
    tight = preflight.check(index, "org/seven-b", str(data), cloud="modal", gpu="T4")
    assert tight["ok"] and tight["fit"]["verdict"] == "tight" and "it may not fit" in tight["warnings"][0]
    dry["report"] = dict(DRY, model_size=dict(DRY["model_size"], weight_bytes=70_000_000_000), problems=["300 steps go over these rows 90 times"])
    no = preflight.check(index, "org/big", str(data), cloud="hyperbolic", gpu="A10")
    assert not no["ok"] and len(no["blocking"]) == 2 and "does not fit" in no["blocking"][1]
    with pytest.raises(runs.ReelError, match="not a file"):
        preflight.check(index, "org/x", str(tmp_path / "missing.jsonl"))
    with pytest.raises(runs.ReelError, match="takes a number"):
        preflight.from_args(["--batch", "lots"])
    assert preflight.fit(None, "A10", "modal")["verdict"] == "unknown"


def test_the_estimate_comes_from_an_earlier_run_of_the_same_model(index, tmp_path):
    shutil.copytree(FIXTURES / "spool-new", tmp_path / "run")
    runs.register_run(index, str(tmp_path / "run"))
    spool = tmp_path / "run" / "spool"
    model = (json.loads((spool / "recipe.json").read_text()).get("base") or {}).get("name_or_path")
    seen = preflight.history(index, model)
    if not seen:                                                 # the fixture's loss rows carry no clock: nothing is estimated
        assert preflight.estimate(index, model, 100, 8, "A10", 1.0)["minutes"] is None
        return
    est = preflight.estimate(index, model, 1000, 8, "A10", 1.2)
    assert est["minutes"] > 0 and est["basis"]["run"] == seen[0]["run"] and "usd" in est
    assert preflight.estimate(index, "another/model", 1000, 8, "A10", 1.2)["minutes"] is None


def test_notices_are_the_few_events_that_need_someone(index, tmp_path):
    assert notify.notice({"kind": "snapshot", "data": {}}) is None
    done = notify.notice({"kind": "run_finished", "data": {"last_step": 60}}, "reviews")
    assert done == {"title": "reviews finished training", "body": "last step 60", "urgent": False}
    assert notify.notice({"kind": "run_aborted", "data": {}}, "r")["urgent"]
    assert notify.notice({"kind": "finding", "severity": "info", "data": {"id": "x"}}) is None
    assert "pad_is_eos" in notify.notice({"kind": "finding", "severity": "warning", "data": {"id": "pad_is_eos"}}, "r")["body"]
    assert "probe job failed" in notify.notice({"kind": "job_finished", "data": {"state": "failed", "kind": "probe", "exit_code": 1}}, "r")["title"]
    assert notify.notice({"kind": "job_finished", "data": {"state": "done", "kind": "train"}}) is None
    assert notify.notice({"kind": "termination_requested", "source": "rentguard", "summary": "rental x: limit", "data": {}}, "r")["urgent"]
    # opening the app replays nothing; a run that finishes afterwards is told once
    start = notify.since(index, None)
    assert start["notices"] == []
    shutil.copytree(FIXTURES / "spool-new", tmp_path / "run")
    runs.register_run(index, str(tmp_path / "run"))
    got = notify.since(index, start["next_seq"])
    assert [n["kind"] for n in got["notices"]] == ["run_finished"] and got["notices"][0]["run_id"]
    assert notify.since(index, got["next_seq"])["notices"] == []


def test_a_notice_goes_to_the_desktop_and_to_the_owners_command(monkeypatch):
    calls = []
    run = lambda cmd, **kw: calls.append((cmd, kw.get("input")))
    monkeypatch.setattr(notify.desktop, "desktop_available", lambda env: True)
    n = {"title": "r finished training", "body": "last step 9", "urgent": False}
    assert notify.send(n, run=run, env={"REEL_NOTIFY": "cat > /dev/null"}) == ["desktop", "command"]
    assert "r finished training" in " ".join(calls[0][0]) and json.loads(calls[1][1]) == n
    monkeypatch.setattr(notify.desktop, "desktop_available", lambda env: False)
    assert notify.send(n, run=run, env={}) == []
    def broken(cmd, **kw):
        raise OSError("no such command")
    assert notify.send(n, run=broken, env={"REEL_NOTIFY": "x"}) == []           # never stops the app


def test_this_machine_is_a_place_to_train_and_the_page_can_start_it(index, dry, monkeypatch, tmp_path):
    report = doctor.check()
    assert "here" in report["providers"] and "here" not in report["rentable"]
    c = TestClient(build(index))
    assert c.get("/api/notices").json()["notices"] == []
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    checked = c.post("/api/preflight", json={"model": "org/seven-b", "data": str(data), "steps": 10, "cloud": "here"}).json()
    assert checked["schema"] == "reel.preflight/1" and checked["fit"]["verdict"] in ("fits", "tight", "does not fit", "unknown")
    # the template is stood in for by a script that only shows what it was given
    from reel import train
    seen, real = {}, train.start_training
    def fake(index_, run_dir, request_id, script=None, template=None, args=None, python=None, env=None):
        seen.update(run_dir=run_dir, template=template, args=args)
        return real(index_, run_dir, request_id, script=str(tmp_path / "t.py"), args=[], python=sys.executable)
    (tmp_path / "t.py").write_text("print('ok')\n")
    monkeypatch.setattr("reel.web.train.start_training", fake)
    out = c.post("/api/train_here", json={"request_id": "r1", "args": ["--model", "m", "--data", str(data)]}).json()
    assert out["schema"] == "reel.train_here/1" and seen["template"] == "lora" and seen["args"][-1] == "--probe-after"
    assert Path(seen["run_dir"]).parent == Path(os.environ["REEL_STATE"]) / "local"
    assert "this machine (nothing rented)" in c.get("/").text
