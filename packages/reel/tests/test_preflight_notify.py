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
    def fake(index_, run_dir, request_id, script=None, template=None, args=None, python=None, env=None, skip_preflight=False):
        seen.update(run_dir=run_dir, template=template, args=args, skip_preflight=skip_preflight)
        return real(index_, run_dir, request_id, script=str(tmp_path / "t.py"), args=[], python=sys.executable)
    (tmp_path / "t.py").write_text("print('ok')\n")
    monkeypatch.setattr("reel.web.train.start_training", fake)
    out = c.post("/api/train_here", json={"request_id": "r1", "args": ["--model", "m", "--data", str(data)]}).json()
    assert out["schema"] == "reel.train_here/1" and seen["template"] == "lora" and seen["args"][-1] == "--probe-after"
    assert seen["skip_preflight"] is False                       # the page says so itself when a person has seen the check
    c.post("/api/train_here", json={"request_id": "r2", "args": ["--model", "m", "--data", str(data)], "skip_preflight": True})
    assert seen["skip_preflight"] is True
    assert Path(seen["run_dir"]).parent == Path(os.environ["REEL_STATE"]) / "local"
    assert "this machine (nothing rented)" in c.get("/").text


def test_replies_and_exports_are_circuitreels_commands_run_as_jobs(index, monkeypatch, tmp_path):
    from reel import analyse, jobs
    shutil.copytree(FIXTURES / "spool-new", tmp_path / "run")
    rid = runs.register_run(index, str(tmp_path / "run")).run_id
    started = []
    def fake(index_, kind, run_dir, command, request_id, args, **more):
        started.append((kind, command, args))
    monkeypatch.setattr(jobs, "start", fake)
    monkeypatch.setattr(analyse, "pick_device", lambda d: "cpu")
    analyse.start_replies(index, rid, "r1", ["Review: Dull.\nSentiment:", " "], how="chat", max_new_tokens=8)
    kind, cmd, args = started[-1]
    assert kind == "replies" and cmd[1:4] == ["-m", "circuitreel", "replies"] and cmd[-2:] == ["--prompt", "Review: Dull.\nSentiment:"]
    assert "--as" in cmd and cmd[cmd.index("--as") + 1] == "chat" and args["prompts"] == ["Review: Dull.\nSentiment:"]
    with pytest.raises(runs.ReelError, match="raw"):
        analyse.start_replies(index, rid, "r2", how="loud")
    with pytest.raises(runs.ReelError, match="at most 20"):
        analyse.start_replies(index, rid, "r3", ["p"] * 21)
    assert analyse.replies(index, rid)["replies"] is None
    (tmp_path / "run" / "replies.json").write_text(json.dumps({"format": "circuitreel.replies/1", "steps": [0, 60], "prompts": []}))
    assert analyse.replies(index, rid)["replies"]["steps"] == [0, 60]
    # export: the adapter alone, the merged model, or a GGUF file when llama.cpp's converter is on this machine
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(runs.ReelError, match="LLAMA_CPP_DIR"):
        analyse.start_export(index, rid, "x1", str(tmp_path / "out"), gguf="q8_0")
    with pytest.raises(runs.ReelError, match="one of f16"):
        analyse.start_export(index, rid, "x2", str(tmp_path / "out"), gguf="q4_k_m")
    (tmp_path / "llama").mkdir()
    (tmp_path / "llama" / "convert_hf_to_gguf.py").write_text("")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path / "llama"))
    with pytest.raises(runs.ReelError, match="merged in"):
        analyse.start_export(index, rid, "x3", str(tmp_path / "out"), merge=False, gguf="f16")
    analyse.start_export(index, rid, "x4", str(tmp_path / "out"), gguf="q8_0")
    assert started[-1][1][-2:] == ["--gguf", "q8_0"] and started[-1][2]["gguf"] == "q8_0"
    analyse.start_export(index, rid, "x5", str(tmp_path / "out"), merge=False)
    assert started[-1][1][-1] == "--no-merge" and "gguf" not in started[-1][2]
    c = TestClient(build(index))
    assert c.get(f"/api/runs/{rid}/replies").json()["schema"] == "reel.replies/1"
    assert c.get(f"/api/runs/{rid}/exports").json() == {"schema": "reel.exports/1", "run_id": rid, "exports": []}
    assert "Take it away" in c.get("/").text


def test_two_runs_are_compared_from_what_was_recorded(index, tmp_path):
    from reel import compare
    shutil.copytree(FIXTURES / "spool-new", tmp_path / "a")
    shutil.copytree(FIXTURES / "spool-new", tmp_path / "b")
    spool = tmp_path / "b" / "spool"
    manifest = json.loads((spool / "spool.json").read_text())
    manifest["run_id"] = "b" * 32                                 # another run, with one setting changed
    (spool / "spool.json").write_text(json.dumps(manifest))
    training = json.loads((spool / "training.json").read_text())
    training.setdefault("arguments", {})["learning_rate"] = 0.5
    (spool / "training.json").write_text(json.dumps(training))
    a, b = runs.register_run(index, str(tmp_path / "a"), "first").run_id, runs.register_run(index, str(tmp_path / "b"), "second").run_id
    assert a != b
    got = compare.compare(index, a, b)
    assert [d["name"] for d in got["different"]] == ["learning_rate"] and got["different"][0]["b"] == 0.5
    assert got["same_probe_prompts"] and got["final_accuracy"] and all(f["difference"] == 0 for f in got["final_accuracy"])
    assert got["a"]["loss"]["steps"] and got["final_loss"]["a"] == got["final_loss"]["b"]
    assert "another seed" in got["notes"][-1]
    (spool / "probes.jsonl").write_text((spool / "probes.jsonl").read_text() + "\n")
    other = compare.compare(index, a, b)
    assert not other["same_probe_prompts"] and all(f["difference"] is None for f in other["final_accuracy"])
    assert "different prompts" in " ".join(other["notes"])
    with pytest.raises(runs.ReelError, match="two different"):
        compare.compare(index, a, a)
    c = TestClient(build(index))
    assert c.get("/api/compare", params={"a": a, "b": b}).json()["schema"] == "reel.compare/1"
    assert c.get("/api/compare", params={"a": a, "b": "nope"}).status_code == 400


def test_the_page_on_watching_a_run_agrees_with_the_code_and_agents_are_told():
    """What is live, where a probe runs and what moves is said once, in docs/watching-a-run.md, and in short to
    every agent that connects. Both name the real settings and the real threshold."""
    from reel import mirror, server
    page = (Path(__file__).parents[3] / "docs" / "watching-a-run.md").read_text()
    assert mirror.WEIGHTS_CAP == 2 * 1024 ** 3                    # the page and the tools both say 2 GB
    for word in ("follow_gpu", "start_following", "start_replies", "start_export", "under 2 GB"):
        assert word in page and word in server.INSTRUCTIONS, word
    assert "probed after training, not during" in server.INSTRUCTIONS
    assert "watching-a-run.md" in (Path(__file__).parents[3] / "AGENTS.md").read_text()


def test_a_session_budget_holds_every_launch_of_one_server_together(index, monkeypatch, tmp_path):
    from reel import orchestrate
    assert orchestrate.session_budget() is None
    orchestrate.within_session_budget(index, {"max_cost_usd": 999.0}, "r0")          # no budget set: nothing is refused
    monkeypatch.setenv("REEL_SESSION_BUDGET_USD", "1.00")
    jobs_seen = []
    monkeypatch.setattr(index, "jobs", lambda *a, **k: jobs_seen)
    def launched(name, most, spent=None, ended=False, kind="launch"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "launch-plan.json").write_text(json.dumps({"max_cost_usd": most}))
        (folder / "launch.json").write_text(json.dumps({"estimated_usd": spent, "ended_unix": 1.0 if ended else None}))
        jobs_seen.append({"kind": kind, "run_dir": str(folder), "request_id": name})
    launched("one", 0.40, spent=0.10, ended=True)                # ended: counts for what it cost
    launched("two", 0.40, spent=0.05)                            # still going: counts for the most it may cost
    launched("probe", 9.0, kind="probe")                         # not a launch of its own
    assert orchestrate.committed_usd(index) == 0.5
    orchestrate.within_session_budget(index, {"max_cost_usd": 0.50}, "three")
    with pytest.raises(runs.ReelError, match=r"session budget is \$1.00.*account for \$0.50.*up to \$0.60"):
        orchestrate.within_session_budget(index, {"max_cost_usd": 0.60}, "three")
    orchestrate.within_session_budget(index, {"max_cost_usd": 0.90}, "two")           # a repeat of a launch is not counted twice
    monkeypatch.setenv("REEL_SESSION_BUDGET_USD", "lots")
    with pytest.raises(runs.ReelError, match="not a number"):
        orchestrate.session_budget()
