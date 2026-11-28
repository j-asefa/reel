"""The page's API: the same functions as the MCP tools, over HTTP."""
import json
import shutil
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from reel.index import Index
from reel.web import build

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def client(tmp_path):
    shutil.copytree(FIXTURES, tmp_path / "fx")
    return TestClient(build(Index(tmp_path / "state" / "index.db"))), tmp_path / "fx"


def test_the_page_and_its_api(client):
    c, fx = client
    page = c.get("/")
    assert page.status_code == 200 and "<title>reel</title>" in page.text
    assert "http://" not in page.text.replace("http://www.w3.org", "") and "https://" not in page.text   # nothing fetched from elsewhere
    assert c.get("/api/runs").json()["runs"] == []
    reg = c.post("/api/runs", json={"path": str(fx / "spool-new")}).json()
    rid = reg["run_id"]
    assert reg["schema"] == "reel.registered/1" and c.get("/api/runs").json()["runs"][0]["step"] == 60
    st = c.get(f"/api/runs/{rid}").json()
    assert st["training"]["state"] == "finished" and st["probe"]["mode"] == "answers" and st["probe_in_progress"] is None
    assert c.get(f"/api/runs/{rid}/findings").json()["schema"] == "reel.findings/1"
    s = c.get(f"/api/runs/{rid}/series", params={"names": "loss,learning_rate", "max_points": 4}).json()
    assert len(s["series"]["loss"]["steps"]) == 4 and "grad_norm" in s["available_names"]
    curve = c.get(f"/api/runs/{rid}/probe_curve").json()
    assert curve["record"] == "finished" and curve["groups"]["taught"]["steps"] == list(range(0, 61, 6))
    assert curve["groups"]["taught"]["accuracy"][0] == 0.0 and curve["groups"]["taught"]["accuracy"][-1] == 1.0
    ev = c.get("/api/events", params={"run_id": rid}).json()
    assert {e["kind"] for e in ev["events"]} == {"run_started", "snapshot", "probe_result", "run_finished"}
    assert c.get("/api/events", params={"run_id": rid, "after": ev["next_seq"]}).json()["events"] == []


def test_a_probe_in_progress_has_its_own_curve(client):
    c, fx = client
    rid = c.post("/api/runs", json={"path": str(fx / "spool-new")}).json()["run_id"]
    shutil.copy(FIXTURES / "running-run.json", fx / "spool-new" / "run.live.json")
    newest = c.get(f"/api/runs/{rid}/probe_curve").json()
    assert newest["record"] == "in_progress" and len(newest["groups"]["taught"]["steps"]) < 11
    assert c.get(f"/api/runs/{rid}/probe_curve", params={"record": "finished"}).json()["groups"]["taught"]["steps"][-1] == 60
    assert c.get(f"/api/runs/{rid}/probe_curve", params={"record": "all"}).status_code == 400


def test_refusals_are_400_with_the_reason_and_nothing_starts(client):
    c, fx = client
    bad = c.post("/api/runs", json={"path": str(fx / "nowhere")})
    assert bad.status_code == 400 and "not a directory" in bad.json()["error"]
    assert c.get("/api/runs/nope").status_code == 400
    rid = c.post("/api/runs", json={"path": str(fx / "spool-new")}).json()["run_id"]
    v = c.get(f"/api/runs/{rid}/verdicts")
    assert v.status_code == 400 and "answers only" in v.json()["error"]
    assert c.get(f"/api/runs/{rid}/series", params={"names": "loss", "max_points": "many"}).status_code == 400
    assert c.post(f"/api/runs/{rid}/follow", json={"request_id": "r", "where": "trainer"}).status_code == 400
    assert c.post(f"/api/runs/{rid}/export", json={"request_id": "r", "out_dir": "/tmp/x", "step": 7}).status_code == 400
    assert c.get(f"/api/runs/{rid}/dashboard").status_code == 400
    assert c.get("/api/jobs/j_none").status_code == 400
    shutil.copy(FIXTURES / "full-run.json", fx / "spool-new" / "run.json")
    assert c.get(f"/api/runs/{rid}/verdicts", params={"limit": 3}).json()["total"] == 12


def test_the_api_needs_the_servers_token_and_a_post_must_come_from_its_own_page(tmp_path):
    """Without this, any web page open in the same browser could ask 127.0.0.1 to start jobs, or rent."""
    c = TestClient(build(Index(tmp_path / "state" / "index.db"), token="s3cret-token-of-enough-length-0123456789"),
                   base_url="http://127.0.0.1:8377", follow_redirects=False)
    assert c.get("/api/runs").status_code == 401 and c.get("/").status_code == 401
    assert "address reel printed" in c.get("/").text and "<title>reel</title>" in c.get("/").text
    assert c.get("/?token=wrong").status_code == 401
    signed = c.get("/?token=s3cret-token-of-enough-length-0123456789")
    assert signed.status_code == 303 and signed.headers["location"] == "/"          # the token leaves the address bar
    cookie = signed.headers["set-cookie"]
    assert "reel_token=s3cret" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert c.get("/").status_code == 200 and c.get("/api/runs").json()["runs"] == []        # the cookie is kept by the client
    assert c.post("/api/spend", json={"allow": False}).status_code == 200
    other = c.post("/api/spend", json={"allow": True}, headers={"origin": "http://evil.example"})
    assert other.status_code == 403 and "own page" in other.json()["error"]
    rebound = c.get("/api/runs", headers={"host": "evil.example:8377"})
    assert rebound.status_code == 403                                                # a name that only resolves here
    fresh = TestClient(build(Index(tmp_path / "state" / "index.db"), token="s3cret-token-of-enough-length-0123456789"),
                       base_url="http://127.0.0.1:8377")
    assert fresh.get("/api/runs", headers={"x-reel-token": "s3cret-token-of-enough-length-0123456789"}).status_code == 200


def test_the_owner_switches_spending_from_the_page_and_a_launch_is_only_planned_without_it(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    monkeypatch.setenv("REEL_RENTGUARD", "off")
    monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
    tool = tmp_path / "modal"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setenv("REEL_MODAL", str(tool))
    c = TestClient(build(Index()))
    setup = c.get("/api/setup").json()
    assert setup["schema"] == "reel.setup/1" and setup["spend_allowed"] is False and setup["can_allow_spend_here"] is True
    sample = c.get("/api/sample").json()
    assert sample["data"].endswith("reviews.jsonl") and sample["templates"] == ["lora"] and sample["modal_prices"]["A10"] == 1.1
    ask = {"request_id": "p1", "template": "lora", "cloud": "modal", "gpu": "A10", "max_hours": 0.5, "budget_usd": 2,
           "files": [sample["data"]], "args": ["--model", "m", "--data", "reviews.jsonl"], "follow_gpu": None, "confirm_spend": True}
    out = c.post("/api/launch", json=ask).json()
    assert out["started"] is False and "not allowed to spend" in out["reason"] and out["plan"]["max_cost_usd"] == 0.55
    assert out["plan"]["files"] == ["reviews.jsonl"] and out["plan"]["probe"] == "after"
    assert c.post("/api/spend", json={"allow": True}).json() == {"spend_allowed": True} and os.environ["REEL_ALLOW_SPEND"] == "1"
    assert c.post("/api/spend", json={"allow": False}).json() == {"spend_allowed": False} and "REEL_ALLOW_SPEND" not in os.environ
    bad = c.post("/api/launch", json={**ask, "request_id": "p2", "files": ["/nowhere/x.jsonl"]})
    assert bad.status_code == 400 and "is not a file on this machine" in bad.json()["error"]
    remote = TestClient(build(Index(), token=None, local_only=False))
    assert remote.post("/api/spend", json={"allow": True}).status_code == 400              # only from the machine itself


def test_a_launched_run_appears_without_any_run_being_selected(tmp_path, monkeypatch):
    """Found by driving the page for real: the first run a new user launched finished and never showed up, because
    runs were only picked up while another run was open."""
    import time
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    index = Index()
    c = TestClient(build(index))
    launch_dir = tmp_path / "state" / "rented" / "reel-new00001"
    launch_dir.mkdir(parents=True)
    (launch_dir / "launch.json").write_text(json.dumps({"state": "launching", "cloud": "modal", "gpu": "A10", "started_unix": time.time()}))
    import os
    index.add_job(job_id="j_new", request_id="r-new", kind="launch", run_id=None, run_dir=str(launch_dir), args={}, command=["x"],
                  state="running", created_unix=time.time(), caveats=[])
    from reel.jobwrap import proc_start
    index.update_job("j_new", pid=os.getpid(), pstart=proc_start(os.getpid()))          # a job that is alive
    waiting = c.get("/api/launches").json()["launches"]
    assert [(w["cluster"], w["state"], w["run_id"]) for w in waiting] == [("reel-new00001", "launching", None)]
    assert c.get("/api/runs").json()["runs"] == []
    shutil.copytree(FIXTURES / "spool-new" / "spool", launch_dir / "spool")                # the machine came up and recorded
    listed = c.get("/api/runs").json()["runs"]
    assert len(listed) == 1 and listed[0]["step"] == 60                                     # with no run open in any page
    assert c.get("/api/launches").json()["launches"][0]["run_id"] == listed[0]["run_id"]


def test_the_page_has_the_new_run_and_setup_views_and_fetches_nothing_from_elsewhere(client):
    c, _ = client
    page = c.get("/").text
    for part in ('id="go-new"', 'id="go-setup"', "/api/launch", "/api/setup", "/api/terminate", "What to do", "window.pywebview"):
        assert part in page
    assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page
