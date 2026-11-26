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
