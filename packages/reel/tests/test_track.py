"""A run reaches the team's experiment tracker with reel's machine half added. The tracker is a real MLflow store
(a SQLite database in the test's folder); the machine is the stand-in `sky` of the orchestration tests."""
import json
from pathlib import Path

import pytest

from reel import mirror, orchestrate, runs, track
from test_train_orchestrate import FIXTURES, index, recorded, rentguard, sky, until  # noqa: F401  fixtures

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("sqlalchemy")


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    client.create_experiment("fine-tunes", artifact_location=str(tmp_path / "artifacts"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    return client, uri


def runs_in(client):
    return client.search_runs([client.get_experiment_by_name("fine-tunes").experiment_id])


def test_the_machine_half_becomes_numbers_words_and_lines():
    rented = track.machine_section({"source": "reel.launch", "cloud": "hyperbolic", "gpu": "H100:1", "cluster": "reel-63e5ca48",
                                    "state": "done", "usd_per_hour": 3.49, "estimated_usd": 0.3222, "started_unix": 1000.0,
                                    "ended_unix": 1337.4, "ending": "the run's record says finished", "teardown": "ok"})
    assert rented["scalars"] == {"cost_usd": 0.3222, "usd_per_hour": 3.49, "machine_minutes": 5.62}
    assert rented["tags"]["provider"] == "hyperbolic" and rented["tags"]["gpu"] == "H100:1" and rented["tags"]["teardown"] == "ok"
    assert "estimated cost $0.3222 at $3.49 an hour (a list-price estimate, not the provider's bill)" in rented["lines"]
    own = track.machine_section({"source": "reel.launch", "cloud": "slurm", "gpu": None, "usd_per_hour": 0.0, "estimated_usd": 0.0,
                                 "started_unix": 0.0, "ended_unix": 120.0, "state": "done"})
    assert "nothing was rented (your own cluster), so no cost" in own["lines"] and "gpu" not in own["tags"]
    guarded = track.machine_section({"source": "rentguard", "provider": "lambda", "phase": "ended", "outcome": "idle limit",
                                     "estimated_usd": 0.5, "rate_usd_per_hour": 0.75, "launch": {"gpu": "A10:1", "cluster": "reel-1"}})
    assert guarded["tags"] == {"provider": "lambda", "gpu": "A10:1", "cluster": "reel-1", "machine_state": "ended", "ending": "idle limit"}
    assert track.machine_section(None) is None


def test_a_run_no_tracker_knows_is_sent_once_and_the_same_tracker_run_is_reused(index, recorded, store, monkeypatch):
    client, uri = store
    with pytest.raises(runs.ReelError, match="in no tracker yet"):
        track.send_to_tracker(index, recorded["run_id"])
    with pytest.raises(runs.ReelError, match="tracker is one of"):
        track.send_to_tracker(index, recorded["run_id"], tracker="neptune")
    first = track.send_to_tracker(index, recorded["run_id"], tracker="mlflow", project="fine-tunes", tracking_uri=uri)
    assert first.created and first.failed == [] and first.sent[0]["tracker"] == "mlflow" and first.state == "finished"
    (got,) = runs_in(client)
    assert got.info.run_name == "big" and got.info.run_id == first.sent[0]["run_id"]
    logged = [json.loads(x) for x in (recorded["dir"] / "spool" / "trainer_log.jsonl").read_text().splitlines()]
    assert [m.step for m in client.get_metric_history(got.info.run_id, "loss")] == [r["step"] for r in logged if "loss" in r]
    assert got.data.tags["circuitreel.state"] == "finished" and "reel.provider" not in got.data.tags      # no machine known
    again = track.send_to_tracker(index, recorded["run_id"], tracker="mlflow", project="fine-tunes", tracking_uri=uri)
    assert not again.created and again.sent[0]["run_id"] == got.info.run_id and len(runs_in(client)) == 1
    bare = track.send_to_tracker(index, recorded["run_id"])      # no tracker named: the one it is in by now
    assert bare.sent[0]["run_id"] == got.info.run_id and len(runs_in(client)) == 1
    status = runs.run_status(index, recorded["run_id"])
    assert [(t["tracker"], t["run_id"], t["by"]) for t in status.trackers] == [("mlflow", got.info.run_id, "reel")]
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
    lost = track.send_to_tracker(index, recorded["run_id"], tracker="mlflow", tracking_uri="http://127.0.0.1:9")
    assert lost.sent == [] and lost.failed[0]["tracker"] == "mlflow"      # a tracker that is not there: reported, not raised
    assert len(runs.run_status(index, recorded["run_id"]).trackers) == 1  # and nothing was noted as started


def test_a_launch_sends_its_run_with_the_machine_half_when_the_owner_names_a_tracker(index, rentguard, sky, store, monkeypatch):
    client, uri = store
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setenv("REEL_TRACKER", "mlflow")
    monkeypatch.setenv("REEL_TRACKER_PROJECT", "fine-tunes")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    out = orchestrate.launch(index, "t1", gpu="A10", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=120)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert done.state == "done" and record["tracker"]["failed"] == [], (done.log_tail, record)
    (got,) = runs_in(client)
    assert record["tracker"]["sent"][0]["run_id"] == got.info.run_id and got.info.run_name == plan["cluster"]
    assert got.data.tags["reel.provider"] == "Lambda" and got.data.tags["reel.gpu"] == "A10:1" and got.data.tags["reel.teardown"] == "ok"
    assert got.data.metrics["reel/usd_per_hour"] == 0.75 and got.data.metrics["reel/cost_usd"] == record["estimated_usd"]
    assert got.data.tags["circuitreel.state"] == "finished" and "loss" in got.data.metrics
    text = Path(client.download_artifacts(got.info.run_id, "circuitreel/record.md", str(plan_path.parent / "dl"))).read_text()
    assert "## reel" in text and "ran on Lambda, A10:1" in text and "the machine's part ended" in text


def test_no_tracker_named_anywhere_sends_nothing(index, rentguard, sky, store, monkeypatch):
    client, _ = store
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.delenv("REEL_TRACKER", raising=False)
    monkeypatch.setattr(mirror, "SSH", "ssh")
    out = orchestrate.launch(index, "t2", gpu="A10", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    assert until(index, out.job.job_id, ("done", "failed"), seconds=120).state == "done"
    assert json.loads((Path(out.job.run_dir) / "launch.json").read_text())["tracker"] is None and runs_in(client) == []
