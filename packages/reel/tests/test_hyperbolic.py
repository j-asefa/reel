"""Hyperbolic through its own API, against a stand-in API server and a stand-in `ssh` that runs commands in a
folder on this machine. Nothing here reaches Hyperbolic."""
import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from reel import hyperjob, orchestrate, runs
from reel.index import Index

FIXTURES = Path(__file__).parent / "fixtures"
PUB = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItestkeytestkeytestkeytestkeytestkeytestkey0 test"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A Hyperbolic account (an HTTP server), a rented machine (a folder) and a key."""
    state = {"active": {}, "posts": 0, "terminated": [], "lose_response": False}

    class Api(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v2/on-demand/rental-options":
                return self.send(200, [{"enabled": True, "machineType": "virtual-machine", "gpuType": "h100", "gpuCount": 1,
                                        "region": "us-east-1", "costPerHourCents": 349},
                                       {"enabled": True, "machineType": "virtual-machine", "gpuType": "h100", "gpuCount": 8,
                                        "region": "jp-east-1", "costPerHourCents": 2792}])
            if self.path == "/v2/ssh-keys":
                return self.send(200, [{"id": 7, "publicKey": "ssh-ed25519 AAAAother other"}, {"id": 21, "publicKey": PUB}])
            if self.path == "/v2/on-demand/rentals/active":
                return self.send(200, {"items": list(state["active"].values())})
            if self.path.startswith("/v2/on-demand/rental?rentalId="):
                rid = self.path.split("=")[1]
                return self.send(200, {"rental": state["active"].get(rid, {})})
            self.send(404, {"detail": "Not Found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/v2/on-demand/rentals":
                state["posts"] += 1
                rid = f"R{state['posts']}"
                state["active"][rid] = {"rentalId": rid, "label": body["label"], "status": "Running", "request": body,
                                        "sshEndpoints": [{"host": "fakehost" if rid == "R1" else "fakehost-" + rid, "port": 22, "user": "root"}]}
                if state.get("pending"):                         # the provider has no machine to give yet
                    state["active"][rid].update(status="Pending", sshEndpoints=[])
                return self.send(500, {"message": "upstream timeout"}) if state["lose_response"] else self.send(200, state["active"][rid])
            if self.path == "/v2/on-demand/rentals/terminate":
                state["terminated"].append(body["rentalId"])
                state["active"].pop(body["rentalId"], None)
                return self.send(200, {})
            self.send(404, {"detail": "Not Found"})

    server = HTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    machine = tmp_path / "machine"
    machine.mkdir()
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text(f"""#!{sys.executable}
import os, subprocess, sys
a, cmd = sys.argv[1:], []
while a:
    if a[0] in ("-p", "-i", "-o", "-l"):
        a = a[2:]
    elif a[0].startswith("-"):
        a = a[1:]
    else:
        host, cmd = a[0].split("@")[-1], a[1:]
        break
home = {str(machine)!r} if host == "fakehost" else {str(machine)!r} + "-" + host      # each rented machine is its own folder
os.makedirs(home, exist_ok=True)
env = dict(os.environ, HOME=home)
sys.exit(subprocess.run(["bash", "-c", " ".join(cmd)], cwd=home, env=env).returncode)
""")
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    key = tmp_path / "key"
    key.write_text("private")
    Path(str(key) + ".pub").write_text(PUB + "\n")
    monkeypatch.setenv("REEL_HYPERBOLIC_API", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "test-token")
    monkeypatch.setenv("REEL_SSH", str(ssh))
    monkeypatch.setenv("REEL_HYPERBOLIC_KEY", str(key))
    monkeypatch.setenv("REEL_RENTGUARD", "off")
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
    yield {"state": state, "machine": machine, "tmp": tmp_path, "key": key}
    server.shutdown()


def plan_for(world, run: str, name="reel-test0001") -> Path:
    local = world["tmp"] / "local" / name
    local.mkdir(parents=True)
    work = world["tmp"] / "work"
    work.mkdir(exist_ok=True)
    (work / "train.py").write_text("print('hello')\n")
    plan = {"cluster": name, "gpu": "H100:1", "gpu_type": "h100", "gpu_count": 1, "region": "us-east-1", "usd_per_hour": 3.49,
            "max_hours": 0.5, "budget_usd": 5, "workdir": str(work), "script": "train.py", "circuitreel_src": str(work),
            "local_run_dir": str(local), "weights": False, "ssh_key": str(world["key"]), "ssh_public_key_id": 21,
            "setup": "echo setting up", "run": run, "copy_every_s": 0.2}
    path = local / "launch-plan.json"
    path.write_text(json.dumps(plan))
    return path


FINISHES = f"echo training; mkdir -p ~/reel_run && cp -r {FIXTURES / 'spool-new' / 'spool'} ~/reel_run/spool"


def test_the_plan_uses_hyperbolics_own_price_and_our_saved_key_and_rents_nothing(world):
    index = Index()
    offers = orchestrate.list_offers("H100", cloud="hyperbolic")
    assert [(o.usd_per_hour, o.region) for o in offers.offers] == [(3.49, "us-east-1")]
    out = orchestrate.launch(index, "h1", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, template="lora", confirm_spend=True)
    p = out.plan
    assert out.started is False and "not allowed to spend" in out.reason
    assert p["usd_per_hour"] == 3.49 and p["max_cost_usd"] == 1.75 and p["ssh_public_key_id"] == 21 and p["region"] == "us-east-1"
    assert "never shuts itself down" in p["warning"] and "CIRCUITREEL_RENTAL=hyperbolic:" in p["run"] and "sees a GPU" in p["run"]
    with pytest.raises(runs.ReelError, match=r"could cost \$6.98, over the budget of \$3"):
        orchestrate.launch(index, "h2", gpu="H100", cloud="hyperbolic", max_hours=2, budget_usd=3, template="lora")
    with pytest.raises(runs.ReelError, match="offers no 1x A10"):
        orchestrate.launch(index, "h3", gpu="A10", cloud="hyperbolic", max_hours=1, budget_usd=9, template="lora")
    Path(str(world["key"]) + ".pub").write_text("ssh-ed25519 AAAAnotsaved x\n")
    with pytest.raises(runs.ReelError, match="not one of the SSH keys saved"):
        orchestrate.launch(index, "h4", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, template="lora")
    assert world["state"]["posts"] == 0 and index.jobs() == []


def test_a_run_is_rented_once_copied_back_and_terminated(world):
    path = plan_for(world, FINISHES)
    assert hyperjob.main([str(path)]) == 0
    local = path.parent
    record = json.loads((local / "launch.json").read_text())
    s = world["state"]
    assert record["state"] == "done" and record["teardown"] == "ok" and record["rental_id"] == "R1" and "finished" in record["ending"]
    assert s["posts"] == 1 and s["terminated"] == ["R1"] and s["active"] == {}
    assert (local / "spool" / "spool.json").exists() and "training" in (local / "remote-job.log").read_text()
    assert (world["machine"] / "reel_work" / "train.py").exists() and (world["machine"] / "reel_pkgs" / "circuitreel" / "train.py").exists()


def test_a_lost_answer_to_the_rent_request_does_not_rent_twice(world):
    world["state"]["lose_response"] = True
    path = plan_for(world, FINISHES)
    assert hyperjob.main([str(path)]) == 0
    s = world["state"]
    assert s["posts"] == 1 and s["terminated"] == ["R1"] and s["active"] == {}
    assert json.loads((path.parent / "launch.json").read_text())["rental_id"] == "R1"


def test_a_job_that_dies_on_the_machine_ends_the_rental(world):
    path = plan_for(world, "echo 'reel: torch cannot see the GPU'; exit 3")
    assert hyperjob.main([str(path)]) == 1
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "stopped" and record["ending"] == "the job on the machine ended (exit 3) without a finished run"
    assert record["teardown"] == "ok" and world["state"]["terminated"] == ["R1"]
    assert "cannot see the GPU" in (path.parent / "remote-job.log").read_text()


def test_terminate_by_name_ends_only_that_rental(world):
    s = world["state"]
    s["active"] = {"X1": {"rentalId": "X1", "label": "someone-elses"}, "X2": {"rentalId": "X2", "label": "reel-mine0001"}}
    assert hyperjob.terminate("reel-none0000") == 0 and s["terminated"] == []
    orig = hyperjob.time.sleep
    hyperjob.time.sleep = lambda _s: None
    try:
        assert hyperjob.terminate("reel-mine0001") == 0
    finally:
        hyperjob.time.sleep = orig
    assert s["terminated"] == ["X2"] and list(s["active"]) == ["X1"]


def test_a_probe_job_ends_on_its_exit_delivers_its_record_and_terminates(world):
    """The record a probe is given already says the run finished, so the job is over when its command exits. Only
    the probe's files come back, and they land beside the run."""
    run = world["tmp"] / "runs" / "big"
    (run / "spool").mkdir(parents=True)
    (run / "spool" / "spool.json").write_text(json.dumps({"state": "finished"}))
    (run / "spool" / "step-000000000.safetensors").write_bytes(b"weights")
    probe = ('rm -rf "$REEL_RUN_DIR" && mkdir -p "$REEL_RUN_DIR" && cp -r spool "$REEL_RUN_DIR"/ && '
             "echo '{\"probed\": true}' > \"$REEL_RUN_DIR\"/run.json")
    path = plan_for(world, "export REEL_RUN_DIR=~/reel_run\nbash -c " + __import__("shlex").quote(probe))
    plan = json.loads(path.read_text())
    plan.update(workdir=str(run), script="circuitreel probe", task="probe", until="exit", exclude=["spool/"],
                deliver={"to": str(run), "files": ["run.json", "answers.json"]})
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 0
    record = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert record["state"] == "done" and record["ending"] == "the job on the machine ended (exit 0)"
    assert record["delivered"] == ["run.json"] and record["teardown"] == "ok" and world["state"]["terminated"] == ["R1"]
    assert json.loads((run / "run.json").read_text()) == {"probed": True}
    assert not (Path(plan["local_run_dir"]) / "spool").exists()
    assert (world["machine"] / "reel_run" / "spool" / "step-000000000.safetensors").read_bytes() == b"weights"   # the snapshots went up


def test_a_probe_job_that_fails_delivers_nothing_and_still_terminates(world):
    run = world["tmp"] / "runs" / "big"
    (run / "spool").mkdir(parents=True)
    path = plan_for(world, "export REEL_RUN_DIR=~/reel_run\nmkdir -p ~/reel_run && echo '{}' > ~/reel_run/run.json\nexit 4")
    plan = json.loads(path.read_text())
    plan.update(workdir=str(run), task="probe", until="exit", exclude=["spool/"], deliver={"to": str(run), "files": ["run.json"]})
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 1
    record = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert record["state"] == "stopped" and record["delivered"] == [] and "(exit 4)" in record["ending"]
    assert not (run / "run.json").exists() and world["state"]["terminated"] == ["R1"]


def test_a_second_machine_follows_the_run_pulling_from_the_trainer_and_both_are_terminated(world, monkeypatch):
    """Two rented machines, each a folder here. The follower reaches the trainer with a key made for this launch,
    pulls the spool from it, and what its probe writes comes back beside the run. Both rentals end."""
    monkeypatch.setenv("REEL_REMOTE_SSH", os.environ["REEL_SSH"])       # the follower's own ssh is the stand-in too
    train = ("mkdir -p ~/reel_run && cp -r " + str(FIXTURES / "spool-new" / "spool") + " ~/reel_run/spool && "
             "echo w > ~/reel_run/spool/step-000000000.safetensors")
    path = plan_for(world, "rc=0\n" + train + " || rc=$?\nexit $rc")
    plan = json.loads(path.read_text())
    plan.update(until="exit", usd_per_hour=6.98, trainer_usd_per_hour=3.49, follow_grace_s=30, weights="none",
                follow={"gpu": "H100", "gpu_type": "h100", "gpu_count": 1, "region": "us-east-1", "usd_per_hour": 3.49,
                        "setup": "echo follower setting up", "pull_every_s": 0.2,
                        "run": "test -f ~/reel_run/spool/step-000000000.safetensors && echo '{\"followed\": true}' > ~/reel_run/run.json"})
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 0
    local = Path(plan["local_run_dir"])
    record = json.loads((local / "launch.json").read_text())
    assert record["state"] == "done" and record["teardown"] == "ok"
    f = record["follow"]
    assert f["state"] == "done" and f["exit"] == "0" and f["teardown"] == "ok" and f["rental_id"] == "R2"
    assert sorted(world["state"]["terminated"]) == ["R1", "R2"] and world["state"]["active"] == {}
    labels = sorted(r["label"] for r in [])                                     # nothing is left
    assert json.loads((local / "run.json").read_text()) == {"followed": True} and record["probed"] is True
    follower_home = Path(str(world["machine"]) + "-fakehost-R2")
    assert (follower_home / "reel_run" / "spool" / "loss.jsonl").is_file()       # it pulled the trainer's spool
    assert (follower_home / ".ssh" / "reel_follow").read_text().startswith("-----BEGIN OPENSSH PRIVATE KEY-----")
    assert "reel-test0001-f" in (world["machine"] / ".ssh" / "authorized_keys").read_text()
    assert "private" not in (follower_home / ".ssh" / "reel_follow").read_text()[:20]      # never the account's own key
    assert not list((local / "spool").glob("*.safetensors"))                    # weights="none": no snapshot came here
    assert hyperjob.terminate("reel-test0001") == 0


def test_a_follower_that_cannot_be_rented_does_not_stop_the_training(world):
    train = "mkdir -p ~/reel_run && cp -r " + str(FIXTURES / "spool-new" / "spool") + " ~/reel_run/spool"
    path = plan_for(world, "rc=0\n" + train + " || rc=$?\nexit $rc")
    plan = json.loads(path.read_text())
    plan.update(until="exit", usd_per_hour=6.98, trainer_usd_per_hour=3.49,
                follow={"gpu": "H100", "gpu_type": "h100", "gpu_count": 1, "region": "us-east-1", "usd_per_hour": 3.49,
                        "setup": "false", "run": "true"})
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 0                                       # training finished and was recorded
    record = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert record["state"] == "done" and record["follow"]["state"].startswith("ended (exit 1)") and record["probed"] is False
    assert sorted(world["state"]["terminated"]) == ["R1", "R2"]


def test_a_script_that_keeps_no_record_and_exits_0_is_a_finished_job_and_says_so(world):
    """A measurement or an evaluation is not a watched training run: it writes its own files and no circuitreel
    record. Exit 0 is then a finished job, not a failed one."""
    path = plan_for(world, "mkdir -p ~/reel_run && echo '{\"answer\": 42}' > ~/reel_run/result.json")
    plan = json.loads(path.read_text())
    path.write_text(json.dumps(dict(plan, until="exit")))
    assert hyperjob.main([str(path)]) == 0
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "done" and record["ending"] == "the job on the machine ended (exit 0)" and record["teardown"] == "ok"
    assert "kept no circuitreel record" in record["note"] and record["probed"] is False
    assert json.loads((path.parent / "result.json").read_text()) == {"answer": 42}
    assert world["state"]["terminated"] == ["R1"]


def test_a_script_that_keeps_no_record_and_fails_is_still_a_failed_job(world):
    path = plan_for(world, "mkdir -p ~/reel_run && echo partial > ~/reel_run/result.txt; exit 2")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), until="exit")))
    assert hyperjob.main([str(path)]) == 1
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "stopped" and "exit 2" in record["ending"] and "note" not in record


def test_a_rental_the_provider_never_starts_says_so_and_ends_within_the_start_limit(world, capsys):
    world["state"]["pending"] = True
    path = plan_for(world, FINISHES)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), start_minutes=0.02)))      # about a second
    assert hyperjob.main([str(path)]) == 1
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "failed" and record["provider_status"] == "Pending" and record["teardown"] == "ok"
    assert "did not start the machine within" in record["ending"] and "Pending" in record["ending"]
    assert record["waiting_for_machine_s"] >= 1 and "training_unix" not in record
    assert world["state"]["terminated"] == ["R1"] and world["state"]["active"] == {}
    assert "the provider says the rental is Pending" in capsys.readouterr().out


def test_a_rental_ended_from_outside_while_the_launch_waits_ends_the_launch(world):
    world["state"]["pending"] = True
    path = plan_for(world, FINISHES)
    threading.Timer(0.6, world["state"]["active"].clear).start()        # terminate, the console, rentguard
    assert hyperjob.main([str(path)]) == 1
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "stopped" and "ended from outside this launch while it waited" in record["ending"]
    assert record["ended_unix"] is not None and record["ended_unix"] - record["started_unix"] < 30
    assert world["state"]["posts"] == 1                                 # and it did not rent again


def test_terminate_stops_a_launch_job_that_is_still_running_for_that_machine(world, monkeypatch):
    """Without this the launch job goes on waiting for a machine that is gone, its record saying "launching" and
    its estimate counting, until its own time limit."""
    from reel import jobs
    from reel.index import state_dir
    monkeypatch.setenv("REEL_HYPERBOLIC_API", os.environ["REEL_HYPERBOLIC_API"])
    index = Index()
    run_dir = state_dir() / "rented" / "reel-test0009"
    run_dir.mkdir(parents=True)
    (run_dir / "launch-plan.json").write_text(json.dumps({"backend": "hyperbolic", "cluster": "reel-test0009"}))
    held = jobs.start(index, "launch", str(run_dir), [sys.executable, "-c", "import time; time.sleep(120)"], "launch-9", {})
    assert [j["kind"] for j in jobs.for_run(index, str(run_dir))] == ["launch"]
    import time
    time.sleep(1.5)                                                     # let the job's wrapper get as far as its command
    done = orchestrate.terminate(index, "reel-test0009", "terminate-9")
    assert done.kind == "terminate"
    assert "launch" not in [j["kind"] for j in jobs.for_run(index, str(run_dir))]
    assert jobs._shape(jobs.resolve(index, index.job(job_id=held.job_id))).state == "cancelled"
