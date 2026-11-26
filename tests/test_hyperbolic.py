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
                                        "sshEndpoints": [{"host": "fakehost", "port": 22, "user": "root"}]}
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
        cmd = a[1:]                      # a[0] is user@host
        break
env = dict(os.environ, HOME={str(machine)!r})
sys.exit(subprocess.run(["bash", "-c", " ".join(cmd)], cwd={str(machine)!r}, env=env).returncode)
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
