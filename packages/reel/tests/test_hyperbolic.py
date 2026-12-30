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
                if state.get("slow_to_list", 0) > 0:             # a provider that does not list a new rental at once
                    state["slow_to_list"] -= 1
                    return self.send(200, {"rental": {}})
                return self.send(200, {"rental": state["active"].get(rid, {})})
            self.send(404, {"detail": "Not Found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/v2/on-demand/rentals":
                state["posts"] += 1
                rid = state.get("rental_id_override") or f"R{state['posts']}"
                ep = state.get("ssh_endpoint") or {"host": "fakehost" if state["posts"] == 1 else "fakehost-" + rid, "port": 22, "user": "root"}
                state["active"][rid] = {"rentalId": rid, "label": body["label"], "status": "Running", "request": body,
                                        "sshEndpoints": [ep]}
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
home = {str(machine)!r} if host in ("fakehost", "127.0.0.1") else {str(machine)!r} + "-" + host      # each rented machine is its own folder
os.makedirs(home, exist_ok=True)
env = dict(os.environ, HOME=home)
sys.exit(subprocess.run(["bash", "-c", " ".join(cmd)], cwd=home, env=env).returncode)
""")
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    key = tmp_path / "key"
    key.write_text("private")
    Path(str(key) + ".pub").write_text(PUB + "\n")
    rg_dir = tmp_path / "rgbin"
    rg_dir.mkdir()
    fake_rg = rg_dir / "rentguard"
    fake_rg.write_text(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.0.0-test (fake)")
    sys.exit(0)
if "--help" in a or "-h" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    elif a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
print(json.dumps({{"directory": {str(tmp_path / 'rg_watch')!r}, "phase": "watching"}}))
""")
    fake_rg.chmod(0o755)
    monkeypatch.setenv("REEL_HYPERBOLIC_API", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "test-token")
    monkeypatch.setenv("REEL_SSH", str(ssh))
    monkeypatch.setenv("REEL_HYPERBOLIC_KEY", str(key))
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))
    monkeypatch.setenv("REEL_ALLOW_UNPINNED_RENTGUARD", "1")
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
    yield {"state": state, "machine": machine, "tmp": tmp_path, "key": key, "rentguard": fake_rg,
           "api": f"http://127.0.0.1:{server.server_address[1]}"}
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


def test_passed_variables_reach_the_job_and_their_values_stay_out_of_this_machines_files(world, monkeypatch):
    """The job on the machine sees the variable; here its value is in no plan, record or log."""
    secret = "wandb-key-0123456789abcdef it's"                   # quoting must survive a quote and a space
    monkeypatch.setenv("WANDB_API_KEY", secret)
    run = orchestrate.launch(Index(), "h-env", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, template="lora",
                             pass_env=["WANDB_API_KEY"]).plan["run"]
    assert "[ -f ~/reel_env.sh ] && . ~/reel_env.sh" in run
    path = plan_for(world, '. ~/reel_env.sh; printf %s "$WANDB_API_KEY" | sha256sum > ~/saw.txt; ' + FINISHES)
    plan = json.loads(path.read_text())
    plan["pass_env"] = ["WANDB_API_KEY", "WANDB_PROJECT"]        # the second is not set here: it is left out
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 0
    import hashlib
    assert (world["machine"] / "saw.txt").read_text().split()[0] == hashlib.sha256(secret.encode()).hexdigest()
    assert oct((world["machine"] / "reel_env.sh").stat().st_mode & 0o777) == "0o600"
    assert not any(secret in p.read_text(errors="ignore") for p in path.parent.rglob("*") if p.is_file())


def test_a_passed_key_the_job_prints_does_not_come_back_in_its_log(world, monkeypatch):
    """A script that prints its environment, or a library that logs the key it was given: the log comes back here,
    where the agent and the page read it, with the value replaced by the variable's name."""
    secret = "wandb-key-0123456789abcdef"
    monkeypatch.setenv("WANDB_API_KEY", secret)
    monkeypatch.setenv("WANDB_PROJECT", "demo")                  # a short setting, not a key: left as it is
    path = plan_for(world, '. ~/reel_env.sh; echo "my key is $WANDB_API_KEY in project $WANDB_PROJECT"; ' + FINISHES)
    plan = json.loads(path.read_text())
    plan["pass_env"] = ["WANDB_API_KEY", "WANDB_PROJECT"]
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 0
    log = (path.parent / "remote-job.log").read_text()
    assert "my key is [WANDB_API_KEY: hidden by reel] in project demo" in log
    assert not any(secret in p.read_text(errors="ignore") for p in path.parent.rglob("*") if p.is_file())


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


# ---- a launch that is not one training run on one machine with the pinned environment alone

def test_an_argument_can_name_the_folder_that_comes_back():
    q = orchestrate._shell_arg
    assert q("plain") == "'plain'" and q("it's") == "'it'\\''s'" and q("") == "''"
    assert q("$REEL_RUN_DIR") == '"$REEL_RUN_DIR"' and q("$REEL_RUN_DIR/out $x") == '"$REEL_RUN_DIR"\'/out $x\''
    assert q("--out=$REEL_RUN_DIR") == "'--out='\"$REEL_RUN_DIR\""
    assert q("$HOME; reboot") == "'$HOME; reboot'"                    # nothing else is ever expanded
    assert q("$REEL_RUN_DIRX") == "'$REEL_RUN_DIRX'" and q("${REEL_RUN_DIR}") == "'${REEL_RUN_DIR}'"   # the whole name only


def test_packages_go_on_top_of_the_pinned_environment_and_are_checked():
    from reel import environment
    pinned = environment.setup_script()
    assert orchestrate._setup("echo base", None) == "echo base" and orchestrate._setup(None, None) == pinned
    with_more = orchestrate._setup(None, ["datasets", "torch==2.15.0", "peft[extra]>=0.22,<1"])
    assert with_more.startswith(pinned.rstrip("\n") + "\n") and "uv pip install --quiet --python ~/reel_venv/bin/python datasets torch==2.15.0" in with_more
    assert "reel: packages" in with_more and "(datasets|peft|torch)==" in with_more
    # the libraries are printed again after the install, since a package may have moved one of them
    assert with_more.index("uv pip install --quiet --python ~/reel_venv/bin/python datasets") < with_more.rindex('print("reel: torch"')
    assert hyperjob.machine_facts("reel: torch 2.14.1 transformers 5.17.0 peft 0.22.0\nreel: packages torch==2.15.0 \n"
                                  "reel: torch 2.15.0 transformers 5.17.0 peft 0.22.0\n")["libraries"] == "torch 2.15.0 transformers 5.17.0 peft 0.22.0"
    with pytest.raises(runs.ReelError, match="one or the other"):      # a setup of your own has no pinned environment to add to
        orchestrate._setup("echo base", ["datasets"])
    for bad in ("torch; reboot", "$(reboot)", "-r requirements.txt", "git+https://x/y", ""):
        with pytest.raises(runs.ReelError, match="names with an optional version"):
            orchestrate._setup(None, [bad])
    with pytest.raises(runs.ReelError, match="shared by every launch"):
        orchestrate._setup(None, ["datasets"], shared=True)


def test_a_launch_on_several_machines_plans_one_launch_each_and_splits_the_budget(world):
    index = Index()
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("print('hi')\n")
    out = orchestrate.launch(index, "study", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=6, script=str(script),
                             args=["run", "$REEL_RUN_DIR", "--shard", "{shard}", "--of", "{shards}"], probe="none",
                             packages=["datasets"], shards=3)
    p = out.plan
    assert out.started is False and p["shards"] == 3 and p["request_ids"] == ["study-0of3", "study-1of3", "study-2of3"]
    assert p["max_cost_usd"] == 5.25 and len(p["launches"]) == 3 and [x["budget_usd"] for x in p["launches"]] == [2.0, 2.0, 2.0]
    for i, one in enumerate(p["launches"]):
        assert f"export CIRCUITREEL_LAUNCH=study-{i}of3 REEL_SHARD={i} REEL_SHARDS=3\n" in one["run"]
        assert f"python measure.py 'run' \"$REEL_RUN_DIR\" '--shard' '{i}' '--of' '3'" in one["run"]
        assert one["packages"] == ["datasets"] and "uv pip install --quiet --python ~/reel_venv/bin/python datasets" in one["setup"]
    with pytest.raises(runs.ReelError, match=r"could cost \$1.75, over the budget of \$1.0"):       # $3 for three machines
        orchestrate.launch(index, "study2", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, script=str(script), shards=3)
    with pytest.raises(runs.ReelError, match="from 2 to 16"):
        orchestrate.launch(index, "study3", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, script=str(script), shards=40)
    with pytest.raises(runs.ReelError, match="no launch on several machines"):
        orchestrate.launch_group(index, "study")                 # nothing was started, so there is nothing to find
    assert world["state"]["posts"] == 0 and index.jobs() == []


MACHINE = ("echo 'reel: driver 580.1, FAKE H100'; echo 'reel: python 3.12.16 /somewhere/python headers: True'; "
           "echo 'reel: torch 2.15.0 transformers 5.23.0 peft 0.22.0'")


def test_what_the_script_prints_and_what_the_machine_is_are_here_while_it_runs(world):
    """The script's own output used to arrive only when the machine was torn down."""
    path = plan_for(world, MACHINE + "; echo step 1 of 2; mkdir -p ~/reel_run; echo x > ~/reel_run/a.txt; sleep 3; echo step 2 of 2")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), until="exit")))
    seen = {}

    def look():
        log, record = path.parent / "remote-job.log", path.parent / "launch.json"
        if log.exists() and record.exists():
            seen["log"], seen["record"] = log.read_text(), json.loads(record.read_text())
    timer = threading.Timer(2.2, look)                           # while the job is still asleep on the machine
    timer.start()
    assert hyperjob.main([str(path)]) == 0
    timer.join()
    assert "step 1 of 2" in seen["log"] and "step 2 of 2" not in seen["log"] and seen["record"]["state"] == "training"
    want = {"driver_and_gpu": "driver 580.1, FAKE H100", "python": "python 3.12.16", "libraries": "torch 2.15.0 transformers 5.23.0 peft 0.22.0"}
    assert seen["record"]["machine"] == want
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["machine"] == want and "step 2 of 2" in (path.parent / "remote-job.log").read_text()
    assert (world["machine"] / "reel_run").is_dir()


def test_several_machines_are_started_followed_together_and_compared(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    index = Index()
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("import os, pathlib\nout = pathlib.Path(os.environ['REEL_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)\n"
                      "(out / ('part' + os.environ['REEL_SHARD'] + '.txt')).write_text(os.environ['REEL_SHARDS'])\n")
    # the stand-in machine has no pinned environment: say what a machine says, and give it a `python`
    setup = MACHINE + "; printf '#!/bin/sh\\nexec %s \"$@\"\\n' " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    out = orchestrate.launch(index, "pair", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(script),
                             probe="none", weights="none", shards=2, confirm_spend=True, setup=setup,
                             no_smoke=True, no_smoke_reason="test fixture")
    assert out.started is True and len(out.plan["launches"]) == 2
    import time
    for _ in range(240):
        group = orchestrate.launch_group(index, "pair")
        if not group["running"]:
            break
        time.sleep(0.5)
    assert group["all_done"] is True and group["comparable"] is True and group["machines_differ_in"] == []
    assert [x["state"] for x in group["launches"]] == ["done", "done"] and [x["job_state"] for x in group["launches"]] == ["done", "done"]
    for i, one in enumerate(group["launches"]):
        assert (Path(one["folder"]) / f"part{i}.txt").read_text() == "2"
    assert sorted(world["state"]["terminated"]) == ["R1", "R2"] and world["state"]["active"] == {}
    again = orchestrate.launch(index, "pair", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(script),
                               probe="none", weights="none", shards=2, confirm_spend=True, setup=setup,
                               no_smoke=True, no_smoke_reason="test fixture")
    assert world["state"]["posts"] == 2 and again.started is True      # asking again rents nothing more
    # machines that say different things about themselves are not comparable, and it says in what
    record = Path(group["launches"][1]["folder"]) / "launch.json"
    changed = json.loads(record.read_text())
    changed["machine"]["driver_and_gpu"] = "driver 580.1, FAKE H200"
    record.write_text(json.dumps(changed))
    group = orchestrate.launch_group(index, "pair")
    assert group["comparable"] is False and group["machines_differ_in"] == ["driver_and_gpu"]


def test_launch_job_and_group_are_commands_too_and_a_plan_rents_nothing(world, capsys):
    """An agent or a person with a shell and no MCP client has the same launch tools."""
    from reel import cli
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("print('hi')\n")
    code = cli.main(["launch", "from-the-shell", "--script", str(script), "--gpu", "H100", "--cloud", "hyperbolic", "--max-hours", "0.5",
                     "--budget", "4", "--probe", "none", "--package", "datasets", "--shards", "2", "--", "run", "$REEL_RUN_DIR", "{shard}"])
    reply = json.loads(capsys.readouterr().out)
    assert code == 0 and reply["started"] is False and reply["plan"]["max_cost_usd"] == 3.5 and "setup" not in reply["plan"]["launches"][0]
    assert "python measure.py 'run' \"$REEL_RUN_DIR\" '1'" in reply["plan"]["launches"][1]["run"]
    assert cli.main(["launch", "too-dear", "--script", str(script), "--gpu", "H100", "--cloud", "hyperbolic", "--max-hours", "2", "--budget", "1"]) == 2
    assert "over the budget" in capsys.readouterr().err
    assert cli.main(["job", "nothing-by-this-name"]) == 2 and cli.main(["group", "from-the-shell"]) == 2
    assert world["state"]["posts"] == 0


# ---- after sorbet's review of the three fixes

def test_a_record_is_still_expected_from_a_template_or_a_launch_that_asked_for_a_probe(tmp_path):
    from reel import mirror
    assert mirror.outcome(tmp_path, True) [0] is True and "kept no circuitreel record" in mirror.outcome(tmp_path, True)[1]
    finished, note = mirror.outcome(tmp_path, True, record_expected=True)
    assert finished is False and "expected one" in note and 'probe="none"' in note
    assert mirror.outcome(tmp_path, False) == (False, None) and mirror.outcome(tmp_path, False, True) == (False, None)
    (tmp_path / "spool").mkdir()
    (tmp_path / "spool" / "spool.json").write_text(json.dumps({"state": "training"}))
    assert mirror.outcome(tmp_path, True) == (False, None)           # a record that does not say finished is never overridden
    (tmp_path / "spool" / "spool.json").write_text(json.dumps({"state": "finished"}))
    assert mirror.outcome(tmp_path, False, True) == (True, None)


def test_the_plan_says_whether_a_record_is_expected(world):
    index = Index()
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("print('hi')\n")
    common = dict(gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3)
    assert orchestrate.launch(index, "e1", script=str(script), probe="none", **common).plan["record_expected"] is False
    assert orchestrate.launch(index, "e2", script=str(script), **common).plan["record_expected"] is True       # probe "after"
    assert orchestrate.launch(index, "e3", template="lora", probe="none", **common).plan["record_expected"] is True


def test_a_rental_the_provider_is_slow_to_list_is_not_taken_for_one_ended_from_outside(world):
    world["state"]["slow_to_list"] = 6
    path = plan_for(world, FINISHES)
    assert hyperjob.main([str(path)]) == 0
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "done" and world["state"]["posts"] == 1


def test_terminate_leaves_a_skypilot_launch_job_alone(world, monkeypatch):
    """Cancelling the launch job is for Hyperbolic, where both teardowns are safe to repeat and it has been run for
    real. A SkyPilot launch job would run `sky down` at the same moment as the terminate job."""
    from reel import jobs
    from reel.index import state_dir
    sky = world["tmp"] / "bin" / "sky"
    sky.write_text("#!/bin/sh\nexit 0\n")
    sky.chmod(0o755)
    monkeypatch.setenv("REEL_SKY", str(sky))
    index = Index()
    run_dir = state_dir() / "rented" / "reel-test0010"
    run_dir.mkdir(parents=True)
    (run_dir / "launch-plan.json").write_text(json.dumps({"cluster": "reel-test0010", "cloud": "lambda"}))
    held = jobs.start(index, "launch", str(run_dir), [sys.executable, "-c", "import time; time.sleep(30)"], "launch-10", {})
    import time
    time.sleep(1.5)
    orchestrate.terminate(index, "reel-test0010", "terminate-10")
    assert jobs._shape(jobs.resolve(index, index.job(job_id=held.job_id))).state == "running"
    jobs.cancel(index, held.job_id)


def test_a_cancelled_launch_says_stopped_at_once_and_two_writers_do_not_share_a_temporary_file(world):
    """The last copy and the log fetch can take minutes against a machine that is gone; the record must not say
    "training" for that long after a terminate."""
    import signal
    path = plan_for(world, "mkdir -p ~/reel_run; sleep 30")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), until="exit")))
    seen = {}

    def cancel():
        os.kill(os.getpid(), signal.SIGTERM)                         # what jobs.cancel sends the launch job

    def look():
        seen["record"] = json.loads((path.parent / "launch.json").read_text())
        seen["tmp"] = [p.name for p in path.parent.glob("launch.json*tmp")]
    old = signal.getsignal(signal.SIGTERM)
    threading.Timer(1.5, cancel).start()
    try:
        assert hyperjob.main([str(path)]) == 1
    finally:
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGINT, signal.default_int_handler)
    record = json.loads((path.parent / "launch.json").read_text())
    assert record["state"] == "stopped" and record["ending"] == "cancelled" and record["teardown"] == "ok"
    assert world["state"]["terminated"] == ["R1"]
    from reel import mirror
    assert mirror.close_record(path.parent, "ok") is False            # nothing left to repair: it already says how it ended
    assert not list(path.parent.glob("launch.json*tmp"))


# ---- after sorbet's review of the launch options

def test_what_modal_cannot_pass_on_is_refused_there(world, monkeypatch):
    """On Modal no shell reads the args and the script's environment is Modal's own. A machine would not be told
    which shard it is. The run's folder is a fixed place there, so its name in args is written out."""
    index = Index()
    stand_in = world["tmp"] / "modal"
    stand_in.write_text("#!/bin/sh\nexit 0\n")
    stand_in.chmod(0o755)
    monkeypatch.setenv("REEL_MODAL", str(stand_in))
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("print('hi')\n")
    common = dict(gpu="A10", cloud="modal", max_hours=0.5, budget_usd=3, script=str(script), probe="none")
    with pytest.raises(runs.ReelError, match="shards are not built for Modal"):
        orchestrate.launch(index, "m1", shards=2, **common)
    # the run's folder is a fixed place on Modal, so its name in args is written out for the script
    planned = orchestrate.launch(index, "m2", args=["--out", "$REEL_RUN_DIR/adapter", "--keep", "$REEL_RUN_DIRX"], **common)
    assert "['--out', '/vol/run/adapter', '--keep', '$REEL_RUN_DIRX']" in planned.plan["modal_app_py"]
    with pytest.raises(runs.ReelError, match="packages are not built for Modal"):
        orchestrate.launch(index, "m3", packages=["datasets"], **common)
    assert index.jobs() == []


def test_machines_that_started_are_found_when_a_later_one_could_not_be(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    index = Index()
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text("import time\ntime.sleep(2)\n")
    real, calls = orchestrate._launch_hyperbolic, []

    def second_fails(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise runs.ReelError("Hyperbolic offers no 1x h100 virtual machine right now")
        return real(*a, **k)
    monkeypatch.setattr(orchestrate, "_launch_hyperbolic", second_fails)
    setup = MACHINE + "; printf '#!/bin/sh\\nexec %s \"$@\"\\n' " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    with pytest.raises(runs.ReelError, match=r"offers no 1x h100.*already started before this: trio-0of3.*launch_group"):
        orchestrate.launch(index, "trio", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=6, script=str(script),
                           probe="none", weights="none", shards=3, confirm_spend=True, setup=setup,
                           no_smoke=True, no_smoke_reason="test fixture")
    import time
    for _ in range(240):
        group = orchestrate.launch_group(index, "trio")
        if not group["running"]:
            break
        time.sleep(0.5)
    assert group["not_started"] == ["trio-1of3", "trio-2of3"] and group["all_done"] is False
    assert [x["state"] for x in group["launches"]] == ["done", None, None] and group["comparable"] is True
    assert world["state"]["posts"] == 1 and world["state"]["active"] == {}


def test_a_cancel_during_the_last_copy_leaves_the_outcome_the_job_earned(world, monkeypatch):
    """An agent that sees its files arrive and calls terminate cancels the launch job after the job on the machine has
    ended. That launch is done, not failed."""
    import signal
    from reel import mirror
    path = plan_for(world, "mkdir -p ~/reel_run && echo ok > ~/reel_run/result.txt")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), until="exit")))
    real, sent = mirror.copy, []

    def copy(*a, **k):
        if k.get("final") and not sent:
            sent.append(1)
            os.kill(os.getpid(), signal.SIGTERM)                     # the cancel, while the last copy is being made
        return real(*a, **k)
    monkeypatch.setattr(mirror, "copy", copy)
    old = signal.getsignal(signal.SIGTERM)
    try:
        assert hyperjob.main([str(path)]) == 0
    finally:
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGINT, signal.default_int_handler)
    record = json.loads((path.parent / "launch.json").read_text())
    assert sent and record["state"] == "done" and record["ending"] == "the job on the machine ended (exit 0)" and record["teardown"] == "ok"
    assert (path.parent / "result.txt").read_text() == "ok\n" and world["state"]["terminated"] == ["R1"]


# ---- a script's own check runs before its real work, and before anything is rented when asked

CHECKS = ("import sys, os, pathlib\n"
          "if sys.argv[1:2] == ['check']:\n"
          "    print('checking my masks'); sys.exit(0 if sys.argv[2] == 'good' else 5)\n"
          "out = pathlib.Path(os.environ['REEL_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)\n"
          "(out / 'result.txt').write_text('the real work')\n")


def _study(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    script.write_text(CHECKS)
    setup = MACHINE + "; printf '#!/bin/sh\\nexec %s \"$@\"\\n' " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    return script, dict(gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=3, script=str(script), probe="none", weights="none", setup=setup,
                        no_smoke=True, no_smoke_reason="test fixture")


def _wait(index, request_id):
    import time
    from reel import jobs
    for _ in range(240):
        job = jobs._shape(jobs.resolve(index, index.job(request_id=request_id)))
        if job.state not in jobs.HOLDING:
            return job
        time.sleep(0.5)
    raise AssertionError("the launch did not end")


def test_a_check_that_fails_on_the_machine_stops_the_launch_before_its_real_work(world, monkeypatch):
    script, common = _study(world, monkeypatch)
    index = Index()
    out = orchestrate.launch(index, "c-bad", check_args=["check", "bad"], confirm_spend=True, **common)
    assert "python measure.py 'check' 'bad' ||" in out.plan["run"] and "exit 97" in out.plan["run"]
    job = _wait(index, "c-bad")
    record = json.loads((Path(out.plan["local_run_dir"]) / "launch.json").read_text())
    assert job.state == "failed" and record["state"] == "stopped" and record["check"] == "failed"
    assert "the script's own check failed on the machine before its real work was started" in record["ending"]
    assert not (Path(out.plan["local_run_dir"]) / "result.txt").exists()
    log = (Path(out.plan["local_run_dir"]) / "remote-job.log").read_text()
    assert "checking my masks" in log and "the script's own check failed (exit 5)" in log
    assert world["state"]["terminated"] == ["R1"]


def test_a_check_that_passes_is_followed_by_the_real_work(world, monkeypatch):
    script, common = _study(world, monkeypatch)
    index = Index()
    out = orchestrate.launch(index, "c-good", check_args=["check", "good"], check_here=True, confirm_spend=True, **common)
    assert _wait(index, "c-good").state == "done"
    folder = Path(out.plan["local_run_dir"])
    assert (folder / "result.txt").read_text() == "the real work" and "reel: the check passed" in (folder / "remote-job.log").read_text()
    assert "check" not in json.loads((folder / "launch.json").read_text())


def test_a_check_that_fails_here_rents_nothing(world, monkeypatch):
    script, common = _study(world, monkeypatch)
    index = Index()
    with pytest.raises(runs.ReelError, match=r"own check failed on this machine \(exit 5\); nothing was rented(.|\n)*checking my masks"):
        orchestrate.launch(index, "c-here", check_args=["check", "bad"], check_here=True, confirm_spend=True, **common)
    with pytest.raises(runs.ReelError, match=r"own check failed on this machine"):        # once for all the machines of a group
        orchestrate.launch(index, "c-here-many", check_args=["check", "bad"], check_here=True, confirm_spend=True, shards=2, **common)
    assert world["state"]["posts"] == 0 and index.jobs() == []
    plan = orchestrate.launch(index, "c-plan", check_args=["check", "bad"], check_here=True, **common)     # a plan runs nothing
    assert plan.started is False and world["state"]["posts"] == 0
    with pytest.raises(runs.ReelError, match="give check_args"):
        orchestrate.launch(index, "c-none", check_here=True, **common)
    with pytest.raises(runs.ReelError, match="need script, not a template"):
        orchestrate.launch(index, "c-template", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=3, template="lora", check_args=["x"])


def test_inspect_is_a_reel_command_and_reads_no_weights(world, capsys):
    from reel import cli
    folder = world["tmp"] / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 2, "num_attention_heads": 8,
                                                     "num_key_value_heads": 2, "hidden_size": 64}))
    (folder / "generation_config.json").write_text(json.dumps({"repetition_penalty": 1.05, "eos_token_id": [5, 6]}))
    assert cli.main(["inspect", str(folder)]) == 0
    said = capsys.readouterr().out
    assert "groups of 4" in said and "is not plain greedy decoding" in said
    assert cli.main(["inspect", str(world["tmp"] / "nothing-here"), "--json"]) == 2


# ---- the check a launch makes before it rents

def test_a_script_that_does_not_parse_is_refused_before_anything_is_rented(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    index = Index()
    script = world["tmp"] / "broken" / "train.py"
    script.parent.mkdir()
    script.write_text("import torch\nfor step in range(10)\n    pass\n")
    plan = orchestrate.launch(index, "broken", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, script=str(script), probe="none",
                              no_smoke=True, no_smoke_reason="test")
    check = plan.plan["preflight"]
    assert plan.started is False and check["ran"] and "does not parse (line 2" in check["blocking"][0]
    with pytest.raises(runs.ReelError, match="not rented: the check before renting found a problem.*does not parse.*cannot be bypassed with --skip-preflight"):
        orchestrate.launch(index, "broken", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, script=str(script),
                           probe="none", confirm_spend=True, no_smoke=True, no_smoke_reason="test")
    assert world["state"]["posts"] == 0 and index.jobs() == []


def test_an_import_the_machine_will_not_have_is_in_the_plan_and_packages_answers_it(world):
    index = Index()
    script = world["tmp"] / "study" / "measure.py"
    script.parent.mkdir()
    (script.parent / "helpers.py").write_text("X = 1\n")
    script.write_text("import os, json\nimport torch\nfrom datasets import load_dataset\nimport helpers\nimport sklearn.metrics\n"
                      "import circuitreel\n\ndef later():\n    import something_optional\n")
    ask = dict(gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, script=str(script), probe="none",
               no_smoke=True, no_smoke_reason="test")
    check = orchestrate.launch(index, "imp1", **ask).plan["preflight"]
    assert check["script"]["imports_not_in_the_environment"] == ["datasets", "sklearn"]
    assert any("datasets" in b for b in check["blocking"]) and any("scikit-learn" in b for b in check["blocking"])
    # the standard library, a file beside the script, circuitreel and an import inside a function are not its business
    assert check["script"]["imports"] == ["os", "json", "torch", "datasets", "helpers", "sklearn", "circuitreel"]
    fixed = orchestrate.launch(index, "imp2", packages=["datasets", "scikit-learn>=1.5"], **ask).plan["preflight"]
    assert fixed["blocking"] == [] and "imports_not_in_the_environment" not in fixed["script"]
    own = orchestrate.launch(index, "imp3", setup="pip install datasets", **ask).plan["preflight"]
    assert own["blocking"] == [] and "a setup of your own" in own["script"]["not_checked"]


def test_a_template_launch_is_checked_refused_on_what_would_waste_it_and_can_be_told_to_go_on(world, monkeypatch):
    from reel import preflight
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    index = Index()
    data, probes = world["tmp"] / "train.jsonl", world["tmp"] / "probes.jsonl"
    data.write_text('{"prompt": "a", "answer": "b"}\n')
    probes.write_text('{"prompt": "a", "target": "b", "foil": "c"}\n')
    seen = {}
    report = {"schema": "circuitreel.dryrun/1", "problems": [], "not_checked": [], "rows": {"kept": 1, "in_file": 1, "shape": "pairs"},
              "samples": [], "model_size": None, "held_out": {"exact": 1, "near": 0, "held_out_rows": 1},
              "findings": [{"id": "no_training_targets", "severity": "warning", "message": "no position in the first batch is a training target"},
                           {"id": "loss_scores_prompt", "severity": "note", "message": "the loss scores the prompt"}]}

    def dry(model, path, **more):
        seen.update(more, model=model, data=path)
        return json.loads(json.dumps(report))
    monkeypatch.setattr(preflight, "dry_run", dry)
    ask = dict(gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, template="lora", files=[str(data), str(probes)],
               args=["--model", "org/small", "--data", "train.jsonl", "--probes", "probes.jsonl", "--steps", "40", "--batch", "4"])
    check = orchestrate.launch(index, "t1", **ask).plan["preflight"]
    # the files were found by the names the args give them, and the probe file went to the comparison
    assert (seen["model"], seen["data"], seen["probes"], seen["steps"], seen["batch"]) == ("org/small", str(data), str(probes), 40, 4)
    assert check["ran"] and check["blocking"] == ["no training targets: no position in the first batch is a training target"]
    assert "loss scores prompt: the loss scores the prompt" in check["warnings"] and check["held_out"]["exact"] == 1
    with pytest.raises(runs.ReelError, match="not rented: the check before renting found a problem"):
        orchestrate.launch(index, "t1", confirm_spend=True, **ask)
    assert world["state"]["posts"] == 0 and index.jobs() == []
    # told to go on, it rents, and the plan it keeps says the check was passed over
    went = orchestrate.launch(index, "t2", confirm_spend=True, skip_preflight=True, **ask)
    kept = json.loads((Path(went.plan["local_run_dir"]) / "launch-plan.json").read_text())
    assert went.started and kept["preflight"]["skipped"] is True and kept["preflight"]["blocking"]
    orchestrate.terminate(index, went.plan["cluster"], "t2-end")


def test_a_check_that_cannot_be_made_says_so_and_does_not_stop_the_launch(world, monkeypatch):
    from reel import preflight
    index = Index()
    data = world["tmp"] / "train.jsonl"
    data.write_text('{"prompt": "a", "answer": "b"}\n')

    def cannot(model, path, **more):
        raise runs.ReelError("circuitreel's dry run failed: no network")
    monkeypatch.setattr(preflight, "dry_run", cannot)
    ask = dict(gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=3, template="lora")
    check = orchestrate.launch(index, "c1", files=[str(data)], args=["--model", "org/small", "--data", "train.jsonl"], **ask).plan["preflight"]
    assert check["ran"] is False and check["blocking"] == [] and "could not be run" in check["why"]
    # data the machine would not have is said, since the template stops at once without it
    missing = orchestrate.launch(index, "c2", args=["--model", "org/small", "--data", "elsewhere.jsonl"], **ask).plan["preflight"]
    assert missing["ran"] is False and "pass it with files=[...]" in missing["warnings"][0]
    bare = orchestrate.launch(index, "c3", args=["--steps", "5"], **ask).plan["preflight"]
    assert bare["ran"] is False and "--model and --data were not both in args" in bare["why"]


# ---- where a result came from, and its answers in a tracker

RECORDS = ("import os, sys\nfrom circuitreel import conditions\n"
           "class M:\n    generation_config = None\n    def parameters(self):\n        import torch\n        return iter([torch.zeros(1)])\n"
           "    def named_parameters(self):\n        return iter([])\n"
           "name = 'cond' + os.environ.get('REEL_SHARD', '0')\n"
           "conditions.record(os.environ['REEL_RUN_DIR'], name, [{'text': 'an answer from ' + name, 'ids': [1, 2]}], M(), 'top-token loop', {})\n")


def _repo(world):
    import subprocess
    repo = world["tmp"] / "study"
    repo.mkdir()
    (repo / "measure.py").write_text(RECORDS)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("add", "measure.py")
    git("commit", "-q", "-m", "the study")
    return repo, git("rev-parse", "HEAD")


def test_a_launch_tells_the_script_which_code_and_which_launch_it_is(world):
    repo, commit = _repo(world)
    index = Index()
    out = orchestrate.launch(index, "traced", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=3, script=str(repo / "measure.py"), probe="none")
    run = out.plan["run"]
    assert out.plan["code"]["git_commit"] == commit and out.plan["code"]["git_dirty_files"] == 0
    assert f"CIRCUITREEL_CODE_COMMIT={commit}" in run and "CIRCUITREEL_LAUNCH=traced" in run and "CIRCUITREEL_CODE_DIRTY_FILES=0" in run
    (repo / "measure.py").write_text(RECORDS + "# edited since the commit\n")
    edited = orchestrate.launch(index, "traced-2", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=3, script=str(repo / "measure.py"), probe="none")
    assert edited.plan["code"]["git_dirty_files"] == 1 and "CIRCUITREEL_CODE_DIRTY_FILES=1" in edited.plan["run"]
    outside = world["tmp"] / "loose"
    outside.mkdir()
    (outside / "measure.py").write_text("print(1)\n")
    loose = orchestrate.launch(index, "untraced", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=3, script=str(outside / "measure.py"), probe="none")
    assert "code" not in loose.plan and "CIRCUITREEL_CODE_COMMIT" not in loose.plan["run"] and "CIRCUITREEL_LAUNCH=untraced" in loose.plan["run"]


def test_the_conditions_of_a_launch_on_two_machines_are_checked_together_and_sent_to_a_tracker(world, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    from reel import cli, track
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    repo, commit = _repo(world)
    import circuitreel
    src = str(Path(circuitreel.__file__).resolve().parent.parent)
    setup = (MACHINE + "; printf '#!/bin/sh\\nPYTHONPATH=%s exec %s \"$@\"\\n' " + src + " " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH")
    index = Index()
    out = orchestrate.launch(index, "pair-c", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(repo / "measure.py"),
                             probe="none", weights="none", shards=2, confirm_spend=True, setup=setup,
                             no_smoke=True, no_smoke_reason="test fixture")
    assert out.started is True
    import time
    for _ in range(240):
        if not orchestrate.launch_group(index, "pair-c")["running"]:
            break
        time.sleep(0.5)
    assert orchestrate.launch_group(index, "pair-c")["all_done"] is True
    got = track.conditions(index, "pair-c")
    check = got["check"]
    assert len(got["folders"]) == 2 and check["conditions"] == ["cond0", "cond1"] and check["comparable"] is True
    assert check["code"]["commits"] == [commit] and check["code"]["launches"] == ["pair-c-0of2", "pair-c-1of2"] and got["sent"] is None
    uri = f"sqlite:///{world['tmp'] / 'mlflow.db'}"
    # the experiment is made here with its files in the test's folder: MLflow would otherwise make ./mlruns in the repository
    mlflow.MlflowClient(tracking_uri=uri).create_experiment("studies", artifact_location=str(world["tmp"] / "artifacts"))
    sent = track.conditions(index, "pair-c", tracker="mlflow", project="studies", tracking_uri=uri)
    assert sent["failed"] is None and sent["sent"]["answers"] == 2 and sent["sent"]["name"] == "pair-c"
    run = mlflow.MlflowClient(tracking_uri=uri).get_run(sent["sent"]["run_id"])
    assert run.data.tags["circuitreel.conditions"] == "2" and run.info.run_name == "pair-c"
    lost = track.conditions(index, "pair-c", tracker="mlflow", project="studies", tracking_uri="http://127.0.0.1:9")
    assert lost["sent"] is None and lost["failed"]["tracker"] == "mlflow"            # a tracker that is not there: reported, not raised
    assert cli.main(["conditions", "pair-c"]) == 0 and json.loads(capsys.readouterr().out)["check"]["comparable"] is True
    with pytest.raises(runs.ReelError, match="not the request_id of a launch here"):
        track.conditions(index, "no-such-launch")
    with pytest.raises(runs.ReelError, match="circuitreel.conditions.record"):
        track.conditions(index, str(world["tmp"]))


# ---- machines the provider never started are rented again as the launch they belonged to

def _stopped_while_waiting(index, request_ids):
    """Each launch is left waiting for a machine the provider does not start, and ended there."""
    import time
    from reel import jobs
    for rid in request_ids:
        for _ in range(120):                                    # until its rental is asked for and it is waiting
            row = index.job(request_id=rid)
            record = Path(row["run_dir"]) / "launch.json"
            if record.exists() and json.loads(record.read_text()).get("provider_status") == "Pending":
                break
            time.sleep(0.25)
        jobs.cancel(index, row["job_id"])
    for rid in request_ids:
        assert _wait(index, rid).state != "running"


def test_machines_that_never_started_are_rented_again_with_the_code_and_name_the_launch_saved(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    repo, commit = _repo(world)
    (world["tmp"] / "data.txt").write_text("the study's data\n")          # a file beside the script: the folder is copied at launch
    setup = MACHINE + "; printf '#!/bin/sh\\nexec %s \"$@\"\\n' " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    index = Index()
    world["state"]["pending"] = True                             # the provider takes the rentals and starts none
    ask = dict(gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(repo / "measure.py"), probe="none",
               weights="none", shards=2, setup=setup, files=[str(world["tmp"] / "data.txt")],
               no_smoke=True, no_smoke_reason="test fixture")
    first = orchestrate.launch(index, "study", confirm_spend=True, **ask)
    ids = [p["cluster"] for p in first.plan["launches"]]
    _stopped_while_waiting(index, ["study-0of2", "study-1of2"])
    was = orchestrate.launch_group(index, "study")
    assert was["all_done"] is False and [r["attempt"] for r in was["launches"]] == [1, 1]
    # a rental that never started is not counted as money spent; what the wait would have come to is kept beside it
    for cluster in ids:
        record = json.loads((Path(os.environ["REEL_STATE"]) / "rented" / cluster / "launch.json").read_text())
        assert record["estimated_usd"] == 0.0 and record["waited_usd"] >= 0 and "never started" in record["cost_note"]

    (repo / "measure.py").write_text(RECORDS + "# edited after the launch\n")      # the folder here has moved on
    world["state"]["pending"] = False
    plan = orchestrate.relaunch(index, "study")                  # without confirm_spend: what it would rent, and nothing rented
    assert plan["started"] is False and [m["relaunch"] for m in plan["machines"]] == [True, True] and world["state"]["posts"] == 2
    assert [m["as"] for m in plan["machines"]] == ["study-0of2-again1", "study-1of2-again1"]
    went = orchestrate.relaunch(index, "study", confirm_spend=True)
    assert went["started"] is True and went["follow_with"] == "study"
    import time
    for _ in range(240):
        group = orchestrate.launch_group(index, "study")
        if not group["running"]:
            break
        time.sleep(0.5)
    # the same launch, as far as anything that reads it can tell: one group, done, and the first attempts kept
    assert group["all_done"] is True and [r["request_id"] for r in group["launches"]] == ["study-0of2-again1", "study-1of2-again1"]
    assert [r["attempt"] for r in group["launches"]] == [2, 2] and [r["earlier"][0]["cluster"] for r in group["launches"]] == ids
    for i, row in enumerate(group["launches"]):
        new = json.loads((Path(row["folder"]) / "launch-plan.json").read_text())
        old = first.plan["launches"][i]
        # the code that was copied at the first launch, its recorded commit and the first launch's own name
        assert new["workdir"] == old["workdir"] and new["code"]["git_commit"] == commit and new["relaunch_of"] == f"study-{i}of2"
        assert f"CIRCUITREEL_CODE_COMMIT={commit}" in new["run"] and f"CIRCUITREEL_LAUNCH=study-{i}of2 " in new["run"]
        assert f"hyperbolic:{new['cluster']} " in new["run"] and old["cluster"] not in new["run"]
        assert "edited after the launch" not in (Path(new["workdir"]) / "measure.py").read_text()
    from reel import track
    check = track.conditions(index, "study")["check"]
    assert check["conditions"] == ["cond0", "cond1"] and check["code"]["commits"] == [commit]
    assert check["code"]["launches"] == ["study-0of2", "study-1of2"]
    # machines that ran are not rented again
    again = orchestrate.relaunch(index, "study", confirm_spend=True)
    assert again["started"] is False and "nothing to launch again" in again["reason"] and world["state"]["posts"] == 4


def test_a_single_launch_is_rented_again_too_and_only_what_was_saved_is_trusted(world, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "echo 'the stand-in machine has no GPU to see'")
    repo, commit = _repo(world)
    setup = MACHINE + "; printf '#!/bin/sh\\nexec %s \"$@\"\\n' " + sys.executable + " > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    index = Index()
    world["state"]["pending"] = True
    orchestrate.launch(index, "one", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(repo / "measure.py"),
                       probe="none", weights="none", setup=setup, confirm_spend=True,
                       no_smoke=True, no_smoke_reason="test fixture")
    _stopped_while_waiting(index, ["one"])
    world["state"]["pending"] = False
    # a launch made before every launch kept a copy of its folder: uploaded from where it was, and that has changed
    row = index.job(request_id="one")
    plan_file = Path(row["run_dir"]) / "launch-plan.json"
    plan = json.loads(plan_file.read_text())
    copied = plan["workdir"]
    assert copied == str(Path(row["run_dir"]) / "work")           # today it is the launch's own copy, files beside it or not
    plan_file.write_text(json.dumps(dict(plan, workdir=str(repo))))
    (repo / "measure.py").write_text(RECORDS + "# edited after the launch\n")
    with pytest.raises(runs.ReelError, match="no copy kept.*not certain to be the code.*with uncommitted changes"):
        orchestrate.relaunch(index, "one", confirm_spend=True)
    plan_file.write_text(json.dumps(plan))                       # the copy it has: the edit above is not in it
    assert "edited after the launch" not in (Path(copied) / "measure.py").read_text()
    went = orchestrate.relaunch(index, "one", confirm_spend=True)
    assert went["started"] is True and went["follow_with"] == "one-again1"
    job = _wait(index, "one-again1")
    assert job.state == "done"
    with pytest.raises(runs.ReelError, match="no launch was started with request_id 'nobody'"):
        orchestrate.relaunch(index, "nobody")


def test_rentguard_ceiling_check_blocks_over_ceiling_before_renting_and_clamps_3h_margin(world, monkeypatch, tmp_path):
    """Regression for the stranded-rental bug: a 3-hour launch previously asked rentguard for 185 min against
    a 180 min ceiling (refused after the VM was already rented), and over-ceiling launches rented first too."""
    conf = tmp_path / "rentguard.json"
    conf.write_text(json.dumps({"limits": {"max_budget_usd": 95, "max_minutes": 180}}))
    monkeypatch.setenv("RENTGUARD_CONFIG", str(conf))
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    # Fake rentguard binary that enforces the 180-min ceiling and records argv.
    recorded = tmp_path / "rg_argv.json"
    fake_rg = tmp_path / "rentguard"
    fake_rg.write_text(f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
if argv == ["--version"]:
    print("rentguard 0.1.0 (ceiling-test)")
    sys.exit(0)
if "--help" in argv:
    print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    sys.exit(0)
open({str(recorded)!r}, "w").write(json.dumps(argv))
m = float(argv[argv.index("--max-minutes") + 1])
if m > 180:
    print("rentguard: refused: above ceiling 180", file=sys.stderr)
    sys.exit(7)
print(json.dumps({{"directory": {str(tmp_path / 'rg_watch')!r}, "phase": "watching"}}))
""")
    fake_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))

    study_dir = tmp_path / "study"
    study_dir.mkdir()
    script = study_dir / "s.py"
    script.write_text("print('hi')\n")
    index = Index()

    # Over-ceiling time or budget must fail BEFORE any rental POST happens.
    with pytest.raises(runs.ReelError, match="limits.max_minutes.*nothing was rented"):
        orchestrate.launch(index, "too-long", gpu="H100", cloud="hyperbolic", max_hours=4.0, budget_usd=20,
                           script=str(script), probe="none", weights="none", setup="true", confirm_spend=True,
                           no_smoke=True, no_smoke_reason="test fixture")
    with pytest.raises(runs.ReelError, match="limits.max_budget_usd.*nothing was rented"):
        orchestrate.launch(index, "too-costly", gpu="H100", cloud="hyperbolic", max_hours=1.0, budget_usd=120,
                           script=str(script), probe="none", weights="none", setup="true", confirm_spend=True,
                           no_smoke=True, no_smoke_reason="test fixture")
    assert world["state"]["posts"] == 0

    # Exact-ceiling 3.0 h launch clamps the +5 min margin to 180 min instead of 185 min.
    assert hyperjob.rentguard_max_minutes(3.0) == 180
    assert hyperjob.rentguard_max_minutes(1.0) == 65
    plan_path = plan_for(world, FINISHES)
    plan = json.loads(plan_path.read_text())
    plan["max_hours"] = 3.0
    plan["budget_usd"] = 20.0
    told = hyperjob.guard(plan, "R1", 20.0, 3.49, "~/reel_job.log")
    assert told["rentguard"] == "watching", told
    argv = json.loads(recorded.read_text())
    assert argv[argv.index("--max-minutes") + 1] == "180"
    assert "--sync-source" in argv and "~/reel_run" in argv
    assert "--sync-out" in argv and str(plan["local_run_dir"]) in argv
    assert "--active-boot-grace" in argv


def test_exit_trap_writes_done_and_driver_end_on_early_abort_and_clean_exit(tmp_path):
    import subprocess
    from reel import environment

    # environment.setup_script() must include apt lock timeout + retry loop and pass bash -n.
    setup = environment.setup_script()
    assert "DPkg::Lock::Timeout=600" in setup
    assert "DEBIAN_FRONTEND=noninteractive" in setup
    assert subprocess.run(["bash", "-n"], input=setup, text=True).returncode == 0

    for label, setup_sh, run_sh, expected_rc in (
        ("setup_fail", "false", "echo SHOULD_NOT_RUN", 1),
        ("job_fail", "true", "exit 7", 7),
        ("clean", "true", "echo ok", 0),
    ):
        home = tmp_path / label
        (home / "reel_work").mkdir(parents=True)
        wrapped = hyperjob.wrap_remote_job(setup_sh, run_sh)
        assert subprocess.run(["bash", "-n"], input=wrapped, text=True).returncode == 0
        res = subprocess.run(["bash", "-c", wrapped], env={**os.environ, "HOME": str(home)},
                             capture_output=True, text=True)
        assert res.returncode == expected_rc
        assert (home / "reel_run" / "DONE").read_text().strip() == str(expected_rc)
        assert f"driver exit {expected_rc}" in (home / "reel_run" / "DRIVER_END").read_text()
        assert "SHOULD_NOT_RUN" not in res.stdout


def test_hyperjob_parses_string_endpoint_redacts_log_and_verifies_by_rental_id(world):
    # Endpoint parsing against real string formats (port 22 and non-22).
    assert hyperjob.parse_endpoint("root@203.0.113.5:22") == {"host": "203.0.113.5", "port": 22, "user": "root"}
    assert hyperjob.parse_endpoint("root@203.0.113.5:31415") == {"host": "203.0.113.5", "port": 31415, "user": "root"}

    # Pre-seed a sibling rental sharing the same account so per-ID verification is exercised.
    world["state"]["active"]["R_SIBLING"] = {
        "rentalId": "R_SIBLING", "label": "sibling-job", "status": "Running",
        "sshEndpoints": ["root@203.0.113.99:31415"],
    }
    path = plan_for(world, "echo 'host=fakehost rental=R1'; " + FINISHES)
    # Switch the rented machine's endpoint to a string with a non-22 port once rented.
    orig_answering = hyperjob.parse_endpoint
    assert orig_answering("root@fakehost:31415")["port"] == 31415
    assert hyperjob.main([str(path)]) == 0
    assert world["state"]["terminated"] == ["R1"]
    assert "R_SIBLING" in world["state"]["active"]
    assert (path.parent / "DONE").read_text().strip() == "0"
    assert (path.parent / "DRIVER_END").is_file()
    redacted = (path.parent / "launch-redacted.log").read_text()
    assert "R1" not in redacted and "fakehost" not in redacted and str(Path.home()) not in redacted


def test_hyperjob_token_matches_rentguard_credential_order(tmp_path, monkeypatch):
    rg_env = tmp_path / ".config" / "rentguard" / "hyperbolic.env"
    rg_env.parent.mkdir(parents=True)
    rg_env.write_text("HYPERBOLIC_API_TOKEN=shared-rg-token\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HYPERBOLIC_API_KEY", raising=False)
    monkeypatch.delenv("HYPERBOLIC_API_TOKEN", raising=False)
    monkeypatch.delenv("HYPERBOLIC_ENV", raising=False)
    assert hyperjob.token() == "shared-rg-token"


def test_pins_setup_script_valid_bash_apt_lock_ensurepip_and_cli_validation(world, tmp_path):
    import subprocess
    from reel import environment

    script = environment.pins_setup_script(["torch==2.15.0", "transformers==5.23.0"], gpu_count=8)
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    assert "DPkg::Lock::Timeout=600" in script
    assert "import venv, ensurepip" in script
    assert "python3 -m venv ~/reel_venv" in script
    assert "pip-freeze.txt" in script
    assert "expected 8 GPUs" in script
    assert "torch==2.15.0" in script and "transformers==5.23.0" in script

    study = tmp_path / "study"
    study.mkdir()
    sh = study / "run.sh"
    sh.write_text("#!/usr/bin/env bash\necho ok\n")
    reqs = tmp_path / "reqs.txt"
    reqs.write_text("# study pins\nnumpy==2.5.5\n\nprotobuf==7.36.2 # inline comment\n")
    index = Index()
    planned = orchestrate.launch(index, "pins-plan", gpu="H100:8", cloud="hyperbolic", max_hours=1.0, budget_usd=35,
                                 script=str(sh), requirements=str(reqs), pins=["sentencepiece==0.2.3"], hang_minutes=20)
    assert planned.started is False
    assert planned.plan["probe"] == "none"
    assert planned.plan["pins"] == ["numpy==2.5.5", "protobuf==7.36.2", "sentencepiece==0.2.3"]
    assert planned.plan["hang_minutes"] == 20
    assert "import venv, ensurepip" in planned.plan["setup"]
    assert "sentencepiece==0.2.3" in planned.plan["setup"]

    with pytest.raises(runs.ReelError, match="do not combine"):
        orchestrate.launch(index, "bad-mix", gpu="H100", cloud="hyperbolic", max_hours=1.0, budget_usd=10,
                           script=str(sh), pins=["numpy==2.5.5"], packages=["datasets"])


def test_arbitrary_shell_script_with_uploads_and_pass_env_end_to_end(world, monkeypatch, tmp_path, capsys):
    from reel import cli

    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_abc123")
    study = tmp_path / "study"
    study.mkdir()
    bad_sh = study / "broken.sh"
    bad_sh.write_text("#!/usr/bin/env bash\nif true; then\n")
    index = Index()
    with pytest.raises(runs.ReelError, match="bash -n"):
        orchestrate.launch(index, "bad-sh", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5,
                           script=str(bad_sh), setup="true", confirm_spend=True,
                           no_smoke=True, no_smoke_reason="test")

    # Stage a file and a directory into workdir via --upload, forward HF_TOKEN via --pass-env.
    extra_file = tmp_path / "data.txt"
    extra_file.write_text("staged-file-payload\n")
    extra_dir = tmp_path / "refs_src"
    extra_dir.mkdir()
    (extra_dir / "spec.json").write_text('{"k": 42}\n')
    good_sh = study / "run.sh"
    good_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'echo "token=$HF_TOKEN"\n'
        'cat inputs/data.txt > "$REEL_RUN_DIR/got_file.txt"\n'
        'cat refs/spec.json > "$REEL_RUN_DIR/got_dir.json"\n'
        'echo "out_flag=$1" > "$2/got_out_arg.txt"\n'
    )
    # Use CLI `reel launch` with --upload, --pass-env, --hang-minutes, and literal '$REEL_RUN_DIR' after --.
    # Override environment.setup_script with fast noop for local fake SSH execution.
    from reel import environment
    monkeypatch.setattr(environment, "setup_script", lambda shared=False: "true")
    rc = cli.main([
        "launch", "sh-e2e", "--cloud", "hyperbolic", "--gpu", "H100", "--max-hours", "0.2", "--budget", "5",
        "--script", str(good_sh), "--weights", "none",
        "--upload", f"{extra_file}:inputs/data.txt",
        "--upload", f"{extra_dir}:refs",
        "--pass-env", "HF_TOKEN",
        "--hang-minutes", "15",
        "--no-smoke", "--no-smoke-reason", "test fixture",
        "--confirm-spend", "--", "--out", "$REEL_RUN_DIR",
    ])
    assert rc == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["started"] is True
    assert reply["plan"]["probe"] == "none"
    assert sorted(reply["plan"]["uploads"]) == ["inputs/data.txt", "refs"]
    job = _wait(index, "sh-e2e")
    assert job.state == "done"
    out_dir = Path(job.run_dir)
    assert (out_dir / "got_file.txt").read_text().strip() == "staged-file-payload"
    assert json.loads((out_dir / "got_dir.json").read_text()) == {"k": 42}
    assert (out_dir / "got_out_arg.txt").read_text().strip() == "out_flag=--out"
    assert (out_dir / "DONE").read_text().strip() == "0"
    assert "hf_secret_abc123" not in (out_dir / "remote-job.log").read_text()
    assert "hf_secret_abc123" not in (out_dir / "launch-redacted.log").read_text()
    assert world["state"]["terminated"] == ["R1"]


def test_worker_pool_cancels_blocked_peers_and_their_children(tmp_path):
    """A high rank fails while earlier ranks are stuck, including a TERM-resistant child."""
    import subprocess
    import time

    workdir = tmp_path / "reel_work"
    workdir.mkdir()
    out = tmp_path / "reel_run"
    worker = workdir / "rank.sh"
    worker.write_text("""set -eu
if [[ $1 == merge ]]; then touch "$REEL_RUN_DIR/merged"; exit 0; fi
echo "$$ $PPID" > "$REEL_RUN_DIR/rank-$1"
if [[ $1 == 7 ]]; then
    until [[ -f $REEL_RUN_DIR/child && -f $REEL_RUN_DIR/rank-6 ]]; do sleep .02; done
    exit 23
fi
if [[ $1 == 0 ]]; then
    (trap '' TERM; echo "$BASHPID" > "$REEL_RUN_DIR/child"; exec sleep 12) &
    wait
else
    exec sleep 12
fi
""")
    work = orchestrate._Work(worker, ["{worker}"], workers=8, merge_args=["merge"])
    # A setup job is outside Reel's pool. A broad kill or wait must not touch it.
    setup = 'export REEL_RUN_DIR=~/reel_run\nsleep 15 >/dev/null 2>&1 &\necho $! > ~/unrelated'
    command = hyperjob.wrap_remote_job(setup, work.remote(1, "none", timeout_s=16))
    started = time.monotonic()
    try:
        result = subprocess.run(["bash", "-c", command], env={**os.environ, "HOME": str(tmp_path)},
                                capture_output=True, timeout=20)
        assert result.returncode == 23
        assert time.monotonic() - started < 8
        assert (out / "DONE").read_text().strip() == "23"
        assert "exit 23" in (out / "DRIVER_END").read_text()
        assert not (out / "merge.log").exists() and not (out / "merged").exists()
        os.kill(int((tmp_path / "unrelated").read_text()), 0)
        pids = [int((out / "child").read_text())]
        for path in out.glob("rank-*"):
            pid, wrapper = map(int, path.read_text().split())
            pids.append(pid)
            with pytest.raises(ProcessLookupError):
                os.kill(wrapper, 0)  # Each timeout was reaped.
        # Container init can leave a killed grandchild as a zombie.
        def alive(pid):
            try:
                os.kill(pid, 0)
                return not Path("/proc").exists() or Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
            except (ProcessLookupError, FileNotFoundError):
                return False
        for _ in range(50):
            if not any(map(alive, pids)):
                break
            time.sleep(.02)
        assert not any(map(alive, pids))
    finally:
        if (tmp_path / "unrelated").exists():
            try:
                os.kill(int((tmp_path / "unrelated").read_text()), 15)
            except ProcessLookupError:
                pass


def test_worker_pool_failure_before_peer_exec(tmp_path):
    """A blocked log open precedes timeout's creation of the worker process group."""
    import subprocess

    worker = tmp_path / "exit.sh"
    worker.write_text('kill -TERM "$$"\n')
    os.mkfifo(tmp_path / "worker-0.log")
    work = orchestrate._Work(worker, ["{worker}"], workers=2)
    # Allow a broken implementation to complete too, without leaving a blocked process.
    with subprocess.Popen(["bash", "-ec", work.remote(1, "none", timeout_s=5)], cwd=tmp_path,
                          env={**os.environ, "REEL_RUN_DIR": str(tmp_path)}, stderr=subprocess.DEVNULL) as job:
        try:
            assert job.wait(timeout=6) == 143
        finally:
            if job.poll() is None:
                os.close(os.open(tmp_path / "worker-0.log", os.O_RDONLY | os.O_NONBLOCK))


@pytest.mark.parametrize("exit_code", [0, 127])
def test_worker_pool_immediate_exits(tmp_path, exit_code):
    """Even a very fast worker must have its actual status collected before merging."""
    import subprocess

    worker = tmp_path / "fast.sh"
    worker.write_text('if [[ $1 == merge ]]; then echo merged; elif [[ $1 == 3 ]]; then exit "$2"; fi\n')
    work = orchestrate._Work(worker, ["{worker}", str(exit_code)], workers=8, merge_args=["merge"])
    result = subprocess.run(["bash", "-ec", work.remote(1, "none", timeout_s=5)], cwd=tmp_path,
                            env={**os.environ, "REEL_RUN_DIR": str(tmp_path)}, capture_output=True, timeout=10)
    assert result.returncode == exit_code
    assert (tmp_path / "merge.log").exists() == (exit_code == 0)
    if not exit_code:
        assert (tmp_path / "merge.log").read_text().strip() == "merged"


def test_multi_gpu_workers_and_merge_step_end_to_end(world, monkeypatch, tmp_path):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")
    study = tmp_path / "mstudy"
    study.mkdir()
    script = study / "worker_job.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[3])\n"
        "if sys.argv[1] == '--merge':\n"
        "    n = int(sys.argv[2])\n"
        "    vals = [json.loads((out / f'w{i}.json').read_text()) for i in range(n)]\n"
        "    (out / 'merged.json').write_text(json.dumps(vals))\n"
        "else:\n"
        "    idx = int(sys.argv[1])\n"
        "    if os.environ.get('FAIL_WORKER') == str(idx):\n"
        "        sys.exit(13)\n"
        "    (out / f'w{idx}.json').write_text(json.dumps({'worker': idx, 'total': int(sys.argv[2]), 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
    )
    index = Index()
    # Refuses --workers exceeding GPU count.
    with pytest.raises(runs.ReelError, match="exceeds requested GPU count"):
        orchestrate.launch(index, "too-many-w", gpu="H100:1", cloud="hyperbolic", max_hours=0.2, budget_usd=5,
                           script=str(script), workers=2, setup="true")

    setup = f"printf '#!/bin/sh\\nexec %s \"$@\"\\n' {sys.executable} > ~/python; chmod +x ~/python; export PATH=~:$PATH"
    out = orchestrate.launch(
        index, "multi-w", gpu="H100:8", cloud="hyperbolic", max_hours=0.2, budget_usd=10,
        script=str(script), args=["{worker}", "{workers}", "$REEL_RUN_DIR"],
        workers=2, merge_args=["--merge", "{workers}", "$REEL_RUN_DIR"],
        weights="none", setup=setup, confirm_spend=True,
        no_smoke=True, no_smoke_reason="test fixture",
    )
    assert out.started is True and out.plan["probe"] == "none"
    job = _wait(index, "multi-w")
    assert job.state == "done"
    run_dir = Path(job.run_dir)
    merged = json.loads((run_dir / "merged.json").read_text())
    assert merged == [{"worker": 0, "total": 2, "cuda": "0"}, {"worker": 1, "total": 2, "cuda": "1"}]
    assert (run_dir / "worker-0.log").is_file() and (run_dir / "worker-1.log").is_file()
    assert (run_dir / "merge.log").is_file()

    # Failing worker MUST propagate non-zero exit code and MUST NOT run the merge step.
    fail_setup = setup + "\nexport FAIL_WORKER=1"
    fail_out = orchestrate.launch(
        index, "multi-w-fail", gpu="H100:8", cloud="hyperbolic", max_hours=0.2, budget_usd=10,
        script=str(script), args=["{worker}", "{workers}", "$REEL_RUN_DIR"],
        workers=2, merge_args=["--merge", "{workers}", "$REEL_RUN_DIR"],
        weights="none", setup=fail_setup, confirm_spend=True,
        no_smoke=True, no_smoke_reason="test fixture",
    )
    assert fail_out.started is True
    fail_job = _wait(index, "multi-w-fail")
    fail_dir = Path(fail_job.run_dir)
    assert fail_job.state != "done"
    assert (fail_dir / "DONE").read_text().strip() == "13"
    assert not (fail_dir / "merged.json").exists()
    assert not (fail_dir / "merge.log").exists()


def test_probe_default_preserved_for_python_and_templates_across_clouds(world, monkeypatch, tmp_path):
    """Pin --probe default invariance: Python/template runs still default to 'after' on Hyperbolic and Modal,
    while .sh scripts and --workers > 1 default to 'none'."""
    stand_in = tmp_path / "modal"
    stand_in.write_text("#!/bin/sh\nexit 0\n")
    stand_in.chmod(0o755)
    monkeypatch.setenv("REEL_MODAL", str(stand_in))

    study = tmp_path / "pstudy"
    study.mkdir()
    py_script = study / "train.py"
    py_script.write_text("print('hi')\n")
    sh_script = study / "run.sh"
    sh_script.write_text("#!/usr/bin/env bash\necho hi\n")
    index = Index()

    p_hyp_py = orchestrate.launch(index, "def-hyp-py", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(py_script))
    p_mod_py = orchestrate.launch(index, "def-mod-py", gpu="A10", cloud="modal", max_hours=0.2, budget_usd=5, script=str(py_script))
    p_mod_tpl = orchestrate.launch(index, "def-mod-tpl", gpu="A10", cloud="modal", max_hours=0.2, budget_usd=5, template="lora")
    p_hyp_sh = orchestrate.launch(index, "def-hyp-sh", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=5, script=str(sh_script))
    p_hyp_w = orchestrate.launch(index, "def-hyp-w", gpu="H100:8", cloud="hyperbolic", max_hours=0.2, budget_usd=10, script=str(py_script), workers=2)
    assert p_hyp_py.plan["probe"] == "after"
    assert p_mod_py.plan["probe"] == "after"
    assert p_mod_tpl.plan["probe"] == "after"
    assert p_hyp_sh.plan["probe"] == "none"
    assert p_hyp_w.plan["probe"] == "none"


def test_hyperjob_hang_guard_syncs_partial_and_passes_flag_to_rentguard(world, monkeypatch, tmp_path):
    recorded = tmp_path / "rg_argv.json"
    fake_rg = tmp_path / "rentguard"
    fake_rg.write_text(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.1.0 (hang-test)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    sys.exit(0)
open({str(recorded)!r}, "w").write(json.dumps(a))
print(json.dumps({{"directory": {str(tmp_path / 'rg_watch')!r}, "phase": "watching"}}))
""")
    fake_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))

    path = plan_for(world, "echo partial > ~/reel_run/partial.txt; sleep 30")
    plan = json.loads(path.read_text())
    plan["hang_minutes"] = 0.01   # 0.6s
    plan["copy_every_s"] = 0.25
    path.write_text(json.dumps(plan))

    assert hyperjob.main([str(path)]) == 1
    rec = json.loads((path.parent / "launch.json").read_text())
    assert "hang guard" in rec["ending"]
    assert rec["teardown"] == "ok"
    assert (path.parent / "partial.txt").read_text().strip() == "partial"
    assert world["state"]["terminated"] == ["R1"]
    rg_argv = json.loads(recorded.read_text())
    assert "--hang-minutes" in rg_argv and "--progress-path" in rg_argv and "~/reel_run" in rg_argv


def test_doctor_reports_pinned_install_and_warns_when_behind_origin_main(tmp_path, monkeypatch):
    import subprocess
    from reel import doctor

    def git(cwd, *args):
        res = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)
        return res.stdout.strip()

    # Missing INSTALLED -> unmanaged, no error.
    missing = tmp_path / "none" / "INSTALLED"
    assert doctor.install_info(missing) == {"present": False, "mode": "unmanaged", "path": str(missing)}

    # Create a bare origin remote and a local repo tracking it.
    origin = tmp_path / "origin.git"
    origin.mkdir()
    git(origin, "init", "--bare", "-b", "main")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "remote", "add", "origin", str(origin))
    (repo / "f.txt").write_text("v1\n")
    git(repo, "add", "f.txt")
    git(repo, "commit", "-m", "v1")
    git(repo, "push", "-u", "origin", "main")
    c1 = git(repo, "rev-parse", "HEAD")

    meta = tmp_path / "INSTALLED"
    meta.write_text(
        f"commit={c1}\nshort_commit={c1[:7]}\nref=main\nmode=pinned\n"
        f"installed_at=2026-12-08T18:00:00Z\nrepo={repo}\n"
    )
    monkeypatch.setenv("REEL_INSTALLED", str(meta))

    # Up to date with origin/main: no warning.
    info = doctor.install_info()
    assert info["present"] is True and info["mode"] == "pinned" and info["commit"] == c1
    assert info["on_origin_main"] is True and info["behind"] == 0 and info["up_to_date"] is True and info["warning"] is None
    rendered = doctor.text({"here": {"python": "3.12.3", "state": "/tmp/s"}, "install": info,
                            "providers": {}, "guard": {"installed": False, "rentguard": None},
                            "spend_allowed": False, "deep": False, "next": []})
    assert f"install: pinned at {c1[:7]}" in rendered and "warning:" not in rendered

    # Ahead of origin/main on a feature branch: NOT up to date, must warn "is not on origin/main".
    git(repo, "checkout", "-q", "-b", "feature/unmerged")
    (repo / "feat.txt").write_text("feature\n")
    git(repo, "add", "feat.txt")
    git(repo, "commit", "-q", "-m", "feature commit")
    c_feat = git(repo, "rev-parse", "HEAD")
    meta.write_text(
        f"commit={c_feat}\nshort_commit={c_feat[:7]}\nref=HEAD\nmode=pinned\n"
        f"installed_at=2026-12-08T18:00:00Z\nrepo={repo}\n"
    )
    ahead = doctor.install_info()
    assert ahead["on_origin_main"] is False and ahead["up_to_date"] is False and ahead["behind"] == 0
    assert ahead["warning"] and "is not on origin/main" in ahead["warning"]

    # Advance origin/main via a second clone without fetching in `repo` -> remote ls-remote catches it.
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(origin), str(other)], check=True)
    git(other, "config", "user.email", "test@example.com")
    git(other, "config", "user.name", "Test")
    (other / "f.txt").write_text("v2\n")
    git(other, "add", "f.txt")
    git(other, "commit", "-m", "v2")
    git(other, "push", "-q", "origin", "main")
    c2 = git(other, "rev-parse", "HEAD")

    # Diverged (feature branch + origin/main moved forward) after fetch -> warn not on origin/main + behind count.
    git(repo, "fetch", "origin", "main")
    diverged = doctor.install_info()
    assert diverged["on_origin_main"] is False and diverged["up_to_date"] is False and diverged["behind"] == 1
    assert diverged["warning"] and "is not on origin/main" in diverged["warning"] and "1 commit(s) behind" in diverged["warning"]

    # Back on c1 (true ancestor of origin/main): behind by 1 commit, on_origin_main=True.
    meta.write_text(
        f"commit={c1}\nshort_commit={c1[:7]}\nref=main\nmode=pinned\n"
        f"installed_at=2026-12-08T18:00:00Z\nrepo={repo}\n"
    )
    stale_fetched = doctor.install_info()
    assert stale_fetched["on_origin_main"] is True and stale_fetched["behind"] == 1 and stale_fetched["up_to_date"] is False
    assert "1 commit(s) behind" in stale_fetched["warning"]

    # Advance origin/main again WITHOUT fetching in `repo` -> remote ls-remote catches unfetched commit.
    (other / "f.txt").write_text("v3\n")
    git(other, "add", "f.txt")
    git(other, "commit", "-m", "v3")
    git(other, "push", "-q", "origin", "main")
    c3 = git(other, "rev-parse", "HEAD")
    stale_remote = doctor.install_info()
    assert stale_remote["up_to_date"] is False and stale_remote["origin_main"] == c3
    assert stale_remote["warning"] and c3[:7] in stale_remote["warning"]

    # If the remote is unreachable/offline, fallback to local origin/main works without raising.
    git(repo, "remote", "set-url", "origin", str(tmp_path / "does-not-exist.git"))
    offline_local = doctor.install_info()
    assert offline_local["origin_main_source"] == "local" and offline_local["on_origin_main"] is True and offline_local["behind"] == 1
    assert "behind local origin/main" in offline_local["warning"]

    # And if neither remote nor local origin/main exists, return cleanly with no error/warning.
    git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    no_origin = doctor.install_info()
    assert no_origin["present"] is True and no_origin["origin_main"] is None and no_origin["warning"] is None

    # If merge-base --is-ancestor fails with exit != 1 (e.g., unknown commit SHA), report "could not check",
    # not a divergence warning.
    meta.write_text(
        f"commit={'0' * 40}\nshort_commit=0000000\nref=HEAD\nmode=pinned\n"
        f"installed_at=2026-12-08T18:00:00Z\nrepo={repo}\n"
    )
    git(repo, "remote", "set-url", "origin", str(origin))
    git(repo, "fetch", "origin", "main")
    unknown_sha = doctor.install_info()
    assert unknown_sha["on_origin_main"] is None and unknown_sha["warning"]
    assert "could not check" in unknown_sha["warning"] and "not on origin/main" not in unknown_sha["warning"]

    # If the recorded repo directory no longer exists, warn instead of returning quietly.
    gone_repo = tmp_path / "deleted-worktree"
    meta.write_text(
        f"commit={c1}\nshort_commit={c1[:7]}\nref=HEAD\nmode=pinned\n"
        f"installed_at=2026-12-08T18:00:00Z\nrepo={gone_repo}\n"
    )
    missing_repo = doctor.install_info()
    assert missing_repo["present"] is True and missing_repo["warning"]
    assert "no longer exists" in missing_repo["warning"] and str(gone_repo) in missing_repo["warning"]


def _write_old_rentguard(path: Path) -> Path:
    """A fake older rentguard lacking --active-boot-grace / --sync-source / --sync-out / --hang-minutes / --progress-path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""#!{sys.executable}
import sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.0.1 (old-stale)")
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --follow")
    elif a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every")
    sys.exit(0)
print("rentguard: error: unrecognized arguments: --active-boot-grace --sync-source --sync-out", file=sys.stderr)
sys.exit(2)
""")
    path.chmod(0o755)
    return path


def _write_good_rentguard(path: Path, version: str = "rentguard 0.2.0 (pinned good123)", watch_dir: str = "/tmp/rg-w") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print({version!r})
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    elif a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
print(json.dumps({{"directory": {watch_dir!r}, "phase": "watching"}}))
""")
    path.chmod(0o755)
    return path


def test_rentguard_resolution_prefers_install_over_stale_path_and_doctor_warns_about_shadow(world, monkeypatch, tmp_path):
    """Incident regression: prepending an older venv to PATH must not hijack reel's guard when the installation
    has its own rentguard, and `reel doctor` must warn about the stale PATH shadow."""
    from reel import doctor, launchjob

    inst_dir = tmp_path / "inst"
    inst_dir.mkdir()
    (inst_dir / "INSTALLED").write_text("commit=good123\nmode=pinned\n")
    good_rg = _write_good_rentguard(inst_dir / "bin" / "rentguard", watch_dir=str(tmp_path / "rg_watch"))
    old_rg = _write_old_rentguard(tmp_path / "oldvenv" / "bin" / "rentguard")

    monkeypatch.delenv("REEL_RENTGUARD", raising=False)
    monkeypatch.setenv("REEL_INSTALLED", str(inst_dir / "INSTALLED"))
    monkeypatch.setenv("PATH", f"{old_rg.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    resolved = launchjob.resolve_rentguard()
    assert resolved["path"] == str(good_rg)
    assert resolved["source"] == "install"
    assert resolved["version"] == "rentguard 0.2.0 (pinned good123)"
    assert resolved["path_shadow"] == str(old_rg)
    assert str(old_rg) in (resolved["shadow_warning"] or "")

    report = doctor.check()
    assert report["guard"]["rentguard"] == str(good_rg)
    assert report["guard"]["version"] == "rentguard 0.2.0 (pinned good123)"
    assert report["guard"]["path_shadow"] == str(old_rg)
    assert report["guard"]["compatible"] is True
    assert any(str(old_rg) in w for w in report["guard"]["warnings"])
    rendered = doctor.text(report)
    assert str(good_rg) in rendered and str(old_rg) in rendered and "warning:" in rendered

    # Launching uses the install's guard, records bin/version in plan + launch.json, and finishes cleanly.
    study = tmp_path / "study"
    study.mkdir()
    script = study / "ok.sh"
    script.write_text("#!/usr/bin/env bash\necho ok > \"$REEL_RUN_DIR/ok.txt\"\n")
    index = Index()
    out = orchestrate.launch(index, "install-wins", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2,
                             script=str(script), probe="none", weights="none", setup="true", confirm_spend=True,
                             no_smoke=True, no_smoke_reason="test fixture")
    assert out.started is True
    assert out.plan["rentguard_bin"] == str(good_rg)
    assert out.plan["rentguard_version"] == "rentguard 0.2.0 (pinned good123)"
    job = _wait(index, "install-wins")
    assert job.state == "done", job.log_tail
    rec = json.loads((Path(out.plan["local_run_dir"]) / "launch.json").read_text())
    assert rec["rentguard"] == "watching"
    assert rec["rentguard_bin"] == str(good_rg)
    assert rec["rentguard_version"] == "rentguard 0.2.0 (pinned good123)"


def test_stale_rentguard_is_refused_before_renting_and_doctor_flags_incompatibility(world, monkeypatch, tmp_path, capsys):
    """When the resolved guard is an older rentguard missing required flags (via PATH fallback or REEL_RENTGUARD),
    or disabled via REEL_RENTGUARD=off, reel refuses BEFORE any rental POST happens."""
    from reel import doctor, launchjob

    old_rg = _write_old_rentguard(tmp_path / "oldvenv" / "bin" / "rentguard")
    monkeypatch.delenv("REEL_RENTGUARD", raising=False)
    monkeypatch.setattr(launchjob, "install_rentguard_bin", lambda: None)
    monkeypatch.setenv("PATH", f"{old_rg.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    study = tmp_path / "study"
    study.mkdir()
    script = study / "s.sh"
    script.write_text("#!/usr/bin/env bash\necho hi\n")
    index = Index()

    # PATH fallback emits a warning naming the binary and refuses before renting with missing flags + fix.
    with pytest.raises(runs.ReelError) as exc:
        orchestrate.launch(index, "stale-path", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2,
                           script=str(script), probe="none", weights="none", setup="true",
                           hang_minutes=10, confirm_spend=True, no_smoke=True, no_smoke_reason="test fixture")
    msg = str(exc.value)
    assert str(old_rg) in msg and "nothing was rented" in msg
    for flag in ("--active-boot-grace", "--sync-source", "--sync-out", "--hang-minutes", "--progress-path"):
        assert flag in msg, msg
    assert "Fix:" in msg
    assert str(old_rg) in capsys.readouterr().err
    assert world["state"]["posts"] == 0

    # Doctor also marks Hyperbolic not ready and warns on the incompatible guard.
    report = doctor.check()
    assert report["providers"]["hyperbolic"]["ready"] is False
    assert report["guard"]["compatible"] is False
    assert any("--active-boot-grace" in w for w in report["guard"]["warnings"])

    # REEL_RENTGUARD=off is also refused before renting.
    monkeypatch.setenv("REEL_RENTGUARD", "off")
    with pytest.raises(runs.ReelError, match="REEL_RENTGUARD=off.*nothing was rented"):
        orchestrate.launch(index, "guard-off", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2,
                           script=str(script), probe="none", weights="none", setup="true", confirm_spend=True,
                           no_smoke=True, no_smoke_reason="test fixture")
    assert world["state"]["posts"] == 0


@pytest.mark.parametrize("mode", ["exit_nonzero", "phase_ended"])
def test_hyperjob_ends_rental_immediately_and_never_starts_job_when_guard_fails_post_rent(world, monkeypatch, tmp_path, mode):
    """A guard that passes pre-rent --help checks but fails to reach watching after the rental is created must
    cause hyperjob to terminate the rental immediately, exit non-zero, and never start the job over SSH."""
    fake_rg = tmp_path / "post_fail_rg"
    body = (
        'print("rentguard: failed to attach watcher", file=sys.stderr); sys.exit(7)'
        if mode == "exit_nonzero"
        else 'print(json.dumps({"directory": "/tmp/w", "phase": "ended", "outcome": "failed"})); sys.exit(0)'
    )
    fake_rg.write_text(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (post-fail)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    sys.exit(0)
{body}
""")
    fake_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))

    marker = world["machine"] / "JOB_STARTED"
    path = plan_for(world, f"touch {marker}; echo ran")
    assert hyperjob.main([str(path)]) == 1
    rec = json.loads((path.parent / "launch.json").read_text())
    assert rec["state"] == "failed"
    assert rec["teardown"] == "ok"
    assert rec["rentguard"] != "watching"
    assert rec["rentguard_bin"] == str(fake_rg)
    assert rec["rentguard_version"] == "rentguard 0.2.0 (post-fail)"
    assert "ending rental immediately without starting job" in rec["ending"]
    assert world["state"]["posts"] == 1
    assert world["state"]["terminated"] == ["R1"]
    assert not marker.exists()
    assert not (world["machine"] / "reel_job.sh").exists()


def test_required_flag_lists_match_real_built_argvs_for_every_guarded_path(world, monkeypatch, tmp_path):
    """Every `--flag` actually passed by hyperjob/launchjob must appear in the preflight required-flag list,
    and no flag in that list may be absent from the built argv."""
    from reel import launchjob

    recorded = tmp_path / "captured.jsonl"
    fake_rg = tmp_path / "capture_rg"
    fake_rg.write_text(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (capture)")
    sys.exit(0)
if "--help" in a:
    print("usage: " + " ".join({list(launchjob.HYPERBOLIC_START_FLAGS + launchjob.HYPERBOLIC_HANG_FLAGS + launchjob.LAMBDA_ATTACH_FLAGS)!r}))
    sys.exit(0)
with open({str(recorded)!r}, "a") as f:
    f.write(json.dumps(a) + "\\n")
print(json.dumps({{"directory": {str(tmp_path / 'rg_w')!r}, "phase": "watching"}}))
""")
    fake_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))

    # 1. Hyperbolic without hang_minutes and with hang_minutes (real hyperjob.guard() invocation)
    plan_no_hang = json.loads(plan_for(world, "echo ok", name="reel-flags0").read_text())
    plan_no_hang.pop("hang_minutes", None)
    assert hyperjob.guard(plan_no_hang, "R1", 5.0, 3.49, "~/reel_job.log")["rentguard"] == "watching"

    plan_hang = json.loads(plan_for(world, "echo ok", name="reel-flags1").read_text())
    plan_hang["hang_minutes"] = 15.0
    assert hyperjob.guard(plan_hang, "R2", 5.0, 3.49, "~/reel_job.log")["rentguard"] == "watching"

    lines = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert "--rental=R1" in lines[0]
    assert "--rental=R2" in lines[1]
    flags_no_hang = {tok.split("=", 1)[0] for tok in lines[0][1:] if tok.startswith("--")}
    flags_hang = {tok.split("=", 1)[0] for tok in lines[1][1:] if tok.startswith("--")}
    assert flags_no_hang == set(launchjob.hyperbolic_required_flags(None)) == set(launchjob.HYPERBOLIC_START_FLAGS)
    assert flags_hang == set(launchjob.hyperbolic_required_flags(15.0)) == set(
        launchjob.HYPERBOLIC_START_FLAGS + launchjob.HYPERBOLIC_HANG_FLAGS
    )

    # 2. Lambda attach argv (with and without --key)
    lam_with_key = launchjob.build_lambda_attach_argv(str(fake_rg), "lambda", "reel-lam0", 1.0, key_path="/k/sky-key")
    lam_no_key = launchjob.build_lambda_attach_argv(str(fake_rg), "lambda", "reel-lam0", 1.0, key_path=None)
    assert "--name-prefix=reel-lam0" in lam_with_key
    assert {tok.split("=", 1)[0] for tok in lam_with_key[2:] if tok.startswith("--")} == set(launchjob.LAMBDA_ATTACH_FLAGS)
    assert {tok.split("=", 1)[0] for tok in lam_no_key[2:] if tok.startswith("--")} == set(launchjob.lambda_required_flags(include_key=False))
    assert set(launchjob.LAMBDA_ATTACH_FLAGS) - {tok.split("=", 1)[0] for tok in lam_no_key[2:] if tok.startswith("--")} == {"--key"}

    # 3. `rentguard extend` argv
    ext_argv = launchjob.build_rentguard_extend_argv(
        str(fake_rg), "/tmp/w", max_minutes=90.0, budget=15.0, hang_minutes=20.0, reason="need more", wait_seconds=15.0, via="reel"
    )
    assert {tok.split("=", 1)[0] for tok in ext_argv[2:] if tok.startswith("--")} == set(launchjob.RENTGUARD_EXTEND_FLAGS)


def test_hyperbolic_remote_timeout_uses_owner_ceiling_and_unextended_launch_ends_at_own_max_hours(world, monkeypatch, tmp_path):
    """Decision 2: node-side GNU timeout is set to owner ceiling (limits.max_minutes * 60) and recorded in
    remote_timeout_s, while an unextended launch still ends at its own max_hours via hyperjob + rentguard."""
    conf = tmp_path / "rentguard.json"
    conf.write_text(json.dumps({"limits": {"max_budget_usd": 95, "max_minutes": 180, "total_budget_usd": 200}}))
    monkeypatch.setenv("RENTGUARD_CONFIG", str(conf))
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    study = tmp_path / "study"
    study.mkdir()
    script = study / "long.sh"
    script.write_text("#!/usr/bin/env bash\nsleep 30\n")
    index = Index()
    dry = orchestrate.launch(index, "rem-to-plan", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=5,
                             script=str(script), probe="none", weights="none", setup="true")
    assert dry.plan["remote_timeout_s"] == 10800
    assert "timeout 10800 " in dry.plan["run"]

    # An unextended launch still ends at its own max_hours (~1.5 s) via hyperjob, NOT waiting for 10800 s.
    path = plan_for(world, "sleep 30", name="reel-unext0")
    plan = json.loads(path.read_text())
    plan["max_hours"] = 0.0004   # ~1.44 s
    plan["remote_timeout_s"] = 10800
    plan["copy_every_s"] = 0.2
    path.write_text(json.dumps(plan))
    assert hyperjob.main([str(path)]) == 1
    rec = json.loads((path.parent / "launch.json").read_text())
    assert "max_hours" in rec["ending"]
    assert rec["teardown"] == "ok"
    assert world["state"]["terminated"] == ["R1"]


def _make_extendable_rentguard(path: Path, watch_dir: Path, calls_file: Path, *, fail_extend: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (extend-fake)")
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    elif a and a[0] == "extend":
        print("usage: rentguard extend --dir --max-minutes --budget --hang-minutes --reason --wait-seconds --via")
    sys.exit(0)
with open({str(calls_file)!r}, "a") as f:
    f.write(json.dumps(a) + "\\n")
wdir = Path({str(watch_dir)!r})
wdir.mkdir(parents=True, exist_ok=True)
if a and a[0] == "start":
    rid = next((t.split("=", 1)[1] for t in a if t.startswith("--rental=")), None) or a[a.index("--rental") + 1]
    (wdir / "watch.json").write_text(json.dumps({{
        "version": 1,
        "identity": {{"provider": "hyperbolic", "rental": rid, "api_base": None}},
        "policy": {{"max_seconds": float(a[a.index("--max-minutes") + 1]) * 60.0,
                    "budget_usd": float(a[a.index("--budget") + 1]),
                    "hang_seconds": float(a[a.index("--hang-minutes") + 1]) * 60.0 if "--hang-minutes" in a else None}},
    }}))
    (wdir / "status.json").write_text(json.dumps({{
        "schema": "rentguard.status/v1", "phase": "watching", "estimated_usd": 0.01, "control_supported": True,
    }}))
    print(json.dumps({{"directory": str(wdir), "phase": "watching"}}))
    sys.exit(0)
if a and a[0] == "extend":
    if {fail_extend!r}:
        print("rentguard: watcher did not acknowledge extension within 1s; old limits remain in force", file=sys.stderr)
        sys.exit(1)
    rid_req = "ext-fake-" + str(len(open({str(calls_file)!r}).read().splitlines()))
    print(json.dumps({{
        "applied": True, "idempotent": False, "request_id": rid_req, "watch_dir": str(wdir),
        "ceilings": {{"max_minutes": 180, "max_budget_usd": 95, "total_budget_usd": 200}},
    }}))
    sys.exit(0)
sys.exit(1)
""")
    path.chmod(0o755)
    return path


def test_reel_extend_moves_both_enforcers_requires_confirm_spend_and_updates_reel_job(world, monkeypatch, tmp_path):
    """End-to-end boundary test of `reel extend` on a live Hyperbolic launch:
    - raise requires REEL_ALLOW_SPEND=1 AND --confirm-spend;
    - over-ceiling / below-elapsed / wrong-owner / unknown-cluster refused cleanly;
    - confirmed raise updates rentguard + hyperjob + launch.json + `reel job` effective_limits;
    - repeat call is idempotent;
    - lowering hang-minutes works without REEL_ALLOW_SPEND or --confirm-spend."""
    import time
    from reel import cli, jobs

    conf = tmp_path / "rentguard.json"
    conf.write_text(json.dumps({"limits": {"max_budget_usd": 95, "max_minutes": 180, "total_budget_usd": 200}}))
    monkeypatch.setenv("RENTGUARD_CONFIG", str(conf))
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setenv("REEL_OWNER", "grebe")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    watch_dir = tmp_path / "rg_watch"
    calls_file = tmp_path / "rg_calls.jsonl"
    fake_rg = _make_extendable_rentguard(tmp_path / "rgbin2" / "rentguard", watch_dir, calls_file)
    monkeypatch.setenv("REEL_RENTGUARD", str(fake_rg))

    study = tmp_path / "study"
    study.mkdir()
    stop_flag = world["machine"] / "STOP_NOW"
    script = study / "hold.sh"
    script.write_text(f"#!/usr/bin/env bash\nwhile [ ! -f {stop_flag} ]; do sleep 0.2; done\necho done > \"$REEL_RUN_DIR/done.txt\"\n")

    index = Index()
    out = orchestrate.launch(index, "ext-live", gpu="H100", cloud="hyperbolic", max_hours=0.5, budget_usd=5,
                             hang_minutes=15, script=str(script), probe="none", weights="none",
                             setup="true", confirm_spend=True, no_smoke=True, no_smoke_reason="test fixture")
    cluster = out.plan["cluster"]
    run_dir = Path(out.plan["local_run_dir"])
    # Speed up hyperjob polling for fast test execution and wait until it reaches training + watching.
    deadline = time.time() + 20.0
    while time.time() < deadline:
        rec = json.loads((run_dir / "launch.json").read_text()) if (run_dir / "launch.json").exists() else {}
        if rec.get("state") == "training" and rec.get("rentguard") == "watching":
            break
        time.sleep(0.15)
    assert rec.get("state") == "training" and rec.get("rentguard") == "watching", rec

    try:
        # 1. Raise WITHOUT --confirm-spend -> dry-run preview (applied=False), touches nothing.
        preview = orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, hang_minutes=30,
                                     reason="need more time", confirm_spend=False)
        assert preview["applied"] is False and "--confirm-spend" in preview["reason"]
        assert not (run_dir / "limits.json").exists()

        # 2. Raise WITHOUT REEL_ALLOW_SPEND -> dry-run preview (applied=False).
        monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
        no_spend = orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, reason="no spend", confirm_spend=True)
        assert no_spend["applied"] is False and "REEL_ALLOW_SPEND" in no_spend["reason"]

        # 3. Over-ceiling, below-elapsed, hang=0, and wrong-owner all raise ReelError with nothing changed.
        monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
        with pytest.raises(runs.ReelError, match="limits.max_minutes"):
            orchestrate.extend(index, cluster, max_hours=4.0, budget_usd=20, reason="over time", confirm_spend=True)
        with pytest.raises(runs.ReelError, match="limits.max_budget_usd"):
            orchestrate.extend(index, cluster, budget_usd=120, reason="over budget", confirm_spend=True)
        with pytest.raises(runs.ReelError, match="already-elapsed"):
            orchestrate.extend(index, cluster, max_hours=1e-7, reason="below elapsed")
        with pytest.raises(runs.ReelError, match="finite and positive"):
            orchestrate.extend(index, cluster, hang_minutes=0, reason="disable hang")
        monkeypatch.setenv("REEL_OWNER", "other-agent")
        with pytest.raises(runs.ReelError, match="another agent's rental"):
            orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, reason="steal", confirm_spend=True)
        monkeypatch.setenv("REEL_OWNER", "grebe")
        assert not (run_dir / "limits.json").exists()

        # 4. Confirmed raise succeeds, updates rentguard + hyperjob + launch.json + `reel job`.
        applied = orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, hang_minutes=30,
                                     reason="judging 85% done", confirm_spend=True)
        assert applied["applied"] is True and applied["partial"] is False
        assert applied["rentguard_applied"] is True and applied["hyperjob_ack"] is True
        assert applied["extension_count"] == 1 and applied["raising_count"] == 1
        rec_after = json.loads((run_dir / "launch.json").read_text())
        assert rec_after["max_hours"] == 1.5 and rec_after["budget_usd"] == 15.0 and rec_after["hang_minutes"] == 30.0
        assert rec_after["extension_count"] == 1 and rec_after["extensions"][0]["reason"] == "judging 85% done"
        job_info = jobs.status(index, out.job.job_id)
        assert job_info.effective_limits["max_hours"] == 1.5
        assert job_info.effective_limits["budget_usd"] == 15.0
        assert job_info.effective_limits["hang_minutes"] == 30.0
        assert job_info.effective_limits["extension_count"] == 1
        assert job_info.effective_limits["extensions"][0]["reason"] == "judging 85% done"

        # 5. Identical repeat is idempotent (does not increment extension_count).
        repeat = orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, hang_minutes=30,
                                    reason="repeat", confirm_spend=True)
        assert repeat["applied"] is True and repeat["idempotent"] is True and repeat["extension_count"] == 1

        # 6. Lowering hang-minutes needs neither REEL_ALLOW_SPEND nor --confirm-spend.
        monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
        lowered = orchestrate.extend(index, cluster, hang_minutes=10, reason="tighten hang")
        assert lowered["applied"] is True and lowered["raising_count"] == 1 and lowered["extension_count"] == 2
        assert json.loads((run_dir / "launch.json").read_text())["hang_minutes"] == 10.0

        # Verify rentguard received `extend` calls with the +2m hang margin (32m then 12m).
        rg_calls = [json.loads(line) for line in calls_file.read_text().splitlines()]
        ext_calls = [c for c in rg_calls if c and c[0] == "extend"]
        assert len(ext_calls) == 2
        assert ext_calls[0][ext_calls[0].index("--hang-minutes") + 1] == "32.0"
        assert ext_calls[1][ext_calls[1].index("--hang-minutes") + 1] == "12.0"
    finally:
        stop_flag.write_text("stop\n")
        _wait(index, "ext-live")

    # 7. After the launch ends, extend refuses cleanly and never relaunches (posts stayed 1).
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    with pytest.raises(runs.ReelError, match="no longer running"):
        orchestrate.extend(index, cluster, max_hours=2.0, budget_usd=20, reason="after end", confirm_spend=True)
    assert world["state"]["posts"] == 1


def test_reel_extend_tighter_limit_wins_when_watcher_fails_is_legacy_or_hyperjob_unresponsive(world, monkeypatch, tmp_path):
    """Fail-closed / tighter-limit-wins tests for `reel extend`:
    - legacy rentguard binary lacking `extend` is refused before touching limits.json;
    - watcher failing to ack a raise leaves limits.json untouched (old limits active on both);
    - watcher acking while hyperjob fails to ack returns partial=True, effective=tighter old limits, CLI exit 1."""
    import subprocess
    import time
    from reel import cli, jobs

    conf = tmp_path / "rentguard.json"
    conf.write_text(json.dumps({"limits": {"max_budget_usd": 95, "max_minutes": 180, "total_budget_usd": 200}}))
    monkeypatch.setenv("RENTGUARD_CONFIG", str(conf))
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")

    index = Index()
    cluster = "reel-deadlock1"
    run_dir = Path(os.environ["REEL_STATE"]) / "rented" / cluster
    run_dir.mkdir(parents=True)
    watch_dir = tmp_path / "rg_w_part"
    watch_dir.mkdir()
    (watch_dir / "watch.json").write_text(json.dumps({
        "version": 1, "identity": {"provider": "hyperbolic", "rental": "R99", "api_base": None},
        "policy": {"max_seconds": 1800.0, "budget_usd": 5.0, "hang_seconds": None},
    }))
    (watch_dir / "status.json").write_text(json.dumps({
        "schema": "rentguard.status/v1", "phase": "watching", "estimated_usd": 0.05, "control_supported": True,
    }))
    # Spawn a dummy sleeping process that stands in for a wedged/non-acking hyperjob.
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        from reel.jobwrap import proc_start
        index.add_job(job_id="j_part", request_id="req-part", kind="launch", run_id=None, run_dir=str(run_dir),
                      args={}, command=["sleep"], state="running", created_unix=time.time(), caveats=[])
        index.update_job("j_part", pid=sleeper.pid, pstart=proc_start(sleeper.pid))
        (run_dir / "launch-plan.json").write_text(json.dumps({
            "backend": "hyperbolic", "cluster": cluster, "cloud": "hyperbolic", "gpu": "H100:1",
            "usd_per_hour": 3.49, "trainer_usd_per_hour": 3.49, "max_hours": 0.5, "budget_usd": 5.0,
            "remote_timeout_s": 10800,
        }))
        (run_dir / "launch.json").write_text(json.dumps({
            "format": "reel.launch/1", "cluster": cluster, "state": "training",
            "started_unix": time.time(), "estimated_usd": 0.05, "ended_unix": None, "ending": None,
            "max_hours": 0.5, "budget_usd": 5.0, "rental_id": "R99",
            "rentguard": "watching", "rentguard_watch_dir": str(watch_dir), "rentguard_rental_id": "R99",
            "pid": None,
        }))

        # A. Legacy rentguard binary lacking `extend` subcommand -> refused before touching limits.json.
        legacy_rg = _write_old_rentguard(tmp_path / "legacy_rg" / "rentguard")
        monkeypatch.setenv("REEL_RENTGUARD", str(legacy_rg))
        with pytest.raises(runs.ReelError, match="incompatible.*old limits remain in force"):
            orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, reason="legacy test", confirm_spend=True)
        assert not (run_dir / "limits.json").exists()

        # B. Watcher fails to ack raise -> refused and limits.json NOT written.
        fail_rg = _make_extendable_rentguard(tmp_path / "fail_rg" / "rentguard", watch_dir, tmp_path / "c1.jsonl", fail_extend=True)
        monkeypatch.setenv("REEL_RENTGUARD", str(fail_rg))
        with pytest.raises(runs.ReelError, match="old limits remain in force on both enforcers"):
            orchestrate.extend(index, cluster, max_hours=1.5, budget_usd=15, reason="watcher ignores", confirm_spend=True)
        assert not (run_dir / "limits.json").exists()

        # C. Watcher acks raise while hyperjob fails to ack launch.json -> partial=True, effective=tighter old limits, CLI exit 1.
        ok_rg = _make_extendable_rentguard(tmp_path / "ok_rg" / "rentguard", watch_dir, tmp_path / "c2.jsonl", fail_extend=False)
        monkeypatch.setenv("REEL_RENTGUARD", str(ok_rg))
        rc = cli.main(["extend", cluster, "--max-hours", "1.5", "--budget", "15", "--reason", "wedged hyperjob",
                       "--confirm-spend", "--wait-seconds", "0.4"])
        assert rc == 1
        # Effective tighter limit remained 0.5 h / $5.0 in launch.json because hyperjob never acked.
        assert json.loads((run_dir / "launch.json").read_text())["max_hours"] == 0.5
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


def test_hyperbolic_launch_attaches_real_rentguard_when_rental_id_starts_with_hyphen(world, monkeypatch, tmp_path):
    """Hyperbolic rental IDs can begin with `-`. Passing `--rental=<id>` through reel -> rentguard start ->
    rentguard watch must attach cleanly against the real rentguard CLI parser without argparse exit 2."""
    import signal
    import socket
    import time

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    ssh_port = sock.getsockname()[1]

    def _serve_ssh():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            try:
                conn.sendall(b"SSH-2.0-OpenSSH_9.6p1 Ubuntu\r\n")
            finally:
                conn.close()

    threading.Thread(target=_serve_ssh, daemon=True).start()

    rg_home = tmp_path / "rg-home"
    rg_conf = tmp_path / "rg-config.json"
    rg_conf.write_text(json.dumps({"limits": {"max_budget_usd": 95, "max_minutes": 180, "total_budget_usd": 200}}))
    monkeypatch.setenv("RENTGUARD_HOME", str(rg_home))
    monkeypatch.setenv("RENTGUARD_CONFIG", str(rg_conf))

    rg_src = str(Path(__file__).resolve().parents[2] / "rentguard" / "src")
    rg_wrap = tmp_path / "real-rentguard-wrap"
    rg_wrap.write_text(f"""#!{sys.executable}
import os, subprocess, sys
args = list(sys.argv[1:])
if args[:1] == ["start"] and "--help" not in args and "-h" not in args:
    args += ["--api-base", {world["api"]!r}, "--supervisor", "session", "--interval", "0.2", "--no-streams"]
env = dict(os.environ)
env["PYTHONPATH"] = {rg_src!r} + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
sys.exit(subprocess.run([sys.executable, "-m", "rentguard", *args], env=env).returncode)
""")
    rg_wrap.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(rg_wrap))

    hyphen_id = "-fake-hyp-42"
    world["state"]["rental_id_override"] = hyphen_id
    world["state"]["ssh_endpoint"] = {"host": "127.0.0.1", "port": ssh_port, "user": "root"}

    path = plan_for(world, "echo hyphen-ok > ~/reel_run/out.txt", name="reel-hyphen0")
    plan = json.loads(path.read_text())
    plan["until"] = "exit"
    path.write_text(json.dumps(plan))
    watcher_pid = None
    try:
        assert hyperjob.main([str(path)]) == 0
        rec = json.loads((path.parent / "launch.json").read_text())
        assert rec["state"] == "done"
        assert rec["rental_id"] == hyphen_id
        assert rec["rentguard"] == "watching", rec
        assert rec["rentguard_rental_id"] == hyphen_id
        assert rec["teardown"] == "ok"
        assert world["state"]["terminated"] == [hyphen_id]

        watch_dir = Path(rec["rentguard_watch_dir"])
        assert watch_dir.is_dir()
        wdata = json.loads((watch_dir / "watch.json").read_text())
        assert wdata["identity"]["rental"] == hyphen_id
        sdata = json.loads((watch_dir / "status.json").read_text())
        assert sdata["rental_id"] == hyphen_id
        watcher_pid = sdata.get("watcher_pid")
    finally:
        sock.close()
        if isinstance(watcher_pid, int) and watcher_pid > 0:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    os.kill(watcher_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                try:
                    os.kill(watcher_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def test_hyperbolic_leading_hyphen_still_fails_closed_when_rentguard_fails(world, monkeypatch, tmp_path):
    """Attach failure on a leading-hyphen rental ID must still fail closed and tear the rental down."""
    fail_rg = tmp_path / "fail_rg"
    fail_rg.write_text(f"""#!{sys.executable}
import sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (fail-hyphen)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    sys.exit(0)
print("rentguard: simulated attach failure", file=sys.stderr)
sys.exit(2)
""")
    fail_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fail_rg))

    hyphen_id = "-fake-hyp-fail"
    world["state"]["rental_id_override"] = hyphen_id
    marker = world["machine"] / "SHOULD_NOT_RUN"
    path = plan_for(world, f"touch {marker}", name="reel-hyphenfail")
    assert hyperjob.main([str(path)]) == 1
    rec = json.loads((path.parent / "launch.json").read_text())
    assert rec["state"] == "failed"
    assert rec["teardown"] == "ok"
    assert rec["rental_id"] == hyphen_id
    assert rec["rentguard"].startswith("did not start (exit 2)")
    assert world["state"]["terminated"] == [hyphen_id]
    assert not marker.exists()
