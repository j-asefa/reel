"""Training as a job, and renting through a stand-in for SkyPilot. No test here rents anything or loads a model:
`sky` is a script the test writes, and the "remote" machine is a folder on this one."""
import asyncio
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from reel import events, jobs, launchjob, machine, mirror, orchestrate, runs, train
from reel.index import Index
from reel.server import build

FIXTURES = Path(__file__).parent / "fixtures"
SHOW_GPUS = """GPU  QTY  CLOUD   INSTANCE_TYPE      DEVICE_MEM  vCPUs  HOST_MEM  HOURLY_PRICE  HOURLY_SPOT_PRICE  REGION
A10  1.0  Lambda  gpu_1x_a10         24GB        30     200GB     $ 0.750       -                  us-east-1
A10  1.0  AWS     g5.xlarge          24GB        4      16GB      $ 1.006       $ 0.432            us-east-1
A10  1.0  Verda   1A10.spot          24GB        4      16GB      -             $ 0.200            FIN-01
"""
SLURM_GPUS = """Slurm GPUs
Slurm Cluster: gpubox
GPU    REQUESTABLE_QTY_PER_NODE  UTILIZATION
H100   1, 2, 4                   3 of 8 free
L40S   1                         0 of 2 free

Slurm Cluster: spare
GPU    REQUESTABLE_QTY_PER_NODE  UTILIZATION
H100   1                         1 of 1 free
"""



@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
    monkeypatch.setenv("REEL_RENTGUARD", "off")                  # no test may reach a real rentguard, or a real account
    monkeypatch.setenv("REEL_ALLOW_UNPINNED_RENTGUARD", "1")
    return Index()


@pytest.fixture
def rentguard(tmp_path, monkeypatch):
    """A `rentguard` whose `attach` loop finds the machine and writes the watch a real one would, then idles."""
    home, calls = tmp_path / "rg-home", tmp_path / "rg-calls.txt"
    script = tmp_path / "rgbin" / "rentguard"
    script.parent.mkdir()
    script.write_text(f"""#!{sys.executable}
import json, os, sys, time
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (lambda-fake)")
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    elif a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    sys.exit(0)
open({str(calls)!r}, "a").write(" ".join(a) + "\\n")
prefix = next((t.split("=", 1)[1] for t in a if t.startswith("--name-prefix=")), None) or a[a.index("--name-prefix") + 1]
watch = os.path.join({str(home)!r}, "watches", "lambda-abc123")
os.makedirs(watch, exist_ok=True)
gone = os.path.exists({str(tmp_path / 'rental-gone')!r})          # the rental was ended from outside, and rentguard saw it
json.dump({{"schema": "rentguard.status/v1", "name": prefix + "-b89f-head", "provider": "lambda", "rental_id": "abc123",
           "phase": "ended" if gone else "watching", "outcome": "rental_ended" if gone else None,
           "provider_state": "active", "estimated_usd": 0.01, "gpus": []}}, open(os.path.join(watch, "status.json"), "w"))
time.sleep(600)
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("REEL_RENTGUARD", str(script))
    monkeypatch.setenv("RENTGUARD_HOME", str(home))
    return {"calls": lambda: calls.read_text().splitlines() if calls.exists() else [], "home": home}


@pytest.fixture
def sky(tmp_path, monkeypatch):
    """A `sky` that prints a price table, 'launches' by copying a finished run into the folder standing in for the
    rented machine, and records every call."""
    calls, remote = tmp_path / "sky-calls.txt", tmp_path / "remote" / "reel_run"
    script = tmp_path / "bin" / "sky"
    script.parent.mkdir()
    script.write_text(f"""#!{sys.executable}
import shutil, sys
open({str(calls)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["gpus", "list"]:
    print({SLURM_GPUS!r})
elif sys.argv[1] == "show-gpus":
    print({SHOW_GPUS!r})
elif sys.argv[1] == "queue" and __import__("os").path.exists({str(tmp_path / 'cluster-gone')!r}):
    print("Failed to get the job queue for cluster.\\n  sky.exceptions.ClusterDoesNotExist: Cluster does not exist.")
elif sys.argv[1] == "queue" and __import__("os").path.exists({str(tmp_path / 'job-running')!r}):
    print("ID NAME STATUS 1 x RUNNING")
elif sys.argv[1] == "queue":
    print("ID NAME STATUS 1 x " + ("FAILED" if __import__("os").path.exists({str(tmp_path / 'job-fails')!r}) else "SUCCEEDED"))
elif sys.argv[1] == "launch":
    if {str(tmp_path / 'launch-fails')!r} and __import__("os").path.exists({str(tmp_path / 'launch-fails')!r}):
        sys.exit(9)
    if not __import__("os").path.exists({str(tmp_path / 'job-fails')!r}):
        shutil.copytree({str(FIXTURES / 'spool-new')!r}, {str(remote)!r})      # a probe leaves run.json beside the spool
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("REEL_SKY", str(script))
    return {"calls": lambda: calls.read_text().splitlines() if calls.exists() else [], "remote": remote, "tmp": tmp_path}


def until(index, job_id, states, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        j = jobs.status(index, job_id)
        if j.state in states:
            return j
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} is {j.state}, wanted {states}: {j.log_tail}")


# ------------------------------------------------------------------ train
def test_a_training_script_runs_as_a_job_and_its_run_registers_itself(index, tmp_path):
    """The script stands in for a trainer: it writes what circuitreel.watch would, into REEL_RUN_DIR."""
    script = tmp_path / "train.py"
    script.write_text(f"""import os, shutil, sys
shutil.copytree({str(FIXTURES / 'spool-new' / 'spool')!r}, os.path.join(os.environ["REEL_RUN_DIR"], "spool"))
print("args", sys.argv[1:], "cwd", os.getcwd(), "extra", os.environ.get("EXTRA"))
""")
    run = tmp_path / "runs" / "a"
    job = train.start_training(index, str(run), "t1", script=str(script), args=["--steps", 5], env={"EXTRA": "yes"})
    assert job.kind == "train" and job.run_id is None
    done = until(index, job.job_id, ("done",))
    assert done.log_tail == [f"args ['--steps', '5'] cwd {tmp_path} extra yes"]
    got = events.wait(index, after_seq=0, kinds=["run_started", "job_finished"], timeout_s=0).events
    assert sorted(e.kind for e in got) == ["job_finished", "run_started"]
    assert jobs.status(index, job.job_id).run_id == runs.list_runs(index).runs[0].run_id       # it registered itself
    assert train.start_training(index, str(run), "t1", script=str(script), args=["--steps", 5], env={"EXTRA": "yes"}).job_id == job.job_id
    with pytest.raises(runs.ReelError, match="already holds a recorded run"):
        train.start_training(index, str(run), "t2", script=str(script))
    with pytest.raises(runs.ReelError, match="either script .* or template"):
        train.start_training(index, str(tmp_path / "b"), "t3")
    with pytest.raises(runs.ReelError, match="no template 'gan'"):
        train.start_training(index, str(tmp_path / "b"), "t4", template="gan")
    with pytest.raises(runs.ReelError, match="is not a file"):
        train.start_training(index, str(tmp_path / "b"), "t5", script=str(tmp_path / "missing.py"))
    assert train.resolve_script(None, "lora").name == "lora.py"


# ------------------------------------------------------------------ orchestrate
def test_offers_are_parsed_cheapest_first(sky):
    offers = orchestrate.list_offers("A10")
    assert [(o.cloud, o.usd_per_hour) for o in offers.offers] == [("Lambda", 0.75), ("AWS", 1.006)] and offers.total == 2
    assert orchestrate.list_offers("A10", cloud="aws").offers[0].instance_type == "g5.xlarge"
    assert sky["calls"]() == ["show-gpus A10:1", "show-gpus A10:1"]
    with pytest.raises(runs.ReelError, match="gpu looks like"):
        orchestrate.list_offers("A10; rm -rf")


def test_launch_only_plans_unless_the_owner_allowed_spending(index, sky, monkeypatch):
    args = dict(gpu="A10", max_hours=2, budget_usd=5, template="lora", args=["--model", "m", "--data", "it's.jsonl"])
    plan = orchestrate.launch(index, "l1", **args, confirm_spend=True)
    assert plan.started is False and "not allowed to spend" in plan.reason and plan.job is None
    p = plan.plan
    assert p["usd_per_hour"] == 0.75 and p["max_cost_usd"] == 1.5 and p["cloud"] == "Lambda" and p["cluster"].startswith("reel-")
    assert "timeout 7200 python lora.py '--model' 'm' '--data' 'it'\\''s.jsonl'" in p["run"]
    assert f"CIRCUITREEL_RENTAL=sky:{p['cluster']}" in p["run"] and "accelerators: \"A10:1\"" in p["task_yaml"]
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    again = orchestrate.launch(index, "l1", **args)                              # allowed, but not confirmed
    assert again.started is False and "confirm_spend" in again.reason
    with pytest.raises(runs.ReelError, match=r"could cost \$7.5, over the budget of \$5"):
        orchestrate.launch(index, "l2", gpu="A10", max_hours=10, budget_usd=5, template="lora", confirm_spend=True)
    assert index.jobs() == [] and all(c.startswith("show-gpus") for c in sky["calls"]())     # nothing was launched
    assert p["autodown"] is True and "warning" not in p
    monkeypatch.setattr(orchestrate, "NO_AUTODOWN", ("lambda",))                 # a cloud SkyPilot cannot autodown
    bare = orchestrate.launch(index, "l3", **args).plan
    assert bare["autodown"] is False and "keeps running until terminate" in bare["warning"]


def test_a_confirmed_launch_copies_the_run_back_and_tears_the_machine_down(index, sky, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    out = orchestrate.launch(index, "l1", gpu="A10", cloud="aws", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    assert out.started and out.job.kind == "launch"
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan["remote"] = str(sky["remote"])                          # the rented machine is a folder here
    plan["copy_every_s"] = 0.3
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["state"] == "done" and record["teardown"] == "ok" and record["ending"] == "the job on the machine succeeded"
    # the plan probes on the training machine once training has ended, before the machine is given back
    assert 'if [ $rc -eq 0 ]; then python -m circuitreel probe "$REEL_RUN_DIR" --device cuda' in plan["run"] and plan["probe"] == "after"
    assert plan["run"].rstrip().endswith("exit $rc") and plan["until"] == "exit" and plan["weights"] == "auto"
    calls = sky["calls"]()
    assert any(c.startswith(f"launch -y -c {plan['cluster']} --detach-run --down") for c in calls)
    assert calls[-1] == f"down -y {plan['cluster']}"
    assert orchestrate.launch(index, "l1", gpu="A10", cloud="aws", max_hours=1, budget_usd=5, template="lora", confirm_spend=True).job.job_id == out.job.job_id
    assert sum(c.startswith("launch") for c in sky["calls"]()) == 1              # asked twice, rented once

    events.sync(index)                                           # the copied run registered itself
    run = runs.list_runs(index).runs[0]
    status = runs.run_status(index, run.run_id)
    assert status.training.step == 60 and status.machine["source"] == "reel.launch" and status.machine["teardown"] == "ok"
    assert not list(Path(out.job.run_dir).rglob("*.safetensors"))


def test_slurm_offers_are_your_own_gpus_with_no_price(sky):
    offers = orchestrate.list_offers("H100:2", cloud="slurm")
    assert [(o.cloud, o.instance_type, o.usd_per_hour, o.available) for o in offers.offers] == [("Slurm", "gpubox", 0.0, "3 of 8 free")]
    assert "nothing is rented" in offers.note and sky["calls"]() == ["gpus list --infra slurm"]
    assert [o.instance_type for o in orchestrate.list_offers("h100", cloud="slurm").offers] == ["gpubox", "spare"]
    with pytest.raises(runs.ReelError, match=r"no A100 on your Slurm clusters \(H100 on gpubox, H100 on spare, L40S on gpubox\)"):
        orchestrate.list_offers("A100", cloud="slurm")
    orchestrate.list_offers("L40S", cloud="slurm/gpubox/night")
    assert sky["calls"]()[-1] == "gpus list --infra slurm/gpubox/night"


def test_a_slurm_launch_rents_nothing_needs_no_spend_switch_and_asks_slurm_for_the_time_limit(index, sky, monkeypatch):
    """The owner's spend switch is off for the whole test: a Slurm cluster of your own costs nothing to use. The
    call must still be confirmed, and the plan carries the limit Slurm itself enforces."""
    monkeypatch.setattr(mirror, "SSH", "ssh")
    args = dict(gpu="H100", max_hours=1.5, budget_usd=1, cloud="slurm/gpubox/night", template="lora")
    plan = orchestrate.launch(index, "s1", **args)
    p = plan.plan
    assert plan.started is False and "submit this to your Slurm cluster" in plan.reason and index.jobs() == []
    assert p["cloud"] == "slurm" and p["usd_per_hour"] == 0.0 and p["max_cost_usd"] == 0.0 and p["autodown"] is False
    assert "  infra: slurm/gpubox/night" in p["task_yaml"] and "cloud:" not in p["task_yaml"]
    assert 'config:\n  slurm:\n    sbatch_options:\n      time: "1:40:00"' in p["task_yaml"]         # 90 minutes and ten
    assert p["remote"] == f"{p['cluster']}:.sky_clusters/{p['cluster']}-*/reel_run"
    assert "CIRCUITREEL_RENTAL=slurm:${SLURM_JOB_ID:-" + p["cluster"] + "}" in p["run"] and "sees a GPU" in p["run"]
    assert "nothing is rented" in p["note"] and "warning" not in p
    cpu = orchestrate.launch(index, "s2", **{**args, "gpu": "none"}).plan       # a CPU partition: no GPU asked for or checked
    assert cpu["gpu"] is None and "accelerators" not in cpu["task_yaml"] and "sees a GPU" not in cpu["run"]
    with pytest.raises(runs.ReelError, match="sees no A100"):
        orchestrate.launch(index, "s3", **{**args, "gpu": "A100"})

    out = orchestrate.launch(index, "s1", **args, confirm_spend=True)
    assert out.started and out.job.kind == "launch"
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)       # the cluster's shared home is a folder here
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["estimated_usd"] == 0.0 and record["teardown"] == "ok" and "nothing is rented on Slurm" in record["rentguard"]
    calls = sky["calls"]()
    assert f"launch -y -c {plan['cluster']} --detach-run {plan_path.parent / 'task.yaml'}" in calls        # no autodown flags
    assert calls[-1] == f"down -y {plan['cluster']}"
    assert "could not be copied from the cluster" in (Path(out.job.run_dir) / "remote-job.log").read_text()   # no cluster here


SECRET = "wandb-key-0123456789abcdef"


def nowhere_on_disk(root: Path, value: str = SECRET) -> bool:
    return not any(value in p.read_text(errors="ignore") for p in root.rglob("*") if p.is_file())


def test_pass_env_takes_names_of_tracker_variables_and_gives_skypilot_the_names_only(index, sky, rentguard, monkeypatch):
    """The value of a passed variable is in no plan, task file, record or log here: SkyPilot reads it from the
    launch job's environment when it launches."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setenv("WANDB_API_KEY", SECRET)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    args = dict(gpu="A10", max_hours=1, budget_usd=5, template="lora", args=["--report-to", "wandb"])
    with pytest.raises(runs.ReelError, match="AWS_SECRET_ACCESS_KEY may not be passed"):
        orchestrate.launch(index, "e0", **args, pass_env=["AWS_SECRET_ACCESS_KEY"])
    with pytest.raises(runs.ReelError, match="WANDB_PROJECT is not set in this server"):
        orchestrate.launch(index, "e0", **args, pass_env=["WANDB_PROJECT"])
    with pytest.raises(runs.ReelError, match="names of environment variables"):
        orchestrate.launch(index, "e0", **args, pass_env=["WANDB_API_KEY=" + SECRET])
    monkeypatch.setenv("REEL_PASS_ENV", "MY_DATA_TOKEN, AWS_SECRET_ACCESS_KEY")           # the owner may allow more
    assert orchestrate.passable(["AWS_SECRET_ACCESS_KEY", "WANDB_API_KEY", "WANDB_API_KEY"]) == ["AWS_SECRET_ACCESS_KEY", "WANDB_API_KEY"]
    monkeypatch.delenv("REEL_PASS_ENV")
    plan = orchestrate.launch(index, "e1-plan", **args, pass_env=["WANDB_API_KEY"]).plan
    assert plan["pass_env"] == ["WANDB_API_KEY"] and SECRET not in json.dumps(plan)
    out = orchestrate.launch(index, "e1", **args, pass_env=["WANDB_API_KEY"], confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=90)
    launched = next(c for c in sky["calls"]() if c.startswith("launch"))
    assert launched == f"launch -y -c {plan['cluster']} --detach-run --down --idle-minutes-to-autostop 10 --secret WANDB_API_KEY {plan_path.parent / 'task.yaml'}"
    assert nowhere_on_disk(Path(os.environ["REEL_STATE"])) and SECRET not in (sky["tmp"] / "sky-calls.txt").read_text()


def test_pass_env_on_modal_is_a_secret_read_when_the_app_starts(index, modal, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.lab.example/" + SECRET)
    plan = orchestrate.launch(index, "m-env", gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2, usd_per_hour=1.1,
                              template="lora", pass_env=["MLFLOW_TRACKING_URI"]).plan
    src = plan["modal_app_py"]
    compile(src, "modal_app.py", "exec")
    assert "SECRETS = [modal.Secret.from_local_environ(['MLFLOW_TRACKING_URI'])] if ['MLFLOW_TRACKING_URI'] else []" in src
    assert 'volumes={"/vol": vol}, secrets=SECRETS)' in src and SECRET not in json.dumps(plan)
    bare = orchestrate.launch(index, "m-none", gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2, usd_per_hour=1.1,
                              template="lora").plan
    assert "SECRETS = [modal.Secret.from_local_environ([])] if [] else []" in bare["modal_app_py"]


def test_a_launch_that_fails_still_tears_down(index, sky, rentguard, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    (sky["tmp"] / "launch-fails").write_text("")
    out = orchestrate.launch(index, "l1", gpu="A10", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    failed = until(index, out.job.job_id, ("failed",), seconds=60)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert record["state"] == "failed" and "sky launch exited 9" in record["ending"] and record["teardown"] == "ok"
    assert sky["calls"]()[-1].startswith("down -y reel-") and failed.exit_code == 1
    t = orchestrate.terminate(index, record["cluster"], "term1")
    until(index, t.job_id, ("done",))
    assert sky["calls"]()[-1] == f"down -y {record['cluster']}"
    with pytest.raises(runs.ReelError, match="cluster is the name"):
        orchestrate.terminate(index, "x; rm", "term2")


def test_a_job_that_dies_on_the_machine_ends_the_rental_at_once(index, sky, rentguard, monkeypatch):
    """The script on the rented machine exits before it records anything (setup failed, or torch cannot see the GPU).
    The launch job notices from `sky queue` and tears down; it does not wait out max_hours."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "job-fails").write_text("")
    out = orchestrate.launch(index, "l1", gpu="A10", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    ended = until(index, out.job.job_id, ("failed", "done"), seconds=60)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert ended.state == "failed" and record["state"] == "stopped" and record["teardown"] == "ok"
    assert record["ending"] == "the job on the machine failed"
    assert sky["calls"]()[-1] == f"down -y {plan['cluster']}" and any(c.startswith("queue") for c in sky["calls"]())
    assert "sees a GPU" in plan["run"] and "torch==2.14.1+cu126" in plan["setup"] and plan["environment"]["torch"] == "2.14.1+cu126"


def test_a_machine_torn_down_from_outside_ends_the_launch_at_once(index, sky, rentguard, monkeypatch):
    """`terminate` on a real Slurm launch cancelled the job in ten seconds, and the launch job went on saying
    "training" for eleven minutes, until max_hours. SkyPilot says the cluster does not exist, with exit code 0."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "job-fails").write_text("")                    # nothing is ever copied back
    (sky["tmp"] / "cluster-gone").write_text("")
    out = orchestrate.launch(index, "g1", gpu="A10", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=60)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert record["state"] == "stopped" and record["ending"] == launchjob.GONE and record["teardown"] == "ok"


def test_a_launch_is_watched_by_rentguard_and_its_watch_becomes_the_machine_half(index, sky, rentguard, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    out = orchestrate.launch(index, "l1", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.5)
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert record["state"] == "done" and record["rentguard"] == "watching" and record["rentguard_rental_id"] == "abc123"
    call = rentguard["calls"]()[0]
    assert call.startswith(f"attach --provider lambda --name-prefix={plan['cluster']} --every 20")
    assert "--until-gone" in call and "--give-up-after" in call      # the loop ends itself if this job cannot stop it
    events.sync(index)
    events.sync(index)
    status = runs.run_status(index, runs.list_runs(index).runs[0].run_id)
    assert status.rental.watch_dir == record["rentguard_watch_dir"] and status.rental.rental_id == "abc123"
    assert status.machine["source"] == "rentguard" and status.machine["launch"]["teardown"] == "ok"
    time.sleep(0.5)
    import subprocess
    assert "rgbin/rentguard" not in subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout   # the loop was stopped


def test_a_rental_rentguard_saw_end_is_not_recorded_as_ended_by_rentguard(index, sky, rentguard, monkeypatch):
    """On Lambda `terminate` ended a real run and the launch record said "rentguard ended the rental"."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "job-fails").write_text("")
    (sky["tmp"] / "rental-gone").write_text("")
    out = orchestrate.launch(index, "rg1", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5, template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=60)
    ending = json.loads((Path(out.job.run_dir) / "launch.json").read_text())["ending"]
    assert ending == launchjob.GONE + "; rentguard saw the rental end"


def test_lambda_launch_refuses_incompatible_or_missing_rentguard_before_renting(index, sky, monkeypatch, tmp_path):
    """Lambda is a guarded cloud with no autodown: reel must refuse before calling `sky launch` when rentguard
    is disabled or lacks required `attach` flags."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    with pytest.raises(runs.ReelError, match="REEL_RENTGUARD=off.*nothing was rented"):
        orchestrate.launch(index, "lam-off", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                           template="lora", confirm_spend=True)

    old_rg = tmp_path / "old-rg"
    old_rg.write_text(f"""#!{sys.executable}
import sys
if sys.argv[1:] == ["--version"]:
    print("rentguard 0.0.1 (old)")
    sys.exit(0)
if "--help" in sys.argv[1:]:
    print("usage: rentguard attach --provider --name-prefix --every")
    sys.exit(0)
sys.exit(2)
""")
    old_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(old_rg))
    with pytest.raises(runs.ReelError) as exc:
        orchestrate.launch(index, "lam-old", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                           template="lora", confirm_spend=True)
    msg = str(exc.value)
    assert str(old_rg) in msg and "--until-gone" in msg and "--give-up-after" in msg and "nothing was rented" in msg
    assert not any(c.startswith("launch") for c in sky["calls"]())


def test_lambda_launchjob_tears_down_immediately_when_guard_fails_after_rent(index, sky, monkeypatch, tmp_path):
    """If `rentguard attach` passes pre-rent --help checks then exits after `sky launch` without reaching watching,
    launchjob must tear down the cluster immediately and exit non-zero."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    home = tmp_path / "rg-home-empty"
    home.mkdir()
    monkeypatch.setenv("RENTGUARD_HOME", str(home))
    sky_calls_file = sky["tmp"] / "sky-calls.txt"
    fail_rg = tmp_path / "rg-die-after-launch"
    fail_rg.write_text(f"""#!{sys.executable}
import os, sys, time
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (die-later)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
# Stay alive through the pre-launch check, then fail once `sky launch` has been invoked.
deadline = time.time() + 10.0
while time.time() < deadline:
    if os.path.exists({str(sky_calls_file)!r}) and "launch " in open({str(sky_calls_file)!r}).read():
        break
    time.sleep(0.02)
print("rentguard attach: failed to authenticate", file=sys.stderr)
sys.exit(1)
""")
    fail_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(fail_rg))

    out = orchestrate.launch(index, "lam-fail-post", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                             template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    ended = until(index, out.job.job_id, ("done", "failed"), seconds=60)
    rec = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert ended.state == "failed" and ended.exit_code == 1
    assert rec["state"] == "failed" and rec["teardown"] == "ok"
    assert rec["rentguard_bin"] == str(fail_rg) and rec["rentguard_version"] == "rentguard 0.2.0 (die-later)"
    assert "rentguard failed to watch" in rec["ending"]
    assert sky["calls"]()[-1] == f"down -y {plan['cluster']}"


def test_lambda_launchjob_tears_down_and_copies_outputs_when_guard_runs_but_never_attaches(index, sky, monkeypatch, tmp_path):
    """A guard that stays alive but never creates a watch must fail closed once the attach deadline passes,
    copy partial outputs back with a bounded timeout, tear down the cluster, and stop the attach process."""
    import subprocess
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "job-running").write_text("")
    home = tmp_path / "rg-home-never"
    home.mkdir()
    monkeypatch.setenv("RENTGUARD_HOME", str(home))
    never_rg = tmp_path / "rg-never-attach"
    never_rg.write_text(f"""#!{sys.executable}
import sys, time
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (never-attach)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
time.sleep(600)
""")
    never_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(never_rg))

    out = orchestrate.launch(index, "lam-never-attach", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                             template="lora", confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(remote=str(sky["remote"]), copy_every_s=0.2, rentguard_attach_timeout_s=0.6)
    plan_path.write_text(json.dumps(plan))
    # Stage a partial output file on the "remote" machine once sky launch creates it.
    sky["remote"].mkdir(parents=True, exist_ok=True)
    (sky["remote"] / "partial.txt").write_text("partial-data\n")
    (sky["tmp"] / "job-fails").write_text("")      # avoid shutil.copytree collision on existing sky["remote"]

    ended = until(index, out.job.job_id, ("done", "failed"), seconds=60)
    rec = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert ended.state == "failed" and ended.exit_code == 1
    assert rec["state"] == "failed" and rec["teardown"] == "ok"
    assert "failed to attach within" in rec["ending"]
    assert rec["final_copy"] == "ok"
    assert (Path(out.job.run_dir) / "partial.txt").read_text() == "partial-data\n"
    assert sky["calls"]()[-1] == f"down -y {plan['cluster']}"
    time.sleep(0.3)
    assert "rg-never-attach" not in subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout


def test_lambda_launchjob_midrun_guard_death_copies_outputs_and_tolerates_copy_failure(index, sky, monkeypatch, tmp_path):
    """When `rentguard attach` dies mid-run inside `over()`, launchjob attempts a bounded final copy (tolerating
    and recording copy failures) before tearing down and exiting non-zero."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "job-running").write_text("")
    (sky["tmp"] / "job-fails").write_text("")      # keep remote dir controlled by the test
    home = tmp_path / "rg-home-midrun"
    home.mkdir()
    monkeypatch.setenv("RENTGUARD_HOME", str(home))
    sky_calls_file = sky["tmp"] / "sky-calls.txt"
    mid_rg = tmp_path / "rg-die-midrun"
    mid_rg.write_text(f"""#!{sys.executable}
import os, sys, time
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.2.0 (die-midrun)")
    sys.exit(0)
if "--help" in a:
    print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
# Wait until `sky queue <this-cluster>` is called (proving launchjob is mid-run inside `over()`), then die.
prefix = next((t.split("=", 1)[1] for t in a if t.startswith("--name-prefix=")), None) or a[a.index("--name-prefix") + 1]
deadline = time.time() + 15.0
while time.time() < deadline:
    if os.path.exists({str(sky_calls_file)!r}) and ("queue " + prefix) in open({str(sky_calls_file)!r}).read():
        break
    time.sleep(0.05)
sys.exit(1)
""")
    mid_rg.chmod(0o755)
    monkeypatch.setenv("REEL_RENTGUARD", str(mid_rg))

    # Case A: remote exists -> partial output is copied back before teardown.
    sky["remote"].mkdir(parents=True, exist_ok=True)
    (sky["remote"] / "midrun.txt").write_text("saved-before-teardown\n")
    out1 = orchestrate.launch(index, "lam-mid-ok", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                              template="lora", confirm_spend=True)
    p1 = Path(out1.job.run_dir) / "launch-plan.json"
    plan1 = json.loads(p1.read_text())
    plan1.update(remote=str(sky["remote"]), copy_every_s=0.2, guard_fail_copy_timeout_s=15)
    p1.write_text(json.dumps(plan1))
    ended1 = until(index, out1.job.job_id, ("done", "failed"), seconds=60)
    rec1 = json.loads((Path(out1.job.run_dir) / "launch.json").read_text())
    assert ended1.state == "failed" and ended1.exit_code == 1
    assert rec1["state"] == "failed" and rec1["teardown"] == "ok" and rec1["final_copy"] == "ok"
    assert (Path(out1.job.run_dir) / "midrun.txt").read_text() == "saved-before-teardown\n"

    # Case B: remote missing -> copy failure is tolerated and recorded, teardown still succeeds.
    out2 = orchestrate.launch(index, "lam-mid-err", gpu="A10", cloud="lambda", max_hours=1, budget_usd=5,
                              template="lora", confirm_spend=True)
    p2 = Path(out2.job.run_dir) / "launch-plan.json"
    plan2 = json.loads(p2.read_text())
    plan2.update(remote=str(tmp_path / "does-not-exist-remote"), copy_every_s=0.2, guard_fail_copy_timeout_s=15)
    p2.write_text(json.dumps(plan2))
    ended2 = until(index, out2.job.job_id, ("done", "failed"), seconds=60)
    rec2 = json.loads((Path(out2.job.run_dir) / "launch.json").read_text())
    assert ended2.state == "failed" and ended2.exit_code == 1
    assert rec2["state"] == "failed" and rec2["teardown"] == "ok"
    assert str(rec2.get("final_copy") or "").startswith("failed")
    assert sky["calls"]()[-1] == f"down -y {plan2['cluster']}"


# ------------------------------------------------------------------ the pinned environment
def test_every_package_of_the_environment_is_pinned_and_the_setup_is_valid_shell(tmp_path):
    import subprocess
    from reel import environment
    lines = [x for x in environment.lock_text().splitlines() if x and not x.lstrip().startswith("#") and not x.startswith("--")]
    assert lines and all("==" in x for x in lines) and len(environment.pins()) == len(lines)
    assert environment.summary()["torch"].endswith("+cu126")
    setup = environment.setup_script()
    (tmp_path / "setup.sh").write_text(setup)
    assert subprocess.run(["bash", "-n", str(tmp_path / "setup.sh")]).returncode == 0
    # uv's own Python, not the machine's: the machine's may have no headers, and torch compiles a C helper (found
    # by the first real run on a Hyperbolic H100, which aborted at its first step)
    assert "--managed-python" in setup and "apt-get install -y -qq gcc" in setup and "torch==2.14.1+cu126" in setup


def test_the_pinned_setup_survives_the_skypilot_task_file():
    yaml = pytest.importorskip("yaml")
    from reel import environment
    plan = {"cluster": "reel-x", "gpu": "A10:1", "cloud": "lambda", "workdir": "/w", "circuitreel_src": "/c",
            "setup": environment.setup_script(), "run": "echo hi"}
    task = yaml.safe_load(orchestrate._task_yaml(plan))
    assert task["setup"].rstrip("\n") == environment.setup_script() and task["run"].strip() == "echo hi"


# ------------------------------------------------------------------ Modal (a stand-in for the modal command)
@pytest.fixture
def modal(tmp_path, monkeypatch):
    """A `modal` whose `run` puts a finished run on the 'volume' and exits, and whose `volume get` copies it down."""
    calls, volume = tmp_path / "modal-calls.txt", tmp_path / "volume"
    script = tmp_path / "mbin" / "modal"
    script.parent.mkdir()
    script.write_text(f"""#!{sys.executable}
import json, os, shutil, sys
open({str(calls)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")
a = sys.argv[1:]
alive = {str(tmp_path / 'app-alive')!r}
if a[:2] == ["app", "list"]:
    name = open(alive).read() if os.path.exists(alive) else None
    print(json.dumps([{{"app_id": "ap-1", "description": name, "state": "ephemeral", "tasks": "1"}}] if name else []))
elif a[:2] == ["container", "list"]:
    print(json.dumps([{{"app_id": "ap-1"}}] if os.path.exists(alive) else []))
elif a[:2] == ["app", "stop"]:
    if a[-1] != "ap-1" or "-y" not in a:
        print("Error: No App with name found"); sys.exit(1)
    if not os.path.exists({str(tmp_path / 'stop-does-nothing')!r}):
        os.remove(alive)
elif a[0] == "run":
    if os.path.exists({str(tmp_path / 'function-hangs')!r}):
        import time
        open(alive, "w").write(os.path.basename(os.path.dirname(a[1].split("::")[0])))
        time.sleep(600)
    if os.path.exists({str(tmp_path / 'function-fails')!r}):
        print("reel: torch cannot see the GPU in this container; not training"); sys.exit(1)
    spool = os.path.join({str(volume)!r}, "run", "spool")
    shutil.copytree({str(FIXTURES / 'spool-new' / 'spool')!r}, spool)
    shutil.copytree(spool, os.path.join({str(volume)!r}, "records", "spool"))      # the run without its snapshots
    rows = [dict(json.loads(line), bytes=64) for line in open(os.path.join(spool, "index.jsonl"))]
    for where in (spool, os.path.join({str(volume)!r}, "records", "spool")):     # small snapshots: these are copied many times
        open(os.path.join(where, "index.jsonl"), "w").write("".join(json.dumps(r) + "\\n" for r in rows))
    for row in rows:
        open(os.path.join(spool, row["file"]), "wb").write(b"w" * 64)
    import re
    asked = re.search(r"PROBE_AFTER, FOLLOW_GPU = (True|False), (.+)", open(a[1].split("::")[0]).read())
    after, following = asked.group(1) == "True", asked.group(2).strip() != "None"
    if os.path.exists({str(tmp_path / 'probe-run')!r}) or after:     # circuitreel's probe leaves its record beside the spool
        for where in ("run", "records"):
            shutil.copy({str(FIXTURES / 'spool-new' / 'run.json')!r}, os.path.join({str(volume)!r}, where, "run.json"))
    if following:                                                # what a follower's probe writes
        os.makedirs(os.path.join({str(volume)!r}, "follow"))
        shutil.copy({str(FIXTURES / 'spool-new' / 'run.json')!r}, os.path.join({str(volume)!r}, "follow", "run.json"))
        open(os.path.join({str(volume)!r}, "follow", "run.live.json"), "w").write("{{}}")
    if os.path.exists({str(tmp_path / 'probe-fails')!r}):
        sys.exit(2)
elif a[:2] == ["volume", "get"]:
    src = os.path.join({str(volume)!r}, a[4])
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(a[5], os.path.basename(src)), dirs_exist_ok=True)
    elif os.path.isfile(src):
        shutil.copy(src, a[5])
    else:
        sys.exit(1)
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("REEL_MODAL", str(script))
    return {"calls": lambda: calls.read_text().splitlines() if calls.exists() else [], "tmp": tmp_path}


def test_modal_needs_a_price_and_only_plans_without_the_two_switches(index, modal, monkeypatch):
    with pytest.raises(runs.ReelError, match="for B200 on Modal pass usd_per_hour"):
        orchestrate.launch(index, "m0", gpu="B200", cloud="modal", max_hours=1, budget_usd=50, template="lora")
    listed = orchestrate.launch(index, "m0", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora").plan
    assert listed["usd_per_hour"] == 1.1 and "list price on 27 November 2026" in listed["price_from"]     # a known GPU needs no price
    with pytest.raises(runs.ReelError, match=r"could cost \$11.0, over the budget"):
        orchestrate.launch(index, "m0", gpu="A10", cloud="modal", max_hours=10, budget_usd=5, template="lora", usd_per_hour=1.1)
    with pytest.raises(runs.ReelError, match="setup is a shell script"):
        orchestrate.launch(index, "m0", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora", usd_per_hour=1.1, setup="x")
    plan = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                              usd_per_hour=1.1, args=["--steps", 5], confirm_spend=True)
    assert plan.started is False and "not allowed to spend" in plan.reason
    src = plan.plan["modal_app_py"]
    compile(src, "modal_app.py", "exec")
    assert "gpu=GPU, timeout=TIMEOUT" in src and "'A10', 3600" in src and "['--steps', '5']" in src
    assert "-r /root/reel_environment.lock" in src and plan.plan["environment"]["transformers"] == "5.17.0"
    assert index.jobs() == [] and modal["calls"]() == []


def test_a_modal_launch_copies_the_run_back_and_stops_the_app(index, modal, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    out = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                             usd_per_hour=1.1, confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan["copy_every_s"] = 0.3
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["cloud"] == "modal" and record["state"] == "done" and record["teardown"].startswith("ok")
    calls = modal["calls"]()
    assert sum(c.startswith("run ") and c.endswith("modal_app.py::main") for c in calls) == 1
    # the records came from the folder kept without snapshots, and each snapshot was fetched once, by name
    assert sum(c.startswith(f"volume get --force {plan['cluster']} records ") for c in calls) >= 1
    assert sum("run/spool/step-000000000.safetensors" in c for c in calls) == 1
    here = Path(out.job.run_dir)
    assert len(list((here / "spool").glob("*.safetensors"))) == 11 and record["snapshots_here"] == 11
    assert record["probed"] is True and (here / "run.json").is_file()         # probed where it trained, before teardown
    assert f"volume delete {plan['cluster']} --yes" in calls and record["teardown"] == "ok: Modal listed no live app of this name"
    events.sync(index)
    status = runs.run_status(index, runs.list_runs(index).runs[0].run_id)
    assert status.training.step == 60 and status.machine["source"] == "reel.launch" and status.machine["cloud"] == "modal"
    t = orchestrate.terminate(index, plan["cluster"], "t1")
    until(index, t.job_id, ("done",))
    assert "app stop" not in " ".join(modal["calls"]()) and modal["calls"]()[-1] == "volume list --json"      # nothing was alive


def test_a_modal_run_over_its_time_is_stopped_by_id_and_the_record_says_so_only_once_modal_agrees(index, modal, monkeypatch):
    """Found by real runs: `modal app stop NAME` fails for an app from `modal run`, and the record said "ok" while
    the container trained on. The app is stopped by the id Modal lists, and "ok" waits for Modal to list it gone."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    (modal["tmp"] / "function-hangs").write_text("")
    out = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                             usd_per_hour=1.1, confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(copy_every_s=0.3, max_hours=3 / 3600, stop_every_s=0.2)
    plan_path.write_text(json.dumps(plan))
    ended = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert ended.state == "failed" and "max_hours" in record["ending"] and record["teardown"] == "ok", record
    calls = modal["calls"]()
    assert "app stop -y ap-1" in calls and calls.index("app stop -y ap-1") < calls.index(f"volume delete {plan['cluster']} --yes")


def test_a_modal_app_that_will_not_stop_is_reported_and_its_volume_kept(index, modal, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    for name in ("function-hangs", "stop-does-nothing"):
        (modal["tmp"] / name).write_text("")
    out = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                             usd_per_hour=1.1, confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan.update(copy_every_s=0.3, max_hours=3 / 3600, stop_every_s=0.2, stop_wait_s=2)
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert record["teardown"].startswith("NOT confirmed stopped after 2 s (Modal says active)"), record
    assert "its volume was kept" in record["teardown"] and not any(c.startswith("volume delete") for c in modal["calls"]())
    t = orchestrate.terminate(index, plan["cluster"], "t1")       # the tool finds the same app by id
    (modal["tmp"] / "stop-does-nothing").unlink()
    done = until(index, t.job_id, ("done", "failed"), seconds=60)
    assert modal["calls"]().count("app stop -y ap-1") >= 1 and done.kind == "terminate"


def test_terminate_after_a_killed_modal_launch_leaves_nothing_behind_and_closes_the_record(index, modal, monkeypatch, tmp_path):
    """Found by killing a launch job for real: rentguard ended the run, but its volume stayed on Modal and the
    record said "training" for good. terminate now copies the records back, deletes the volume and says how it ended."""
    from reel import modaljob
    name = "reel-killed01"
    local = Path(os.environ["REEL_STATE"]) / "rented" / name
    local.mkdir(parents=True)
    (local / "launch-plan.json").write_text(json.dumps({"cluster": name, "weights": "none"}))
    (local / "launch.json").write_text(json.dumps({"cluster": name, "state": "training", "ended_unix": None, "ending": None, "teardown": None}))
    volume = modal["tmp"] / "volume"
    import shutil
    shutil.copytree(FIXTURES / "spool-new" / "spool", volume / "records" / "spool")
    listing = modal["tmp"] / "mbin" / "modal"
    listing.write_text(listing.read_text().replace('elif a[:2] == ["volume", "get"]:',
                       'elif a[:2] == ["volume", "list"]:\n    print(json.dumps([{"name": ' + repr(name) + '}]))\nelif a[:2] == ["volume", "get"]:'))
    assert modaljob.terminate(str(listing), name) == 0
    record = json.loads((local / "launch.json").read_text())
    assert record["state"] == "stopped" and "ended by terminate" in record["ending"] and "volume deleted" in record["teardown"]
    assert (local / "spool" / "loss.jsonl").is_file() and f"volume delete {name} --yes" in modal["calls"]()
    status = runs.run_status(index, runs.register_run(index, str(local)).run_id)
    assert status.machine["state"] == "stopped" and status.machine["advice"] == []          # no longer "lost"
    assert modaljob.terminate(str(listing), name) == 0                                       # safe to repeat


def test_a_modal_launch_starts_rentguard_as_its_guard_with_the_plans_limits(index, modal, monkeypatch, tmp_path):
    """Modal had no guard of ours: only its own timeout ended a run whose launch job had died. The launch now
    starts rentguard's watch of the app, in a process of its own, and records where the watch is."""
    calls, watch = tmp_path / "rg-calls.txt", tmp_path / "rg-home" / "watches" / "modal-x"
    script = tmp_path / "rgbin" / "rentguard"
    script.parent.mkdir()
    script.write_text(f"""#!{sys.executable}
import json, os, sys
open({str(calls)!r}, "a").write(" ".join(sys.argv[1:]) + " | modal=" + os.environ.get("RENTGUARD_MODAL", "") + "\\n")
os.makedirs({str(watch)!r}, exist_ok=True)
rid = next((t.split("=", 1)[1] for t in sys.argv[1:] if t.startswith("--rental=")), None) or sys.argv[sys.argv.index("--rental") + 1]
json.dump({{"schema": "rentguard.status/v1", "provider": "modal", "rental_id": rid,
           "phase": "watching", "provider_state": "active", "estimated_usd": 0.0, "gpus": []}}, open(os.path.join({str(watch)!r}, "status.json"), "w"))
print(json.dumps({{"directory": {str(watch)!r}, "phase": "watching"}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("REEL_RENTGUARD", str(script))
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    out = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2, template="lora",
                             usd_per_hour=1.1, confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan["copy_every_s"] = 0.3
    plan_path.write_text(json.dumps(plan))
    until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert record["rentguard"] == "watching" and record["rentguard_watch_dir"] == str(watch)
    call = calls.read_text().splitlines()[0]
    assert call.startswith(f"start --provider modal --rental={plan['cluster']} --budget 2 --max-minutes 35 --rate 1.1 --no-streams")
    assert call.endswith("| modal=" + os.environ["REEL_MODAL"])               # the watch is told which modal command to use
    # rentguard acts first (max_hours + 5 min); Modal's own timeout is the last resort (max_hours + 10 min)
    assert plan["guard"] == "rentguard" and plan["function_timeout_s"] == 1800 + 600 and "'A10', 2400" in plan["modal_app_py"]
    events.sync(index)
    events.sync(index)
    status = runs.run_status(index, runs.list_runs(index).runs[0].run_id)
    assert status.machine["source"] == "rentguard" and status.machine["provider"] == "modal"
    assert status.machine["launch"]["teardown"].startswith("ok")


def test_a_modal_function_that_dies_ends_the_launch(index, modal, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    (modal["tmp"] / "function-fails").write_text("")
    out = orchestrate.launch(index, "m1", gpu="A10", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                             usd_per_hour=1.1, confirm_spend=True)
    ended = until(index, out.job.job_id, ("done", "failed"), seconds=60)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert ended.state == "failed" and record["state"] == "stopped" and record["ending"] == "the function ended (exit 1)"
    assert "cannot see the GPU" in (Path(out.job.run_dir) / "remote-job.log").read_text()


# ------------------------------------------------------------------ the files a script reads
def test_files_are_uploaded_beside_the_script_and_a_template_is_staged_alone(index, modal, monkeypatch, tmp_path):
    """The first thing a new user hits: the template's --data file was not uploaded. files= names what the script
    reads; they are put beside it in a folder made for the launch, and that folder is what goes up."""
    data, probes = tmp_path / "mine" / "train.jsonl", tmp_path / "elsewhere" / "probes.jsonl"
    for f, text in ((data, '{"prompt": "a", "answer": " b"}\n'), (probes, "{}\n")):
        f.parent.mkdir()
        f.write_text(text)
    ask = dict(gpu="A10", cloud="modal", max_hours=1, budget_usd=5, usd_per_hour=1.1, template="lora",
               args=["--model", "m", "--data", "train.jsonl", "--probes", "probes.jsonl"], files=[str(data), str(probes)])
    plan = orchestrate.launch(index, "f0", **ask).plan
    assert plan["files"] == ["train.jsonl", "probes.jsonl"] and plan["files_bytes"] == data.stat().st_size + 3
    assert plan["workdir"].endswith(f"{plan['cluster']}/work") and not Path(plan["workdir"]).exists()      # only a plan so far
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    out = orchestrate.launch(index, "f1", confirm_spend=True, **ask)
    work = Path(out.plan["workdir"])
    assert sorted(p.name for p in work.iterdir()) == ["lora.py", "probes.jsonl", "train.jsonl"]            # the template alone
    assert (work / "train.jsonl").read_text() == data.read_text() and f"add_local_dir({str(work)!r}" in out.plan["modal_app_py"]
    until(index, out.job.job_id, ("done", "failed"), seconds=90)
    with pytest.raises(runs.ReelError, match="is not a file on this machine"):
        orchestrate.launch(index, "f2", **{**ask, "files": [str(tmp_path / "missing.jsonl")]})
    with pytest.raises(runs.ReelError, match="both named train.jsonl"):
        orchestrate.launch(index, "f3", **{**ask, "files": [str(data), str(data)]})
    # your own script keeps its folder; the files are added to a copy of it
    script = tmp_path / "proj" / "train.py"
    script.parent.mkdir()
    script.write_text("print('hi')\n")
    (script.parent / "helper.py").write_text("")
    mine = orchestrate.launch(index, "f4", confirm_spend=True, no_smoke=True, no_smoke_reason="test fixture",
                              **{**ask, "template": None, "script": str(script)})
    assert sorted(p.name for p in Path(mine.plan["workdir"]).iterdir()) == ["helper.py", "probes.jsonl", "train.jsonl", "train.py"]
    until(index, mine.job.job_id, ("done", "failed"), seconds=90)
    plain = orchestrate.launch(index, "f5", **{**ask, "template": None, "script": str(script), "files": None})
    # no files: still a copy made for this launch, so a later edit here does not reach the machine or a relaunch
    assert plain.plan["workdir"].endswith(f"{plain.plan['cluster']}/work") and "files" not in plain.plan


# ------------------------------------------------------------------ which snapshots come home, and a follower
def test_snapshots_come_home_by_size_not_by_count(tmp_path):
    """All of them while the whole run's stay under the cap; over it, the first, and the last once the run is over."""
    import shutil
    run = tmp_path / "run"
    shutil.copytree(FIXTURES / "spool-new" / "spool", run / "spool")
    assert mirror.expected_bytes(run) == 11 * 1859776 and len(mirror.snapshots(run)) == 11      # eleven files as written
    assert mirror.wanted(run, "auto") is True and mirror.wanted(run, "all") is True and mirror.wanted(run, "none") is False
    assert mirror.wanted(run, "auto", cap=10 * 1024 ** 2) == ["step-000000000.safetensors"]
    assert mirror.wanted(run, "auto", final=True, cap=10 * 1024 ** 2) == ["step-000000000.safetensors", "step-000000060.safetensors"]
    assert mirror.wanted(run, "ends", final=True) == ["step-000000000.safetensors", "step-000000060.safetensors"]
    assert mirror.policy(True) == "all" and mirror.policy(False) == "none" and mirror.policy("ends") == "ends"
    # a run still training is judged by what it will come to, not by what it has written so far
    rows = (run / "spool" / "index.jsonl").read_text().splitlines()
    (run / "spool" / "index.jsonl").write_text(rows[0] + "\n")
    assert mirror.expected_bytes(run) == 11 * 1843200        # eleven planned, each the size the record says is trained
    # the copy itself: only the named files cross
    src, dst = tmp_path / "remote", tmp_path / "local"
    shutil.copytree(FIXTURES / "spool-new" / "spool", src / "spool")
    for name in ("step-000000000.safetensors", "step-000000006.safetensors", "step-000000060.safetensors"):
        (src / "spool" / name).write_bytes(b"w")
    mirror.SSH, kept = "ssh", mirror.SSH
    try:
        assert mirror.copy(str(src), dst, "ends", final=True)[0] == 0
    finally:
        mirror.SSH = kept
    assert sorted(p.name for p in (dst / "spool").glob("*.safetensors")) == ["step-000000000.safetensors", "step-000000060.safetensors"]
    assert (dst / "spool" / "loss.jsonl").is_file()


def test_launch_refuses_settings_it_cannot_honour(index, sky, modal):
    ask = dict(gpu="A10", max_hours=1, budget_usd=5, template="lora")
    with pytest.raises(runs.ReelError, match="weights is one of auto, all, ends, none"):
        orchestrate.launch(index, "x", weights="some", **ask)
    with pytest.raises(runs.ReelError, match="probe is one of after, none"):
        orchestrate.launch(index, "x", probe="live", **ask)
    with pytest.raises(runs.ReelError, match='built for cloud "modal" and "hyperbolic" only'):
        orchestrate.launch(index, "x", follow_gpu="A10", **ask)
    with pytest.raises(runs.ReelError, match="for B200 on Modal pass follow_usd_per_hour"):
        orchestrate.launch(index, "x", cloud="modal", usd_per_hour=1.1, follow_gpu="B200", **ask)
    with pytest.raises(runs.ReelError, match=r"with A10 to follow on at \$1.1/h, for 3 h could cost \$6.6, over the budget"):
        orchestrate.launch(index, "x", cloud="modal", usd_per_hour=1.1, follow_gpu="A10", follow_usd_per_hour=1.1,
                           gpu="A10", max_hours=3, budget_usd=5, template="lora")
    quiet = orchestrate.launch(index, "x", probe="none", **ask).plan
    assert "circuitreel probe" not in quiet["run"] and quiet["run"].rstrip().endswith("python lora.py")


def test_a_modal_launch_with_a_second_gpu_follows_the_run_and_brings_the_followers_record_back(index, modal, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    out = orchestrate.launch(index, "m1", gpu="L40S", cloud="modal", max_hours=1, budget_usd=5, template="lora",
                             usd_per_hour=1.95, follow_gpu="A10", follow_usd_per_hour=1.1, confirm_spend=True)
    plan_path = Path(out.job.run_dir) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    src = plan["modal_app_py"]
    compile(src, "modal_app.py", "exec")
    assert plan["usd_per_hour"] == 3.05 and plan["max_cost_usd"] == 3.05 and plan["follow"] == {"gpu": "A10", "usd_per_hour": 1.1}
    assert plan["probe"] == "live" and "PROBE_AFTER, FOLLOW_GPU = False, 'A10'" in src       # the follower is the probe
    assert "follow.spawn() if FOLLOW_GPU" in src and '"--follow", "--device", "cuda"' in src
    plan["copy_every_s"] = 0.3
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.job.run_dir) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["probed"] is True and (Path(out.job.run_dir) / "run.live.json").is_file()
    assert any(c.startswith(f"volume get --force {plan['cluster']} follow ") for c in modal["calls"]())


# ------------------------------------------------------------------ probing on a rented GPU
@pytest.fixture
def recorded(index, tmp_path):
    """A registered run whose snapshots are on this machine, as a rented run launched with weights leaves it."""
    import shutil
    run = tmp_path / "runs" / "big"
    shutil.copytree(FIXTURES / "spool-new" / "spool", run / "spool")
    (run / "spool" / "step-000000000.safetensors").write_bytes(b"weights")
    return {"run_id": runs.register_run(index, str(run)).run_id, "dir": run}


def test_a_probe_on_a_rented_gpu_is_circuitreels_command_and_is_only_planned_without_the_switches(index, modal, recorded, tmp_path):
    out = orchestrate.launch_probe(index, "p0", recorded["run_id"], gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2,
                                   usd_per_hour=1.1, confirm_spend=True)
    p = out.plan
    assert out.started is False and "not allowed to spend" in out.reason and index.jobs() == []
    assert p["task"] == "probe" and p["until"] == "exit" and p["workdir"] == str(recorded["dir"])
    assert p["deliver"] == {"to": str(recorded["dir"]), "files": ["run.json", "answers.json", "dashboard.html", "replies.json"]}
    assert p["command"][:2] == ["bash", "-c"] and 'python -m circuitreel probe "$REEL_RUN_DIR" --device cuda' in p["command"][2]
    assert "COMMAND or [sys.executable, SCRIPT" in p["modal_app_py"]
    full = orchestrate.launch_probe(index, "p1", recorded["run_id"], gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2,
                                    usd_per_hour=1.1, mode="full", retention=False).plan["command"][2]
    assert full.endswith("--device cuda --full --no-retention")
    bare = tmp_path / "runs" / "no-weights"
    import shutil
    shutil.copytree(FIXTURES / "spool-new" / "spool", bare / "spool")
    with pytest.raises(runs.ReelError, match="holds no snapshots on this machine"):
        orchestrate.launch_probe(index, "p2", runs.register_run(index, str(bare)).run_id, gpu="A10", cloud="modal",
                                 max_hours=0.5, budget_usd=2, usd_per_hour=1.1)


def test_a_modal_probe_brings_the_record_back_beside_the_run_and_stops_the_app(index, modal, recorded, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    (modal["tmp"] / "probe-run").write_text("")
    ask = dict(gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2, usd_per_hour=1.1, confirm_spend=True)
    out = orchestrate.launch_probe(index, "p1", recorded["run_id"], **ask)
    assert out.started and out.job.kind == "probe" and out.job.run_id == recorded["run_id"]
    plan_path = Path(out.plan["local_run_dir"]) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    plan["copy_every_s"] = 0.3
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["delivered"] == ["run.json"] and record["ending"] == "the function ended (exit 0)"
    assert (recorded["dir"] / "run.json").read_text() == (FIXTURES / "spool-new" / "run.json").read_text()
    assert not (Path(plan["local_run_dir"]) / "spool").exists()                 # nothing of the spool came back
    assert sorted(p.name for p in (recorded["dir"] / "spool").glob("*.safetensors")) == ["step-000000000.safetensors"]
    assert orchestrate.launch_probe(index, "p1", recorded["run_id"], **ask).job.job_id == out.job.job_id   # asked twice, run once
    assert sum(c.startswith("run ") for c in modal["calls"]()) == 1
    events.sync(index)
    assert runs.run_status(index, recorded["run_id"]).probe is not None
    assert len(runs.list_runs(index).runs) == 1                                 # the launch folder is not a second run


def test_a_modal_probe_that_fails_delivers_nothing(index, modal, recorded, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    for name in ("probe-run", "probe-fails"):
        (modal["tmp"] / name).write_text("")
    out = orchestrate.launch_probe(index, "p1", recorded["run_id"], gpu="A10", cloud="modal", max_hours=0.5, budget_usd=2,
                                   usd_per_hour=1.1, confirm_spend=True)
    ended = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(out.plan["local_run_dir"]) / "launch.json").read_text())
    assert ended.state == "failed" and record["delivered"] == [] and record["state"] == "stopped"
    assert not (recorded["dir"] / "run.json").exists()


def test_a_skypilot_probe_ends_when_its_job_succeeds_and_tears_the_machine_down(index, sky, rentguard, recorded, monkeypatch):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(mirror, "SSH", "ssh")
    (sky["tmp"] / "probe-run").write_text("")
    out = orchestrate.launch_probe(index, "p1", recorded["run_id"], gpu="A10", max_hours=1, budget_usd=5, confirm_spend=True)
    plan_path = Path(out.plan["local_run_dir"]) / "launch-plan.json"
    plan = json.loads(plan_path.read_text())
    assert "timeout 3600 bash -c 'rm -rf \"$REEL_RUN_DIR\"" in plan["run"] and plan["workdir"] == str(recorded["dir"])
    plan.update(remote=str(sky["remote"]), copy_every_s=0.3)
    plan_path.write_text(json.dumps(plan))
    done = until(index, out.job.job_id, ("done", "failed"), seconds=90)
    record = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert done.state == "done", (done.log_tail, record)
    assert record["ending"] == "the job on the machine succeeded" and record["delivered"] == ["run.json"] and record["teardown"] == "ok"
    assert (recorded["dir"] / "run.json").is_file() and not (Path(plan["local_run_dir"]) / "spool").exists()
    assert sky["calls"]()[-1] == f"down -y {plan['cluster']}"


# ------------------------------------------------------------------ machine
def test_a_launch_whose_job_was_killed_is_reported_as_lost_not_as_training(index, tmp_path):
    """Found by killing a launch job for real: launch.json went on saying "training" for good."""
    run = tmp_path / "rented" / "reel-dead0001"
    import shutil
    shutil.copytree(FIXTURES / "spool-new" / "spool", run / "spool")
    (run / "launch.json").write_text(json.dumps({"cluster": "reel-dead0001", "cloud": "modal", "gpu": "A10", "state": "training",
                                                "usd_per_hour": 1.1, "estimated_usd": 0.01, "budget_usd": 1, "max_hours": 0.1,
                                                "started_unix": time.time() - 600, "ended_unix": None, "ending": None,
                                                "teardown": None}))
    rid = runs.register_run(index, str(run)).run_id
    index.add_job(job_id="j_dead", request_id="l-dead", kind="launch", run_id=rid, run_dir=str(run), args={}, command=["x"],
                  state="running", created_unix=time.time() - 600, caveats=[])
    index.update_job("j_dead", pid=2 ** 22 + 12345, pstart="1")              # a process that is not there
    m = runs.run_status(index, rid).machine
    assert m["state"] == "lost" and "is gone" in m["ending"] and "call terminate" in m["teardown"] and m["estimated_usd"] is None
    index.update_job("j_dead", state="done", exit_code=0)                    # a job that ended properly is left alone
    (run / "launch.json").write_text(json.dumps({"cluster": "reel-dead0001", "state": "done", "ended_unix": time.time(),
                                                "ending": "the run's record says finished", "teardown": "ok"}))
    assert runs.run_status(index, rid).machine["state"] == "done"


def test_a_linked_rental_gives_the_machine_half_and_gpu_series(index, tmp_path):
    import shutil
    shutil.copytree(FIXTURES, tmp_path / "fx")
    link = {"provider": "lambda", "rental_id": "00000000000000000000000000000001", "watch_dir": str(tmp_path / "fx" / "rental")}
    rid = runs.register_run(index, str(tmp_path / "fx" / "spool-new"), rental=link).run_id
    m = runs.run_status(index, rid).machine
    assert m["source"] == "rentguard" and m["phase"] == "ended" and m["estimated_usd"] == 0.42 and m["gpus"][0]["index"] == 0
    s = runs.series(index, rid, ["gpu0.utilization", "gpu0.memory_used_mb", "loss"], max_points=10)
    assert {"gpu0.utilization", "gpu0.temperature_c", "loss"} <= set(s.available_names)
    util = s.series["gpu0.utilization"]
    assert len(util.values) == 10 and util.total_points > 10 and util.unix == sorted(util.unix) and len(util.steps) == 10
    assert machine.gpu_series(None) == {} and runs.run_status(index, runs.register_run(index, str(tmp_path / "fx" / "spool-old")).run_id).machine is None


def test_the_server_lists_every_tool(index):
    from mcp import Client

    async def go():
        async with Client(build(index)) as client:
            tools = (await client.list_tools()).tools
            waited = await client.call_tool("wait_for_event", {"timeout_s": 0})
            refused = await client.call_tool("start_following", {"run_id": "nope", "request_id": "r"})
            return sorted(t.name for t in tools), waited.structured_content, refused
    names, waited, refused = asyncio.run(go())
    assert names == ["cancel_job", "check_setup", "compare_runs", "conditions", "findings", "inspect_model", "job_status", "launch", "launch_group", "launch_probe", "list_offers", "list_runs", "preflight", "register_run", "relaunch",
                     "replies", "run_status", "send_to_tracker", "series", "start_export", "start_following", "start_probe",
                     "start_replies", "start_training",
                     "terminate", "verdicts", "wait_for_event"]
    assert waited["schema"] == "reel.events/1" and waited["events"] == [] and refused.is_error


# ------------------------------------------------------------------ is this machine ready, and what to do when it is not
def test_the_setup_check_names_each_problem_and_its_fix(index, monkeypatch, tmp_path):
    from reel import doctor
    monkeypatch.setenv("HOME", str(tmp_path))                     # a machine with nothing on it
    for name in ("REEL_MODAL", "REEL_SKY", "MODAL_TOKEN_ID", "HYPERBOLIC_API_KEY", "HYPERBOLIC_API_TOKEN", "LAMBDA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(orchestrate, "find_tool", lambda name, env: None)
    bare = doctor.check()
    assert bare["rentable"] == [] and bare["spend_allowed"] is False and bare["schema"] == "reel.setup/1"
    assert "modal command is not installed" in bare["providers"]["modal"]["problems"][0]["problem"]
    assert "~/.hyperbolic/api_key" in bare["providers"]["hyperbolic"]["problems"][0]["fix"]
    assert any("connect one provider" in line for line in bare["next"]) and "problem:" in doctor.text(bare) and "fix:" in doctor.text(bare)
    # with the command and a token, Modal is ready; the server still may not spend, and the report says how to try it
    tool = tmp_path / "modal"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setattr(orchestrate, "find_tool", lambda name, env: str(tool) if name == "modal" else None)
    (tmp_path / ".modal.toml").write_text("[x]\n")
    ready = doctor.check()
    assert ready["rentable"] == ["modal"] and "reel first-run --cloud modal" in ready["next"][-1]
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    assert doctor.check()["next"][-1] == "ready to launch on modal"


def test_advice_says_what_to_do_in_the_users_terms():
    from reel import advice
    assert advice.explain({"state": "done", "teardown": "ok", "probed": True}) == []
    lost = advice.explain({"state": "lost", "ending": "the launch job is gone", "teardown": "not done by the launch job"})
    assert len(lost) == 1 and "call terminate" in lost[0]
    data = advice.explain({"state": "stopped", "ending": "the function ended (exit 1)", "teardown": "ok"},
                          "SystemExit: train.jsonl is not a file here (/root/work). A rented machine only has the files")
    assert len(data) == 1 and "files=[...]" in data[0]
    oom = advice.explain({"state": "stopped", "ending": "the job on the machine ended (exit 1)", "teardown": "ok"},
                         "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert "lower --batch" in oom[0]
    assert "raise max_hours" in advice.explain({"state": "stopped", "ending": "max_hours (0.1) reached", "teardown": "ok"})[0]
    assert "no capacity" in advice.explain({"state": "failed", "ending": "sky launch exited 1", "teardown": "ok"})[0]
    unknown = advice.explain({"state": "stopped", "ending": "the job on the machine failed", "teardown": "ok"}, "something odd")
    assert "remote-job.log" in unknown[0]                                       # no guess: where to look
    stuck = advice.explain({"state": "stopped", "ending": "cancelled", "teardown": "NOT confirmed stopped after 240 s (Modal says active)"})
    assert any("teardown is not confirmed" in line for line in stuck)
    assert "not probed" in advice.explain({"state": "done", "teardown": "ok", "probed": False})[0]


def test_the_guided_first_run_plans_asks_and_runs_one_small_launch(index, modal, monkeypatch, tmp_path):
    from reel import doctor, firstrun
    monkeypatch.setattr(doctor, "check", lambda deep=False: {"providers": {"modal": {"ready": True, "problems": []},
                        "lambda": {"ready": False, "problems": [{"problem": "no cloud credentials", "fix": "add the key"}]}},
                        "guard": {"installed": False}})
    said = []
    assert firstrun.first_run("lambda", say=said.append) == 2 and "fix:     add the key" in "\n".join(said)
    said.clear()
    assert firstrun.first_run("modal", say=said.append, ask=lambda q: "n") == 0
    assert said[-1] == "nothing was rented" and "cannot cost more than $0.28" in "\n".join(said) and modal["calls"]() == []
    said.clear()
    monkeypatch.delenv("REEL_ALLOW_SPEND", raising=False)
    code = firstrun.first_run("modal", say=said.append, ask=lambda q: "y", poll_s=0.3)
    text = "\n".join(said)
    assert code == 0 and said[-1].startswith("it worked") and "teardown: ok" in text, text
    assert "the task it was taught" in text and "input checks:" in text
    work = Path(runs._json(next(Path(os.environ["REEL_STATE"], "rented").glob("*/launch-plan.json")))["workdir"])
    assert sorted(p.name for p in work.iterdir()) == ["lora.py", "reviews-probes.jsonl", "reviews.jsonl"]   # the sample went up


# ---- a run on this machine is checked before it starts, as a rental is

def test_a_script_that_cannot_start_here_is_refused_and_can_be_told_to_go_on(tmp_path, monkeypatch):
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    index = Index(tmp_path / "state" / "index.db")
    broken = tmp_path / "work" / "broken.py"
    broken.parent.mkdir()
    broken.write_text("for step in range(3)\n    pass\n")
    with pytest.raises(runs.ReelError, match="not started: the check before training found a problem.*does not parse.*line 1"):
        train.start_training(index, str(tmp_path / "r1"), "h1", script=str(broken))
    missing = tmp_path / "work" / "needs.py"
    (tmp_path / "work" / "beside.py").write_text("X = 1\n")
    missing.write_text("import os\nimport beside\nimport a_module_nobody_has_installed\n\ndef later():\n    import another_missing_one\n")
    with pytest.raises(runs.ReelError, match="imports a_module_nobody_has_installed at its top.*cannot find it"):
        train.start_training(index, str(tmp_path / "r2"), "h2", script=str(missing))
    assert index.jobs() == [] and not (tmp_path / "r1").exists() and not (tmp_path / "r2").exists()
    # told to go on, it starts, and the run's folder keeps what the check said
    job = train.start_training(index, str(tmp_path / "r3"), "h3", script=str(missing), skip_preflight=True)
    kept = json.loads((tmp_path / "r3" / "preflight.json").read_text())
    assert job.kind == "train" and kept["skipped"] is True and kept["script"]["imports_not_found"] == ["a_module_nobody_has_installed"]
    # a script that can start is started, and a repeat of the same request is the same job, not a second check
    fine = tmp_path / "work" / "fine.py"
    fine.write_text("import os, json\nimport beside\nprint('ok')\n")
    first = train.start_training(index, str(tmp_path / "r4"), "h4", script=str(fine))
    assert json.loads((tmp_path / "r4" / "preflight.json").read_text())["blocking"] == []
    assert train.start_training(index, str(tmp_path / "r4"), "h4", script=str(fine)).job_id == first.job_id


def test_the_template_on_this_machine_gets_the_whole_check(tmp_path, monkeypatch):
    from reel import preflight
    monkeypatch.setenv("REEL_STATE", str(tmp_path / "state"))
    index = Index(tmp_path / "state" / "index.db")
    data = tmp_path / "train.jsonl"
    data.write_text('{"prompt": "a", "answer": "b"}\n')
    seen = {}
    report = {"schema": "circuitreel.dryrun/1", "problems": [], "not_checked": [], "rows": {"kept": 1}, "samples": [], "model_size": None,
              "findings": [{"id": "end_token_not_scored", "severity": "warning", "message": "the end token is there but not scored"}]}

    def dry(model, path, **more):
        seen.update(model=model, data=path)
        return json.loads(json.dumps(report))
    monkeypatch.setattr(preflight, "dry_run", dry)
    args = ["--model", "org/small", "--data", str(data), "--steps", "10"]
    with pytest.raises(runs.ReelError, match="not started.*end token not scored"):
        train.start_training(index, str(tmp_path / "t1"), "tt1", template="lora", args=args)
    assert (seen["model"], seen["data"]) == ("org/small", str(data)) and index.jobs() == []
    with pytest.raises(runs.ReelError, match="is not a file on this machine, so the template would stop at once"):
        train.start_training(index, str(tmp_path / "t2"), "tt2", template="lora", args=["--model", "org/small", "--data", "nowhere.jsonl"])
