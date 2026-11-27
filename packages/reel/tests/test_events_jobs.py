"""Events and jobs. Jobs here run small real processes through the real wrapper; no model is loaded."""
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import pytest

from reel import analyse, events, jobs, runs
from reel.index import Index
from reel.jobwrap import proc_start

FIXTURES = Path(__file__).parent / "fixtures"
SLEEP = [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]
QUICK = [sys.executable, "-c", "print('hello from the job')"]
FAIL = [sys.executable, "-c", "import sys; print('no good'); sys.exit(3)"]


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


def until(index, job_id, states, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        j = jobs.status(index, job_id)
        if j.state in states:
            return j
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} is {j.state}, wanted {states}: {j.log_tail}")


# ------------------------------------------------------------------ events
def test_a_finished_run_gives_its_whole_story_once(fx, index):
    rid = runs.register_run(index, str(fx / "spool-new")).run_id
    start = events.wait(index, after_seq=None)
    assert start.events == [] and start.next_seq > 0 and start.epoch == index.epoch
    all_ = events.wait(index, after_seq=0, timeout_s=0, limit=200).events
    kinds = [e.kind for e in all_]
    assert kinds.count("run_started") == 1 and kinds.count("run_finished") == 1
    assert kinds.count("snapshot") == 11 and kinds.count("probe_result") == 11
    assert [e.seq for e in all_] == sorted(e.seq for e in all_) and {e.run_id for e in all_} == {rid}
    snap = [e for e in all_ if e.kind == "snapshot"]
    assert [e.data["step"] for e in snap] == list(range(0, 61, 6)) and all(e.at for e in snap)
    last = next(e for e in all_ if e.kind == "probe_result" and e.data["step"] == 60)
    assert last.data["mode"] == "answers" and last.data["accuracy"]["taught"] == 1.0
    events.sync(index)
    events.sync(index)                                           # reading the same files again adds nothing
    assert index.last_seq() == all_[-1].seq
    only = events.wait(index, after_seq=0, kinds=["run_finished"], timeout_s=0).events
    assert [e.kind for e in only] == ["run_finished"] and only[0].at
    quiet = events.wait(index, after_seq=all_[-1].seq, timeout_s=0)
    assert quiet.events == [] and quiet.next_seq == all_[-1].seq
    with pytest.raises(runs.ReelError, match="no run with id"):
        events.wait(index, after_seq=0, run_id="nope", timeout_s=0)


def test_a_run_that_says_running_and_writes_nothing_is_stalled_once(fx, index):
    spool = fx / "spool-new" / "spool"
    m = json.loads((spool / "spool.json").read_text())
    m["state"] = "running"
    (spool / "spool.json").write_text(json.dumps(m))
    old = time.time() - 3600
    for f in spool.iterdir():
        os.utime(f, (old, old))
    runs.register_run(index, str(fx / "spool-new"), stall_after_s=600)
    got = events.wait(index, after_seq=0, kinds=["run_stalled", "run_finished"], timeout_s=0).events
    assert [e.kind for e in got] == ["run_stalled"] and got[0].severity == "warning"
    events.sync(index)
    assert len(events.wait(index, after_seq=0, kinds=["run_stalled"], timeout_s=0).events) == 1
    (spool / "loss.jsonl").touch()                               # training wrote again, then stopped again
    os.utime(spool / "loss.jsonl", (old + 1200, old + 1200))
    assert len(events.wait(index, after_seq=0, kinds=["run_stalled"], timeout_s=0).events) == 2


def test_a_linked_rental_brings_rentguards_events(fx, index):
    link = {"provider": "lambda", "rental_id": "00000000000000000000000000000001", "watch_dir": str(fx / "rental")}
    rid = runs.register_run(index, str(fx / "spool-old"), rental=link).run_id
    got = [e for e in events.wait(index, after_seq=0, timeout_s=0, limit=200).events if e.source == "rentguard"]
    names = [e.kind for e in got]
    assert names[0] == "started" and names[-1] == "ended" and "rental_observed" not in names
    assert all(e.run_id == rid and e.at for e in got) and "rental_ended" in got[-1].summary
    assert next(e for e in got if e.kind == "terminate").severity == "warning"


def test_a_new_snapshot_wakes_a_waiter(fx, index):
    rid = runs.register_run(index, str(fx / "spool-new")).run_id
    at = events.wait(index, after_seq=None).next_seq

    def a_snapshot_lands(_seconds):
        with open(fx / "spool-new" / "spool" / "index.jsonl", "a") as f:
            f.write(json.dumps({"step": 66, "loss": None, "file": "step-000000066.safetensors", "taken_unix": 1.0}) + "\n")
    got = events.wait(index, after_seq=at, run_id=rid, timeout_s=5, sleep=a_snapshot_lands).events
    assert [(e.kind, e.data["step"]) for e in got] == [("snapshot", 66)]


# ------------------------------------------------------------------ jobs
def test_a_job_runs_once_however_often_it_is_asked_for(index, tmp_path):
    run = tmp_path / "run"
    a = jobs.start(index, "probe", str(run), QUICK, "req-1", {"x": 1})
    assert a.state == "running" and a.job_id.startswith("j_")
    again = jobs.start(index, "probe", str(run), QUICK, "req-1", {"x": 1})
    assert again.job_id == a.job_id
    with pytest.raises(runs.ReelError, match="already used"):
        jobs.start(index, "probe", str(run), QUICK, "req-1", {"x": 2})
    done = until(index, a.job_id, ("done",))
    assert done.exit_code == 0 and done.log_tail == ["hello from the job"] and not (run / "probe.lock").exists()
    assert json.loads((run / f"job-{a.job_id}.exit").read_text())["exit_code"] == 0
    assert jobs.start(index, "probe", str(run), QUICK, "req-1", {"x": 1}).state == "done"     # still the first job
    failed = until(index, jobs.start(index, "probe", str(run), FAIL, "req-2", {}).job_id, ("failed",))
    assert failed.exit_code == 3 and failed.log_tail == ["no good"]
    with pytest.raises(runs.ReelError, match="request_id is required"):
        jobs.start(index, "probe", str(run), QUICK, "", {})
    got = events.wait(index, after_seq=0, kinds=["job_finished"], timeout_s=0).events
    assert got == [] or {e.data["job_id"] for e in got} <= {a.job_id, failed.job_id}


def test_one_job_holds_a_run_until_it_ends_and_cancel_ends_it(index, tmp_path):
    run = tmp_path / "run"
    a = jobs.start(index, "follow", str(run), SLEEP, "req-a", {})
    until(index, a.job_id, ("running",))
    for _ in range(50):
        if (run / "probe.lock").exists():
            break
        time.sleep(0.1)
    lock = json.loads((run / "probe.lock").read_text())
    assert lock["job_id"] == a.job_id and lock["host"] == socket.gethostname()
    with pytest.raises(runs.ReelError, match="already holds this run"):
        jobs.start(index, "probe", str(run), QUICK, "req-b", {})
    train = jobs.start(index, "train", str(run), QUICK, "req-train", {})          # another class is not blocked
    until(index, train.job_id, ("done",))
    gone = jobs.cancel(index, a.job_id)
    assert gone.state == "cancelled" and not (run / "probe.lock").exists()
    assert until(index, jobs.start(index, "probe", str(run), QUICK, "req-b", {}).job_id, ("done",)).exit_code == 0


def test_after_a_restart_jobs_are_resolved_and_never_started_again(index, tmp_path):
    run = tmp_path / "run"
    a = jobs.start(index, "probe", str(run), SLEEP, "req-a", {})
    for _ in range(50):
        if (run / "probe.lock").exists():
            break
        time.sleep(0.1)
    pid = index.job(job_id=a.job_id)["pid"]

    # the server died after the spawn and before it wrote the process id: the lock says the job is alive
    index.update_job(a.job_id, state="unknown", pid=None, pstart=None)
    with pytest.raises(runs.ReelError, match="already holds this run"):
        jobs.start(index, "probe", str(run), QUICK, "req-b", {})
    assert jobs.status(index, a.job_id).state == "running"

    # the process is killed outright: no exit file, a stale lock
    os.killpg(pid, 9)
    for _ in range(50):
        if proc_start(pid) is None or jobs.status(index, a.job_id).state == "failed":
            break
        time.sleep(0.1)
    dead = until(index, a.job_id, ("failed",))
    assert "left no exit file" in dead.note and (run / "probe.lock").exists()
    b = until(index, jobs.start(index, "probe", str(run), QUICK, "req-b", {}).job_id, ("done",))   # stale lock replaced
    assert b.exit_code == 0

    # a lock taken on another machine is never replaced
    (run / "probe.lock").write_text(json.dumps({"job_id": "j_x", "host": "elsewhere", "pid": 1, "pstart": "1"}))
    with pytest.raises(runs.ReelError, match="another machine .elsewhere."):
        jobs.start(index, "probe", str(run), QUICK, "req-c", {})


# ------------------------------------------------------------------ analyse
def test_verdicts_need_a_full_probe_and_come_largest_first(fx, index):
    rid = runs.register_run(index, str(fx / "spool-new")).run_id
    with pytest.raises(runs.ReelError, match="recorded answers only"):
        analyse.verdicts(index, rid)
    shutil.copy(FIXTURES / "full-run.json", fx / "spool-new" / "run.json")
    v = analyse.verdicts(index, rid, limit=5)
    assert v.step == 60 and v.total == 12 and len(v.verdicts) == 5 and sum(v.counts.values()) == 12
    sizes = [abs(x.mean) for x in v.verdicts]
    assert sizes == sorted(sizes, reverse=True) and all(x.ci and x.verdict for x in v.verdicts)
    assert analyse.verdicts(index, rid, limit=5, offset=10).verdicts[-1].target != v.verdicts[0].target
    with pytest.raises(runs.ReelError, match="was not probed"):
        analyse.verdicts(index, rid, step=7)
    with pytest.raises(runs.ReelError, match="no 'base' interventions"):
        analyse.verdicts(index, rid, kind="base")
    assert runs.run_status(index, rid).probe.mode == "full"


def test_what_following_and_exporting_refuse(fx, index):
    ck = runs.register_run(index, str(fx / "ckpt-new")).run_id
    sp = runs.register_run(index, str(fx / "spool-new")).run_id
    with pytest.raises(runs.ReelError, match="cannot follow"):
        analyse.start_following(index, ck, "r1")
    with pytest.raises(runs.ReelError, match="not available yet"):
        analyse.start_following(index, sp, "r2", where="trainer")
    with pytest.raises(runs.ReelError, match="where is one of"):
        analyse.start_following(index, sp, "r3", where="moon")
    with pytest.raises(runs.ReelError, match="already an adapter"):
        analyse.start_export(index, ck, "r4", out_dir="/tmp/x")
    with pytest.raises(runs.ReelError, match="step 7 was not recorded"):
        analyse.start_export(index, sp, "r5", out_dir="/tmp/x", step=7)
    with pytest.raises(runs.ReelError, match="not on this machine"):
        analyse.start_probe(index, ck, "r6")

    # a run that is training on this machine is not followed here unless the caller says the probe has its own GPU
    spool = fx / "spool-new" / "spool" / "spool.json"
    m = json.loads(spool.read_text())
    m.update(state="running", trainer_host=socket.gethostname())
    spool.write_text(json.dumps(m))
    with pytest.raises(runs.ReelError, match="training on this machine"):
        analyse.start_following(index, sp, "r7")
    old = runs.register_run(index, str(fx / "spool-old")).run_id
    spool = fx / "spool-old" / "spool" / "spool.json"
    m = json.loads(spool.read_text())
    m["state"] = "running"
    spool.write_text(json.dumps(m))
    with pytest.raises(runs.ReelError, match="does not say which machine"):
        analyse.start_following(index, old, "r8")
    assert index.jobs() == []                                    # nothing above started a process
