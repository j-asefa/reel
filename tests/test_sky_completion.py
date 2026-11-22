"""Collector CLI contract with a local Rentguard stand-in; no cloud calls."""
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/planted_fault/collect_sky.py"
JOB = SCRIPT.with_name("sky_job.sh")


def fixture(tmp_path, rental1="slow"):
    (tmp_path / "instances.txt").write_text(f"pf1 {rental1}\npf2 fast\n")
    (tmp_path / "plan1.txt").write_text("a clean 0 1\nb shuffled_labels 0 1\n")
    (tmp_path / "plan2.txt").write_text("c clean 1 0\n")
    fake = tmp_path / "rentguard"
    fake.write_text(f"#!{sys.executable}\n" + '''
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('command')
p.add_argument('--rental')
p.add_argument('--out', type=Path)
p.add_argument('--require', action='append')
a, _ = p.parse_known_args()
state = a.out.parent.parent
with (state / 'calls').open('a') as f:
    f.write(a.rental + '\\n')
if a.rental == 'uncertain':
    raise SystemExit(3)
if a.rental == 'slow' and not (state / 'done-fast').exists():
    raise SystemExit(2)
for marker in a.require:
    file = a.out / 'artifacts' / marker
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text('1\\n' if a.rental == 'failedjob' else '0\\n')
(state / ('done-' + a.rental)).touch()
''')
    fake.chmod(0o700)
    return [sys.executable, str(SCRIPT), "--state", str(tmp_path), "--key", "unused-key",
            "--rentguard", str(fake), "--poll-seconds", "0.02", "--wait-minutes", "0.02"]


def test_cluster_finishes_without_waiting_for_other_queue(tmp_path):
    result = subprocess.run(fixture(tmp_path), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "done-fast").exists()
    assert (tmp_path / "done-slow").exists()
    assert result.stdout.index("pf2: artifacts verified") < result.stdout.index("pf1: artifacts verified")
    # Both planned jobs, including the initial launch, must be required and collected.
    assert (tmp_path / "collected/pf1/artifacts/a/JOB_DONE").exists()
    assert (tmp_path / "collected/pf1/artifacts/b/JOB_DONE").exists()


def test_uncertain_shutdown_does_not_block_other_cluster(tmp_path):
    result = subprocess.run(fixture(tmp_path, "uncertain"), capture_output=True, text=True, timeout=10)
    assert result.returncode == 1
    assert "may still be billing" in result.stdout
    assert (tmp_path / "done-fast").exists()
    assert (tmp_path / "calls").read_text().splitlines().count("uncertain") == 1


def test_failed_job_is_collected_but_reported_as_failed(tmp_path):
    result = subprocess.run(fixture(tmp_path, "failedjob"), capture_output=True, text=True, timeout=10)
    assert result.returncode == 1
    assert "FAILED jobs: a, b" in result.stdout
    assert (tmp_path / "done-failedjob").exists()
    assert (tmp_path / "done-fast").exists()


def test_invalid_plan_is_rejected_before_any_cluster_is_touched(tmp_path):
    command = fixture(tmp_path)
    (tmp_path / "plan2.txt").write_text("../escape clean 1 0\n")
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 1
    assert "bad job" in result.stderr
    assert not (tmp_path / "calls").exists()


def job_fixture(tmp_path, child_code):
    (tmp_path / "sky_workdir").mkdir()
    (tmp_path / "pf_venv/bin").mkdir(parents=True)
    python = tmp_path / "pf_venv/bin/python"
    python.write_text(f"#!{sys.executable}\n" + child_code)
    python.chmod(0o700)
    # Run the production shell body with only its dependency paths redirected
    # into a fixture. Do not override HOME or touch the test VM's actual job dirs.
    source = JOB.read_text().replace("cd ~/sky_workdir", f"cd {shlex.quote(str(tmp_path / 'sky_workdir'))}")
    source = source.replace("$HOME/", shlex.quote(str(tmp_path)) + "/")
    script = tmp_path / "job.sh"
    script.write_text(source)
    env = dict(os.environ, CODE="testjob", COND="base", SEED="0", MLP="0")
    return ["bash", str(script)], env


@pytest.mark.parametrize("exit_code", [0, 7])
def test_job_completion_marker_records_success_or_failure(tmp_path, exit_code):
    command, env = job_fixture(tmp_path, f"raise SystemExit({exit_code})\n")
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert (tmp_path / "pf_out/testjob/JOB_DONE").read_text() == f"{exit_code}\n"


@pytest.mark.parametrize("interrupt", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_interrupted_shell_never_marks_a_live_child_complete(tmp_path, interrupt):
    started = tmp_path / "child-started"
    finished = tmp_path / "child-finished"
    command, env = job_fixture(tmp_path, f"""
import time
from pathlib import Path
Path({str(started)!r}).touch()
time.sleep(.5)
Path({str(finished)!r}).touch()
""")
    proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert started.exists(), "fake training child did not start"
        os.kill(proc.pid, interrupt)  # shell only: the child can still be running
        proc.communicate(timeout=5)
        assert not (tmp_path / "pf_out/testjob/JOB_DONE").exists()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
