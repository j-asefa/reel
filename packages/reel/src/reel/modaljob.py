"""Drives one training run on Modal, which SkyPilot does not cover: start it, copy the records back, stop it.

    python -m reel.modaljob PLAN.json

The run happens in a Modal function with the platform's own `timeout`, which ends it whatever happens to this
process: at `max_hours` when rentguard is not installed, and ten minutes later when it is, so that rentguard (five
minutes after `max_hours`) is the guard that acts first and Modal's timeout is the last resort. The run directory lives on a Modal volume that the function commits every few seconds,
and this job downloads it in a loop. `launch.json` in the run directory says what happened.

    python -m reel.modaljob --terminate NAME

stops the app of that name. An app started by `modal run` has no name Modal can stop it by, only an id; rentguard's
Modal provider does the finding and stopping, and ``stop_app`` reports "ok" only once Modal lists the app as
stopped with no container. The first real runs showed what skipping that costs: `modal app stop NAME` failed, the
container trained on for three and a half minutes, and the launch record said the teardown was fine.

rentguard is also the guard here: once `modal run` has started, this job starts `rentguard start --provider modal`
with the plan's budget and time limit, in a process of its own that outlives this one.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import environment, mirror, track

# The whole name only, as in orchestrate. The run's folder on Modal is always /vol/run, so the name is written out.
RUN_DIR_WORD = re.compile(r"\$REEL_RUN_DIR(?![A-Za-z0-9_])")

APP = '''\"\"\"Written by reel for one run. Do not edit: it is rewritten for every launch.\"\"\"
import os
import shutil
import subprocess
import sys
import time

import modal

NAME, GPU, TIMEOUT = {name!r}, {gpu!r}, {timeout!r}
SCRIPT, ARGS, COMMAND = {script!r}, {args!r}, {command!r}
PROBE_AFTER, FOLLOW_GPU = {probe_after!r}, {follow_gpu!r}
# Variables the caller asked to pass (a tracker's key, say). Modal reads their values from the environment of the
# process that starts the app; only the names are in this file.
SECRETS = [modal.Secret.from_local_environ({pass_env!r})] if {pass_env!r} else []
app = modal.App(NAME)
vol = modal.Volume.from_name(NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version={python!r})          # every package pinned: reel/environment.lock
         .apt_install("gcc", "libc6-dev")                           # torch compiles a C helper for some GPU kernels
         .pip_install("uv=={uv}")
         .add_local_file({lock!r}, "/root/reel_environment.lock", copy=True)
         .run_commands({install!r})
         .add_local_dir({circuitreel!r}, "/root/reel_pkgs/circuitreel")
         .add_local_dir({workdir!r}, "/root/work"))
ENV = dict(PYTHONPATH="/root/reel_pkgs", TOKENIZERS_PARALLELISM="false")


def newer(src, dst):
    try:
        a, b = os.stat(src), os.stat(dst)
    except OSError:
        return True
    return a.st_size != b.st_size or a.st_mtime > b.st_mtime


def records(run="/vol/run", out="/vol/records"):
    \"\"\"The run without its snapshots, kept beside it: the launcher downloads this folder every round, and a
    snapshot only when it wants that one.\"\"\"
    for folder, _, files in os.walk(run):
        rel = os.path.relpath(folder, run)
        for name in files:
            if name.endswith((".safetensors", ".tmp")):
                continue
            src, dst = os.path.join(folder, name), os.path.join(out, rel, name)
            if newer(src, dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst + ".part")
                os.replace(dst + ".part", dst)


def gpu_or_stop():
    import torch
    print("torch", torch.__version__, "sees a GPU:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("reel: torch cannot see the GPU in this container; not running")


def run_committing(command, cwd, env):
    job = subprocess.Popen(command, cwd=cwd, env=env)
    while job.poll() is None:                 # commit as it goes, so the launcher can read the run while it trains
        time.sleep(10)
        records()
        vol.commit()
    records()
    vol.commit()
    return job.returncode


@app.function(image=image, gpu=GPU, timeout=TIMEOUT, volumes={{"/vol": vol}}, secrets=SECRETS)
def train():
    gpu_or_stop()
    env = dict(os.environ, **ENV, REEL_RUN_DIR="/vol/run", CIRCUITREEL_RENTAL="modal:" + NAME)
    code = 1
    try:
        code = run_committing(COMMAND or [sys.executable, SCRIPT, *ARGS], "/root/work", env)
        if code == 0 and PROBE_AFTER:         # the snapshots are here and the GPU is free: probe before it is given back
            probed = run_committing([sys.executable, "-m", "circuitreel", "probe", "/vol/run", "--device", "cuda"], "/root", env)
            if probed:
                print("reel: the probe after training failed (exit", probed, "); the training itself finished", flush=True)
    finally:
        open("/vol/trainer-ended", "w").write(str(time.time()))
        vol.commit()
    if code:
        raise SystemExit(code)


@app.function(image=image, gpu=FOLLOW_GPU or GPU, timeout=TIMEOUT, volumes={{"/vol": vol}})
def follow():
    \"\"\"A second GPU that follows the run while it trains. Each round it takes what the trainer has committed to
    the shared volume onto its own disk, snapshots before the index that lists them, and circuitreel's probe
    follows that copy. What the probe writes goes back to the volume for the launcher.\"\"\"
    gpu_or_stop()
    local, prober, ended_at = "/root/follow_run", None, None
    env = dict(os.environ, **ENV, REEL_RUN_DIR=local)
    while True:
        try:
            vol.reload()
        except Exception as e:                # a reload can be refused while a file is open; the next round retries
            print("reel: volume reload:", type(e).__name__, e, flush=True)
        spool = "/vol/run/spool"
        if os.path.isdir(spool):
            found = [os.path.relpath(os.path.join(folder, name), spool) for folder, _, files in os.walk(spool) for name in files]
            # every file, in its folders (the adapter's configuration is in one); snapshots before the index
            for rel in sorted(found, key=lambda n: (not n.endswith(".safetensors"), n)):
                src, dst = os.path.join(spool, rel), os.path.join(local, "spool", rel)
                if not rel.endswith(".tmp") and newer(src, dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst + ".part")
                    os.replace(dst + ".part", dst)
            if prober is None and os.path.exists(os.path.join(local, "spool", "spool.json")):
                prober = subprocess.Popen([sys.executable, "-m", "circuitreel", "probe", local, "--follow", "--device", "cuda"],
                                          cwd="/root", env=env)
        for name in ("run.live.json", "replies.json", "run.json", "answers.json", "dashboard.html"):
            src, dst = os.path.join(local, name), os.path.join("/vol/follow", name)
            if os.path.isfile(src) and newer(src, dst):
                os.makedirs("/vol/follow", exist_ok=True)
                shutil.copy2(src, dst + ".part")
                os.replace(dst + ".part", dst)
        vol.commit()
        if prober is not None and prober.poll() is not None:
            print("reel: the follower's probe ended, exit", prober.returncode, flush=True)
            if prober.returncode:
                raise SystemExit(prober.returncode)
            return
        if os.path.exists("/vol/trainer-ended"):               # the trainer is gone: give the probe time to finish, no more
            ended_at = ended_at or time.time()
            if time.time() - ended_at > {follow_grace!r}:
                if prober is not None:
                    prober.terminate()
                raise SystemExit("reel: the trainer ended and the follower's probe did not finish in time")
        time.sleep(5)


@app.local_entrypoint()
def main():
    watching = follow.spawn() if FOLLOW_GPU else None
    try:
        train.remote()
    finally:
        if watching is not None:
            try:
                watching.get()
            except BaseException as e:
                print("reel: the follower ended with", type(e).__name__, e, flush=True)
'''


def app_source(plan: dict) -> str:
    follow = plan.get("follow") or {}
    return APP.format(name=plan["cluster"], gpu=plan["gpu"].split(":")[0],
                      timeout=int(plan.get("function_timeout_s") or plan["max_hours"] * 3600),
                      script=plan["script"], args=[RUN_DIR_WORD.sub("/vol/run", str(a)) for a in plan["args"]], command=plan.get("command"),
                      probe_after=plan.get("probe") == "after" and plan.get("task") != "probe",
                      follow_gpu=(follow.get("gpu") or "").split(":")[0] or None,
                      follow_grace=float(plan.get("follow_grace_s", 900.0)), pass_env=list(plan.get("pass_env") or []),
                      python=environment.PYTHON,
                      uv=environment.UV, lock=plan["environment_lock"],
                      install=environment.INSTALL + " --system -r /root/reel_environment.lock",
                      circuitreel=plan["circuitreel_src"], workdir=plan["workdir"])


def stop_app(modal: str, name: str, wait_s: float = 240.0, every: float = 5.0) -> tuple[bool, str]:
    """Stop the apps of this name and wait until Modal lists none of them alive and no container.
    ``(stopped, what happened)``. Safe to repeat; it never starts anything. Finding the app and stopping it by id is
    rentguard's (``rentguard.providers.Modal``); this only asks and waits."""
    from rentguard.providers import Modal, ProviderError
    provider = Modal()
    provider.command = modal
    deadline, asked, said, state = time.time() + wait_s, False, [], "unknown"
    while True:
        try:
            state = provider.state(name).state
            if state in ("terminated", "not_listed"):
                return True, "ok" if asked else "ok: Modal listed no live app of this name"
            if state == "active":
                provider.terminate(name, "reel: the launch job is ending this run")
                asked = True
        except ProviderError as e:
            said.append(str(e)[-200:])
        if time.time() >= deadline:
            return False, f"NOT confirmed stopped after {int(wait_s)} s (Modal says {state})" + ("; " + said[-1] if said else "")
        time.sleep(every)


def _get(modal: str, volume: str, what: str, where: str, timeout: int = 600) -> tuple[int, str]:
    out = subprocess.run([modal, "volume", "get", "--force", volume, what, where], capture_output=True, text=True, timeout=timeout)
    return out.returncode, (out.stderr or "").strip()[-300:]


def fetch(modal: str, volume: str, local: Path, outputs: tuple = (), weights: str = "none", final: bool = False,
          follow: bool = False) -> tuple[int, str]:
    """One round of copying a Modal run back. The run's records come from the folder the function keeps without
    snapshots; where `modal volume get` puts a directory is not relied on, the spool is found wherever it landed.
    Then the snapshots the policy asks for, one file each and only once; and, with a follower, what its probe has
    written. With ``outputs`` (a probe of a run already here) only those files are taken, from beside the spool."""
    with tempfile.TemporaryDirectory() as tmp:
        code, err = _get(modal, volume, "records", tmp)
        found = [p.parent for name in ("spool.json", "weights.json") for p in Path(tmp).rglob(name)]
        if found and outputs:
            for name in outputs:
                if (found[0].parent / name).is_file():
                    shutil.copy2(found[0].parent / name, local / name)
            return code, err
        if found:
            shutil.copytree(found[0], local / "spool", dirs_exist_ok=True)
            for item in found[0].parent.iterdir():              # the record of a probe run after training
                if item.is_file():
                    shutil.copy2(item, local / item.name)
    if follow:
        with tempfile.TemporaryDirectory() as tmp:
            if _get(modal, volume, "follow", tmp)[0] == 0:
                for item in Path(tmp).rglob("*"):
                    if item.is_file() and not item.name.endswith(".part"):
                        shutil.copy2(item, local / item.name)
    want = mirror.wanted(local, weights, final) if weights != "none" else False
    rows = mirror.snapshots(local)
    names = [r["file"] for r in rows] if want is True else list(want or [])
    sizes = {r["file"]: int(r.get("bytes") or 0) for r in rows}
    for name in names:
        have = local / "spool" / name
        if have.is_file() and have.stat().st_size == sizes.get(name, -1):
            continue
        got, why = _get(modal, volume, f"run/spool/{name}", str(have), timeout=3600)
        if got != 0:
            code, err = got, why
    return code, err


def terminate(modal: str, name: str) -> int:
    """Stop the run and leave nothing behind: once Modal agrees the app is stopped, bring back what the run
    recorded, delete its volume, and close a launch record that a killed launch job left saying "training". A
    volume whose records could not be copied is kept, since they exist nowhere else."""
    from .index import state_dir
    stopped, how = stop_app(modal, name)
    if not stopped:
        print(f"{name}: {how}. Its volume was left as it is", flush=True)
        return 1
    local = state_dir() / "rented" / name
    try:
        plan = json.loads((local / "launch-plan.json").read_text())
    except (OSError, ValueError):
        plan = None
    listed = subprocess.run([modal, "volume", "list", "--json"], capture_output=True, text=True)
    there = name in [v.get("name") for v in (json.loads(listed.stdout or "[]") if listed.returncode == 0 else [])]
    kept = "it had no volume left"
    if there:
        rc, err = (0, "") if plan is None else fetch(modal, name, local, tuple((plan.get("deliver") or {}).get("files", ())),
                                                    mirror.policy(plan.get("weights")), final=True, follow=bool(plan.get("follow")))
        if plan is None:
            kept = "its volume was kept: this machine has no plan for that name, so its records were not copied"
        elif rc != 0 and "No such file" not in err and "not found" not in err:
            kept = f"its volume was kept: the records could not be copied ({err[-120:]})"
        else:
            gone = subprocess.run([modal, "volume", "delete", name, "--yes"], capture_output=True, text=True)
            kept = "its records were copied here and its volume deleted" if gone.returncode == 0 else "its volume could not be deleted"
    closed = mirror.close_record(local, how + "; " + kept)
    print(f"{name}: {how}; {kept}" + ("; the launch record now says how it ended" if closed else ""), flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    modal = os.environ.get("REEL_MODAL", "modal")
    if argv and argv[0] == "--terminate":
        return terminate(modal, argv[1])
    plan = json.loads(Path(argv[0]).read_text())
    local, name = Path(plan["local_run_dir"]), plan["cluster"]
    from . import preflight as _pf
    pf_doc = plan.get("preflight") if isinstance(plan.get("preflight"), dict) else {}
    smoke_rec = _pf.smoke_summary(pf_doc.get("smoke"), preflight_skipped=bool(pf_doc.get("skipped")))
    status = {"format": "reel.launch/1", "cluster": name, "cloud": "modal", "gpu": plan["gpu"],
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None, "ending": None,
              "teardown": None, "rentguard": "not installed here; Modal's own timeout and this job's limits apply",
              "smoke": smoke_rec}
    stopping = {"now": False}

    def write():
        tmp = local / "launch.json.tmp"
        tmp.write_text(json.dumps(status, indent=1) + "\n")
        os.replace(tmp, local / "launch.json")

    def stop(signum, frame):
        stopping["now"] = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    write()
    code, child = 1, None
    try:
        child = subprocess.Popen([modal, "run", str(local / "modal_app.py") + "::main"], stdin=subprocess.DEVNULL,
                                 stdout=open(local / "remote-job.log", "ab"), stderr=subprocess.STDOUT)
        status.update(state="training", training_unix=time.time())
        rg = os.environ.get("REEL_RENTGUARD")
        if rg and rg != "off":                                   # the guard, in processes of its own
            started = subprocess.run([rg, "start", "--provider", "modal", f"--rental={name}", "--budget", str(plan["budget_usd"]),
                                      "--max-minutes", str(int(plan["max_hours"] * 60) + 5), "--rate", str(plan["usd_per_hour"]),
                                      "--no-streams"], capture_output=True, text=True, env={**os.environ, "RENTGUARD_MODAL": modal})
            lines = (started.stdout or "").strip().splitlines()
            try:
                rec = json.loads(lines[-1]) if lines else {}
            except ValueError:
                rec = {}
            status["rentguard"] = "watching" if started.returncode == 0 else f"did not start: {(started.stderr or started.stdout)[-200:]}"
            if rec.get("directory"):
                status.update(rentguard_watch_dir=rec["directory"], rentguard_rental_id=name)
        write()
        last, settled, every = None, 0, float(plan.get("copy_every_s", 20.0))
        by_exit, outputs = plan.get("until") == "exit", tuple((plan.get("deliver") or {}).get("files", ()))
        how, following = mirror.policy(plan.get("weights")), bool(plan.get("follow"))
        while status["ending"] is None:
            rc, err = fetch(modal, name, local, outputs, how, follow=following)
            now = mirror.fingerprint(local)
            print(f"{time.strftime('%H:%M:%S')} volume get exit {rc}, {len(now)} files" + (f", {err}" if rc else ""), flush=True)
            settled = settled + 1 if (now == last and rc == 0) else 0
            last = now
            hours = (time.time() - status["started_unix"]) / 3600
            status["estimated_usd"] = round(hours * plan["usd_per_hour"], 4)
            write()
            recorded = None if by_exit else mirror.state(local)
            if recorded in ("finished", "aborted") and settled >= 1:
                status["ending"] = f"the run's record says {recorded}"
            elif stopping["now"]:
                status["ending"] = "cancelled"
            elif hours >= plan["max_hours"]:
                status["ending"] = f"max_hours ({plan['max_hours']}) reached"
            elif status["estimated_usd"] >= plan["budget_usd"]:
                status["ending"] = f"the estimated spend reached the budget of ${plan['budget_usd']}"
            elif child.poll() is not None and recorded not in ("finished", "aborted"):
                fetch(modal, name, local, outputs, how, follow=following)   # it may have finished just now
                if by_exit:
                    status["ending"] = f"the function ended (exit {child.returncode})"
                elif mirror.state(local) not in ("finished", "aborted"):
                    status["ending"] = f"the function ended (exit {child.returncode}) without a finished run"
            else:
                time.sleep(every)
        fetch(modal, name, local, outputs, how, final=True, follow=following)
        if plan.get("deliver"):                                  # a probe of a run already here
            ok = child.poll() == 0
            status["delivered"] = mirror.deliver(plan, local) if ok else []
            finished = ok and "run.json" in status["delivered"]
        else:
            finished, note = mirror.outcome(local, child.poll() == 0, bool(plan.get("record_expected")))
            if note:
                status["note"] = note
            status["probed"] = (local / "run.json").is_file()
            status["snapshots_here"] = len(list((local / "spool").glob("*.safetensors")))
        status["state"] = "done" if finished else "stopped"
        code = 0 if finished else 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
        try:
            # Modal's output is written straight into the log as it arrives, so a passed key a script printed is in
            # that file while the run goes on; it is taken out here, once the run is over.
            log = local / "remote-job.log"
            log.write_text(mirror.scrub(log.read_text(errors="replace"), plan.get("pass_env")))
        except OSError:
            pass
        stopped, how = stop_app(modal, name, wait_s=float(plan.get("stop_wait_s", 240.0)), every=float(plan.get("stop_every_s", 5.0)))
        status["teardown"] = how
        if stopped:                                              # a volume deleted under a live function makes it restart
            gone = subprocess.run([modal, "volume", "delete", name, "--yes"], capture_output=True, text=True)
            if gone.returncode != 0:
                status["teardown"] += "; its volume was not deleted"
        else:
            status["teardown"] += "; its volume was kept. Stop it at modal.com or with terminate"
        hours = (time.time() - status["started_unix"]) / 3600
        status.update(ended_unix=time.time(), estimated_usd=round(hours * plan["usd_per_hour"], 4))
        if status["state"] in ("launching", "training"):
            status["state"] = "failed"
        write()
        track.at_end(local, plan, status, write)
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
