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
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import environment, mirror

APP = '''"""Written by reel for one run. Do not edit: it is rewritten for every launch."""
import os
import subprocess
import sys
import time

import modal

NAME, GPU, TIMEOUT = {name!r}, {gpu!r}, {timeout!r}
SCRIPT, ARGS, COMMAND = {script!r}, {args!r}, {command!r}
app = modal.App(NAME)
vol = modal.Volume.from_name(NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version={python!r})          # every package pinned: reel/environment.lock
         .apt_install("gcc", "libc6-dev")                           # torch compiles a C helper for some GPU kernels
         .pip_install("uv=={uv}")
         .add_local_file({lock!r}, "/root/reel_environment.lock", copy=True)
         .run_commands({install!r})
         .add_local_dir({circuitreel!r}, "/root/reel_pkgs/circuitreel")
         .add_local_dir({workdir!r}, "/root/work"))


@app.function(image=image, gpu=GPU, timeout=TIMEOUT, volumes={{"/vol": vol}})
def train():
    import torch
    print("torch", torch.__version__, "sees a GPU:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("reel: torch cannot see the GPU in this container; not training")
    env = dict(os.environ, PYTHONPATH="/root/reel_pkgs", REEL_RUN_DIR="/vol/run", CIRCUITREEL_RENTAL="modal:" + NAME,
               TOKENIZERS_PARALLELISM="false")
    job = subprocess.Popen(COMMAND or [sys.executable, SCRIPT, *ARGS], cwd="/root/work", env=env)
    while job.poll() is None:                 # commit as it goes, so the launcher can read the run while it trains
        time.sleep(10)
        vol.commit()
    vol.commit()
    if job.returncode:
        raise SystemExit(job.returncode)
'''


def app_source(plan: dict) -> str:
    return APP.format(name=plan["cluster"], gpu=plan["gpu"].split(":")[0],
                      timeout=int(plan.get("function_timeout_s") or plan["max_hours"] * 3600),
                      script=plan["script"], args=[str(a) for a in plan["args"]], command=plan.get("command"),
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


def fetch(modal: str, volume: str, local: Path, outputs: tuple = ()) -> tuple[int, str]:
    """Download the volume's run directory and lay its ``spool`` over the local one. Where `modal volume get` puts
    a directory is not relied on: the spool is found wherever it landed. With ``outputs`` (a probe's files) only
    those are taken, from beside the spool."""
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([modal, "volume", "get", "--force", volume, "run", tmp], capture_output=True, text=True,
                             timeout=600)
        found = [p.parent for name in ("spool.json", "weights.json") for p in Path(tmp).rglob(name)]
        if found and outputs:
            for name in outputs:
                if (found[0].parent / name).is_file():
                    shutil.copy2(found[0].parent / name, local / name)
        elif found:
            shutil.copytree(found[0], local / "spool", dirs_exist_ok=True)
        return out.returncode, (out.stderr or "").strip()[-300:]


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    modal = os.environ.get("REEL_MODAL", "modal")
    if argv and argv[0] == "--terminate":
        stopped, how = stop_app(modal, argv[1])
        print(f"{argv[1]}: {how}. Its volume, if it still exists, was left: it holds the run's record", flush=True)
        return 0 if stopped else 1
    plan = json.loads(Path(argv[0]).read_text())
    local, name = Path(plan["local_run_dir"]), plan["cluster"]
    status = {"format": "reel.launch/1", "cluster": name, "cloud": "modal", "gpu": plan["gpu"],
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None, "ending": None,
              "teardown": None, "rentguard": "not installed here; Modal's own timeout and this job's limits apply"}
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
        child = subprocess.Popen([modal, "run", str(local / "modal_app.py") + "::train"], stdin=subprocess.DEVNULL,
                                 stdout=open(local / "remote-job.log", "ab"), stderr=subprocess.STDOUT)
        status.update(state="training", training_unix=time.time())
        rg = os.environ.get("REEL_RENTGUARD")
        if rg and rg != "off":                                   # the guard, in processes of its own
            started = subprocess.run([rg, "start", "--provider", "modal", "--rental", name, "--budget", str(plan["budget_usd"]),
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
        while status["ending"] is None:
            rc, err = fetch(modal, name, local, outputs)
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
                fetch(modal, name, local, outputs)              # it may have finished just now
                if by_exit:
                    status["ending"] = f"the function ended (exit {child.returncode})"
                elif mirror.state(local) not in ("finished", "aborted"):
                    status["ending"] = f"the function ended (exit {child.returncode}) without a finished run"
            else:
                time.sleep(every)
        fetch(modal, name, local, outputs)
        if by_exit:
            ok = child.poll() == 0
            status["delivered"] = mirror.deliver(plan, local) if ok else []
            finished = ok and "run.json" in status["delivered"]
        else:
            finished = mirror.state(local) == "finished"
        status["state"] = "done" if finished else "stopped"
        code = 0 if finished else 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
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
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
