"""Drives one training run on Modal, which SkyPilot does not cover: start it, copy the records back, stop it.

    python -m reel.modaljob PLAN.json

The run happens in a Modal function with the platform's own `timeout`, which ends it at `max_hours` whatever
happens to this process. The run directory lives on a Modal volume that the function commits every few seconds,
and this job downloads it in a loop. `launch.json` in the run directory says what happened.

    python -m reel.modaljob --terminate NAME

stops the app of that name. An app started by `modal run` has no name Modal can stop it by, only an id, so ending one
means finding its id in `modal app list` first. The first real runs showed what skipping that costs: `modal app
stop NAME` failed, the container trained on for three and a half minutes until Modal noticed the client was gone,
and the launch record said the teardown was fine. ``stop_app`` therefore reports "ok" only once Modal lists the app as
stopped with no container.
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
SCRIPT, ARGS = {script!r}, {args!r}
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
    job = subprocess.Popen([sys.executable, SCRIPT, *ARGS], cwd="/root/work", env=env)
    while job.poll() is None:                 # commit as it goes, so the launcher can read the run while it trains
        time.sleep(10)
        vol.commit()
    vol.commit()
    if job.returncode:
        raise SystemExit(job.returncode)
'''


def app_source(plan: dict) -> str:
    return APP.format(name=plan["cluster"], gpu=plan["gpu"].split(":")[0], timeout=int(plan["max_hours"] * 3600),
                      script=plan["script"], args=[str(a) for a in plan["args"]], python=environment.PYTHON,
                      uv=environment.UV, lock=plan["environment_lock"],
                      install=environment.INSTALL + " --system -r /root/reel_environment.lock",
                      circuitreel=plan["circuitreel_src"], workdir=plan["workdir"])


def _listed(modal: str, what: str) -> list[dict]:
    out = subprocess.run([modal, what, "list", "--json"], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"modal {what} list exited {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
    return json.loads(out.stdout or "[]")


def live(modal: str, name: str) -> tuple[list[dict], int]:
    """The apps of this name that Modal does not list as stopped, and how many containers they have."""
    apps = [a for a in _listed(modal, "app") if a.get("description") == name and a.get("state") != "stopped"]
    ids = {a.get("app_id") for a in apps}
    return apps, sum(1 for c in _listed(modal, "container") if c.get("app_id") in ids or c.get("app_name") == name)


def stop_app(modal: str, name: str, wait_s: float = 240.0, every: float = 5.0) -> tuple[bool, str]:
    """Stop every app of this name, by id, and wait until Modal lists none of them alive and no container.
    ``(stopped, what happened)``. Safe to repeat; it never starts anything."""
    deadline, said = time.time() + wait_s, []
    asked = set()
    while True:
        try:
            apps, boxes = live(modal, name)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
            apps, boxes = None, None
            said.append(f"could not ask Modal what is running: {e}")
        if apps is not None:
            for a in apps:
                if a.get("app_id") and a["app_id"] not in asked:
                    asked.add(a["app_id"])
                    out = subprocess.run([modal, "app", "stop", "-y", a["app_id"]], capture_output=True, text=True, timeout=120)
                    if out.returncode != 0:
                        said.append(f"modal app stop {a['app_id']} exited {out.returncode}: {(out.stderr or out.stdout).strip()[-160:]}")
            if not apps and not boxes:
                return True, "ok" if asked else "ok: Modal listed no live app of this name"
        if time.time() >= deadline:
            left = "unknown" if apps is None else f"{len(apps)} app(s) not stopped, {boxes} container(s)"
            return False, f"NOT confirmed stopped after {int(wait_s)} s ({left})" + ("; " + "; ".join(said[-2:]) if said else "")
        time.sleep(every)


def fetch(modal: str, volume: str, local: Path) -> tuple[int, str]:
    """Download the volume's run directory and lay its ``spool`` over the local one. Where `modal volume get` puts
    a directory is not relied on: the spool is found wherever it landed."""
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([modal, "volume", "get", "--force", volume, "run", tmp], capture_output=True, text=True,
                             timeout=600)
        found = [p.parent for name in ("spool.json", "weights.json") for p in Path(tmp).rglob(name)]
        if found:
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
              "teardown": None, "rentguard": "rentguard does not watch Modal; Modal's own timeout and this job's limits apply"}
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
        last, settled, every = None, 0, float(plan.get("copy_every_s", 20.0))
        while status["ending"] is None:
            rc, err = fetch(modal, name, local)
            now = mirror.fingerprint(local)
            print(f"{time.strftime('%H:%M:%S')} volume get exit {rc}, {len(now)} files" + (f", {err}" if rc else ""), flush=True)
            settled = settled + 1 if (now == last and rc == 0) else 0
            last = now
            hours = (time.time() - status["started_unix"]) / 3600
            status["estimated_usd"] = round(hours * plan["usd_per_hour"], 4)
            write()
            recorded = mirror.state(local)
            if recorded in ("finished", "aborted") and settled >= 1:
                status["ending"] = f"the run's record says {recorded}"
            elif stopping["now"]:
                status["ending"] = "cancelled"
            elif hours >= plan["max_hours"]:
                status["ending"] = f"max_hours ({plan['max_hours']}) reached"
            elif status["estimated_usd"] >= plan["budget_usd"]:
                status["ending"] = f"the estimated spend reached the budget of ${plan['budget_usd']}"
            elif child.poll() is not None and recorded not in ("finished", "aborted"):
                fetch(modal, name, local)                       # it may have finished just now
                if mirror.state(local) not in ("finished", "aborted"):
                    status["ending"] = f"the function ended (exit {child.returncode}) without a finished run"
            else:
                time.sleep(every)
        fetch(modal, name, local)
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
