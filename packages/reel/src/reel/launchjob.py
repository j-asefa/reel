"""Drives one rented training run from this machine: launch, copy the records back, tear down.

    python -m reel.launchjob PLAN.json

The machine is torn down in every ending this process lives to see: the run finished, ``max_hours`` passed, the
estimated spend reached the budget, the launch failed, or this job was cancelled. If this process is itself killed
outright, the rental's own limits still apply (the run is under ``timeout`` and the cluster is launched with
autodown when idle), and ``terminate`` tears it down by name.

``launch.json`` in the run directory says what happened, and is rewritten as it goes.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import mirror, track

GUARDED = ("lambda",)        # the providers `rentguard attach` can watch
GONE = "the machine is gone: it was torn down from outside this job (terminate, or the provider)"


def rentguard_bin(sky: str = ""):
    """rentguard's command: REEL_RENTGUARD (or "off" for none), the PATH, beside this Python (reel installs
    rentguard with itself), the installer's tools folder, or beside `sky`."""
    import shutil
    import sys
    if os.environ.get("REEL_RENTGUARD") == "off":
        return None
    named = os.environ.get("REEL_RENTGUARD") or shutil.which("rentguard")
    if named:
        return named
    spots = [Path(sys.executable).parent, Path("~/.reel/tools/bin").expanduser()]
    if os.sep in (sky or ""):
        spots.append(Path(sky).expanduser().resolve().parent)
    for folder in spots:
        if (folder / "rentguard").exists():
            return str(folder / "rentguard")
    return None


def rentguard_watch(cluster: str):
    """``(directory, status)`` of rentguard's watch of this cluster's machine, or ``(None, None)``. rentguard names
    a watch by the provider's rental id; its status carries the machine's name, which starts with the cluster's."""
    home = Path(os.environ.get("RENTGUARD_HOME") or "~/.local/state/rentguard").expanduser() / "watches"
    try:
        found = sorted(home.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    except OSError:
        return None, None
    for path in found:
        try:
            status = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if str(status.get("name") or "").startswith(cluster):
            return str(path.parent), status
    return None, None


def slurm_logs(cluster: str, local: Path) -> str:
    """What the setup and the job printed, from the log files SkyPilot keeps in the launch's home on the cluster."""
    kept = local / "remote-logs"
    code, err = mirror.rsync(f"{cluster}:.sky_clusters/{cluster}-*/sky_logs/*/tasks", kept, True, timeout=120)
    if code != 0:
        return f"\n(the job's log files could not be copied from the cluster: {err})\n"
    return "".join(f"\n== {p.name}\n{p.read_text(errors='replace')}" for p in sorted(kept.glob("*.log")))


def main(argv=None) -> int:
    plan = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    sky = os.environ.get("REEL_SKY", "sky")
    local, cluster = Path(plan["local_run_dir"]), plan["cluster"]
    status = {"format": "reel.launch/1", "cluster": cluster, "cloud": plan["cloud"], "gpu": plan["gpu"],
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None,
              "ending": None, "teardown": None}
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
    code = 1
    guard = None
    try:
        # rentguard watches the machine from here, in processes of its own that outlive this one: if this job is
        # killed, the owner's limits in rentguard's configuration still end the rental. It is started before the
        # launch so the minutes a machine spends booting are watched too.
        rg = rentguard_bin(sky)
        if rg and str(plan["cloud"]).lower() in GUARDED:
            keys = sorted(Path("~/.sky/clients").expanduser().glob("*/ssh/sky-key"), key=lambda p: p.stat().st_mtime)
            # The loop ends itself once the cluster's machine is gone, or if none ever appears: it must not go on
            # asking the provider for this name after a launch job that was killed could no longer stop it.
            cmd = [rg, "attach", "--provider", str(plan["cloud"]).lower(), "--name-prefix", cluster, "--every", "20",
                   "--until-gone", "--give-up-after", str(round(float(plan["max_hours"]) * 60 + 15, 1)),
                   "--follow", "~/sky_logs/*/tasks/*.log"] + (["--key", str(keys[-1])] if keys else [])
            guard = subprocess.Popen(cmd, stdout=open(local / "rentguard-attach.log", "ab"), stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            status["rentguard"] = "attaching"
        elif plan.get("infra"):                                 # a Slurm cluster of the owner's: there is no rental
            status["rentguard"] = (f"nothing is rented on Slurm; the allocation's own time limit ({plan.get('slurm_time')}) "
                                   "ends it if this job cannot")
        else:
            status["rentguard"] = ("not installed here" if not rg else
                                   f"rentguard cannot attach to {plan['cloud']} rentals; only this job's limits apply")
        write()
        down_when_idle = (["--down", "--idle-minutes-to-autostop", str(plan["idle_minutes_to_autodown"])]
                          if plan.get("autodown", True) else [])
        status["autodown"] = bool(down_when_idle)
        # Variables the caller asked to pass (a tracker's key, say): SkyPilot takes each value from this process's
        # environment and keeps it out of its logs. Only the names are in the plan.
        secrets = [x for name in plan.get("pass_env") or [] for x in ("--secret", name)]
        up = subprocess.run([sky, "launch", "-y", "-c", cluster, "--detach-run", *down_when_idle, *secrets,
                             str(local / "task.yaml")])
        if up.returncode != 0:
            status.update(state="failed", ending=f"sky launch exited {up.returncode}")
            return 1
        status.update(state="training", training_unix=time.time())
        write()

        def remote_job() -> str:
            """"active", "succeeded", "failed", "gone" or "unknown", from `sky queue`: has the job on the machine
            stopped by itself, and how? "gone": SkyPilot no longer knows the cluster, so something else tore it
            down (`terminate`, or the provider)."""
            try:
                out = subprocess.run([sky, "queue", cluster], capture_output=True, text=True, timeout=90)
            except (OSError, subprocess.SubprocessError):
                return "unknown"
            if "ClusterDoesNotExist" in (out.stdout or "") + (out.stderr or ""):
                return "gone"                                   # it says so with exit code 0 (SkyPilot 0.14.3)
            if out.returncode != 0:
                return "unknown"
            words = set(out.stdout.split())
            if words & {"RUNNING", "PENDING", "SETTING_UP", "INIT"}:
                return "active"
            if words & {"FAILED", "FAILED_SETUP", "FAILED_DRIVER", "CANCELLED"}:
                return "failed"
            return "succeeded" if "SUCCEEDED" in words else "unknown"

        # A probe's job is over when its command exits: the record it was given already says the run finished.
        by_exit, skip = plan.get("until") == "exit", tuple(plan.get("exclude") or ())

        def over():
            hours = (time.time() - status["started_unix"]) / 3600
            status["estimated_usd"] = round(hours * plan["usd_per_hour"], 4)
            watched = None
            if guard is not None:
                where, watched = rentguard_watch(cluster)
                if where:
                    status.update(rentguard="watching", rentguard_watch_dir=where, rentguard_rental_id=watched.get("rental_id"))
                elif guard.poll() not in (None, 0):             # it never attached: say so instead of "attaching" for ever
                    status["rentguard"] = (f"rentguard attach exited {guard.returncode} without watching the machine "
                                           "(see rentguard-attach.log); only this job's limits apply")
            write()
            if watched and watched.get("phase") == "ended" and not stopping["now"]:
                # "rental_ended" is rentguard noticing that the rental is over, not ending it: seen on Lambda, where
                # `terminate` ended a run and this record said rentguard had
                status["ending"] = (GONE + "; rentguard saw the rental end" if watched.get("outcome") == "rental_ended"
                                    else f"rentguard ended the rental ({watched.get('outcome')})")
                return True
            if stopping["now"]:
                status["ending"] = "cancelled"
            elif hours >= plan["max_hours"]:
                status["ending"] = f"max_hours ({plan['max_hours']}) reached"
            elif status["estimated_usd"] >= plan["budget_usd"]:
                status["ending"] = f"the estimated spend reached the budget of ${plan['budget_usd']}"
            elif by_exit:
                result = remote_job()
                if result in ("succeeded", "failed"):
                    status.update(job_result=result, ending=f"the job on the machine {result}")
                elif result == "gone":
                    status["ending"] = GONE
            elif mirror.state(local) not in ("finished", "aborted"):
                result = remote_job()
                if result == "gone":
                    # Found by calling terminate on a real launch: this job went on "training" until max_hours,
                    # copying from a machine that was no longer there.
                    status["ending"] = GONE
                elif result in ("succeeded", "failed"):
                    # The job on the machine is over. Copy once more before judging: it may have finished just now.
                    mirror.copy(plan["remote"], local, plan.get("weights"))
                    if mirror.state(local) not in ("finished", "aborted"):
                        # it exited without closing a record: it failed in setup, or before training began
                        status["ending"] = "the job on the machine ended without a finished run"
            return status["ending"] is not None
        ended = mirror.loop(plan["remote"], local, float(plan.get("copy_every_s", 20.0)), plan.get("weights"),
                            plan["max_hours"] * 3600 + 600, stop=over, until_exit=by_exit, exclude=skip)
        if status["ending"] is None:
            status["ending"] = f"the run's record says {ended}" if ended in ("finished", "aborted") else f"copying ended: {ended}"
        mirror.copy(plan["remote"], local, plan.get("weights"), exclude=skip, final=True)   # one last copy before the machine goes
        if plan.get("deliver"):                                  # a probe of a run already here
            status["delivered"] = mirror.deliver(plan, local) if status.get("job_result") == "succeeded" else []
            ended = "finished" if "run.json" in status["delivered"] else "stopped"
        elif by_exit:                                            # a training run, with or without a probe after it
            finished, note = mirror.outcome(local, status.get("job_result") == "succeeded", bool(plan.get("record_expected")))
            if note:
                status["note"] = note
            ended = "finished" if finished else "stopped"
            status["probed"] = (local / "run.json").is_file()
            status["snapshots_here"] = len(list((local / "spool").glob("*.safetensors")))
        status["state"] = "done" if ended == "finished" else "stopped"
        code = 0 if ended == "finished" else 1
    finally:
        if guard is not None:                                   # the loop that looks for machines; its watches go on
            guard.terminate()
        try:                                                    # what the job on the machine printed, before it is gone
            logs = subprocess.run([sky, "logs", cluster, "--no-follow"], capture_output=True, text=True, timeout=180)
            text = (logs.stdout or "") + (logs.stderr or "")
            if plan.get("infra"):
                # On Slurm `sky logs --no-follow` prints nothing for a job that has ended (seen on SkyPilot 0.14.3),
                # and teardown removes the files: so read the job's own log files from the shared home.
                text += slurm_logs(cluster, local)
            (local / "remote-job.log").write_text(mirror.scrub(text, plan.get("pass_env")))
        except (OSError, subprocess.SubprocessError) as e:
            (local / "remote-job.log").write_text(f"could not fetch the job's log: {e}\n")
        for attempt in range(3):
            down = subprocess.run([sky, "down", "-y", cluster])
            status["teardown"] = "ok" if down.returncode == 0 else f"sky down exited {down.returncode} (attempt {attempt + 1})"
            if down.returncode == 0:
                break
            time.sleep(10)
        hours = (time.time() - status["started_unix"]) / 3600
        status.update(ended_unix=time.time(), estimated_usd=round(hours * plan["usd_per_hour"], 4))
        if status["state"] in ("launching", "training"):
            status["state"] = "failed"
        write()
        track.at_end(local, plan, status, write)                # the record and the machine half, to the team's tracker
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
