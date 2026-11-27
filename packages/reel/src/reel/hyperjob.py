"""Drives one training run on a Hyperbolic machine through Hyperbolic's own API: rent, upload, run, copy the
records back, terminate.

    python -m reel.hyperjob PLAN.json

SkyPilot 0.14.3 lists Hyperbolic but cannot launch on it (its calls get HTTP 404 from the current API, and its
catalogue price was a third of the real one), so this talks to ``/v2/on-demand`` directly.

A Hyperbolic machine never shuts itself down. Three things end this rental: this job, in every ending it lives to
see; rentguard, started here with the plan's budget and time limit, in processes of its own that outlive this one;
and ``terminate``. The rental is created at most once: it carries the cluster's name as its label, and a response
that is lost is settled by looking for that label, never by asking again.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import mirror

API = "https://api.hyperbolic.ai"


class ApiError(RuntimeError):
    pass


def token() -> str:
    found = os.environ.get("HYPERBOLIC_API_KEY") or os.environ.get("HYPERBOLIC_API_TOKEN")
    if not found:
        try:
            found = Path("~/.hyperbolic/api_key").expanduser().read_text().strip()
        except OSError as e:
            raise ApiError("no Hyperbolic key: set HYPERBOLIC_API_KEY or put it in ~/.hyperbolic/api_key") from e
    return found


def call(path: str, method: str = "GET", body=None, timeout: float = 30.0):
    base = os.environ.get("REEL_HYPERBOLIC_API", API).rstrip("/")
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + token(), "Content-Type": "application/json",
                                          "User-Agent": "reel"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise ApiError(f"{method} {path}: HTTP {e.code} {e.read()[:300].decode(errors='replace')}") from e
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise ApiError(f"{method} {path}: {type(e).__name__}: {e}") from e


def options() -> list[dict]:
    """What can be rented now, with real prices. Reading it costs nothing."""
    return [{"gpu": o["gpuType"], "count": o["gpuCount"], "region": o["region"], "usd_per_hour": o["costPerHourCents"] / 100}
            for o in call("/v2/on-demand/rental-options") if o.get("enabled") and o.get("machineType") == "virtual-machine"]


def key_id(public_key_file: Path) -> int:
    """The saved Hyperbolic key that matches a local public key file, so the machine is certain to accept ours."""
    mine = public_key_file.read_text().split()[1]
    saved = call("/v2/ssh-keys")
    for k in (saved.get("keys") or saved.get("items") or []) if isinstance(saved, dict) else saved:
        if mine in (k.get("publicKey") or ""):
            return int(k["id"])
    raise ApiError(f"{public_key_file} is not one of the SSH keys saved on the Hyperbolic account; add it there first")


def by_label(label: str):
    for r in call("/v2/on-demand/rentals/active").get("items", []):
        if r.get("label") == label:
            return r
    return None


def ssh_base(plan: dict, endpoint: dict) -> list[str]:
    ssh = os.environ.get("REEL_SSH", "ssh")
    return [ssh, "-p", str(endpoint.get("port") or 22), "-i", plan["ssh_key"], "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={plan['local_run_dir']}/known_hosts",
            f"{endpoint.get('user') or 'root'}@{endpoint['host']}"]


def terminate(label: str) -> int:
    """End the rental labelled ``label``, if there is one. Safe to repeat."""
    found = by_label(label)
    if found is None:
        print(f"no active Hyperbolic rental is labelled {label}", flush=True)
        return 0
    call("/v2/on-demand/rentals/terminate", "POST", {"rentalId": found["rentalId"], "reason": "reel: terminate"})
    for _ in range(8):
        time.sleep(10)
        if by_label(label) is None:
            print(f"terminated {found['rentalId']} ({label})", flush=True)
            return 0
    print(f"{found['rentalId']} ({label}) is still listed as active", flush=True)
    return 1


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv and argv[0] == "--terminate":
        return terminate(argv[1])
    plan = json.loads(Path(argv[0]).read_text())
    local, label = Path(plan["local_run_dir"]), plan["cluster"]
    status = {"format": "reel.launch/1", "cluster": label, "cloud": "hyperbolic", "gpu": plan["gpu"],
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None, "ending": None,
              "teardown": None, "rental_id": None, "autodown": False, "rentguard": None}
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

    def spent() -> float:
        billed_from = status.get("rented_unix") or status["started_unix"]
        status["estimated_usd"] = round((time.time() - billed_from) / 3600 * plan["usd_per_hour"], 4)
        return status["estimated_usd"]

    def over() -> bool:
        spent()
        hours = (time.time() - status["started_unix"]) / 3600
        if stopping["now"]:
            status["ending"] = "cancelled"
        elif hours >= plan["max_hours"]:
            status["ending"] = f"max_hours ({plan['max_hours']}) reached"
        elif status["estimated_usd"] >= plan["budget_usd"]:
            status["ending"] = f"the estimated spend reached the budget of ${plan['budget_usd']}"
        write()
        return status["ending"] is not None

    code, rental_id, remote = 1, None, None
    try:
        # ---- rent, at most once
        rental = by_label(label)
        if rental is None:
            try:
                rental = call("/v2/on-demand/rentals", "POST", {
                    "rentalType": "virtual-machine", "gpuCount": plan["gpu_count"], "gpuType": plan["gpu_type"],
                    "region": plan["region"], "label": label, "sshPublicKeyId": plan["ssh_public_key_id"]}, timeout=120)
            except ApiError as e:
                print(f"the request to rent failed or went unanswered ({e}); looking for a rental labelled {label}", flush=True)
                for _ in range(6):                               # did it go through anyway? never ask twice
                    time.sleep(10)
                    try:
                        rental = by_label(label)
                    except ApiError:
                        rental = None
                    if rental:
                        break
                if rental is None:
                    status.update(state="failed", ending=f"could not rent: {e}")
                    return 1
        rental_id = rental["rentalId"]
        status.update(rental_id=rental_id, rented_unix=time.time())
        write()
        print(f"rented {rental_id} ({label})", flush=True)

        # ---- rentguard, with this plan's limits, in processes of its own
        rg = os.environ.get("REEL_RENTGUARD")
        if rg and rg != "off":
            started = subprocess.run([rg, "start", "--provider", "hyperbolic", "--rental", rental_id, "--key", plan["ssh_key"],
                                      "--budget", str(plan["budget_usd"]), "--max-minutes", str(int(plan["max_hours"] * 60) + 5),
                                      "--rate", str(plan["usd_per_hour"]), "--follow", "~/reel_job.log"],
                                     capture_output=True, text=True, env={**os.environ, "HYPERBOLIC_API_TOKEN": token()})
            out = (started.stdout or "").strip().splitlines()
            try:
                rec = json.loads(out[-1]) if out else {}
            except ValueError:
                rec = {}
            status["rentguard"] = "watching" if started.returncode == 0 else f"did not start: {(started.stderr or started.stdout)[-200:]}"
            if rec.get("directory"):
                status.update(rentguard_watch_dir=rec["directory"], rentguard_rental_id=rental_id)
        else:
            status["rentguard"] = "not installed here; only this job's limits apply, and the machine never shuts itself down"
        write()

        # ---- wait for the machine to answer
        endpoint = None
        while not over():
            try:
                r = call(f"/v2/on-demand/rental?rentalId={rental_id}").get("rental") or {}
            except ApiError as e:
                print(f"status: {e}", flush=True)
                r = {}
            ep = (r.get("sshEndpoints") or [{}])[0]
            if ep.get("host"):
                probe = subprocess.run(ssh_base(plan, ep) + ["true"], capture_output=True, text=True)
                if probe.returncode == 0:
                    endpoint = ep
                    break
            time.sleep(float(plan.get("copy_every_s", 20.0)) / 2)
        if endpoint is None:
            return 1
        ssh = ssh_base(plan, endpoint)
        remote = f"{endpoint.get('user') or 'root'}@{endpoint['host']}"
        rsh = " ".join(shlex.quote(x) for x in ssh[:-1])
        print(f"the machine answers at {remote}", flush=True)

        # ---- upload the script's folder and circuitreel, write the job, start it detached
        for src, dst in ((plan["workdir"], "reel_work"), (plan["circuitreel_src"], "reel_pkgs/circuitreel")):
            subprocess.run(ssh + [f"mkdir -p ~/{dst}"], check=True)
            up = subprocess.run(["rsync", "-az", "--timeout=60", "-e", rsh, "--exclude", "__pycache__", "--exclude", ".git",
                                 "--exclude", "trainer/", "--exclude", "job-*", "--exclude", "*.lock",
                                 str(src).rstrip("/") + "/", f"{remote}:{dst}/"])
            if up.returncode != 0:
                status["ending"] = f"could not upload {src} (rsync exit {up.returncode})"
                return 1
        job = "set -e\n" + plan["setup"] + "\ncd ~/reel_work\n" + plan["run"] + "\n"
        subprocess.run(ssh + ["cat > ~/reel_job.sh"], input=job, text=True, check=True)
        subprocess.run(ssh + ["rm -f ~/reel_job.exit; (setsid bash -c 'bash ~/reel_job.sh > ~/reel_job.log 2>&1; echo $? > ~/reel_job.exit' "
                              "< /dev/null > /dev/null 2>&1 &)"], check=True)
        status.update(state="training", training_unix=time.time())
        write()

        # ---- copy the run back until it ends
        last, settled, every = None, 0, float(plan.get("copy_every_s", 20.0))
        # A probe's job is over when its command exits: the record it was given already says the run finished.
        by_exit, skip, exit_code = plan.get("until") == "exit", tuple(plan.get("exclude") or ()), None
        while status["ending"] is None:
            rc, err = mirror.rsync(f"{remote}:reel_run", local, bool(plan.get("weights")), ssh=rsh, exclude=skip)
            now = mirror.fingerprint(local)
            print(f"{time.strftime('%H:%M:%S')} rsync exit {rc}, {len(now)} files" + (f", {err[-120:]}" if rc else ""), flush=True)
            settled = settled + 1 if (now == last and rc == 0) else 0
            last = now
            recorded = None if by_exit else mirror.state(local)
            if recorded in ("finished", "aborted") and settled >= 1:
                status["ending"] = f"the run's record says {recorded}"
            elif over():
                pass
            else:
                done = subprocess.run(ssh + ["cat ~/reel_job.exit 2>/dev/null"], capture_output=True, text=True)
                if done.returncode == 0 and done.stdout.strip() and recorded not in ("finished", "aborted"):
                    mirror.rsync(f"{remote}:reel_run", local, bool(plan.get("weights")), ssh=rsh, exclude=skip)   # it may have finished just now
                    if by_exit:
                        exit_code = done.stdout.strip()
                        status["ending"] = f"the job on the machine ended (exit {exit_code})"
                    elif mirror.state(local) not in ("finished", "aborted"):
                        status["ending"] = f"the job on the machine ended (exit {done.stdout.strip()}) without a finished run"
                else:
                    time.sleep(every)
        mirror.rsync(f"{remote}:reel_run", local, bool(plan.get("weights")), ssh=rsh, exclude=skip)
        if by_exit:
            status["delivered"] = mirror.deliver(plan, local) if exit_code == "0" else []
            finished = exit_code == "0" and "run.json" in status["delivered"]
        else:
            finished = mirror.state(local) == "finished"
        status["state"] = "done" if finished else "stopped"
        code = 0 if finished else 1
    except (ApiError, subprocess.CalledProcessError, OSError) as e:
        status["ending"] = status["ending"] or f"{type(e).__name__}: {e}"
    finally:
        if remote is not None:                                   # what the job printed, before the machine is gone
            try:
                log = subprocess.run(ssh_base(plan, endpoint) + ["tail -c 200000 ~/reel_job.log"], capture_output=True, text=True, timeout=60)
                (local / "remote-job.log").write_text(log.stdout or "")
            except (OSError, subprocess.SubprocessError):
                pass
        if rental_id is None:
            try:                                                 # a rental we never heard about must not be left running
                found = by_label(label)
                rental_id = found["rentalId"] if found else None
                status["rental_id"] = rental_id
            except ApiError:
                pass
        if rental_id is None:
            status["teardown"] = "nothing was rented"
        else:
            for attempt in range(4):
                try:
                    call("/v2/on-demand/rentals/terminate", "POST", {"rentalId": rental_id, "reason": "reel: " + str(status["ending"])[:80]})
                except ApiError as e:
                    status["teardown"] = f"terminate failed (attempt {attempt + 1}): {e}"
                try:
                    if by_label(label) is None:
                        status["teardown"] = "ok"
                        break
                    status["teardown"] = f"still listed as active after terminate (attempt {attempt + 1})"
                except ApiError as e:
                    status["teardown"] = f"could not confirm the rental ended: {e}"
                time.sleep(15)
        spent()
        status["ended_unix"] = time.time()
        if status["state"] in ("launching", "training"):
            status["state"] = "failed"
        write()
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
