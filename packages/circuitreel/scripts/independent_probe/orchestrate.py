"""Unattended, resumable runner for the study's paid work. It does nothing until the owner has approved a ceiling.

    python orchestrate.py plan                              # print the machines and jobs (no rental)
    python orchestrate.py run --ceiling ceiling.json        # detach it: setsid nohup python orchestrate.py run ... &
    python orchestrate.py status

`ceiling.json` is {"usd": N, "minutes": M, "approved_by": "...", "approved_at": "..."} exactly as the owner approved it.
The runner never launches a machine that could take committed spend past `usd` or the wall-clock past `minutes`,
keeps every partial artifact and writes `INCOMPLETE` into the study state when it stops early.

Design (the reasons are the earlier studies' friction logs):
* plain `sky launch ... -i 10 --down` clusters named `st-<n>`, NOT managed jobs (a managed job's machine is gone seconds
  after success, leaving no room to verify results). rentguard's `attach --every ... --name-prefix st-` (run by the
  owner of this session) watches each instance within 10 s of Lambda listing it, with `--notify` appending to
  `notify.jsonl`; this script reads that file and acts on it (an agent turn cannot be woken by a shell command).
* each machine runs a list of (condition, seed) jobs with `machine_job.sh`; the first thing every job does is
  `envcheck` (exit 42 on a different GPU model, driver or torch build). A machine whose first job exits 42 is
  released at once (`sky down`, nothing to collect) and its jobs go back to the queue; mismatches are counted.
* a machine is ended only with `rentguard finish --require <every JOB_DONE>`: markers present, artifacts copied,
  remote and local SHA-256 inventories equal, then terminate, then wait for the provider to confirm.
* state is one JSON file written atomically after every transition, so a killed script resumes where it was.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spec  # noqa: E402

S = Path(os.environ.get("IP_STATE", Path.home() / ".ip-study"))
REPO = HERE.parents[1]
BIN = Path.home() / ".venvs" / "sky" / "bin"
KEY = next(iter(sorted((Path.home() / ".sky" / "clients").glob("*/ssh/sky-key"))), None)
NOTIFY = S / "notify.jsonl"
JOBS_PER_MACHINE = int(os.environ.get("IP_JOBS_PER_MACHINE", "3"))
MAX_AT_ONCE = int(os.environ.get("IP_MAX_AT_ONCE", "3"))
PRICE_PER_HOUR = 1.09                    # Lambda gpu_1x_a6000, API quote 2026-11-23
RENTAL_CAP_USD = 3.5                     # rentguard's per-rental budget limit (amendment E)
AUTODOWN_IDLE_MIN = 120                  # amendment H: SkyPilot autodown must not race collection (was 10)
MISSING_PASSES = 3                       # a recorded rental absent from the provider list this many passes: lost
LAUNCH_GIVE_UP_MIN = 25                  # no instance this long after `sky launch`: treat the launch as failed
TERMINATING_MIN = 20                     # Lambda's "terminating" state, assumed billed (measured: about 19 minutes)


def jobs() -> list:
    """The 60 primary runs, then the secondary lesion jobs that follow clean seeds 100-102 on the same machine."""
    out = [{"id": f"{c}-{s}", "condition": c, "seed": s} for s in spec.MAIN_SEEDS for c in spec.CONDITIONS]
    return out


def machines(job_list: list, per: int = JOBS_PER_MACHINE) -> list:
    """Batches of jobs for one machine. Clean seeds 100-102 are batched with their lesion job."""
    rows = []
    batch = []
    for j in job_list:
        batch.append(j["id"] + ("+lesion" if j["condition"] == "clean" and j["seed"] in spec.LESION_SEEDS else ""))
        if len(batch) == per:
            rows.append(batch)
            batch = []
    if batch:
        rows.append(batch)
    return rows


class State:
    def __init__(self, path: Path = S / "state.json"):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {"machines": {}, "done": [], "mismatches": 0,
                                                                     "spent_usd": 0.0, "started": time.time(), "status": "new"}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1))
        os.replace(tmp, self.path)


class Cloud:
    """The only place that touches SkyPilot / rentguard; replaced by a fake in tests."""

    def launch(self, name: str, job_ids: list) -> None:
        env = ["--env", f"JOBS={' '.join(job_ids)}", "--env", "JOB=scripts/independent_probe/machine_job.sh"]
        subprocess.Popen([str(BIN / "sky"), "launch", "-c", name, "--infra", f"lambda/{spec.GPU_REGION}",
                          "--instance-type", spec.GPU_INSTANCE, "-i", str(AUTODOWN_IDLE_MIN), "--down", "-y", "--detach-run",
                          "--workdir", str(REPO), *env, str(HERE / "sky_task.yaml")],
                         stdout=open(S / f"launch-{name}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)

    _listed = (0.0, [])

    def _list(self):
        """Lambda's instance list, fetched at most once a minute (amendment G: HTTP 429 at one call per machine per pass)."""
        from rentguard.providers import Lambda
        at, rows = self._listed
        if time.time() - at > 60:
            rows = Lambda().list()
            self._listed = (time.time(), rows)
        return rows

    def _rental(self, rental: str):
        """The cached provider row for `rental` (amendment H: no per-machine state call)."""
        for r in self._list():
            if r.rental_id == rental:
                return r
        return None

    def instance(self, name: str):
        """(id, state) of the Lambda instance whose name starts with `name`, or None."""
        for r in self._list():
            if (r.name or "").startswith(name + "-"):
                return r.rental_id, r.state
        return None

    def release(self, name: str) -> None:
        subprocess.run([str(BIN / "sky"), "down", "-y", name], capture_output=True)

    def finish(self, rental: str, markers: list, out: Path) -> int:
        cmd = [str(BIN / "rentguard"), "finish", "--provider", "lambda", "--rental", rental, "--key", str(KEY),
               "--source", "~/out", "--out", str(out)]
        for m in markers:
            cmd += ["--require", m]
        return subprocess.run(cmd, capture_output=True, text=True).returncode

    def _ssh(self, r, cmd: str, **kw):
        """SSH to a rental; on a changed host key (Lambda reuses IP addresses, so ~/.ssh/known_hosts can hold an
        earlier machine's key) forget that address and retry once (amendment I)."""
        from rentguard.streams import ssh_argv
        argv = ssh_argv(r.host, r.port, r.user or "ubuntu", str(KEY), cmd)
        res = subprocess.run(argv, capture_output=True, **kw)
        err = res.stderr if isinstance(res.stderr, str) else res.stderr.decode(errors="replace")
        if res.returncode == 255 and "Host key verification failed" in err:
            subprocess.run(["ssh-keygen", "-R", r.host], capture_output=True)
            res = subprocess.run(argv, capture_output=True, **kw)
        return res

    def remote_exists(self, rental: str, paths: list) -> list:
        """Which of `paths` (relative to ~/out) exist on the machine; [] when it cannot be reached."""
        from rentguard.streams import ssh_argv
        r = self._rental(rental)
        if not (r and r.host and r.state.lower() == "active"):
            return []
        cmd = "cd ~/out && for p in " + " ".join(paths) + '; do [ -e "$p" ] && echo "$p"; done; true'
        res = self._ssh(r, cmd, text=True, timeout=60)
        return res.stdout.split() if res.returncode == 0 else []

    def pull(self, rental: str, rel: str, out: Path) -> bool:
        """Copy ~/out/<rel> to out/<rel> without ending the machine and verify SHA-256 inventories (amendment E:
        a finished clean run is stored before the lesion job ends)."""
        import hashlib
        from rentguard.streams import ssh_argv
        r = self._rental(rental)
        if not (r and r.host and r.state.lower() == "active"):
            return False
        out.mkdir(parents=True, exist_ok=True)
        tar = self._ssh(r, f"cd ~/out && tar cf - {rel}", timeout=900)
        if tar.returncode != 0:
            return False
        subprocess.run(["tar", "xf", "-", "-C", str(out)], input=tar.stdout, check=True)
        inv = self._ssh(r, f"cd ~/out && find {rel} -type f | sort | xargs sha256sum", text=True, timeout=900)
        if inv.returncode != 0:
            return False
        want = {}
        for line in inv.stdout.splitlines():
            h, _, name = line.partition("  ")
            want[name] = h
        have = {}
        for name in want:
            p = out / name
            if p.is_file():
                have[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return want == have and bool(want)

    def markers_ready(self, rental: str, markers: list) -> bool:
        return set(markers) <= set(self.remote_exists(rental, markers))

    def mismatch(self, rental: str) -> bool:
        return "ip/ENV_MISMATCH" in self.remote_exists(rental, ["ip/ENV_MISMATCH"])


def events() -> list:
    return [json.loads(l) for l in NOTIFY.read_text().splitlines() if l.strip()] if NOTIFY.exists() else []


def committed_usd(d: dict, now_ts: float) -> float:
    """Money already spent plus what the machines still up could cost: each ended machine at its elapsed time and the
    terminating state, each live machine at the per-rental cap. Amendment F: the old code never added spend, so the
    ceiling was not enforced."""
    total = 0.0
    for m in d["machines"].values():
        if m["status"] in ("launching", "running"):
            total += RENTAL_CAP_USD
        elif m["status"] == "launch_failed":      # never rented
            continue
        else:
            minutes = max(0.0, (m.get("at", now_ts) - m["launched"]) / 60) + TERMINATING_MIN
            total += min(minutes / 60 * PRICE_PER_HOUR, RENTAL_CAP_USD)
    return total


def act(state: State, cloud: Cloud, ceiling: dict, now=time.time, sleep=time.sleep, tick=30) -> None:
    """One pass over the machines. Pure function of the state, the notify file and the cloud."""
    d = state.d
    hold = set(d.setdefault("hold", []))          # amendment H: jobs with an uncertain outcome wait for the owner
    queue = [j for j in jobs() if j["id"] not in d["done"] and j["id"] not in hold and not any(j["id"].split("+")[0] in m["jobs"]
                                                                       for m in d["machines"].values() if m["status"] in ("launching", "running"))]
    running = [m for m in d["machines"].values() if m["status"] in ("launching", "running")]
    if d["mismatches"] >= 5 and queue:
        d["status"] = "INCOMPLETE: five machines in a row did not match the frozen environment; ask the owner"
        state.save()
        return
    over_time = (now() - d["started"]) / 60 > ceiling["minutes"]
    d["spent_usd"] = round(committed_usd(d, now()), 2)
    over_money = d["spent_usd"] + RENTAL_CAP_USD > ceiling["usd"]
    if queue and (over_time or (over_money and not running)):
        d["status"] = "INCOMPLETE: stopped at the approved ceiling; partial artifacts kept"
    elif queue and not over_money and len(running) < MAX_AT_ONCE:      # over the money line with machines up: wait for them
        batch = machines(queue)[0]
        name = f"st-{len(d['machines']) + 1:02d}"
        ids = [b.split("+")[0] for b in batch]
        cloud.launch(name, ids)
        d["machines"][name] = {"jobs": ids, "status": "launching", "launched": now(), "rental": None}
        d["status"] = "running"
    for name, m in d["machines"].items():
        if m["status"] not in ("launching", "running"):
            continue
        inst = cloud.instance(name)
        if inst:
            m["rental"] = inst[0]
            m.pop("missing", None)
        elif m["rental"] is not None:
            m["missing"] = m.get("missing", 0) + 1
            if m["missing"] >= MISSING_PASSES:        # amendment H: the machine ended before it was collected
                m.update(status="lost_uncollected", at=now(), why="rental no longer listed by the provider before collection")
                d["hold"] = sorted(set(d.get("hold", [])) | set(m["jobs"]))
            continue
        elif m["rental"] is None and now() - m["launched"] > LAUNCH_GIVE_UP_MIN * 60:
            # amendment G: `sky launch` found no capacity and no instance ever appeared; free the slot, requeue the job
            m.update(status="launch_failed", at=m["launched"])
            continue
        for e in events():
            if m["rental"] and e.get("rental_id") == m["rental"] and e["kind"] in ("unreachable", "limit_reached", "not_confirmed"):
                m.update(status="failed", why=e["kind"], at=now())
        markers = [f"ip/{j}/JOB_DONE" for j in m["jobs"]]
        markers += [f"ip/lesion-{j.rsplit('-', 1)[1]}/JOB_DONE" for j in m["jobs"]
                    if j.startswith("clean-") and int(j.rsplit("-", 1)[1]) in spec.LESION_SEEDS]
        for j in m["jobs"]:                      # amendment E: store a finished clean run before its lesion job ends
            if (m["rental"] and m["status"] != "failed" and j.startswith("clean-") and int(j.rsplit("-", 1)[1]) in spec.LESION_SEEDS
                    and j not in m.setdefault("pulled", []) and cloud.markers_ready(m["rental"], [f"ip/{j}/JOB_DONE"])
                    and cloud.pull(m["rental"], f"ip/{j}", S / "early" / name)):
                m["pulled"].append(j)
        if m["rental"] and cloud.mismatch(m["rental"]):
            cloud.release(name)
            m.update(status="released_environment_mismatch", at=now())
            d["mismatches"] += 1
        elif m["rental"] and m["status"] != "failed" and cloud.markers_ready(m["rental"], markers):
            rc = cloud.finish(m["rental"], markers, S / "collected" / name)
            # rentguard finish exits 3 when the artifacts were copied and verified and shutdown was requested but the
            # provider had not reported it ended within the wait (Lambda's "terminating" state lasts many minutes). The
            # data is safe: count the jobs as done, keep the flag, and do not rent a second machine for them.
            m.update(status="finished" if rc == 0 else "finished_shutdown_unconfirmed" if rc == 3 else f"finish_exit_{rc}", at=now())
            if rc in (0, 3):
                d["done"] += m["jobs"]
            else:                                    # amendment H: copy failed or unverified; never rerun on its own
                d["hold"] = sorted(set(d.get("hold", [])) | set(m["jobs"]))
        if m["status"] == "failed":
            d["failed_machines"] = d.get("failed_machines", 0) + 1
    state.save()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--ceiling", type=Path, required=True)
    sub.add_parser("status")
    a = ap.parse_args()
    S.mkdir(parents=True, exist_ok=True)
    if a.cmd == "plan":
        js = jobs()
        print(json.dumps({"jobs": len(js), "machines": machines(js)}, indent=1))
    elif a.cmd == "status":
        print(json.dumps(State().d, indent=1))
    else:
        ceiling = json.loads(a.ceiling.read_text())
        assert {"usd", "minutes", "approved_by", "approved_at"} <= set(ceiling), "ceiling.json must record the owner's approval"
        state, cloud = State(), Cloud()
        while state.d["status"] not in ("done",) and not state.d["status"].startswith("INCOMPLETE"):
            try:
                act(state, cloud, ceiling)
            except Exception as exc:              # amendment G: a provider error (e.g. HTTP 429) must not end the run
                print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pass failed, retrying: {exc!r}", flush=True)
                state.save()                      # keep any launch already recorded in memory this pass
                time.sleep(120)
                continue
            if len(state.d["done"]) == len(jobs()):
                state.d["status"] = "done"
                state.save()
            time.sleep(60)                        # amendment G: fewer provider calls (was 30 s)


if __name__ == "__main__":
    main()
