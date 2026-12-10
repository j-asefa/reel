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
from typing import Optional

from . import launchjob as guard_mod, mirror, track

API = "https://api.hyperbolic.ai"


class ApiError(RuntimeError):
    pass


def token() -> str:
    from rentguard.providers import ProviderError, read_hyperbolic_token
    try:
        return read_hyperbolic_token()
    except ProviderError as e:
        raise ApiError(str(e)) from e


def parse_endpoint(raw) -> dict:
    """Parse a Hyperbolic SSH endpoint (dict or ``user@host:port`` / ``ssh -p ...`` string) into a dict."""
    from rentguard.providers import ProviderError, parse_ssh_endpoint
    try:
        host, port, user = parse_ssh_endpoint(raw)
    except ProviderError as e:
        raise ApiError(str(e)) from e
    if not host:
        return {}
    return {"host": host, "port": port or 22, "user": user or "root"}


def wrap_remote_job(setup: str, run: str) -> str:
    """Build ~/reel_job.sh with an EXIT trap that always writes ~/reel_run/DRIVER_END and ~/reel_run/DONE."""
    return (
        "set -eo pipefail\n"
        "mkdir -p ~/reel_run\n"
        "_reel_exit_trap() {\n"
        "  _rc=$?\n"
        '  echo "$(date -u) driver exit $_rc" > ~/reel_run/DRIVER_END\n'
        '  [ -f ~/reel_run/DONE ] || echo "$_rc" > ~/reel_run/DONE\n'
        "}\n"
        "trap _reel_exit_trap EXIT\n"
        + setup.rstrip("\n") + "\n"
        + "cd ~/reel_work\n"
        + run.rstrip("\n") + "\n"
    )


def rentguard_max_minutes(max_hours: float) -> int:
    """Backstop time limit for rentguard: +5 min margin, clamped so an in-ceiling launch is never refused."""
    base = max(1, int(round(max_hours * 60)))
    padded = base + 5
    try:
        from rentguard import config as rg_config
        ceiling = (rg_config.load().get("limits") or {}).get("max_minutes")
        if ceiling is not None and base <= float(ceiling):
            return min(padded, int(ceiling))
    except (ImportError, ValueError, OSError):
        pass
    return padded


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


def _is_rental_active(rental_id: str) -> bool:
    """Whether ``rental_id`` is still active on Hyperbolic (strictly by rental ID, never by label)."""
    st, _ = provider_state(rental_id)
    if st is not None and st.lower() in ENDED:
        return False
    items = call("/v2/on-demand/rentals/active").get("items", [])
    return any((r.get("rentalId") or r.get("id")) == rental_id for r in items)


def terminate(label: str) -> int:
    """End the rental labelled ``label``, if there is one. Safe to repeat."""
    found = by_label(label)
    if found is None:
        print(f"no active Hyperbolic rental is labelled {label}", flush=True)
        return 0
    rid = found["rentalId"]
    call("/v2/on-demand/rentals/terminate", "POST", {"rentalId": rid, "reason": "reel: terminate"})
    for _ in range(8):
        time.sleep(10)
        if not _is_rental_active(rid):
            print(f"terminated {rid} ({label})", flush=True)
            return 0
    print(f"{rid} ({label}) is still listed as active", flush=True)
    return 1


def rent(plan: dict, label: str, gpu_type: str, gpu_count: int, region: str):
    """Rent one machine labelled ``label``, at most once: ``(rental, None)`` or ``(None, why not)``. A request that
    fails or goes unanswered is settled by looking for the label, never by asking again."""
    rental = by_label(label)
    if rental is None:
        try:
            rental = call("/v2/on-demand/rentals", "POST", {
                "rentalType": "virtual-machine", "gpuCount": gpu_count, "gpuType": gpu_type,
                "region": region, "label": label, "sshPublicKeyId": plan["ssh_public_key_id"]}, timeout=120)
        except ApiError as e:
            print(f"the request to rent failed or went unanswered ({e}); looking for a rental labelled {label}", flush=True)
            for _ in range(6):                                   # did it go through anyway? never ask twice
                time.sleep(10)
                try:
                    rental = by_label(label)
                except ApiError:
                    rental = None
                if rental:
                    break
            if rental is None:
                return None, f"could not rent: {e}"
    return rental, None


def guard(plan: dict, rental_id: str, budget: float, rate: float, log: str) -> dict:
    """Start rentguard's watch of one rental, in processes of its own. What to record about it."""
    res = guard_mod.resolve_rentguard()
    rg = res["path"]
    rg_ver = res["version"]
    rg_src = res["source"]
    if rg and plan.get("rentguard_bin") and guard_mod._same_file(rg, plan["rentguard_bin"]) and plan.get("rentguard_source"):
        rg_src = plan["rentguard_source"]
    if not rg and plan.get("rentguard_bin") and rg_src != "disabled":
        rg = plan["rentguard_bin"]
        rg_ver = plan.get("rentguard_version") or guard_mod.probe_rentguard_version(rg)
        rg_src = plan.get("rentguard_source") or "plan"
    for w in (res.get("warning"), res.get("unpinned_warning")):
        if w:
            print(f"reel: warning: {w}", file=sys.stderr, flush=True)
    rg_warnings = list(plan.get("rentguard_warnings") or [])
    for w in (res.get("warning"), res.get("unpinned_warning"), res.get("shadow_warning")):
        if w and w not in rg_warnings:
            rg_warnings.append(w)
    told: dict = {
        "rentguard_bin": rg,
        "rentguard_version": rg_ver,
        "rentguard_source": rg_src,
        "rentguard_warnings": rg_warnings,
        "rentguard_unpinned_allowed": bool(plan.get("rentguard_unpinned_allowed") or (rg and not res.get("pinned") and res.get("unpinned_allowed"))),
    }
    if not rg:
        why = "disabled via REEL_RENTGUARD=off" if rg_src == "disabled" else "not installed or not found"
        told["rentguard"] = f"did not start: rentguard {why}"
        return told
    max_minutes = rentguard_max_minutes(float(plan["max_hours"]))
    argv = guard_mod.build_hyperbolic_start_argv(
        rg, rental_id, plan["ssh_key"], budget, max_minutes, rate,
        str(plan["local_run_dir"]), log, hang_minutes=plan.get("hang_minutes"),
    )
    try:
        started = subprocess.run(argv, capture_output=True, text=True,
                                 env={**os.environ, "HYPERBOLIC_API_TOKEN": token()})
    except (OSError, subprocess.SubprocessError) as e:
        told["rentguard"] = f"did not start: {type(e).__name__}: {e}"
        return told
    out = (started.stdout or "").strip().splitlines()
    try:
        rec = json.loads(out[-1]) if out else {}
    except ValueError:
        rec = {}
    if not isinstance(rec, dict):
        rec = {}
    if started.returncode != 0:
        detail = (started.stderr or started.stdout or f"exit {started.returncode}").strip()[-200:]
        told["rentguard"] = f"did not start (exit {started.returncode}): {detail}"
    elif rec.get("phase") != "watching":
        told["rentguard"] = (
            f"did not reach watching state (phase={rec.get('phase')!r}, outcome={rec.get('outcome')!r})"
        )
    else:
        told["rentguard"] = "watching"
    if rec.get("directory"):
        told.update(rentguard_watch_dir=rec["directory"], rentguard_rental_id=rental_id)
    return told


def machine_facts(log: str) -> dict:
    """What a machine printed about itself while it was set up: its driver and GPU, its Python, its torch,
    transformers and peft, and the packages a launch added. Two machines with the same facts ran the same software
    on the same kind of GPU."""
    facts = {}
    for line in log.splitlines()[:400]:
        for key, start in (("driver_and_gpu", "reel: driver "), ("python", "reel: python "), ("libraries", "reel: torch "),
                           ("packages", "reel: packages ")):
            if line.startswith(start):
                value = line[len("reel: "):].strip()
                facts[key] = value.split(" /")[0] if key == "python" else value     # the Python's version, not where it is
    return facts


ENDED = ("terminated", "stopped", "cancelled", "canceled", "deleted", "failed", "expired")


def provider_state(rental_id: str):
    """What Hyperbolic says about a rental: ``(status, rental)``. The status is "not listed" when it answers but
    has no such rental, and None when it could not be asked."""
    try:
        r = call(f"/v2/on-demand/rental?rentalId={rental_id}").get("rental") or {}
    except ApiError as e:
        print(f"status: {e}", flush=True)
        return None, {}
    if not (r.get("rentalId") or r.get("id") or r.get("status")):
        return "not listed", {}
    return str(r.get("status") or "unknown"), r


def ended_elsewhere(rental_id: str, asks: int = 3, every: float = 2.0):
    """The provider's word for a rental that is over (asked a few times, so that one odd answer is not believed),
    or None while it still has it."""
    seen = None
    for i in range(asks):
        seen, _ = provider_state(rental_id)
        if seen is None or (seen.lower() not in ENDED and seen != "not listed"):
            return None
        if i + 1 < asks:
            time.sleep(every)
    return seen


def answering(plan: dict, rental_id: str, over, every: float, status: Optional[dict] = None):
    """Wait until the rented machine answers over SSH: its endpoint, or None when the wait is over for another
    reason, which ``status["ending"]`` then names. While it waits, ``status`` says what the provider says about the
    rental and for how long, so a rental the provider has not started does not look like a launch going well.

    The wait ends by itself when the provider says the rental is over (someone ended it: ``terminate``, the
    console, rentguard) and after ``start_minutes`` (default 15) without a machine: a rental can sit "Pending" for
    as long as the provider has no machine to give, and the launch's own time limit is far too long to wait."""
    status = status if status is not None else {}
    began, said, missing, listed = time.time(), None, 0, False
    limit = float(plan.get("start_minutes", 15.0)) * 60
    while not over():
        now, r = provider_state(rental_id)
        status["waiting_for_machine_s"] = round(time.time() - began)
        if now is not None:
            status["provider_status"] = now
            if now != said:
                print(f"the provider says the rental is {now} ({status['waiting_for_machine_s']} s after renting)", flush=True)
                said = now
            listed = listed or now != "not listed"
            # "not listed" counts only once the rental has been seen: a provider slow to list a new rental must not
            # end a good launch as "ended from outside"
            missing = missing + 1 if (now == "not listed" and listed) else 0
            if now.lower() in ENDED or missing >= 3:
                status.update(state="stopped", rental_over_unix=time.time(),
                              ending=f"the rental was ended from outside this launch while it waited for the machine "
                                     f"(the provider says: {now})")
                return None
        eps = r.get("sshEndpoints")
        raw_ep = (eps[0] if isinstance(eps, list) and eps else None) or r.get("sshEndpoint") or r.get("ssh")
        ep = parse_endpoint(raw_ep)
        if ep.get("host"):
            probe = subprocess.run(ssh_base(plan, ep) + ["true"], capture_output=True, text=True)
            if probe.returncode == 0:
                status["machine_answered_unix"] = time.time()
                return ep
        if time.time() - began >= limit:
            status["ending"] = (f"the provider did not start the machine within {limit / 60:g} minutes (it says the rental is "
                                f"{said or 'unknown'}); the rental is ended. Launch again, or try another GPU type or provider")
            return None
        time.sleep(every)
    return None


def end_rental(rental_id: str, label: str, reason: str) -> str:
    """Terminate one rental by ID and verify that rental ID is gone."""
    told = "terminate not attempted"
    for attempt in range(4):
        try:
            call("/v2/on-demand/rentals/terminate", "POST", {"rentalId": rental_id, "reason": "reel: " + reason[:80]})
        except ApiError as e:
            told = f"terminate failed (attempt {attempt + 1}): {e}"
        try:
            if not _is_rental_active(rental_id):
                return "ok"
            told = f"still listed as active after terminate (attempt {attempt + 1})"
        except ApiError as e:
            told = f"could not confirm the rental ended: {e}"
        time.sleep(15)
    return told


FOLLOW_JOB = """set -e
{setup}
mkdir -p ~/reel_run/spool
SSH="${{REEL_REMOTE_SSH:-ssh}} -i $HOME/.ssh/reel_follow -p {port} -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15"
pull() {{
  # snapshots before the index that lists them, so the probe never reads of a file that has not arrived
  rsync -az --timeout=60 -e "$SSH" --include '*.safetensors' --exclude '*' {trainer}:reel_run/spool/ ~/reel_run/spool/ 2>> ~/reel_pull.log || true
  rsync -az --timeout=60 -e "$SSH" --exclude '*.tmp' {trainer}:reel_run/spool/ ~/reel_run/spool/ 2>> ~/reel_pull.log || true
}}
( while [ ! -f ~/reel_follow.stop ]; do pull; sleep {every}; done ) &
until [ -f ~/reel_run/spool/spool.json ]; do sleep 2; done
rc=0
bash ~/reel_follow_run.sh || rc=$?
pull
touch ~/reel_follow.stop
exit $rc
"""


class Follower:
    """A second rented machine, with its own GPU, that follows the run while it trains. It pulls each snapshot
    straight from the trainer as it is written (the two machines talk to each other; nothing goes through this
    one) and runs circuitreel's probe over its copy. What the probe writes is copied back here beside the run.

    The follower reaches the trainer with a key made for this launch alone: its public half is added to the
    trainer, its private half goes to the follower, and both machines are gone when the launch ends. The
    account's own key never leaves this machine."""

    def __init__(self, plan: dict, local: Path, status: dict):
        self.plan, self.local, self.spec = plan, local, plan["follow"]
        self.label = plan["cluster"] + "-f"
        self.told = status.setdefault("follow", {"gpu": self.spec.get("gpu"), "state": "starting", "rental_id": None,
                                                 "teardown": None, "exit": None})
        self.rental_id = self.endpoint = self.ssh = self.rsh = self.remote = None

    def start(self, trainer_ssh: list, trainer_endpoint: dict, over, every: float) -> None:
        plan, spec = self.plan, self.spec
        rental, why = rent(plan, self.label, spec["gpu_type"], spec["gpu_count"], spec["region"])
        if rental is None:
            self.told["state"] = f"not started: {why}"
            return
        self.rental_id = rental["rentalId"]
        self.told.update(rental_id=self.rental_id, rented_unix=time.time())
        share = spec["usd_per_hour"] / plan["usd_per_hour"]
        self.told.update(guard(plan, self.rental_id, round(plan["budget_usd"] * share, 2), spec["usd_per_hour"], "~/reel_follow.log"))
        if self.told.get("rentguard") != "watching":
            why_g = (
                f"rentguard failed to watch follower rental ({self.told.get('rentguard')}); "
                "ending follower immediately without starting job"
            )
            self.told["state"] = f"not started: {why_g}"
            self.stop(why_g)
            return
        print(f"rented {self.rental_id} ({self.label}) to follow on", flush=True)
        self.endpoint = answering(plan, self.rental_id, over, every)
        if self.endpoint is None:
            self.told["state"] = "not started: the machine did not answer before this launch was over"
            return
        self.ssh = ssh_base(plan, self.endpoint)
        self.remote = f"{self.endpoint.get('user') or 'root'}@{self.endpoint['host']}"
        self.rsh = " ".join(shlex.quote(x) for x in self.ssh[:-1])
        key = self.local / "follow_key"                          # a key for this launch alone
        if not key.exists():
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", self.label, "-f", str(key)], check=True)
        subprocess.run(trainer_ssh + ["mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"], input=Path(str(key) + ".pub").read_text(),
                       text=True, check=True)
        subprocess.run(self.ssh + ["mkdir -p ~/.ssh ~/reel_pkgs/circuitreel && cat > ~/.ssh/reel_follow && chmod 600 ~/.ssh/reel_follow"],
                       input=key.read_text(), text=True, check=True)
        up = subprocess.run(["rsync", "-az", "--timeout=60", "-e", self.rsh, "--exclude", "__pycache__",
                             str(plan["circuitreel_src"]).rstrip("/") + "/", f"{self.remote}:reel_pkgs/circuitreel/"])
        if up.returncode != 0:
            self.told["state"] = f"not started: could not upload circuitreel (rsync exit {up.returncode})"
            return
        trainer = f"{trainer_endpoint.get('user') or 'root'}@{trainer_endpoint['host']}"
        job = FOLLOW_JOB.format(setup=spec["setup"], port=trainer_endpoint.get("port") or 22, trainer=trainer,
                                every=float(spec.get("pull_every_s", 5.0)))
        subprocess.run(self.ssh + ["cat > ~/reel_follow_run.sh"], input=spec["run"] + "\n", text=True, check=True)
        subprocess.run(self.ssh + ["cat > ~/reel_follow.sh"], input=job, text=True, check=True)
        subprocess.run(self.ssh + ["rm -f ~/reel_follow.exit; (setsid bash -c 'bash ~/reel_follow.sh > ~/reel_follow.log 2>&1; "
                                   "echo $? > ~/reel_follow.exit' < /dev/null > /dev/null 2>&1 &)"], check=True)
        self.told.update(state="following", following_unix=time.time())
        print(f"the follower answers at {self.remote} and is pulling from {trainer}", flush=True)

    def copy(self) -> None:
        """Bring back what the follower's probe has written so far. Its copy of the spool stays there."""
        if self.remote is not None:
            mirror.rsync(f"{self.remote}:reel_run", self.local, False, ssh=self.rsh, exclude=("spool/",))

    def ended(self):
        """The follower job's exit code as text, or None while it runs."""
        if self.remote is None:
            return "not started"
        done = subprocess.run(self.ssh + ["cat ~/reel_follow.exit 2>/dev/null"], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None

    def stop(self, reason: str) -> None:
        if self.remote is not None:
            try:
                log = subprocess.run(self.ssh + ["tail -c 200000 ~/reel_follow.log; echo '--- pull'; tail -c 4000 ~/reel_pull.log"],
                                     capture_output=True, text=True, timeout=60)
                (self.local / "follow-job.log").write_text(log.stdout or "")
            except (OSError, subprocess.SubprocessError):
                pass
        if self.rental_id is None:
            try:
                found = by_label(self.label)
                self.rental_id = found["rentalId"] if found else None
                self.told["rental_id"] = self.rental_id
            except ApiError:
                pass
        self.told["teardown"] = "nothing was rented" if self.rental_id is None else end_rental(self.rental_id, self.label, reason)


def _write_redacted_log(local: Path, raw: str, plan: dict, rental_id: str | None, endpoint: dict | None) -> None:
    from rentguard.summary import redact_text
    ep = endpoint or {}
    scrubbed = mirror.scrub(raw, plan.get("pass_env"))
    redacted = redact_text(
        scrubbed,
        rental_id=rental_id,
        host=ep.get("host"),
        port=ep.get("port"),
        user=ep.get("user"),
        key=plan.get("ssh_key"),
    )
    (local / "launch-redacted.log").write_text(redacted)


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv and argv[0] == "--terminate":
        code = max(terminate(argv[1]), terminate(argv[1] + "-f"))    # and the machine that followed it, if there was one
        if code == 0:                                             # a killed launch job left the record saying "training"
            from .index import state_dir
            mirror.close_record(state_dir() / "rented" / argv[1], "ok")
        return code
    plan = json.loads(Path(argv[0]).read_text())
    local, label = Path(plan["local_run_dir"]), plan["cluster"]
    from . import preflight as _pf
    pf_doc = plan.get("preflight") if isinstance(plan.get("preflight"), dict) else {}
    smoke_rec = _pf.smoke_summary(pf_doc.get("smoke"), preflight_skipped=bool(pf_doc.get("skipped")))
    status = {"format": "reel.launch/1", "cluster": label, "cloud": "hyperbolic", "gpu": plan["gpu"],
              "pid": os.getpid(),
              "usd_per_hour": plan["usd_per_hour"], "budget_usd": plan["budget_usd"], "max_hours": plan["max_hours"],
              "hang_minutes": plan.get("hang_minutes"),
              "original_limits": {"max_hours": plan["max_hours"], "budget_usd": plan["budget_usd"],
                                  "hang_minutes": plan.get("hang_minutes")},
              "extension_count": 0, "extensions": [], "last_extend_id": None,
              "launched_by": plan.get("launched_by"),
              "state": "launching", "started_unix": time.time(), "estimated_usd": 0.0, "ended_unix": None, "ending": None,
              "teardown": None, "rental_id": None, "autodown": False, "rentguard": None,
              "rentguard_bin": plan.get("rentguard_bin"), "rentguard_version": plan.get("rentguard_version"),
              "rentguard_source": plan.get("rentguard_source"),
              "rentguard_warnings": list(plan.get("rentguard_warnings") or []),
              "rentguard_unpinned_allowed": bool(plan.get("rentguard_unpinned_allowed")),
              "smoke": smoke_rec}
    stopping = {"now": False}
    wake = {"now": False}
    limits = {
        "max_hours": float(plan["max_hours"]),
        "budget_usd": float(plan["budget_usd"]),
        "hang_minutes": float(plan["hang_minutes"]) if plan.get("hang_minutes") else None,
    }

    def write():
        tmp = local / f"launch.json.{os.getpid()}.tmp"            # a terminate job may be writing the record too
        tmp.write_text(json.dumps(status, indent=1) + "\n")
        os.replace(tmp, local / "launch.json")

    def reload_limits() -> bool:
        """Pick up live extensions written by `reel extend` into limits.json / extensions.jsonl."""
        lim_path = local / "limits.json"
        if not lim_path.is_file():
            return False
        try:
            lim = json.loads(lim_path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(lim, dict):
            return False
        rid = lim.get("request_id")
        if not rid or rid == status.get("last_extend_id"):
            return False
        if status.get("ending") is not None:
            return False
        if lim.get("max_hours") is not None:
            limits["max_hours"] = float(lim["max_hours"])
        if lim.get("budget_usd") is not None:
            limits["budget_usd"] = float(lim["budget_usd"])
        if "hang_minutes" in lim:
            limits["hang_minutes"] = float(lim["hang_minutes"]) if lim["hang_minutes"] is not None else None
        exts = []
        ext_path = local / "extensions.jsonl"
        if ext_path.is_file():
            try:
                for line in ext_path.read_text().splitlines():
                    if line.strip():
                        exts.append(json.loads(line))
            except (OSError, ValueError):
                pass
        status.update(
            max_hours=limits["max_hours"],
            budget_usd=limits["budget_usd"],
            hang_minutes=limits["hang_minutes"],
            last_extend_id=rid,
            extension_count=len(exts),
            extensions=exts,
        )
        write()
        return True

    def stop(signum, frame):
        stopping["now"] = True

    def nudge(signum, frame):
        wake["now"] = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, nudge)
    write()

    def spent() -> float:
        billed_from = status.get("rented_unix") or status["started_unix"]
        # to the moment the rental was known to be over, when that came before this job's own end
        status["estimated_usd"] = round(((status.get("rental_over_unix") or time.time()) - billed_from) / 3600 * plan["usd_per_hour"], 4)
        return status["estimated_usd"]

    def over() -> bool:
        reload_limits()
        spent()
        hours = (time.time() - status["started_unix"]) / 3600
        if stopping["now"]:
            # Say so at once. The last copy and the log fetch can take minutes against a machine that is gone, and a
            # record that still said "training" for that long would be the wrong answer this job exists to prevent.
            status.update(state="stopped", ending="cancelled")
            if status.get("rental_id") and "rental_over_unix" not in status and ended_elsewhere(status["rental_id"], asks=1):
                status["rental_over_unix"] = time.time()         # cancelled because the rental was ended: stop counting
        elif hours >= limits["max_hours"]:
            status["ending"] = f"max_hours ({limits['max_hours']:g}) reached"
        elif status["estimated_usd"] >= limits["budget_usd"]:
            status["ending"] = f"the estimated spend reached the budget of ${limits['budget_usd']:g}"
        write()
        return status["ending"] is not None

    code, rental_id, remote, follower = 1, None, None, None
    try:
        # ---- rent, at most once
        rental, why = rent(plan, label, plan["gpu_type"], plan["gpu_count"], plan["region"])
        if rental is None:
            status.update(state="failed", ending=why)
            return 1
        rental_id = rental["rentalId"]
        status.update(rental_id=rental_id, rented_unix=time.time())
        write()
        print(f"rented {rental_id} ({label})", flush=True)

        # ---- rentguard, with this plan's limits, in processes of its own (fail closed if not watching)
        mine = plan.get("trainer_usd_per_hour") or plan["usd_per_hour"]
        status.update(guard(plan, rental_id, round(plan["budget_usd"] * mine / plan["usd_per_hour"], 2), mine, "~/reel_job.log"))
        write()
        if status.get("rentguard") != "watching":
            status.update(
                state="failed",
                ending=(
                    f"rentguard failed to watch the rental ({status.get('rentguard')}); "
                    "ending rental immediately without starting job"
                ),
            )
            write()
            return 1

        # ---- wait for the machine to answer
        endpoint = answering(plan, rental_id, over, float(plan.get("copy_every_s", 20.0)) / 2, status)
        if endpoint is None:
            return 1
        # The estimate counts from the request to rent, which is the safe side for the budget. How much of it was
        # the wait for a machine is recorded beside it: whether the provider bills that wait is its own affair.
        status["waited_usd"] = round((status["machine_answered_unix"] - status["rented_unix"]) / 3600 * plan["usd_per_hour"], 4)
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
        subprocess.run(ssh + ["mkdir -p ~/reel_run"], check=True)   # so the first copies back find a folder, not an error
        job = wrap_remote_job(plan["setup"], plan["run"])
        passed = [n for n in plan.get("pass_env") or [] if os.environ.get(n)]
        if passed:
            # The values go straight from this process to a file only the machine's user can read, which the job
            # reads; they are in no file here. The machine is terminated when the run ends.
            lines = "".join(f"export {n}={shlex.quote(os.environ[n])}\n" for n in passed)
            subprocess.run(ssh + ["umask 077; cat > ~/reel_env.sh"], input=lines, text=True, check=True)
        subprocess.run(ssh + ["cat > ~/reel_job.sh"], input=job, text=True, check=True)
        subprocess.run(ssh + ["rm -f ~/reel_job.exit ~/reel_run/DONE ~/reel_run/DRIVER_END; "
                              "(setsid bash -c 'bash ~/reel_job.sh > ~/reel_job.log 2>&1; echo $? > ~/reel_job.exit' "
                              "< /dev/null > /dev/null 2>&1 &)"], check=True)
        status.update(state="training", training_unix=time.time())
        write()

        # ---- a second machine to follow the run, when the plan asks for one. Training does not wait for it, and
        # a follower that cannot start does not stop the training.
        if plan.get("follow"):
            follower = Follower(plan, local, status)
            try:
                follower.start(ssh, endpoint, over, float(plan.get("copy_every_s", 20.0)) / 2)
            except (ApiError, subprocess.CalledProcessError, OSError) as e:
                status["follow"]["state"] = f"not started: {type(e).__name__}: {e}"
            write()

        # ---- copy the run back until it ends
        last, settled, every = None, 0, float(plan.get("copy_every_s", 20.0))
        last_progress_mono = time.monotonic()
        last_progress_sig = None
        progress_confirmed_unchanged = False
        # A probe's job is over when its command exits: the record it was given already says the run finished.
        by_exit, skip, exit_code, unreachable = plan.get("until") == "exit", tuple(plan.get("exclude") or ()), None, 0
        while status["ending"] is None:
            reload_limits()
            hang_s = limits["hang_minutes"] * 60.0 if limits["hang_minutes"] else None
            rc, err = mirror.copy(f"{remote}:reel_run", local, plan.get("weights"), ssh=rsh, exclude=skip)
            # What the job has printed so far, every round: a script's progress is not only in its files. The first
            # lines are the machine's own account of itself, kept in the record so that machines can be compared.
            log_sig = None
            if rc in (0, 23, 24):
                said = subprocess.run(ssh + ["tail -c 200000 ~/reel_job.log 2>/dev/null"], capture_output=True, text=True)
                if said.returncode == 0 and said.stdout:
                    log_sig = (len(said.stdout), hash(said.stdout))
                    (local / "remote-job.log").write_text(mirror.scrub(said.stdout, plan.get("pass_env")))
                    _write_redacted_log(local, said.stdout, plan, rental_id, endpoint)
                    facts = machine_facts(said.stdout)
                    if facts and facts != status.get("machine"):
                        status["machine"] = facts
                        write()
            # A machine that stops answering may have been ended from outside (terminate, the console, rentguard at
            # its limit). Ask the provider, so the launch ends then and not at its own time limit.
            unreachable = unreachable + 1 if rc not in (0, 23, 24) else 0
            if unreachable >= 3:
                gone = ended_elsewhere(rental_id)
                if gone:
                    status.update(state="stopped", rental_over_unix=time.time(),
                                  ending=f"the rental was ended from outside this launch while the job ran "
                                         f"(the provider says: {gone})")
                    break
                unreachable = 0
            now = mirror.fingerprint(local)
            if hang_s is not None and rc in (0, 23, 24):
                prog_sig = (now, log_sig)
                if last_progress_sig is None:
                    last_progress_sig = prog_sig
                    last_progress_mono = time.monotonic()
                    progress_confirmed_unchanged = False
                elif prog_sig != last_progress_sig:
                    last_progress_sig = prog_sig
                    last_progress_mono = time.monotonic()
                    progress_confirmed_unchanged = False
                else:
                    progress_confirmed_unchanged = True
            print(f"{time.strftime('%H:%M:%S')} rsync exit {rc}, {len(now)} files" + (f", {err[-120:]}" if rc else ""), flush=True)
            settled = settled + 1 if (now == last and rc == 0) else 0
            last = now
            if follower is not None:
                follower.copy()
            recorded = None if by_exit else mirror.state(local)
            if recorded in ("finished", "aborted") and settled >= 1:
                status["ending"] = f"the run's record says {recorded}"
            elif over():
                pass
            elif (limits["hang_minutes"] and rc in (0, 23, 24) and progress_confirmed_unchanged
                  and (time.monotonic() - last_progress_mono) >= limits["hang_minutes"] * 60.0):
                status["ending"] = f"no log or file progress for {limits['hang_minutes']:g} minutes (hang guard)"
            else:
                done = subprocess.run(ssh + ["cat ~/reel_job.exit 2>/dev/null"], capture_output=True, text=True)
                if done.returncode == 0 and done.stdout.strip() and recorded not in ("finished", "aborted"):
                    mirror.copy(f"{remote}:reel_run", local, plan.get("weights"), ssh=rsh, exclude=skip)   # it may have finished just now
                    if by_exit:
                        exit_code = done.stdout.strip()
                        status["ending"] = f"the job on the machine ended (exit {exit_code})"
                        if exit_code == "97":                    # orchestrate.CHECK_FAILED
                            status.update(check="failed", ending="the script's own check failed on the machine before its real "
                                                                 "work was started (the end of remote-job.log says why)")
                    elif mirror.state(local) not in ("finished", "aborted"):
                        status["ending"] = f"the job on the machine ended (exit {done.stdout.strip()}) without a finished run"
                else:
                    sleep_end = time.monotonic() + every
                    while not stopping["now"]:
                        if wake["now"]:
                            wake["now"] = False
                            reload_limits()
                            break
                        rem = sleep_end - time.monotonic()
                        if rem <= 0:
                            break
                        time.sleep(min(rem, 0.5))
                        if (local / "limits.json").is_file() and reload_limits():
                            break
        mirror.copy(f"{remote}:reel_run", local, plan.get("weights"), ssh=rsh, exclude=skip, final=True)
        if follower is not None and follower.remote is not None:
            # Training is over; the follower may still be on its last snapshots. The trainer stays up while it
            # pulls them, for at most the grace the plan gives and never past this launch's own limits.
            waited_from, grace = time.time(), float(plan.get("follow_grace_s", 900.0))
            while follower.ended() is None and time.time() - waited_from < grace and exit_code == "0":
                spent()
                if stopping["now"] or (time.time() - status["started_unix"]) / 3600 >= limits["max_hours"]:
                    break
                follower.copy()
                write()
                time.sleep(every)
            status["follow"]["exit"] = follower.ended()
            follower.copy()
            status["follow"]["state"] = ("done" if status["follow"]["exit"] == "0" else
                                         f"ended (exit {status['follow']['exit']})" if status["follow"]["exit"] else "still running when the launch ended")
        if plan.get("deliver"):                                  # a probe of a run already here
            status["delivered"] = mirror.deliver(plan, local) if exit_code == "0" else []
            finished = exit_code == "0" and "run.json" in status["delivered"]
        else:
            finished, note = mirror.outcome(local, exit_code == "0", bool(plan.get("record_expected")))
            if note:
                status["note"] = note
            status["probed"] = (local / "run.json").is_file()
            status["snapshots_here"] = len(list((local / "spool").glob("*.safetensors")))
        # Judged by what was recorded, not by whether a cancel has arrived since: a job that had already ended keeps
        # the outcome it earned when the cancel comes during the last copy (an agent that sees its files and calls
        # terminate does exactly that).
        ending = str(status.get("ending") or "")
        if ending != "cancelled" and not ending.startswith("the rental was ended from outside"):
            status["state"] = "done" if finished else "stopped"
        code = 0 if finished and status["state"] == "done" else 1
    except (ApiError, subprocess.CalledProcessError, OSError) as e:
        status["ending"] = status["ending"] or f"{type(e).__name__}: {e}"
    finally:
        if remote is not None:                                   # what the job printed, before the machine is gone
            try:
                log = subprocess.run(ssh_base(plan, endpoint) + ["tail -c 200000 ~/reel_job.log"], capture_output=True, text=True, timeout=60)
                if log.stdout or not (local / "remote-job.log").exists():     # keep the last copy if the machine is gone
                    (local / "remote-job.log").write_text(mirror.scrub(log.stdout or "", plan.get("pass_env")))
                    _write_redacted_log(local, log.stdout or "", plan, rental_id, endpoint)
                if machine_facts(log.stdout or ""):
                    status["machine"] = machine_facts(log.stdout)
            except (OSError, subprocess.SubprocessError):
                pass
        if rental_id is None:
            try:                                                 # a rental we never heard about must not be left running
                found = by_label(label)
                rental_id = found["rentalId"] if found else None
                status["rental_id"] = rental_id
            except ApiError:
                pass
        if follower is not None:
            follower.stop(str(status["ending"]))
        status["teardown"] = "nothing was rented" if rental_id is None else end_rental(rental_id, label, str(status["ending"]))
        spent()
        status["ended_unix"] = time.time()
        if rental_id is not None and not status.get("machine_answered_unix"):
            # The machine never started. While it waited the estimate counted from the request, which is the safe side
            # for a budget; as a record of what was spent it is wrong. On 28 November 2026 four such rentals were
            # estimated at $3.52 together and the account was charged for none of them.
            status["waited_usd"] = status["estimated_usd"]
            status["estimated_usd"] = 0.0
            status["cost_note"] = (f"the machine never started, so nothing is estimated as spent; ${status['waited_usd']} is what the "
                                   "wait would have come to at the machine's price, which Hyperbolic was seen not to charge")
        if status["state"] in ("launching", "training"):
            status["state"] = "failed"
        write()
        track.at_end(local, plan, status, write)
        print(json.dumps(status), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
