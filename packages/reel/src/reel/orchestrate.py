"""Renting a GPU to train on, through SkyPilot. Nothing here spends money unless the owner has allowed it.

Two switches must both be on for ``launch`` to rent anything: the server's environment has ``REEL_ALLOW_SPEND=1``
(the owner's decision, made outside the agent), and the call passes ``confirm_spend=true`` with a ``budget_usd``.
Otherwise ``launch`` returns the plan it would have run, and what it would cost at most.

The rental is driven from this machine by ``reel.launchjob``: it launches, copies the run's records back while it
trains, and tears the machine down when the run ends, when ``max_hours`` passes or when the estimated spend reaches
the budget, whichever is first.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

from . import environment, jobs, runs, shapes as S, train
from .index import Index, state_dir
from .runs import ReelError

ROW = re.compile(r"^(\S+)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\$ [\d.]+|-)\s+(\$ [\d.]+|-)\s+(\S+)\s*$")


NO_AUTODOWN = ("hyperbolic",)     # found by launching: "autodown: Auto-down not supported" (SkyPilot 0.14.3)


def sky_bin() -> str:
    found = os.environ.get("REEL_SKY") or shutil.which("sky")
    if not found:
        raise ReelError("SkyPilot's `sky` command is not on this machine's PATH (set REEL_SKY to where it is)")
    return found


def spend_allowed() -> bool:
    return os.environ.get("REEL_ALLOW_SPEND") == "1"


def parse_offers(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = ROW.match(line.strip())
        if not m or m.group(1) == "GPU":
            continue
        price = lambda s: None if s == "-" else float(s[2:])     # noqa: E731
        out.append({"gpu": m.group(1), "count": int(float(m.group(2))), "cloud": m.group(3), "instance_type": m.group(4),
                    "gpu_memory": m.group(5), "usd_per_hour": price(m.group(8)), "spot_usd_per_hour": price(m.group(9)),
                    "region": m.group(10)})
    return out


def list_offers(gpu: str, cloud: Optional[str] = None, limit: int = 20) -> S.Offers:
    """On-demand list prices for a GPU type from SkyPilot's catalogue, cheapest first. Reading it costs nothing."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+(:\d+)?", gpu or ""):
        raise ReelError('gpu looks like "A10", "H100:1" or "RTX4090:2"')
    if (cloud or "").lower() == "hyperbolic":                   # SkyPilot's Hyperbolic prices are stale: ask Hyperbolic
        from . import hyperjob
        name, _, count = gpu.partition(":")
        try:
            rows = [o for o in hyperjob.options() if o["gpu"].lower() == name.lower() and o["count"] == int(count or 1)]
        except hyperjob.ApiError as e:
            raise ReelError(f"could not read Hyperbolic's rental options: {e}") from e
        if not rows:
            raise ReelError(f"Hyperbolic offers no {gpu} virtual machine right now")
        rows.sort(key=lambda o: o["usd_per_hour"])
        return S.Offers(as_of=time.time(), gpu=gpu, total=len(rows), note="from Hyperbolic's own rental options, now",
                        offers=[S.Offer(gpu=o["gpu"], count=o["count"], cloud="Hyperbolic", instance_type=f"{o['count']}x-{o['gpu']}",
                                        usd_per_hour=o["usd_per_hour"], region=o["region"]) for o in rows[:limit]])
    try:
        out = subprocess.run([sky_bin(), "show-gpus", gpu if ":" in gpu else gpu + ":1"], capture_output=True, text=True,
                             timeout=120)
    except subprocess.TimeoutExpired as e:
        raise ReelError("`sky show-gpus` did not answer in two minutes") from e
    offers = [o for o in parse_offers(out.stdout) if o["usd_per_hour"] is not None
              and (cloud is None or o["cloud"].lower() == cloud.lower())]
    offers.sort(key=lambda o: o["usd_per_hour"])
    if not offers:
        raise ReelError(f"SkyPilot's catalogue has no on-demand offer for {gpu}" + (f" on {cloud}" if cloud else "")
                        + (f": {out.stderr.strip()[-200:]}" if out.returncode else ""))
    return S.Offers(as_of=time.time(), gpu=gpu, offers=[S.Offer(**o) for o in offers[:limit]], total=len(offers),
                    note="catalogue list prices; availability and whether your account can use a cloud are not checked")


def _task_yaml(plan: dict) -> str:
    q = json.dumps                                               # a JSON string is a valid YAML scalar
    lines = [f"name: {q(plan['cluster'])}", "resources:", f"  accelerators: {q(plan['gpu'])}"]
    if plan.get("cloud"):
        lines.append(f"  cloud: {plan['cloud'].lower()}")
    lines += [f"workdir: {q(plan['workdir'])}", "file_mounts:", f"  ~/reel_pkgs/circuitreel: {q(plan['circuitreel_src'])}",
              "setup: |", *["  " + line for line in plan["setup"].splitlines()], "run: |",
              *["  " + line for line in plan["run"].splitlines()]]
    return "\n".join(lines) + "\n"


PROBE_OUTPUTS = ("run.json", "answers.json", "dashboard.html")


class _Work:
    """What the rented machine is asked to do: run a training script from its folder, or run circuitreel's probe
    over a run whose snapshots are on this machine. Everything else about a launch is the same for both."""

    def __init__(self, path: Optional[Path] = None, args: Optional[list] = None, probe: Optional[dict] = None):
        self.path, self.args, self.probe = path, [str(x) for x in (args or [])], probe
        self.folder = probe["run_dir"] if probe else str(path.parent)       # uploaded as the working directory
        self.name = "circuitreel probe" if probe else path.name

    def shell(self) -> str:
        if self.probe:
            return "bash -c " + shlex.quote(self.probe["shell"])
        quoted = " ".join("'" + x.replace("'", "'\\''") + "'" for x in self.args)
        return f"python {self.name} {quoted}".rstrip()

    def cluster(self, request_id: str) -> str:
        """A probe's name comes from its request, so a repeated call finds the first launch's plan."""
        if self.probe:
            return "reel-" + hashlib.sha1(request_id.encode()).hexdigest()[:8]
        return "reel-" + uuid.uuid4().hex[:8]

    def plan(self) -> dict:
        """What a probe adds to a plan: it ends when its command exits (the copied record already says the run
        finished), nothing of the spool comes back, and the probe's record is delivered to the run's own folder."""
        if not self.probe:
            return {}
        return {"task": "probe", "run_id": self.probe["run_id"], "until": "exit", "exclude": ["spool/"], "weights": False,
                "command": ["bash", "-c", self.probe["shell"]],
                "deliver": {"to": self.probe["run_dir"], "files": list(PROBE_OUTPUTS)}}

    def start(self, index: Index, launch_dir: Path, command: list, request_id: str, args: dict, env: dict) -> S.Job:
        if self.probe:                                           # a probe job holds the run, like a probe run here
            return jobs.start(index, "probe", self.probe["run_dir"], command, request_id,
                              {**args, "run_id": self.probe["run_id"], "mode": self.probe["mode"]},
                              run_id=self.probe["run_id"], env=env,
                              caveats=["probed on a rented GPU, not on the machine that trained it"])
        return jobs.start(index, "launch", str(launch_dir), command, request_id, args, env=env)


def launch_probe(index: Index, request_id: str, run_id: str, gpu: str, max_hours: float, budget_usd: float,
                 cloud: Optional[str] = None, mode: str = "answers", retention: bool = True, stopping: bool = True,
                 confirm_spend: bool = False, usd_per_hour: Optional[float] = None) -> S.Launch:
    """Plan, and if allowed start, circuitreel's probe of a run on a rented GPU: for a model too large to probe on
    this machine. The probing is circuitreel's own command; this rents the machine, puts the run's snapshots on
    it, runs the command and brings its record back beside the run."""
    if mode not in ("answers", "full"):
        raise ReelError('mode is "answers" or "full"')
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    if kind == "checkpoint":
        raise ReelError("this run's weights are the Trainer's checkpoints; probing on a rented GPU needs a run recorded "
                        'with watch(..., weights="spool")')
    if not any(spool.glob("*.safetensors")):
        raise ReelError(f"{spool} holds no snapshots on this machine, so there is nothing to send to the rented GPU. "
                        "A rented run brings them back when launched with weights=true")
    flags = (" --full" if mode == "full" else "") + ("" if retention else " --no-retention") + ("" if stopping else " --no-stopping")
    shell = ('rm -rf "$REEL_RUN_DIR" && mkdir -p "$REEL_RUN_DIR" && cp -r spool "$REEL_RUN_DIR"/ && '
             'python -m circuitreel probe "$REEL_RUN_DIR" --device cuda' + flags)
    work = _Work(probe={"run_id": run_id, "run_dir": str(run_dir), "mode": mode, "shell": shell})
    return launch(index, request_id, gpu, max_hours, budget_usd, cloud=cloud, confirm_spend=confirm_spend,
                  usd_per_hour=usd_per_hour, work=work)


def launch(index: Index, request_id: str, gpu: str, max_hours: float, budget_usd: float, script: Optional[str] = None,
           template: Optional[str] = None, args: Optional[list[str]] = None, cloud: Optional[str] = None,
           setup: Optional[str] = None, weights: bool = False, confirm_spend: bool = False,
           usd_per_hour: Optional[float] = None, work: Optional[_Work] = None) -> S.Launch:
    """Plan, and if allowed start, a training run on a rented GPU. ``cloud="modal"`` goes to Modal, which SkyPilot
    does not cover; every other cloud goes through SkyPilot. ``work`` is given by ``launch_probe``."""
    earlier = index.job(request_id=request_id) if request_id else None
    if earlier is not None:
        where = Path(earlier["run_dir"]) / "launch-plan.json"
        if earlier["kind"] == "probe":                           # a probe's job lives in the run; its plan in the launch
            where = state_dir() / "rented" / ("reel-" + hashlib.sha1(request_id.encode()).hexdigest()[:8]) / "launch-plan.json"
        plan = json.loads(where.read_text())
        return S.Launch(as_of=time.time(), started=True, plan=plan, job=jobs._shape(jobs.resolve(index, earlier)), reason=None)
    if not 0 < max_hours <= 72:
        raise ReelError("max_hours must be more than 0 and at most 72")
    if budget_usd <= 0:
        raise ReelError("budget_usd must be positive")
    work = work or _Work(train.resolve_script(script, template), args)
    if (cloud or "").lower() == "modal":
        return _launch_modal(index, request_id, gpu, max_hours, budget_usd, work, setup, confirm_spend, usd_per_hour)
    if (cloud or "").lower() == "hyperbolic":
        return _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, work, setup, weights, confirm_spend)
    offer = list_offers(gpu, cloud, limit=1).offers[0]
    if usd_per_hour is not None:
        raise ReelError("usd_per_hour is only for Modal, whose prices SkyPilot's catalogue does not have")
    worst = round(offer.usd_per_hour * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"the cheapest {gpu} is ${offer.usd_per_hour}/h on {offer.cloud}; {max_hours} h could cost ${worst}, "
                        f"over the budget of ${budget_usd}. Lower max_hours, raise the budget or pick another GPU.")
    import circuitreel
    cluster = work.cluster(request_id)
    run_dir = state_dir() / "rented" / cluster
    plan = {
        "cluster": cluster, "gpu": gpu if ":" in gpu else gpu + ":1", "cloud": cloud or offer.cloud,
        "usd_per_hour": offer.usd_per_hour, "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst,
        "workdir": work.folder, "script": work.name, "circuitreel_src": str(Path(circuitreel.__file__).parent),
        "remote_run_dir": "~/reel_run", "remote": f"{cluster}:reel_run", "local_run_dir": str(run_dir), "weights": weights,
        # A pinned environment in its own virtual environment (reel.environment). Before this the setup tried torch
        # builds until one saw the GPU; of the first seven real launches, five failed or trained on the CPU because
        # of what the machine's image had or lacked.
        "setup": setup or environment.setup_script(), "environment": None if setup else environment.summary(),
        "run": (f"export PYTHONPATH=~/reel_pkgs:$PYTHONPATH REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL=sky:{cluster} "
                "TOKENIZERS_PARALLELISM=false\n"
                "[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                # paying for a GPU the trainer cannot see is the failure to stop at once
                "python -c 'import torch, sys; ok = torch.cuda.is_available(); "
                "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
                "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }\n"
                f"timeout {int(max_hours * 3600)} {work.shell()}"),
        "idle_minutes_to_autodown": 10,
        # SkyPilot refuses autodown on some clouds. There the machine does not shut itself down when idle, so if the
        # launch job is killed it keeps running, and billing, until `terminate` or the provider's console stops it.
        "autodown": (cloud or offer.cloud).lower() not in NO_AUTODOWN,
    }
    if not plan["autodown"]:
        plan["warning"] = (f"{plan['cloud']} has no autodown in SkyPilot: only this launch job tears the machine down. If "
                           "the job is killed, the machine keeps running until terminate is called")
    plan.update(work.plan())
    plan["task_yaml"] = _task_yaml(plan)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "task.yaml").write_text(plan["task_yaml"])
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.launchjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": work.args, "cloud": cloud, "weights": weights},
                     env={"REEL_SKY": sky_bin()})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


GPU_CHECK = ("python -c 'import torch, sys; ok = torch.cuda.is_available(); "
             "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
             "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }")


def _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, work, setup, weights, confirm_spend) -> S.Launch:
    """Hyperbolic through its own API (``reel.hyperjob``): SkyPilot lists it but cannot launch on it."""
    from . import hyperjob
    name, _, count = gpu.partition(":")
    count = int(count or 1)
    try:
        offers = [o for o in hyperjob.options() if o["gpu"].lower() == name.lower().replace("_", "-") and o["count"] == count]
    except hyperjob.ApiError as e:
        raise ReelError(f"could not read Hyperbolic's rental options: {e}") from e
    if not offers:
        raise ReelError(f"Hyperbolic offers no {count}x {name} virtual machine right now; its gpu types are h100, h200, b200, "
                        "b300 and rtx-6000-pro")
    offer = min(offers, key=lambda o: o["usd_per_hour"])
    worst = round(offer["usd_per_hour"] * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"{gpu} on Hyperbolic is ${offer['usd_per_hour']}/h; {max_hours} h could cost ${worst}, over the budget "
                        f"of ${budget_usd}. Lower max_hours or raise the budget.")
    key = Path(os.environ.get("REEL_HYPERBOLIC_KEY") or "~/.ssh/hyperbolic_ed25519").expanduser()
    if not key.is_file() or not Path(str(key) + ".pub").is_file():
        raise ReelError(f"no SSH key at {key} (with its .pub): set REEL_HYPERBOLIC_KEY to a key saved on the Hyperbolic account")
    try:
        key_id = hyperjob.key_id(Path(str(key) + ".pub"))
    except hyperjob.ApiError as e:
        raise ReelError(str(e)) from e
    import circuitreel
    cluster = work.cluster(request_id)
    run_dir = state_dir() / "rented" / cluster
    plan = {"backend": "hyperbolic", "cluster": cluster, "gpu": gpu if ":" in gpu else gpu + ":1", "gpu_type": offer["gpu"],
            "gpu_count": count, "region": offer["region"], "cloud": "hyperbolic", "usd_per_hour": offer["usd_per_hour"],
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "workdir": work.folder,
            "script": work.name, "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "weights": weights, "ssh_key": str(key), "ssh_public_key_id": key_id, "autodown": False,
            "setup": setup or environment.setup_script(), "environment": None if setup else environment.summary(),
            "run": (f"export PYTHONPATH=~/reel_pkgs:$PYTHONPATH REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL=hyperbolic:{cluster} "
                    "TOKENIZERS_PARALLELISM=false\n[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                    + GPU_CHECK + f"\ntimeout {int(max_hours * 3600)} {work.shell()}"),
            "warning": "a Hyperbolic machine never shuts itself down: this launch job, rentguard (when installed) and "
                       "terminate are what end the rental"}
    plan.update(work.plan())
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    from .launchjob import rentguard_bin
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.hyperjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": work.args, "cloud": "hyperbolic", "weights": weights},
                     env={"REEL_RENTGUARD": rentguard_bin(os.environ.get("REEL_SKY") or shutil.which("sky") or "sky") or "off"})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


def modal_bin() -> str:
    found = os.environ.get("REEL_MODAL") or shutil.which("modal")
    if not found:
        raise ReelError("Modal's `modal` command is not on this machine's PATH (set REEL_MODAL to where it is)")
    return found


def _launch_modal(index, request_id, gpu, max_hours, budget_usd, work, setup, confirm_spend, usd_per_hour) -> S.Launch:
    if usd_per_hour is None or usd_per_hour <= 0:
        raise ReelError("for Modal pass usd_per_hour, the GPU's hourly price from modal.com/pricing: SkyPilot's "
                        "catalogue has no Modal prices, and the budget cannot be enforced without one")
    if setup:
        raise ReelError("setup is a shell script for a rented machine; on Modal the container image is built from reel's "
                        "pinned environment (reel/environment.lock), and a script that needs more is not supported yet")
    worst = round(usd_per_hour * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"{gpu} on Modal at ${usd_per_hour}/h for {max_hours} h could cost ${worst}, over the budget of "
                        f"${budget_usd}. Lower max_hours or raise the budget.")
    import circuitreel
    from . import modaljob
    from .launchjob import rentguard_bin
    name = work.cluster(request_id)
    run_dir = state_dir() / "rented" / name
    plan = {"backend": "modal", "cluster": name, "gpu": gpu, "cloud": "modal", "usd_per_hour": usd_per_hour,
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "workdir": work.folder,
            "script": work.name, "args": work.args,
            "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "environment": environment.summary(), "environment_lock": str(environment.LOCK)}
    guard = rentguard_bin(modal_bin())
    # Three things end a Modal run, in this order: the launch job at max_hours, rentguard five minutes later (in a
    # process of its own), and Modal's own timeout ten minutes later. Without rentguard, Modal's timeout is at max_hours.
    plan.update(guard="rentguard" if guard else "Modal's own timeout only",
                function_timeout_s=int(max_hours * 3600) + (600 if guard else 0))
    plan.update(work.plan())
    plan["modal_app_py"] = modaljob.app_source(plan)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to start this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "modal_app.py").write_text(plan["modal_app_py"])
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.modaljob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": plan["args"], "cloud": "modal", "usd_per_hour": usd_per_hour},
                     env={"REEL_MODAL": modal_bin(), "REEL_RENTGUARD": rentguard_bin(modal_bin()) or "off"})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


def terminate(index: Index, cluster: str, request_id: str) -> S.Job:
    """Tear a rented machine down by its cluster name. Safe to repeat; it never starts a machine."""
    if not re.fullmatch(r"[A-Za-z0-9-]{1,60}", cluster or ""):
        raise ReelError("cluster is the name launch gave, like reel-1a2b3c4d")
    run_dir = state_dir() / "rented" / cluster
    plan = {}
    try:
        plan = json.loads((run_dir / "launch-plan.json").read_text())
    except (OSError, ValueError):
        pass
    env = None
    if plan.get("backend") == "hyperbolic":
        command = [sys.executable, "-m", "reel.hyperjob", "--terminate", cluster]
    elif plan.get("backend") == "modal":                        # an app from `modal run` can only be stopped by its id
        command, env = [sys.executable, "-m", "reel.modaljob", "--terminate", cluster], {"REEL_MODAL": modal_bin()}
    else:
        command = [sky_bin(), "down", "-y", cluster]
    return jobs.start(index, "terminate", str(run_dir), command, request_id, {"cluster": cluster}, env=env)
