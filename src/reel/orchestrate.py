"""Renting a GPU to train on, through SkyPilot. Nothing here spends money unless the owner has allowed it.

Two switches must both be on for ``launch`` to rent anything: the server's environment has ``REEL_ALLOW_SPEND=1``
(the owner's decision, made outside the agent), and the call passes ``confirm_spend=true`` with a ``budget_usd``.
Otherwise ``launch`` returns the plan it would have run, and what it would cost at most.

The rental is driven from this machine by ``reel.launchjob``: it launches, copies the run's records back while it
trains, and tears the machine down when the run ends, when ``max_hours`` passes or when the estimated spend reaches
the budget, whichever is first.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

from . import jobs, shapes as S, train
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


def launch(index: Index, request_id: str, gpu: str, max_hours: float, budget_usd: float, script: Optional[str] = None,
           template: Optional[str] = None, args: Optional[list[str]] = None, cloud: Optional[str] = None,
           setup: Optional[str] = None, weights: bool = False, confirm_spend: bool = False,
           usd_per_hour: Optional[float] = None) -> S.Launch:
    """Plan, and if allowed start, a training run on a rented GPU. ``cloud="modal"`` goes to Modal, which SkyPilot
    does not cover; every other cloud goes through SkyPilot."""
    earlier = index.job(request_id=request_id) if request_id else None
    if earlier is not None:
        plan = json.loads((Path(earlier["run_dir"]) / "launch-plan.json").read_text())
        return S.Launch(as_of=time.time(), started=True, plan=plan, job=jobs._shape(jobs.resolve(index, earlier)), reason=None)
    if not 0 < max_hours <= 72:
        raise ReelError("max_hours must be more than 0 and at most 72")
    if budget_usd <= 0:
        raise ReelError("budget_usd must be positive")
    path = train.resolve_script(script, template)
    if (cloud or "").lower() == "modal":
        return _launch_modal(index, request_id, gpu, max_hours, budget_usd, path, args, setup, confirm_spend, usd_per_hour)
    if (cloud or "").lower() == "hyperbolic":
        return _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, path, args, setup, weights, confirm_spend)
    offer = list_offers(gpu, cloud, limit=1).offers[0]
    if usd_per_hour is not None:
        raise ReelError("usd_per_hour is only for Modal, whose prices SkyPilot's catalogue does not have")
    worst = round(offer.usd_per_hour * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"the cheapest {gpu} is ${offer.usd_per_hour}/h on {offer.cloud}; {max_hours} h could cost ${worst}, "
                        f"over the budget of ${budget_usd}. Lower max_hours, raise the budget or pick another GPU.")
    import circuitreel
    cluster = "reel-" + uuid.uuid4().hex[:8]
    run_dir = state_dir() / "rented" / cluster
    quoted = " ".join("'" + str(x).replace("'", "'\\''") + "'" for x in (args or []))
    plan = {
        "cluster": cluster, "gpu": gpu if ":" in gpu else gpu + ":1", "cloud": cloud or offer.cloud,
        "usd_per_hour": offer.usd_per_hour, "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst,
        "workdir": str(path.parent), "script": path.name, "circuitreel_src": str(Path(circuitreel.__file__).parent),
        "remote_run_dir": "~/reel_run", "remote": f"{cluster}:reel_run", "local_run_dir": str(run_dir), "weights": weights,
        # Its own virtual environment, with a torch that can see this machine's GPU. Three real launches taught this:
        # torch straight from PyPI could not see an A10 (its CUDA runtime was newer than the image's driver) and the
        # run trained on the CPU; borrowing the image's own packages gave a torch that saw the GPU and a PIL and a
        # numpy too old for transformers. So: try torch builds, newest CUDA first, and keep the first that sees it.
        "setup": setup or (
            "python3 -m venv ~/reel_venv\n"
            "for idx in https://download.pytorch.org/whl/cu126 https://download.pytorch.org/whl/cu124 "
            "https://download.pytorch.org/whl/cu121 pypi; do\n"
            "  if [ $idx = pypi ]; then ~/reel_venv/bin/pip install -q --force-reinstall torch || continue\n"
            "  else ~/reel_venv/bin/pip install -q --force-reinstall torch --index-url $idx || continue; fi\n"
            "  ~/reel_venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' "
            "&& echo \"reel: torch from $idx sees the GPU\" && break\n"
            "done\n"
            "~/reel_venv/bin/pip install -q transformers peft accelerate safetensors"),
        "run": (f"export PYTHONPATH=~/reel_pkgs:$PYTHONPATH REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL=sky:{cluster} "
                "TOKENIZERS_PARALLELISM=false\n"
                "[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                # paying for a GPU the trainer cannot see is the failure to stop at once
                "python -c 'import torch, sys; ok = torch.cuda.is_available(); "
                "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
                "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }\n"
                f"timeout {int(max_hours * 3600)} python {path.name} {quoted}".rstrip()),
        "idle_minutes_to_autodown": 10,
        # SkyPilot refuses autodown on some clouds. There the machine does not shut itself down when idle, so if the
        # launch job is killed it keeps running, and billing, until `terminate` or the provider's console stops it.
        "autodown": (cloud or offer.cloud).lower() not in NO_AUTODOWN,
    }
    if not plan["autodown"]:
        plan["warning"] = (f"{plan['cloud']} has no autodown in SkyPilot: only this launch job tears the machine down. If "
                           "the job is killed, the machine keeps running until terminate is called")
    plan["task_yaml"] = _task_yaml(plan)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "task.yaml").write_text(plan["task_yaml"])
    job = jobs.start(index, "launch", str(run_dir), [sys.executable, "-m", "reel.launchjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(path),
                                  "args": [str(x) for x in (args or [])], "cloud": cloud, "weights": weights},
                     env={"REEL_SKY": sky_bin()})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


DEFAULT_SETUP = (
    "python3 -m venv ~/reel_venv\n"
    "for idx in https://download.pytorch.org/whl/cu126 https://download.pytorch.org/whl/cu124 "
    "https://download.pytorch.org/whl/cu121 pypi; do\n"
    "  if [ $idx = pypi ]; then ~/reel_venv/bin/pip install -q --force-reinstall torch || continue\n"
    "  else ~/reel_venv/bin/pip install -q --force-reinstall torch --index-url $idx || continue; fi\n"
    "  ~/reel_venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' "
    "&& echo \"reel: torch from $idx sees the GPU\" && break\n"
    "done\n"
    "~/reel_venv/bin/pip install -q transformers peft accelerate safetensors")
GPU_CHECK = ("python -c 'import torch, sys; ok = torch.cuda.is_available(); "
             "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
             "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }")


def _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, path, args, setup, weights, confirm_spend) -> S.Launch:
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
    cluster = "reel-" + uuid.uuid4().hex[:8]
    run_dir = state_dir() / "rented" / cluster
    quoted = " ".join("'" + str(x).replace("'", "'\\''") + "'" for x in (args or []))
    plan = {"backend": "hyperbolic", "cluster": cluster, "gpu": gpu if ":" in gpu else gpu + ":1", "gpu_type": offer["gpu"],
            "gpu_count": count, "region": offer["region"], "cloud": "hyperbolic", "usd_per_hour": offer["usd_per_hour"],
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "workdir": str(path.parent),
            "script": path.name, "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "weights": weights, "ssh_key": str(key), "ssh_public_key_id": key_id, "autodown": False,
            "setup": setup or DEFAULT_SETUP,
            "run": (f"export PYTHONPATH=~/reel_pkgs:$PYTHONPATH REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL=hyperbolic:{cluster} "
                    "TOKENIZERS_PARALLELISM=false\n[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                    + GPU_CHECK + f"\ntimeout {int(max_hours * 3600)} python {path.name} {quoted}".rstrip()),
            "warning": "a Hyperbolic machine never shuts itself down: this launch job, rentguard (when installed) and "
                       "terminate are what end the rental"}
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    from .launchjob import rentguard_bin
    job = jobs.start(index, "launch", str(run_dir), [sys.executable, "-m", "reel.hyperjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(path),
                                  "args": [str(x) for x in (args or [])], "cloud": "hyperbolic", "weights": weights},
                     env={"REEL_RENTGUARD": rentguard_bin(os.environ.get("REEL_SKY") or shutil.which("sky") or "sky") or "off"})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


def modal_bin() -> str:
    found = os.environ.get("REEL_MODAL") or shutil.which("modal")
    if not found:
        raise ReelError("Modal's `modal` command is not on this machine's PATH (set REEL_MODAL to where it is)")
    return found


def _launch_modal(index, request_id, gpu, max_hours, budget_usd, path, args, setup, confirm_spend, usd_per_hour) -> S.Launch:
    if usd_per_hour is None or usd_per_hour <= 0:
        raise ReelError("for Modal pass usd_per_hour, the GPU's hourly price from modal.com/pricing: SkyPilot's "
                        "catalogue has no Modal prices, and the budget cannot be enforced without one")
    if setup:
        raise ReelError("setup is a shell script for a rented machine; on Modal the container image installs torch, "
                        "transformers, peft, accelerate and safetensors, and a script that needs more is not supported yet")
    worst = round(usd_per_hour * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"{gpu} on Modal at ${usd_per_hour}/h for {max_hours} h could cost ${worst}, over the budget of "
                        f"${budget_usd}. Lower max_hours or raise the budget.")
    import circuitreel
    from . import modaljob
    name = "reel-" + uuid.uuid4().hex[:8]
    run_dir = state_dir() / "rented" / name
    plan = {"backend": "modal", "cluster": name, "gpu": gpu, "cloud": "modal", "usd_per_hour": usd_per_hour,
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "workdir": str(path.parent),
            "script": path.name, "args": [str(x) for x in (args or [])],
            "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "pip": ["torch", "transformers", "peft", "accelerate", "safetensors"],
            "never_run_for_real": "reel's Modal path has only been tested against a stand-in for the modal command"}
    plan["modal_app_py"] = modaljob.app_source(plan)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to start this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "modal_app.py").write_text(plan["modal_app_py"])
    job = jobs.start(index, "launch", str(run_dir), [sys.executable, "-m", "reel.modaljob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(path),
                                  "args": plan["args"], "cloud": "modal", "usd_per_hour": usd_per_hour},
                     env={"REEL_MODAL": modal_bin()})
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
    if plan.get("backend") == "hyperbolic":
        command = [sys.executable, "-m", "reel.hyperjob", "--terminate", cluster]
    else:
        command = [modal_bin(), "app", "stop", cluster] if plan.get("backend") == "modal" else [sky_bin(), "down", "-y", cluster]
    return jobs.start(index, "terminate", str(run_dir), command, request_id, {"cluster": cluster})
