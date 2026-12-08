"""Is this machine ready to run something? ``reel doctor`` and the ``check_setup`` tool.

For each provider it says whether a launch could work and, when not, the one thing to do about it. It reads what is
installed and which credentials are present; it rents nothing. ``deep`` also asks each provider a free question
(does this key work?), which takes up to a minute.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import orchestrate
from .index import state_dir
from .launchjob import rentguard_bin

INSTALL = "run install.sh from the repository's root with --providers, or see docs/first-run.md"


def _run(cmd: list, timeout: float = 60.0):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return out.returncode, (out.stdout or "") + (out.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return 127, f"{type(e).__name__}: {e}"


def _problem(what: str, fix: str) -> dict:
    return {"problem": what, "fix": fix}


def modal(deep: bool) -> dict:
    out = {"how": "reel's own driver over the modal command", "problems": [], "notes": []}
    tool = orchestrate.find_tool("modal", "REEL_MODAL")
    if not tool:
        out["problems"].append(_problem("the modal command is not installed", INSTALL + " (or: pip install modal)"))
        return out
    out["command"] = tool
    if not (os.environ.get("MODAL_TOKEN_ID") or Path("~/.modal.toml").expanduser().is_file()):
        out["problems"].append(_problem("no Modal token on this machine", f"{tool} token new"))
    elif deep:
        code, said = _run([tool, "profile", "current"])
        if code != 0:
            out["problems"].append(_problem(f"Modal did not accept the token here ({said.strip()[-120:]})", f"{tool} token new"))
    out["notes"].append("prices: reel knows Modal's list price for " + ", ".join(sorted(orchestrate.MODAL_PRICES))
                        + "; pass usd_per_hour for any other GPU")
    return out


def hyperbolic(deep: bool) -> dict:
    from . import hyperjob
    out = {"how": "reel's own driver over Hyperbolic's API", "problems": [], "notes": []}
    try:
        hyperjob.token()
    except hyperjob.ApiError:
        out["problems"].append(_problem("no Hyperbolic API key on this machine",
                                        "put HYPERBOLIC_API_TOKEN=... in ~/.config/rentguard/hyperbolic.env or the key in ~/.hyperbolic/api_key (chmod 600)"))
        return out
    key = Path(os.environ.get("REEL_HYPERBOLIC_KEY") or "~/.ssh/hyperbolic_ed25519").expanduser()
    if not key.is_file():
        out["problems"].append(_problem(f"no SSH key at {key}", f"ssh-keygen -t ed25519 -N '' -f {key}, then add {key}.pub to "
                                        "the Hyperbolic account (Settings, SSH keys)"))
    elif not Path(str(key) + ".pub").is_file():
        out["problems"].append(_problem(f"{key}.pub is missing", f"ssh-keygen -y -f {key} > {key}.pub"))
    elif deep:
        try:
            hyperjob.key_id(Path(str(key) + ".pub"))
            offers = hyperjob.options()
            out["notes"].append("rentable now: " + ", ".join(sorted({f"{o['count']}x {o['gpu']} ${o['usd_per_hour']}/h" for o in offers})[:6]))
        except hyperjob.ApiError as e:
            out["problems"].append(_problem(str(e)[:200], f"check the API key, and that {key}.pub is saved on the Hyperbolic account"))
    if not rentguard_bin():
        out["problems"].append(_problem("rentguard is not installed, and a Hyperbolic machine never shuts itself down", INSTALL))
    return out


def skypilot(deep: bool) -> dict:
    """Lambda and the other clouds SkyPilot reaches."""
    out = {"how": "SkyPilot", "problems": [], "notes": [], "clouds": []}
    tool = orchestrate.find_tool("sky", "REEL_SKY")
    if not tool:
        out["problems"].append(_problem("SkyPilot's sky command is not installed", INSTALL + ' (or: pip install "skypilot[lambda]")'))
        return out
    out["command"] = tool
    if Path("~/.lambda_cloud/lambda_keys").expanduser().is_file():
        out["clouds"].append("lambda")
    if deep:
        code, said = _run([tool, "check"], timeout=240)
        plain = re.sub(r"\x1b\[[0-9;]*m", "", said)
        enabled = sorted({m.group(1).strip().lower() for m in re.finditer(r"^\s*([A-Za-z0-9 ]+): enabled", plain, re.M)})
        out["clouds"] = enabled or out["clouds"]
        if code != 0 and not out["clouds"]:
            out["problems"].append(_problem("sky check found no cloud it can use", f"{tool} check, and follow what it says"))
    if not out["clouds"]:
        out["problems"].append(_problem("no cloud credentials SkyPilot can use were found",
                                        "for Lambda: put the API key in ~/.lambda_cloud/lambda_keys as `api_key = ...`; "
                                        f"then {tool} check"))
    elif "lambda" in out["clouds"] and rentguard_bin() and not (
            os.environ.get("LAMBDA_API_KEY") or Path("~/.config/rentguard/lambda.env").expanduser().is_file()):
        out["notes"].append("rentguard cannot watch Lambda machines until its own copy of the key is in "
                            "~/.config/rentguard/lambda.env as LAMBDA_API_KEY=...; launches work without it, unguarded")
    return out


def check(deep: bool = False) -> dict:
    """The whole report: ``ready`` lists the providers a launch can use now, ``next`` says what to do."""
    providers = {"modal": modal(deep), "hyperbolic": hyperbolic(deep), "lambda": skypilot(deep)}
    guard = rentguard_bin()
    spend = orchestrate.spend_allowed()
    try:
        state_dir().mkdir(parents=True, exist_ok=True)
        writable = os.access(state_dir(), os.W_OK)
    except OSError:
        writable = False
    here = {"python": sys.version.split()[0], "state": str(state_dir()), "state_writable": writable,
            "circuitreel": importlib.util.find_spec("circuitreel") is not None,
            "torch": importlib.util.find_spec("torch") is not None}
    missing = [m for m in ("torch", "transformers", "peft") if importlib.util.find_spec(m) is None]
    local = {"how": "trains on this machine: nothing is rented", "problems": [], "notes": []}
    if missing:
        local["problems"].append(_problem(f"{', '.join(missing)} not installed in reel's environment",
                                          "install reel with the `local` extra (install.sh does this)"))
    else:
        from . import preflight
        machine = preflight.here()
        here["device"] = machine
        local["notes"].append(f"it would train on {machine['name']}" + (f", {machine['memory_gb']} GB" if machine["memory_gb"] else "")
                              + ("; a CPU is fine for a model of a few hundred million parameters and slow beyond that"
                                 if machine["device"] == "cpu" else ""))
    providers = {"here": local, **providers}
    for p in providers.values():
        p["ready"] = not p["problems"]
    ready = [name for name, p in providers.items() if p["ready"]]
    rentable = [name for name in ready if name != "here"]
    nxt = []
    if not here["circuitreel"]:
        nxt.append("circuitreel is not installed in this environment: " + INSTALL)
    if "here" in ready:
        nxt.append("this machine can train a small model now, with nothing rented: reel first-run --cloud here")
    if not rentable:
        nxt.append("to rent a GPU, connect one provider: Modal is the quickest (an account and `modal token new`)")
    elif not spend:
        nxt.append("to let this server rent, start it with REEL_ALLOW_SPEND=1 in its environment; "
                   f"or try a guided first run from a terminal: reel first-run --cloud {rentable[0]}")
    else:
        nxt.append(f"ready to launch on {', '.join(rentable)}")
    return {"schema": "reel.setup/1", "as_of": time.time(), "deep": deep, "ready": ready, "rentable": rentable, "providers": providers,
            "spend_allowed": spend, "guard": {"rentguard": guard, "installed": bool(guard)}, "here": here, "next": nxt}


def text(report: dict) -> str:
    lines = [f"reel on Python {report['here']['python']}, state in {report['here']['state']}"]
    for name, p in report["providers"].items():
        lines.append(f"\n{name}: {'ready' if p['ready'] else 'not ready'}  ({p['how']})")
        for problem in p["problems"]:
            lines += [f"  problem: {problem['problem']}", f"  fix:     {problem['fix']}"]
        for note in p["notes"]:
            lines.append(f"  note:    {note}")
        if p.get("clouds"):
            lines.append(f"  clouds:  {', '.join(p['clouds'])}")
    lines.append(f"\nguard: {'rentguard at ' + report['guard']['rentguard'] if report['guard']['installed'] else 'rentguard NOT installed: only the launch job and the provider end a run'}")
    lines.append(f"spending: {'allowed for this process' if report['spend_allowed'] else 'not allowed (REEL_ALLOW_SPEND is not 1): launches only plan'}")
    if not report["deep"]:
        lines.append("this looked at what is installed and which keys are present; `reel doctor --deep` also asks each provider")
    lines += ["", *("next: " + n for n in report["next"])]
    return "\n".join(lines)
