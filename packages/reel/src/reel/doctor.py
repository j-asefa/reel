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

from . import launchjob as guard_mod, orchestrate
from .index import state_dir

INSTALL = "run install.sh from the repository's root with --providers, or see docs/first-run.md"


def _run(cmd: list, timeout: float = 60.0, env: Optional[dict] = None):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, env=env)
        return out.returncode, (out.stdout or "") + (out.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return 127, f"{type(e).__name__}: {e}"


_HEX_SHA = re.compile(r"^[0-9a-f]{7,40}$")


def _installed_file(installed_path: Optional[Path] = None) -> Path:
    if installed_path is not None:
        return Path(installed_path)
    env_path = os.environ.get("REEL_INSTALLED")
    if env_path:
        return Path(env_path).expanduser()
    return Path(sys.prefix).parent / "INSTALLED"


def install_info(installed_path: Optional[Path] = None, check_remote: bool = True) -> dict:
    """Read $REEL_HOME/INSTALLED and, when possible without failing offline, check origin/main."""
    path = _installed_file(installed_path)
    if not path.is_file():
        return {"present": False, "mode": "unmanaged", "path": str(path)}
    meta: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    except OSError:
        return {"present": False, "mode": "unmanaged", "path": str(path)}

    commit = meta.get("commit", "unknown")
    short_commit = meta.get("short_commit") or (commit[:7] if _HEX_SHA.match(commit) else commit)
    repo = meta.get("repo") or None
    info: dict = {
        "present": True,
        "path": str(path),
        "mode": meta.get("mode", "unknown"),
        "commit": commit,
        "short_commit": short_commit,
        "ref": meta.get("ref") or None,
        "installed_at": meta.get("installed_at") or None,
        "repo": repo,
        "origin_main": None,
        "origin_main_source": None,
        "on_origin_main": None,
        "behind": None,
        "up_to_date": None,
        "warning": None,
    }
    if not check_remote or not repo or not _HEX_SHA.match(commit):
        return info
    if not Path(repo).is_dir():
        info["warning"] = (
            f"installed from {repo}, which no longer exists; cannot check origin/main "
            "(re-run ./install.sh --pin origin/main from a persistent checkout such as ~/projects/reel)"
        )
        return info

    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    target_sha: Optional[str] = None
    source: Optional[str] = None

    code, out = _run(["git", "-C", repo, "ls-remote", "--heads", "origin", "main"], timeout=5.0, env=git_env)
    if code == 0:
        for line in out.splitlines():
            parts = line.split()
            if parts and _HEX_SHA.match(parts[0]):
                target_sha = parts[0]
                source = "remote"
                break

    if target_sha is None:
        code, out = _run(["git", "-C", repo, "rev-parse", "--verify", "origin/main"], timeout=5.0, env=git_env)
        cand = out.strip().splitlines()[0].strip() if out.strip() else ""
        if code == 0 and _HEX_SHA.match(cand):
            target_sha = cand
            source = "local"

    if target_sha is None:
        return info

    info["origin_main"] = target_sha
    info["origin_main_source"] = source
    if target_sha == commit or target_sha.startswith(commit):
        info["on_origin_main"] = True
        info["behind"] = 0
        info["up_to_date"] = True
        return info

    which = "origin/main" if source == "remote" else "local origin/main"
    have_target, _ = _run(["git", "-C", repo, "cat-file", "-e", f"{target_sha}^{{commit}}"], timeout=5.0, env=git_env)
    if have_target == 0:
        anc_code, _ = _run(["git", "-C", repo, "merge-base", "--is-ancestor", commit, target_sha], timeout=5.0, env=git_env)
        if anc_code not in (0, 1):
            info["warning"] = (
                f"could not check whether installed {short_commit} is on {which} ({target_sha[:7]})"
            )
            return info
        c_code, c_out = _run(["git", "-C", repo, "rev-list", "--count", f"{commit}..{target_sha}"], timeout=5.0, env=git_env)
        behind = int(c_out.strip()) if c_code == 0 and c_out.strip().isdigit() else None
        if anc_code == 1:
            info["on_origin_main"] = False
            info["behind"] = behind
            info["up_to_date"] = False
            if behind is not None and behind > 0:
                info["warning"] = (
                    f"installed {short_commit} is not on {which} ({target_sha[:7]}; diverged, {behind} commit(s) behind); "
                    "check `rentguard status` then re-run ./install.sh --pin origin/main"
                )
            else:
                info["warning"] = (
                    f"installed {short_commit} is not on {which} ({target_sha[:7]}); "
                    "check `rentguard status` then re-run ./install.sh --pin origin/main"
                )
            return info
        info["on_origin_main"] = True
        if behind is not None:
            info["behind"] = behind
            info["up_to_date"] = behind == 0
            if behind > 0:
                info["warning"] = (
                    f"installed {short_commit} is {behind} commit(s) behind {which} ({target_sha[:7]}); "
                    "check `rentguard status` then re-run ./install.sh --pin origin/main"
                )
            return info

    info["up_to_date"] = False
    info["warning"] = (
        f"installed {short_commit} differs from origin/main ({target_sha[:7]}); "
        f"run `git -C {repo} fetch origin main`, check `rentguard status`, then re-run ./install.sh --pin origin/main"
    )
    return info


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


def _guard_report() -> dict:
    res = guard_mod.resolve_rentguard()
    hyp = guard_mod.check_rentguard_compatibility(
        res["path"],
        "start",
        guard_mod.HYPERBOLIC_START_FLAGS + guard_mod.HYPERBOLIC_HANG_FLAGS,
        version=res["version"],
        cloud="hyperbolic",
        source=res["source"],
    )
    lam = guard_mod.check_rentguard_compatibility(
        res["path"],
        "attach",
        guard_mod.LAMBDA_ATTACH_FLAGS,
        version=res["version"],
        cloud="lambda",
        source=res["source"],
    )
    warnings: list[str] = []
    if res.get("warning"):
        warnings.append(res["warning"])
    if res.get("unpinned_warning"):
        warnings.append(res["unpinned_warning"])
    if res.get("shadow_warning"):
        warnings.append(res["shadow_warning"])
    if res["path"]:
        for chk in (hyp, lam):
            if not chk["ok"] and chk.get("error"):
                warnings.append(chk["error"])
    return {
        "rentguard": res["path"],
        "installed": bool(res["path"]),
        "source": res["source"],
        "version": res["version"],
        "pinned": res.get("pinned"),
        "install_path": res["install_path"],
        "path_first": res["path_first"],
        "path_shadow": res["path_shadow"],
        "compatible": hyp["ok"] and lam["ok"],
        "checks": {"hyperbolic": hyp, "lambda": lam},
        "warnings": warnings,
    }


def hyperbolic(deep: bool, guard_info: Optional[dict] = None) -> dict:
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
    g = guard_info if guard_info is not None else _guard_report()
    hyp_chk = g["checks"]["hyperbolic"]
    if not hyp_chk["ok"]:
        out["problems"].append(_problem(hyp_chk["error"], hyp_chk["fix"] or INSTALL))
    return out


def skypilot(deep: bool, guard_info: Optional[dict] = None) -> dict:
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
    g = guard_info if guard_info is not None else _guard_report()
    if not out["clouds"]:
        out["problems"].append(_problem("no cloud credentials SkyPilot can use were found",
                                        "for Lambda: put the API key in ~/.lambda_cloud/lambda_keys as `api_key = ...`; "
                                        f"then {tool} check"))
    elif "lambda" in out["clouds"]:
        lam_chk = g["checks"]["lambda"]
        if not lam_chk["ok"]:
            out["problems"].append(_problem(lam_chk["error"], lam_chk["fix"] or INSTALL))
        elif not (os.environ.get("LAMBDA_API_KEY") or Path("~/.config/rentguard/lambda.env").expanduser().is_file()):
            out["problems"].append(_problem(
                "rentguard cannot watch Lambda machines until LAMBDA_API_KEY is configured (Lambda launches fail closed without a watcher)",
                "put LAMBDA_API_KEY=... in ~/.config/rentguard/lambda.env (chmod 600)",
            ))
    return out


def check(deep: bool = False) -> dict:
    """The whole report: ``ready`` lists the providers a launch can use now, ``next`` says what to do."""
    guard_info = _guard_report()
    providers = {"modal": modal(deep), "hyperbolic": hyperbolic(deep, guard_info), "lambda": skypilot(deep, guard_info)}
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
            "spend_allowed": spend, "guard": guard_info, "install": install_info(), "here": here, "next": nxt}


def text(report: dict) -> str:
    lines = [f"reel on Python {report['here']['python']}, state in {report['here']['state']}"]
    inst = report.get("install") or {}
    if inst.get("present"):
        when = f" ({inst['installed_at']})" if inst.get("installed_at") else ""
        src = f" from {inst['repo']}" if inst.get("repo") else ""
        lines.append(f"install: {inst.get('mode', 'unknown')} at {inst.get('short_commit', 'unknown')}{when}{src}")
        if inst.get("warning"):
            lines.append(f"  warning: {inst['warning']}")
    for name, p in report["providers"].items():
        lines.append(f"\n{name}: {'ready' if p['ready'] else 'not ready'}  ({p['how']})")
        for problem in p["problems"]:
            lines += [f"  problem: {problem['problem']}", f"  fix:     {problem['fix']}"]
        for note in p["notes"]:
            lines.append(f"  note:    {note}")
        if p.get("clouds"):
            lines.append(f"  clouds:  {', '.join(p['clouds'])}")
    g = report["guard"]
    if g["installed"]:
        ver = f" ({g['version']})" if g.get("version") else ""
        src = f" [{g['source']}]" if g.get("source") else ""
        lines.append(f"\nguard: rentguard at {g['rentguard']}{ver}{src}")
    else:
        lines.append("\nguard: rentguard NOT installed: Hyperbolic and Lambda launches will refuse to rent")
    for w in g.get("warnings") or []:
        lines.append(f"  warning: {w}")
    lines.append(f"spending: {'allowed for this process' if report['spend_allowed'] else 'not allowed (REEL_ALLOW_SPEND is not 1): launches only plan'}")
    if not report["deep"]:
        lines.append("this looked at what is installed and which keys are present; `reel doctor --deep` also asks each provider")
    lines += ["", *("next: " + n for n in report["next"])]
    return "\n".join(lines)
