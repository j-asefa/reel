"""Renting a GPU to train on, through SkyPilot. Nothing here spends money unless the owner has allowed it.

Two switches must both be on for ``launch`` to rent anything: the server's environment has ``REEL_ALLOW_SPEND=1``
(the owner's decision, made outside the agent), and the call passes ``confirm_spend=true`` with a ``budget_usd``.
Otherwise ``launch`` returns the plan it would have run, and what it would cost at most.

The rental is driven from this machine by ``reel.launchjob``: it launches, copies the run's records back while it
trains, and tears the machine down when the run ends, when ``max_hours`` passes or when the estimated spend reaches
the budget, whichever is first.
"""
from __future__ import annotations

import fcntl
import getpass
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Optional

from . import environment, jobs, mirror, runs, shapes as S, train
from .index import Index, state_dir
from .runs import ReelError

ROW = re.compile(r"^(\S+)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\$ [\d.]+|-)\s+(\$ [\d.]+|-)\s+(\S+)\s*$")


NO_AUTODOWN = ("hyperbolic", "slurm")   # found by launching: "autodown: Auto-down not supported" (SkyPilot 0.14.3)


# Variables of this server's environment a launch may hand to the machine: the trackers' own. Their values are read
# when the machine is started and are never written into a plan, a task file or a record here.
PASSABLE = ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_BASE_URL", "WANDB_RUN_GROUP",
            "MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_TOKEN",
            "MLFLOW_EXPERIMENT_NAME", "TRACKIO_PROJECT", "TRACKIO_SPACE_ID", "HF_TOKEN")


def passable(names: Optional[list]) -> list:
    """Check ``pass_env``: each name must be a tracker's variable (or one the owner added in ``REEL_PASS_ENV``,
    comma-separated) and must be set here. Returns the names, in order, without repeats."""
    allowed = set(PASSABLE) | {n.strip() for n in (os.environ.get("REEL_PASS_ENV") or "").split(",") if n.strip()}
    out = []
    for name in names or []:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ReelError(f"pass_env takes the names of environment variables, not {name!r}; values are never given in a call")
        if name not in allowed:
            raise ReelError(f"{name} may not be passed to a rented machine. Allowed: the trackers' variables "
                            f"({', '.join(PASSABLE)}) and any the owner lists in REEL_PASS_ENV")
        if not os.environ.get(name):
            raise ReelError(f"{name} is not set in this server's environment, so there is nothing to pass")
        if name not in out:
            out.append(name)
    return out


def is_slurm(cloud: Optional[str]) -> bool:
    """``"slurm"``, or SkyPilot's fuller form ``"slurm/CLUSTER"`` or ``"slurm/CLUSTER/PARTITION"``."""
    return (cloud or "").lower().split("/")[0] == "slurm"


def slurm_gpus(infra: str = "slurm") -> list[dict]:
    """The GPU types SkyPilot sees on your Slurm clusters, with how many are free: ``[{"cluster", "gpu",
    "quantities", "free", "total"}]``. Reads ``sky gpus list --infra slurm``; costs nothing and submits nothing."""
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", infra):
        raise ReelError('a Slurm target looks like "slurm", "slurm/CLUSTER" or "slurm/CLUSTER/PARTITION"')
    out = None
    for verb in (["gpus", "list"], ["show-gpus"]):                # the second is the name before SkyPilot 0.14
        try:
            out = subprocess.run([sky_bin(), *verb, "--infra", infra], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired as e:
            raise ReelError("SkyPilot did not answer about Slurm in two minutes") from e
        if out.returncode == 0:
            break
    if out.returncode != 0:
        raise ReelError("SkyPilot could not read your Slurm clusters: " + ((out.stderr or out.stdout).strip()[-300:] or
                        f"exit {out.returncode}") + ". Run `sky check slurm`; clusters are named in ~/.slurm/config")
    rows, cluster = [], None
    for line in out.stdout.splitlines():
        m = re.match(r"\s*Slurm Cluster: (\S+)", line)
        if m:
            cluster = m.group(1)
            continue
        m = re.match(r"\s*(\S+)\s+([\d, ]+?)\s+(\d+) of (\d+) free\s*$", line)
        if m and cluster:
            rows.append({"cluster": cluster, "gpu": m.group(1), "quantities": [int(x) for x in m.group(2).replace(" ", "").split(",") if x],
                         "free": int(m.group(3)), "total": int(m.group(4))})
    return rows


def _slurm_offers(gpu: str, cloud: str, limit: int) -> S.Offers:
    name, _, count = gpu.partition(":")
    count = int(count or 1)
    seen = slurm_gpus(cloud.lower() if "/" in cloud else "slurm")
    rows = [r for r in seen if r["gpu"].lower() == name.lower() and (not r["quantities"] or count <= max(r["quantities"]))]
    if not rows:
        have = ", ".join(sorted({f"{r['gpu']} on {r['cluster']}" for r in seen})) or "no GPUs at all"
        raise ReelError(f"SkyPilot sees no {gpu} on your Slurm clusters ({have}). The name is the GPU type in the "
                        "cluster's own configuration (its GRES), not a product name")
    rows.sort(key=lambda r: -r["free"])
    return S.Offers(as_of=time.time(), gpu=gpu, total=len(rows),
                    note="your own Slurm clusters through SkyPilot: nothing is rented, so no price; most free first",
                    offers=[S.Offer(gpu=r["gpu"], count=count, cloud="Slurm", instance_type=r["cluster"], usd_per_hour=0.0,
                                    region=r["cluster"], available=f"{r['free']} of {r['total']} free") for r in rows[:limit]])


def find_tool(name: str, env: str) -> Optional[str]:
    """Where a provider's command is: the variable that names it, the PATH, beside this Python (one environment for
    everything), or the tools folder the installer makes (``~/.reel/tools``, since SkyPilot's pins and ours differ)."""
    named = os.environ.get(env)
    if named and named != "off":
        return named
    for folder in (None, Path(sys.executable).parent, Path("~/.reel/tools/bin").expanduser()):
        found = shutil.which(name) if folder is None else (str(folder / name) if (folder / name).exists() else None)
        if found:
            return found
    return None


def sky_bin() -> str:
    found = find_tool("sky", "REEL_SKY")
    if not found:
        raise ReelError("SkyPilot's `sky` command was not found (set REEL_SKY to where it is, or run `reel doctor`)")
    return found


def spend_allowed() -> bool:
    return os.environ.get("REEL_ALLOW_SPEND") == "1"


def session_budget() -> Optional[float]:
    """The most all of this server's launches together may cost, when its owner set one (``REEL_SESSION_BUDGET_USD``)."""
    raw = os.environ.get("REEL_SESSION_BUDGET_USD")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ReelError(f"REEL_SESSION_BUDGET_USD is {raw!r}, which is not a number of dollars") from None


def committed_usd(index: Index, but: Optional[str] = None) -> float:
    """What this server's launches have cost or could still cost: a launch that has ended counts for what it is
    estimated to have cost, one still going for the most its plan allows. ``but`` is a request_id left out (the
    launch being asked about, when the call is a repeat)."""
    total = 0.0
    for job in index.jobs():
        if job["kind"] != "launch" or (but and job.get("request_id") == but):
            continue
        folder = Path(job["run_dir"])
        plan, record = runs._json(folder / "launch-plan.json") or {}, runs._json(folder / "launch.json") or {}
        lim = runs._json(folder / "limits.json") or {}
        most = float(plan.get("max_cost_usd") or 0.0)
        if lim:
            rate = float(plan.get("usd_per_hour") or 0.0)
            ext_budget = float(lim.get("budget_usd") or 0.0)
            ext_hours = float(lim.get("max_hours") or 0.0)
            most = max(most, ext_budget, round(rate * ext_hours, 2))
        spent = record.get("estimated_usd")
        total += min(most, float(spent)) if record.get("ended_unix") is not None and spent is not None else most
    return round(total, 4)


def within_session_budget(index: Index, plan: dict, request_id: str) -> None:
    """Refuse a launch that would take this server's launches past its owner's session budget. Each launch has its
    own budget already; this is the one across launches, which an agent that launches again cannot raise."""
    budget = session_budget()
    if budget is None:
        return
    so_far, this = committed_usd(index, request_id), float(plan.get("max_cost_usd") or 0.0)
    if so_far + this > budget + 1e-9:
        raise ReelError(f"this server's session budget is ${budget:.2f}: its launches so far account for ${so_far:.2f} and "
                        f"this one could cost up to ${this:.2f}. The owner set the budget (REEL_SESSION_BUDGET_USD in the "
                        "server's environment); it cannot be raised from here. A shorter max_hours or a cheaper GPU may fit.")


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
    if is_slurm(cloud):
        return _slurm_offers(gpu, cloud, limit)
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
    lines = [f"name: {q(plan['cluster'])}", "resources:"]
    if plan.get("gpu"):
        lines.append(f"  accelerators: {q(plan['gpu'])}")
    if plan.get("infra"):                                        # a Slurm cluster, and partition, by SkyPilot's name
        lines.append(f"  infra: {plan['infra']}")
    elif plan.get("cloud"):
        lines.append(f"  cloud: {plan['cloud'].lower()}")
    if plan.get("slurm_time"):
        # The allocation's own time limit, enforced by Slurm: it ends the job if the launch job here is killed.
        lines += ["config:", "  slurm:", "    sbatch_options:", f"      time: {q(plan['slurm_time'])}"]
    lines += [f"workdir: {q(plan['workdir'])}", "file_mounts:", f"  ~/reel_pkgs/circuitreel: {q(plan['circuitreel_src'])}",
              "setup: |", *["  " + line for line in plan["setup"].splitlines()], "run: |",
              *["  " + line for line in plan["run"].splitlines()]]
    return "\n".join(lines) + "\n"


PROBE_OUTPUTS = ("run.json", "answers.json", "dashboard.html", "replies.json")
PROBE_AFTER = 'python -m circuitreel probe "$REEL_RUN_DIR" --device cuda'
PROBES = ("after", "none")
FOLLOW = 'python -m circuitreel probe "$REEL_RUN_DIR" --follow --device cuda'


RUN_DIR = "$REEL_RUN_DIR"
CHECK_FAILED = 97                        # the job's exit code when the script's own check failed before its real work
RUN_DIR_WORD = re.compile(r"\$REEL_RUN_DIR(?![A-Za-z0-9_])")
PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*(\[[A-Za-z0-9_,.\-]+\])?((==|>=|<=|~=|!=|>|<)[A-Za-z0-9_.+!*\-]+)?(,(==|>=|<=|~=|!=|>|<)[A-Za-z0-9_.+!*\-]+)*")


def _shell_arg(x: str, *, worker_var: bool = False) -> str:
    """One argument for the script, quoted so the shell passes it as written, except the words ``$REEL_RUN_DIR``:
    those become the folder on the machine that is copied back here, which only the machine knows.
    When ``worker_var`` is true, ``{worker}`` expands to the bash loop variable ``$i``."""
    quote = lambda s: "'" + s.replace("'", "'\\''") + "'" if s else ""
    if worker_var and "{worker}" in x:
        return '"$i"'.join(_shell_arg(part, worker_var=False) for part in x.split("{worker}"))
    parts = RUN_DIR_WORD.split(x)                                # the whole name only: $REEL_RUN_DIRX is left as written
    if len(parts) == 1:
        return quote(x) or "''"
    return ('"' + RUN_DIR + '"').join(quote(part) for part in parts)


def _resolve_pins(requirements: Optional[str], pins: Optional[list]) -> Optional[list[str]]:
    if not requirements and not pins:
        return None
    specs: list[str] = []
    if requirements:
        req_path = Path(str(requirements)).expanduser().resolve()
        if not req_path.is_file():
            raise ReelError(f"requirements file not found: {req_path}")
        for raw in req_path.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                specs.append(line)
    for item in pins or []:
        s = str(item).strip()
        if s:
            specs.append(s)
    bad = [p for p in specs if not PACKAGE.fullmatch(p)]
    if bad:
        raise ReelError(f"pins must be package specs like torch==2.15.0 or datasets; not {bad[0]!r}")
    return specs


def _parse_upload(spec: str) -> tuple[Path, PurePosixPath]:
    raw = str(spec)
    direct = Path(raw).expanduser()
    if direct.exists():
        src = direct.resolve()
        rel = PurePosixPath(src.name)
    elif ":" in raw:
        src_part, rel_part = raw.rsplit(":", 1)
        src = Path(src_part).expanduser().resolve()
        if not src.exists():
            raise ReelError(f"upload source not found: {src}")
        rel = PurePosixPath(rel_part.rstrip("/"))
    else:
        raise ReelError(f"upload source not found: {direct.resolve()}")
    if not str(rel) or rel.is_absolute() or ".." in rel.parts or str(rel) == ".":
        raise ReelError(f"upload target path must be a relative subpath inside workdir, not {str(rel)!r}")
    return src, rel


def _setup(setup: Optional[str], packages: Optional[list], shared: bool = False) -> str:
    """The shell that prepares the machine: reel's pinned environment (or the caller's own ``setup`` in its place),
    then ``packages`` installed on top of it, so a script that needs one more package, or one pin moved, does not
    have to replace the whole environment. What was installed is printed, for the launch's record of its machine."""
    base = setup or environment.setup_script(shared=shared)
    if not packages:
        return base
    if setup:
        raise ReelError("packages are installed into reel's pinned environment, which a setup of your own replaces: "
                        "give one or the other (a setup of your own installs what it needs itself)")
    bad = [p for p in packages if not PACKAGE.fullmatch(str(p))]
    if bad:
        raise ReelError(f"packages are names with an optional version, like datasets or torch==2.15.0; not {bad[0]!r}")
    if shared:
        raise ReelError("packages are not installed on a Slurm cluster: its environment is shared by every launch. "
                        "Give setup with an environment of your own")
    names = "|".join(sorted({re.split(r"[\[=<>!~]", str(p))[0].lower().replace("_", "-") for p in packages}))
    return (base.rstrip("\n") + "\n"
            + 'export PATH="$HOME/.local/bin:$PATH"\n'
            + "uv pip install --quiet --python ~/reel_venv/bin/python " + " ".join(shlex.quote(str(p)) for p in packages) + "\n"
            + 'echo "reel: packages $(uv pip freeze --python ~/reel_venv/bin/python | tr \'[:upper:]_\' \'[:lower:]-\' | '
            + f"grep -E '^({names})==' | tr '\\n' ' ')\"\n"
            # the libraries again, as they are now: a package may have moved one of them (torch==2.15.0 is the plain case)
            + "~/reel_venv/bin/python -c 'import torch, transformers, peft; print(\"reel: torch\", torch.__version__, "
            + "\"transformers\", transformers.__version__, \"peft\", peft.__version__)'\n")


LINK_ABOVE = 64 * 1024 * 1024       # files this large are hard-linked into a launch's folder; smaller ones are copied


# Wait by PID only after the worker has finished. An ordered wait can deadlock on a
# collective, and Bash's wait -n can miss a job that exited before the first wait.
# Each GNU timeout owns a process group. Keep the failed group for any surviving
# descendants, but only wait for our own outstanding children (never setup jobs).
_WAIT_FOR_WORKERS = r"""
while (( ${#__pids[@]} )); do
  for i in "${!__pids[@]}"; do
    __pid=${__pids[$i]}
    if kill -0 "$__pid" 2>/dev/null; then continue; fi
    __rc=0
    wait "$__pid" || __rc=$?
    unset '__pids[i]'
    if (( __rc != 0 )); then
      echo "reel: worker $i exited $__rc, stopping peers" >&2
      for __group in "$__pid" "${__pids[@]}"; do
        kill -TERM -- "-$__group" 2>/dev/null || true
      done
      sleep 1
      kill -KILL -- "-$__pid" 2>/dev/null || true
      for __peer in "${__pids[@]}"; do
        # A peer can still be opening its log, before timeout creates its group.
        kill -KILL -- "-$__peer" 2>/dev/null || kill -KILL "$__peer" 2>/dev/null || true
      done
      for __peer in "${__pids[@]}"; do
        wait "$__peer" || true
      done
      exit "$__rc"
    fi
  done
  if (( ${#__pids[@]} )); then sleep 0.2; fi
done
""".strip()


class _Work:
    """What the rented machine is asked to do: run a training script from its folder, or run circuitreel's probe
    over a run whose snapshots are on this machine. Everything else about a launch is the same for both."""

    def __init__(self, path: Optional[Path] = None, args: Optional[list] = None, probe: Optional[dict] = None,
                 files: Optional[list] = None, template: bool = False, env: Optional[dict] = None,
                 check: Optional[list] = None, uploads: Optional[list] = None,
                 workers: int = 1, merge_args: Optional[list] = None):
        self.path, self.args, self.probe = path, [str(x) for x in (args or [])], probe
        self.check = [str(x) for x in check] if check is not None else None      # the script's own check, run first
        self.code = None                                         # the script's commit, set by launch for your own script
        self.env = dict(env or {})                               # set for the script on the machine (a shard's number)
        self.preflight = None                                    # what launch's own check found, kept in the plan
        self.folder = probe["run_dir"] if probe else str(path.parent)       # uploaded as the working directory
        self.name = "circuitreel probe" if probe else path.name
        self.is_shell = bool(path and path.suffix == ".sh")
        self.interp = "bash" if self.is_shell else "python"
        self.workers = int(workers)
        self.merge_args = [str(x) for x in merge_args] if merge_args is not None else None
        # Files the script needs (its data, its probes) that are not in its folder. They are put beside the script
        # in a folder made for this launch, and that folder is what is uploaded. A template is always staged that
        # way, alone: its own folder is circuitreel's package, which is no one's working directory.
        self.files = []
        for given in files or []:
            f = Path(str(given)).expanduser().resolve()
            if not f.is_file():
                raise ReelError(f"{f} is not a file on this machine (files are the data and other files the script reads)")
            if f.name == self.name or f.name in [x.name for x in self.files]:
                raise ReelError(f"two files to upload are both named {f.name}; they land in one folder")
            self.files.append(f)
        self.upload_items: list[tuple[Path, PurePosixPath]] = []
        seen_rels: set[str] = {f.name for f in self.files}
        for spec in uploads or []:
            src, rel = _parse_upload(spec)
            rel_s = str(rel)
            if rel_s == self.name or rel_s in seen_rels:
                raise ReelError(f"two uploads target the same relative path {rel_s!r}")
            seen_rels.add(rel_s)
            self.upload_items.append((src, rel))
        # Every launch of a script gets a folder of its own, copied when the launch is asked for. Before, a script
        # with no files beside it was uploaded from where it was, later, by the launch job: an edit in between went to
        # the machine under the commit recorded before it, and a relaunch had nothing to launch again but the folder
        # as it had since become.
        self.staged = not probe
        self.template = template

    def workdir(self, launch_dir: Path) -> str:
        """The folder that is uploaded as the working directory."""
        return str(launch_dir / "work") if self.staged else self.folder

    def stage_for_smoke(self, work_dir: Path) -> None:
        """Build the ephemeral smoke-test bundle matching the exact node layout without copying large data files.

        Code files (.py, .sh, .pth) and files < 1 MiB are copied physically (dereferencing symlinks);
        non-code files >= 1 MiB are hard-linked (0 bytes) with symlink fallback on cross-device EXDEV.
        Real launch staging (``stage()``) is intentionally untouched.
        """
        if not self.staged:
            return
        from . import preflight as pf

        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)

        def put_smoke(src, dst):
            real_src = Path(src).resolve()
            dst_p = Path(dst)
            if dst_p.exists() or dst_p.is_symlink():
                dst_p.unlink()
            is_code = real_src.suffix.lower() in pf.SMOKE_CODE_SUFFIXES
            try:
                size = real_src.stat().st_size
            except OSError:
                size = 0
            if is_code or size < pf.SMOKE_LINK_ABOVE:
                shutil.copy2(real_src, dst_p)
                return
            try:
                os.link(real_src, dst_p)
            except OSError:
                os.symlink(real_src, dst_p)

        def _ignore(dirpath, names):
            out = []
            for n in names:
                full = Path(dirpath) / n
                if pf._is_bundle_excluded(n, full.is_dir()):
                    out.append(n)
            return out

        if self.template:
            put_smoke(self.path, work / self.name)
        else:
            shutil.copytree(self.path.parent, work, copy_function=put_smoke, dirs_exist_ok=True, ignore=_ignore)
        for f in self.files:
            put_smoke(f, work / f.name)
        for src, rel in self.upload_items:
            dst = work / Path(*rel.parts)
            if src.is_dir():
                if dst.exists() and dst.is_file():
                    dst.unlink()
                shutil.copytree(src, dst, copy_function=put_smoke, dirs_exist_ok=True, ignore=_ignore)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                put_smoke(src, dst)

    def stage(self, launch_dir: Path) -> None:
        """Build the folder for this launch: the script (a template alone, your own script with its folder) and the
        files/uploads. Large files are hard-linked where the disk allows, so that data is not copied twice."""
        if not self.staged:
            return
        work = launch_dir / "work"

        def put(src, dst):
            # A hard link is the same file: an edit made in place after the launch would change the launch's copy
            # too. So code and other small files are copied, and only large data is linked.
            try:
                if os.path.getsize(src) < LINK_ABOVE:
                    raise OSError("small enough to copy")
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        if self.template:
            work.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.path, work / self.name)
        else:
            shutil.copytree(self.path.parent, work, copy_function=put, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "node_modules", "*.pyc"))
        for f in self.files:
            if (work / f.name).exists():
                (work / f.name).unlink()
            put(f, work / f.name)
        for src, rel in self.upload_items:
            dst = work / Path(*rel.parts)
            if src.is_dir():
                if dst.exists() and dst.is_file():
                    dst.unlink()
                shutil.copytree(src, dst, copy_function=put, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "node_modules", "*.pyc"))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()
                put(src, dst)

    def uploads(self) -> dict:
        """What a plan says about the files/uploads: their names as the script will see them, and how much goes up."""
        out: dict = {}
        if self.files:
            out.update(files=[f.name for f in self.files], files_bytes=sum(f.stat().st_size for f in self.files))
        if self.upload_items:
            total = 0
            for src, _ in self.upload_items:
                if src.is_dir():
                    total += sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
                else:
                    total += src.stat().st_size
            out.update(uploads=[str(rel) for _, rel in self.upload_items], uploads_bytes=total)
        return out

    def shell(self, args: Optional[list[str]] = None, *, worker_var: bool = False) -> str:
        if self.probe:
            return "bash -c " + shlex.quote(self.probe["shell"])
        use = self.args if args is None else args
        return f"{self.interp} {self.name} {' '.join(_shell_arg(x, worker_var=worker_var) for x in use)}".rstrip()

    def remote(self, max_hours: float, probe: str, timeout_s: Optional[int] = None) -> str:
        """The last lines of the job on a rented machine: the work under a time limit and, for a training run that
        asked for it, circuitreel's probe on the same GPU once training has ended. The snapshots are on that
        machine and the GPU is free then, so nothing has to be moved. The job's exit code is the training's."""
        limit_s = int(timeout_s) if timeout_s is not None else int(max_hours * 3600)
        if self.workers > 1:
            w_args = [a.replace("{workers}", str(self.workers)) for a in self.args]
            w_cmd = self.shell(w_args, worker_var=True)
            lines = [
                f"__nworkers={self.workers}",
                "__pids=()",
                'for ((i=0; i<__nworkers; i++)); do',
                f'  CUDA_VISIBLE_DEVICES=$i timeout --kill-after=2s {limit_s} {w_cmd} > "$REEL_RUN_DIR/worker-${{i}}.log" 2>&1 &',
                '  __pids+=($!)',
                "done",
                _WAIT_FOR_WORKERS,
            ]
            if self.merge_args is not None:
                m_args = [a.replace("{workers}", str(self.workers)) for a in self.merge_args]
                m_cmd = self.shell(m_args)
                lines.append(f'timeout {limit_s} {m_cmd} > "$REEL_RUN_DIR/merge.log" 2>&1')
            work = "\n".join(lines)
        else:
            work = f"timeout {limit_s} {self.shell()}"
        if self.check is not None:
            # The script's own check, on the machine, before its real work: a wrong setup then costs the minute the
            # check takes and not the run. Its failure has an exit code of its own, so the launch can say what failed.
            checking = self.shell(self.check)
            work = (f'echo "reel: running the script\'s own check"\n{checking} || {{ echo "reel: the script\'s own check failed '
                    f'(exit $?); its real work was not started"; exit {CHECK_FAILED}; }}\necho "reel: the check passed"\n' + work)
        if self.env:
            work = "export " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(self.env.items())) + "\n" + work
        if self.probe or probe != "after":
            return work
        return ("rc=0\n" + work + " || rc=$?\n"
                f'if [ $rc -eq 0 ]; then {PROBE_AFTER} || echo "reel: the probe after training failed (exit $?); '
                'the training itself finished"; fi\nexit $rc')

    def cluster(self, request_id: str) -> str:
        """A probe's name comes from its request, so a repeated call finds the first launch's plan."""
        if self.probe:
            return "reel-" + hashlib.sha1(request_id.encode()).hexdigest()[:8]
        return "reel-" + uuid.uuid4().hex[:8]

    def plan(self) -> dict:
        """What a probe adds to a plan: it ends when its command exits (the copied record already says the run
        finished), nothing of the spool comes back, and the probe's record is delivered to the run's own folder."""
        if not self.probe:
            # which code this launch runs, for whatever the script records about where its results came from
            return {"code": self.code} if self.code else {}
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


def _verify_staged_bundle_hash(work_dir: Path, preflight_doc: Optional[dict]) -> None:
    if not isinstance(preflight_doc, dict):
        return
    smoke = preflight_doc.get("smoke")
    if not isinstance(smoke, dict) or not smoke.get("bundle_sha256"):
        return
    from . import preflight as pf
    now = pf.bundle_digest(work_dir)["bundle_sha256"]
    if now != smoke["bundle_sha256"]:
        raise ReelError(
            "upload bundle changed between pre-launch smoke check and staging "
            f"(smoke {smoke['bundle_sha256'][:12]} != staged {now[:12]}); nothing was rented. "
            "Re-run launch to re-verify the current files."
        )


def _record_rentguard_in_plan(plan: dict, rg_res: dict, *, emit_stderr: bool = True) -> None:
    plan["rentguard_bin"] = rg_res["path"]
    plan["rentguard_version"] = rg_res["version"]
    plan["rentguard_source"] = rg_res["source"]
    plan["rentguard_unpinned_allowed"] = bool(rg_res.get("path") and not rg_res.get("pinned") and rg_res.get("unpinned_allowed"))
    if emit_stderr:
        for w in (rg_res.get("warning"), rg_res.get("unpinned_warning")):
            if w:
                print(f"reel: warning: {w}", file=sys.stderr)
    existing = plan.setdefault("rentguard_warnings", [])
    for w in (rg_res.get("warning"), rg_res.get("unpinned_warning"), rg_res.get("shadow_warning")):
        if w and w not in existing:
            existing.append(w)
    if not existing:
        plan.pop("rentguard_warnings", None)
    unpinned_w = rg_res.get("unpinned_warning")
    if unpinned_w and isinstance(plan.get("preflight"), dict):
        pf_w = plan["preflight"].setdefault("warnings", [])
        if unpinned_w not in pf_w:
            pf_w.append(unpinned_w)


def launch(index: Index, request_id: str, gpu: str, max_hours: float, budget_usd: float, script: Optional[str] = None,
           template: Optional[str] = None, args: Optional[list[str]] = None, cloud: Optional[str] = None,
           setup: Optional[str] = None, weights="auto", confirm_spend: bool = False,
           usd_per_hour: Optional[float] = None, work: Optional[_Work] = None, probe: Optional[str] = None,
           follow_gpu: Optional[str] = None, follow_usd_per_hour: Optional[float] = None,
           files: Optional[list] = None, packages: Optional[list] = None, shards: int = 1,
           _shard: Optional[tuple] = None, pass_env: Optional[list] = None,
           check_args: Optional[list] = None, check_here: bool = False, skip_preflight: bool = False,
           uploads: Optional[list] = None, requirements: Optional[str] = None, pins: Optional[list] = None,
           workers: int = 1, merge_args: Optional[list] = None, hang_minutes: Optional[float] = None,
           smoke: Optional[str] = None, smoke_timeout: float = 30.0, smoke_python: Optional[str] = None,
           no_smoke: bool = False, no_smoke_reason: Optional[str] = None,
           _precomputed_preflight: Optional[dict] = None) -> S.Launch:
    """Plan, and if allowed start, a training run on a rented GPU. ``cloud="modal"`` goes to Modal, which SkyPilot
    does not cover; every other cloud goes through SkyPilot. ``work`` is given by ``launch_probe``.

    ``probe="after"`` (the default for Python/template runs; ``"none"`` for ``.sh`` or ``--workers``) runs
    circuitreel's probe on the training machine when training ends, before teardown; ``"none"`` does not.
    ``follow_gpu`` rents a second GPU that follows the run while it trains: it pulls each snapshot from the trainer
    as it is written and probes it, so a long run can be watched and checked as it goes. ``weights`` is which
    snapshots come back here: ``"auto"`` (all of them while the run's stay under 2 GB, else the first and the last),
    ``"all"``, ``"ends"`` or ``"none"``. ``files`` are flat files uploaded beside the script; ``uploads``
    (``SRC[:REL]``) stages local files or directories into the working directory."""
    if shards != 1:
        return _launch_shards(index, request_id, gpu, max_hours, budget_usd, shards, dict(
            script=script, template=template, args=args, cloud=cloud, setup=setup, weights=weights, confirm_spend=confirm_spend,
            usd_per_hour=usd_per_hour, work=work, probe=probe, follow_gpu=follow_gpu, follow_usd_per_hour=follow_usd_per_hour,
            files=files, packages=packages, pass_env=pass_env, check_args=check_args, check_here=check_here,
            skip_preflight=skip_preflight, uploads=uploads, requirements=requirements, pins=pins,
            workers=workers, merge_args=merge_args, hang_minutes=hang_minutes,
            smoke=smoke, smoke_timeout=smoke_timeout, smoke_python=smoke_python,
            no_smoke=no_smoke, no_smoke_reason=no_smoke_reason))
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
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ReelError("workers must be a positive whole number")
    if merge_args is not None and workers <= 1:
        raise ReelError("merge_args requires workers > 1")
    if workers > 1 and (work is not None or template):
        raise ReelError("workers > 1 is for a launch of your own script, not a template or a probe")
    if hang_minutes is not None and (not math.isfinite(hang_minutes) or hang_minutes <= 0):
        raise ReelError("hang_minutes must be finite and positive")
    resolved_pins = _resolve_pins(requirements, pins)
    if resolved_pins is not None:
        if work is not None:
            raise ReelError("requirements/pins are for a launch of your own script or a template")
        if setup or packages:
            raise ReelError("requirements/pins replace reel's environment; do not combine with setup or packages")
    if probe is None:
        is_sh = bool(script and Path(str(script)).suffix == ".sh")
        probe = "none" if (is_sh or workers > 1) else "after"
    weights = mirror.policy(weights)
    if weights not in mirror.POLICIES:
        raise ReelError(f"weights is one of {', '.join(mirror.POLICIES)}")
    if probe not in PROBES:
        raise ReelError(f"probe is one of {', '.join(PROBES)}; to probe while it trains, give follow_gpu")
    if (files or uploads) and work is not None:
        raise ReelError("files/uploads are for a training launch")
    if packages and work is not None:
        raise ReelError("packages are for a launch of your own script or a template")
    if (check_args is not None or check_here) and (work is not None or template or not script):
        raise ReelError("check_args are arguments for your own script's check; they need script, not a template or a probe")
    if check_here and check_args is None:
        raise ReelError("check_here runs the script's own check on this machine before renting: give check_args, the "
                        "arguments that make the script check itself")
    if check_args is not None and (cloud or "").lower() == "modal":
        raise ReelError("check_args are not built for Modal, where the job is one command; have the script run its check first")
    if (smoke is not None or no_smoke or no_smoke_reason is not None or smoke_python is not None) and (work is not None or template or not script):
        raise ReelError("smoke options are for a launch of your own script, not a template or a probe")
    if check_here and confirm_spend and spend_allowed() and not (request_id and index.job(request_id=request_id)):
        _check_here(train.resolve_script(script, None), check_args)      # refuses the launch, before anything is rented
    if _shard:                                                   # one machine of several: it is told which
        args = [str(x).replace("{shard}", str(_shard[0])).replace("{shards}", str(_shard[1])) for x in (args or [])]
    checks_itself = work is None                                 # a probe of a run already here has nothing to check
    work = work or _Work(train.resolve_script(script, template), args, files=files, template=bool(template),
                         env={"REEL_SHARD": _shard[0], "REEL_SHARDS": _shard[1]} if _shard else None, check=check_args,
                         uploads=uploads, workers=workers, merge_args=merge_args)
    if checks_itself:
        # The check before renting, made by the launch itself and not left to whoever calls it: the reported
        # failures are of agents that rented first and found the broken script or the unusable data afterwards.
        from . import preflight as pf
        if _precomputed_preflight is not None:
            work.preflight = json.loads(json.dumps(_precomputed_preflight, default=str))
        else:
            work.preflight = pf.for_launch(index, template, None if template else work.path, args, files, packages, setup,
                                           cloud, gpu, usd_per_hour, pins=resolved_pins,
                                           work=None if template else work, smoke=smoke, smoke_timeout=smoke_timeout,
                                           smoke_python=smoke_python, no_smoke=no_smoke, no_smoke_reason=no_smoke_reason,
                                           pass_env=pass_env)
        non_skippable = list(work.preflight.get("non_skippable_blocking") or [])
        if non_skippable and confirm_spend:
            raise ReelError(pf.refusal(work.preflight, non_skippable=True))
        if work.preflight["blocking"] and confirm_spend and not skip_preflight:
            raise ReelError(pf.refusal(work.preflight))
        work.preflight["skipped"] = bool(skip_preflight and work.preflight["blocking"] and not non_skippable)
    if not work.probe:
        # The machine gets a copy of the script's folder with no repository in it, so the script cannot ask git which
        # code it is. It is told: the commit of the folder as it is here now, and this launch's own name. circuitreel's
        # condition records keep both, so a result can be traced to the code and the launch that produced it.
        if request_id:
            work.env["CIRCUITREEL_LAUNCH"] = request_id
        if not work.template:
            from circuitreel.snapshots import code_of
            work.code = code_of(work.path.parent)
            if work.code:
                work.env.update({"CIRCUITREEL_CODE_COMMIT": work.code["git_commit"], "CIRCUITREEL_CODE_BRANCH": work.code.get("git_branch") or "",
                                 "CIRCUITREEL_CODE_DIRTY_FILES": str(work.code.get("git_dirty_files") if work.code.get("git_dirty_files") is not None else "")})
    if follow_gpu:
        if work.probe:
            raise ReelError("follow_gpu is for a training launch")
        if (cloud or "").lower() not in ("modal", "hyperbolic"):
            raise ReelError('following on a second rented GPU is built for cloud "modal" and "hyperbolic" only; on a '
                            "SkyPilot cloud the run is probed on its own machine when training ends")
        probe = "live"                                           # the follower's record is the probe; none is run after
    if follow_usd_per_hour is not None and not (follow_gpu and (cloud or "").lower() == "modal"):
        raise ReelError("follow_usd_per_hour is the price of follow_gpu on Modal")
    pass_env = passable(pass_env)
    if pass_env and work.probe:
        raise ReelError("pass_env is for a training launch")
    if (cloud or "").lower() == "modal":
        if packages:
            raise ReelError("packages are not built for Modal, whose image is made from reel's pinned environment alone; "
                            "use another cloud, or have the script install what it needs")
        if resolved_pins is not None:
            raise ReelError("requirements/pins are not built for Modal, whose image is made from reel's pinned environment alone; "
                            "use another cloud, or have the script install what it needs")
        if workers > 1:
            raise ReelError("workers > 1 is not built for Modal; use another cloud")
        # On Modal no shell sees the args and the script's environment is Modal's own, so neither of these would
        # reach the script: it would write where nothing is copied back, or every machine would do the same work.
        if _shard:
            raise ReelError("shards are not built for Modal: a machine there is not told which shard it is. Use another cloud")
        return _launch_modal(index, request_id, gpu, max_hours, budget_usd, work, setup, confirm_spend, usd_per_hour,
                             weights, probe, follow_gpu, follow_usd_per_hour, pass_env)
    if (cloud or "").lower() == "hyperbolic":
        return _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, work, setup, weights, confirm_spend,
                                  probe, follow_gpu, packages, pass_env, pins=resolved_pins, hang_minutes=hang_minutes)
    slurm, no_gpu = is_slurm(cloud), False
    if slurm and resolved_pins is not None:
        raise ReelError("requirements/pins are not installed on a Slurm cluster: its environment is shared by every launch")
    if slurm:
        # Your own cluster: nothing is rented and nothing is priced. "none" asks for no GPU (a CPU partition).
        no_gpu = (gpu or "").lower() == "none"
        if no_gpu:
            slurm_gpus(cloud.lower() if "/" in cloud else "slurm")          # still checks that SkyPilot reaches Slurm
            offer = S.Offer(gpu="none", count=0, cloud="Slurm", instance_type="-", usd_per_hour=0.0)
        else:
            offer = list_offers(gpu, cloud, limit=1).offers[0]
    else:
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
    rental = "slurm:${SLURM_JOB_ID:-" + cluster + "}" if slurm else f"sky:{cluster}"
    gpu_check = ("" if no_gpu else
                 # paying for a GPU the trainer cannot see is the failure to stop at once
                 "python -c 'import torch, sys; ok = torch.cuda.is_available(); "
                 "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
                 "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }\n")
    plan = {
        "cluster": cluster, "gpu": None if no_gpu else (gpu if ":" in gpu else gpu + ":1"), "cloud": "slurm" if slurm else (cloud or offer.cloud),
        "usd_per_hour": offer.usd_per_hour, "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst,
        "workdir": work.workdir(run_dir), "script": work.name, "circuitreel_src": str(Path(circuitreel.__file__).parent),
        # On Slurm SkyPilot gives each launch a home of its own under the shared home (~/.sky_clusters/NAME-HASH),
        # so the run's folder is there, and is found from the login node by the launch's name.
        "remote_run_dir": "~/reel_run", "remote": f"{cluster}:.sky_clusters/{cluster}-*/reel_run" if slurm else f"{cluster}:reel_run",
        "local_run_dir": str(run_dir), "weights": weights,
        # A pinned environment in its own virtual environment (reel.environment). Before this the setup tried torch
        # builds until one saw the GPU; of the first seven real launches, five failed or trained on the CPU because
        # of what the machine's image had or lacked.
        "setup": _setup(setup, packages, shared=slurm), "environment": None if setup else environment.summary(),
        "packages": list(packages or []), "record_expected": bool(work.probe or work.template or probe != "none"), "preflight": work.preflight,
        "run": (f"export PYTHONPATH=~/reel_pkgs:$PYTHONPATH REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL={rental} "
                "TOKENIZERS_PARALLELISM=false\n"
                + (# the launch's home is removed at teardown: keep downloaded models in the account's own cache
                   'export HF_HOME="${HF_HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)/.cache/huggingface}"\n' if slurm else "") +
                "[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                + gpu_check
                + work.remote(max_hours, probe)),
        "probe": probe, "until": "exit",                         # the job is over when its command exits
        "pass_env": pass_env,                                    # names only; SkyPilot reads the values at launch
        "idle_minutes_to_autodown": 10,
        # SkyPilot refuses autodown on some clouds. There the machine does not shut itself down when idle, so if the
        # launch job is killed it keeps running, and billing, until `terminate` or the provider's console stops it.
        "autodown": not slurm and (cloud or offer.cloud).lower() not in NO_AUTODOWN,
    }
    if no_gpu:                                                   # the probe after training runs where training did
        plan["run"] = plan["run"].replace("--device cuda", "--device cpu")
    if slurm:
        minutes = math.ceil(max_hours * 60) + 10                 # ten minutes for setup and the last copy back
        plan.update(
            infra=cloud.lower() if "/" in cloud else "slurm", slurm_time=f"{minutes // 60}:{minutes % 60:02d}:00",
            note=("Your own Slurm cluster through SkyPilot: nothing is rented, budget_usd is not used and rentguard has "
                  f"nothing to watch. The allocation asks Slurm for a time limit of {minutes} minutes, which Slurm "
                  "enforces even if this launch job is killed; a partition that allows less refuses the job. The run's "
                  "folder lives in a home SkyPilot makes for this launch and removes at teardown: the records are copied "
                  "back here first, and anything else to keep must be written to a path of your own on the cluster. "
                  "The pinned environment is built once in ~/.reel on the cluster and reused by later launches."))
    elif not plan["autodown"]:
        plan["warning"] = (f"{plan['cloud']} has no autodown in SkyPilot: only this launch job tears the machine down. If "
                           "the job is killed, the machine keeps running until terminate is called")
    plan.update(work.plan())
    plan.update(work.uploads())
    plan["task_yaml"] = _task_yaml(plan)
    if slurm and not confirm_spend:                              # no money is spent, so the owner's switch is not asked for
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None,
                        reason="pass confirm_spend=true to submit this to your Slurm cluster (nothing is rented)")
    from . import launchjob as guard_mod
    needs_lambda_guard = (not slurm) and (str(plan["cloud"]).lower() in guard_mod.GUARDED)
    if needs_lambda_guard:
        rg_res = guard_mod.resolve_rentguard()
        _record_rentguard_in_plan(plan, rg_res)
    if not slurm and not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    within_session_budget(index, plan, request_id)
    job_env = {"REEL_SKY": sky_bin()}
    if needs_lambda_guard:
        rg_res = guard_mod.require_compatible_rentguard("attach", guard_mod.LAMBDA_ATTACH_FLAGS, cloud=str(plan["cloud"]))
        _record_rentguard_in_plan(plan, rg_res, emit_stderr=False)
        job_env["REEL_RENTGUARD"] = rg_res["path"]
    run_dir.mkdir(parents=True, exist_ok=True)
    work.stage(run_dir)
    if work.staged:
        _verify_staged_bundle_hash(run_dir / "work", work.preflight)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "task.yaml").write_text(plan["task_yaml"])
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.launchjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": work.args, "cloud": cloud, "weights": weights},
                     env=job_env)
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


GPU_CHECK = ("python -c 'import torch, sys; ok = torch.cuda.is_available(); "
             "print(\"torch\", torch.__version__, \"sees a GPU:\", ok); sys.exit(0 if ok else 3)' || "
             "{ echo 'reel: torch cannot see the GPU on this machine; not training'; exit 3; }")


MAX_EXTENSIONS_PER_RENTAL = 3
MAX_HANG_MINUTES = 120.0


def _caller_identity() -> dict:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER") or str(os.getuid())
    owner = (os.environ.get("REEL_OWNER") or os.environ.get("LOOP_AGENT") or "").strip() or None
    return {"uid": os.getuid(), "user": user, "pid": os.getpid(), "owner": owner}


def _hyperbolic_remote_timeout_s(max_hours: float) -> int:
    """Node-side GNU timeout for Hyperbolic: owner's per-rental ceiling when configured, else max_hours.

    This is a last-resort bound on the remote process (not a billing protection: a Hyperbolic VM never shuts
    itself down), sized at the owner ceiling so `reel extend` can raise `max_hours` up to the ceiling without
    GNU `timeout` killing the workload at the initial `max_hours`.
    """
    base = max(1, int(max_hours * 3600))
    try:
        from rentguard import config as rg_config
        ceiling_min = (rg_config.load().get("limits") or {}).get("max_minutes")
        if ceiling_min is not None:
            return max(base, int(round(float(ceiling_min) * 60)))
    except (ImportError, ValueError, OSError):
        pass
    return base


def _check_rentguard_ceilings(budget_usd: float, max_hours: float) -> dict:
    """Refuse a Hyperbolic launch/extend before renting if rentguard's owner ceilings would reject it."""
    try:
        from rentguard import config as rg_config
        limits = (rg_config.load().get("limits") or {})
        cfg_path = rg_config.path()
    except (ImportError, OSError):
        return {}
    except ValueError as e:
        raise ReelError(f"rentguard configuration is invalid ({e}); nothing was rented") from e
    max_budget = limits.get("max_budget_usd")
    if max_budget is not None and budget_usd > float(max_budget) + 1e-9:
        raise ReelError(
            f"budget ${budget_usd:g} exceeds rentguard's per-rental ceiling ${float(max_budget):g} "
            f"(limits.max_budget_usd in {cfg_path}); nothing was rented. Only the owner may raise that ceiling.")
    max_minutes = limits.get("max_minutes")
    requested_min = max_hours * 60.0
    if max_minutes is not None and requested_min > float(max_minutes) + 1e-9:
        raise ReelError(
            f"max_hours ({max_hours:g} h = {requested_min:g} min) exceeds rentguard's per-rental ceiling "
            f"{float(max_minutes):g} min (limits.max_minutes in {cfg_path}); nothing was rented. "
            "Only the owner may raise that ceiling.")
    return dict(limits)


def _launch_hyperbolic(index, request_id, gpu, max_hours, budget_usd, work, setup, weights, confirm_spend,
                       probe="after", follow_gpu=None, packages=None, pass_env=None,
                       pins: Optional[list[str]] = None, hang_minutes: Optional[float] = None) -> S.Launch:
    """Hyperbolic through its own API (``reel.hyperjob``): SkyPilot lists it but cannot launch on it."""
    from . import hyperjob
    name, _, count = gpu.partition(":")
    count = int(count or 1)
    if work.workers > count:
        raise ReelError(f"workers ({work.workers}) exceeds requested GPU count ({count}) for {gpu}")
    try:
        all_offers = hyperjob.options()
        offers = [o for o in all_offers if o["gpu"].lower() == name.lower().replace("_", "-") and o["count"] == count]
    except hyperjob.ApiError as e:
        raise ReelError(f"could not read Hyperbolic's rental options: {e}") from e
    if not offers:
        raise ReelError(f"Hyperbolic offers no {count}x {name} virtual machine right now; its gpu types are h100, h200, b200, "
                        "b300 and rtx-6000-pro")
    offer = min(offers, key=lambda o: o["usd_per_hour"])
    follow = None
    if follow_gpu:                                               # a second machine, with its own GPU, to follow the run
        fname, _, fcount = follow_gpu.partition(":")
        wanted = [o for o in all_offers if o["gpu"].lower() == fname.lower().replace("_", "-") and o["count"] == int(fcount or 1)]
        if not wanted:
            raise ReelError(f"Hyperbolic offers no {follow_gpu} virtual machine right now to follow on")
        f = min(wanted, key=lambda o: o["usd_per_hour"])
        follow = {"gpu": follow_gpu, "gpu_type": f["gpu"], "gpu_count": f["count"], "region": f["region"],
                  "usd_per_hour": f["usd_per_hour"]}
    rate = round(offer["usd_per_hour"] + (follow["usd_per_hour"] if follow else 0), 4)
    worst = round(rate * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"{gpu} on Hyperbolic is ${offer['usd_per_hour']}/h" + (f", and {follow_gpu} to follow on is "
                        f"${follow['usd_per_hour']}/h" if follow else "") + f"; {max_hours} h could cost ${worst}, over the "
                        f"budget of ${budget_usd}. Lower max_hours or raise the budget.")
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
    use_pins = pins is not None
    setup_cmd = environment.pins_setup_script(pins, gpu_count=count) if use_pins else _setup(setup, packages)
    has_torch = (not use_pins) or any(re.split(r"[\[=<>!~]", p)[0].strip().lower() == "torch" for p in (pins or []))
    gpu_check_line = (GPU_CHECK + "\n") if (has_torch and not work.is_shell) else ""
    remote_timeout_s = _hyperbolic_remote_timeout_s(max_hours)
    plan = {"backend": "hyperbolic", "cluster": cluster, "gpu": gpu if ":" in gpu else gpu + ":1", "gpu_type": offer["gpu"],
            "gpu_count": count, "region": offer["region"], "cloud": "hyperbolic", "usd_per_hour": rate,
            "trainer_usd_per_hour": offer["usd_per_hour"], "probe": probe, "until": "exit",
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "remote_timeout_s": remote_timeout_s,
            "launched_by": _caller_identity(), "workdir": work.workdir(run_dir),
            "script": work.name, "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "weights": weights, "ssh_key": str(key), "ssh_public_key_id": key_id, "autodown": False,
            "setup": setup_cmd, "environment": None if (setup or use_pins) else environment.summary(),
            "packages": list(packages or []), "pins": list(pins) if use_pins else None,
            "workers": work.workers, "hang_minutes": hang_minutes,
            "record_expected": bool(work.probe or work.template or probe != "none"), "preflight": work.preflight,
            "pass_env": pass_env or [],                          # names only; the values go to the machine over SSH
            "run": (f"export PYTHONPATH=~/reel_pkgs${{PYTHONPATH:+:$PYTHONPATH}} REEL_RUN_DIR=~/reel_run CIRCUITREEL_RENTAL=hyperbolic:{cluster} "
                    "TOKENIZERS_PARALLELISM=false\n[ -f ~/reel_env.sh ] && . ~/reel_env.sh\n"
                    "[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n"
                    + gpu_check_line + work.remote(max_hours, probe, timeout_s=remote_timeout_s)),
            "warning": "a Hyperbolic machine never shuts itself down: this launch job, rentguard (when installed) and "
                       "terminate are what end the rental"}
    if follow:
        follow.update(setup=environment.setup_script(),
                      run=("export PYTHONPATH=~/reel_pkgs${PYTHONPATH:+:$PYTHONPATH} REEL_RUN_DIR=~/reel_run TOKENIZERS_PARALLELISM=false\n"
                           "[ -f ~/reel_venv/bin/activate ] && source ~/reel_venv/bin/activate\n" + GPU_CHECK + "\n" + FOLLOW))
        plan["follow"] = follow
    plan.update(work.plan())
    plan.update(work.uploads())
    from . import launchjob as guard_mod
    rg_res = guard_mod.resolve_rentguard()
    _record_rentguard_in_plan(plan, rg_res)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to rent this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    within_session_budget(index, plan, request_id)
    rg_res = guard_mod.require_compatible_rentguard(
        "start", guard_mod.hyperbolic_required_flags(hang_minutes), cloud="hyperbolic"
    )
    _record_rentguard_in_plan(plan, rg_res, emit_stderr=False)
    _check_rentguard_ceilings(budget_usd, max_hours)
    run_dir.mkdir(parents=True, exist_ok=True)
    work.stage(run_dir)
    if work.staged:
        _verify_staged_bundle_hash(run_dir / "work", work.preflight)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.hyperjob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": work.args, "cloud": "hyperbolic", "weights": weights},
                     env={"REEL_RENTGUARD": rg_res["path"]})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


def modal_bin() -> str:
    found = find_tool("modal", "REEL_MODAL")
    if not found:
        raise ReelError("Modal's `modal` command was not found (set REEL_MODAL to where it is, or run `reel doctor`)")
    return found


# Modal's list prices per GPU-hour, read from modal.com/pricing on 27 November 2026. Used when a launch gives no
# price, and said in the plan; a price given with the launch always wins. They will go stale.
MODAL_PRICES = {"T4": 0.59, "L4": 0.80, "A10": 1.10, "A10G": 1.10, "L40S": 1.95, "A100": 2.10, "A100-40GB": 2.10,
                "A100-80GB": 2.50, "H100": 3.95, "H200": 4.54}


def modal_price(gpu: str, given: Optional[float], what: str = "usd_per_hour"):
    """``(price, where it came from)`` for a Modal GPU."""
    if given is not None:
        return given, "given with the launch"
    listed = MODAL_PRICES.get((gpu or "").split(":")[0].upper())
    if listed is None:
        raise ReelError(f"for {gpu} on Modal pass {what}, its hourly price from modal.com/pricing: reel knows the list "
                        f"prices of {', '.join(sorted(MODAL_PRICES))} only, and the budget cannot be enforced without one")
    return listed, "Modal's list price on 27 November 2026; pass a price to override"


def _launch_modal(index, request_id, gpu, max_hours, budget_usd, work, setup, confirm_spend, usd_per_hour,
                  weights="auto", probe="after", follow_gpu=None, follow_usd_per_hour=None, pass_env=None) -> S.Launch:
    usd_per_hour, price_from = modal_price(gpu, usd_per_hour)
    if usd_per_hour <= 0:
        raise ReelError("usd_per_hour must be positive")
    if follow_gpu:
        follow_usd_per_hour, _ = modal_price(follow_gpu, follow_usd_per_hour, "follow_usd_per_hour")
    if setup:
        raise ReelError("setup is a shell script for a rented machine; on Modal the container image is built from reel's "
                        "pinned environment (reel/environment.lock), and a script that needs more is not supported yet")
    rate = round(usd_per_hour + (follow_usd_per_hour or 0 if follow_gpu else 0), 4)
    worst = round(rate * max_hours, 2)
    if worst > budget_usd:
        raise ReelError(f"{gpu} on Modal at ${usd_per_hour}/h" + (f", with {follow_gpu} to follow on at ${follow_usd_per_hour}/h,"
                        if follow_gpu else "") + f" for {max_hours} h could cost ${worst}, over the budget of "
                        f"${budget_usd}. Lower max_hours or raise the budget.")
    import circuitreel
    from . import modaljob
    from .launchjob import rentguard_bin
    name = work.cluster(request_id)
    run_dir = state_dir() / "rented" / name
    plan = {"backend": "modal", "cluster": name, "gpu": gpu, "cloud": "modal", "usd_per_hour": rate,
            "trainer_usd_per_hour": usd_per_hour, "price_from": price_from, "weights": weights, "probe": probe, "until": "exit",
            "record_expected": bool(work.probe or work.template or probe != "none"), "preflight": work.preflight,
            "follow": {"gpu": follow_gpu, "usd_per_hour": follow_usd_per_hour} if follow_gpu else None,
            "max_hours": max_hours, "budget_usd": budget_usd, "max_cost_usd": worst, "workdir": work.workdir(run_dir),
            "script": work.name, "args": work.args,
            "circuitreel_src": str(Path(circuitreel.__file__).parent), "local_run_dir": str(run_dir),
            "environment": environment.summary(), "environment_lock": str(environment.LOCK),
            "pass_env": pass_env or []}                          # names only; Modal reads the values when the app starts
    guard = rentguard_bin(modal_bin())
    # Three things end a Modal run, in this order: the launch job at max_hours, rentguard five minutes later (in a
    # process of its own), and Modal's own timeout ten minutes later. Without rentguard, Modal's timeout is at max_hours.
    plan.update(guard="rentguard" if guard else "Modal's own timeout only",
                function_timeout_s=int(max_hours * 3600) + (600 if guard else 0))
    plan.update(work.plan())
    plan.update(work.uploads())
    plan["modal_app_py"] = modaljob.app_source(plan)
    if not (confirm_spend and spend_allowed()):
        why = ("pass confirm_spend=true to start this" if spend_allowed() else
               "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
        return S.Launch(as_of=time.time(), started=False, plan=plan, job=None, reason=why)
    within_session_budget(index, plan, request_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    work.stage(run_dir)
    if work.staged:
        _verify_staged_bundle_hash(run_dir / "work", work.preflight)
    (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (run_dir / "modal_app.py").write_text(plan["modal_app_py"])
    job = work.start(index, run_dir, [sys.executable, "-m", "reel.modaljob", str(run_dir / "launch-plan.json")],
                     request_id, {"gpu": gpu, "max_hours": max_hours, "budget_usd": budget_usd, "script": str(work.path or work.name),
                                  "args": plan["args"], "cloud": "modal", "usd_per_hour": usd_per_hour},
                     env={"REEL_MODAL": modal_bin(), "REEL_RENTGUARD": rentguard_bin(modal_bin()) or "off"})
    return S.Launch(as_of=time.time(), started=True, plan=plan, job=job, reason=None)


def _check_here(script: Path, check_args: list, timeout: float = 900.0) -> None:
    """Run the script's own check on this machine, in its own folder, before a machine is rented for it. A check
    that fails here would have failed there after the wait and the bill for a machine; one that cannot run here
    (no GPU, a missing package) is the caller's to leave out. Raises with the end of what it printed."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="reel-check-") as scratch:
        env = dict(os.environ, REEL_RUN_DIR=scratch, REEL_CHECK_HERE="1")
        args = [str(a).replace(RUN_DIR, scratch) for a in check_args]
        try:
            done = subprocess.run([sys.executable, script.name, *args], cwd=str(script.parent), env=env, capture_output=True,
                                  text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ReelError(f"the script's own check did not finish on this machine in {timeout / 60:g} minutes; nothing was rented. "
                            "Leave check_here out to run it on the rented machine only") from None
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-12:])
        raise ReelError(f"the script's own check failed on this machine (exit {done.returncode}); nothing was rented. It printed:\n{tail}")


def _group_file(request_id: str) -> Path:
    return state_dir() / "groups" / (hashlib.sha1(request_id.encode()).hexdigest()[:12] + ".json")


def _launch_shards(index: Index, request_id: str, gpu: str, max_hours: float, budget_usd: float, shards: int, rest: dict) -> S.Launch:
    """The same script on several machines at once, each told which it is: ``REEL_SHARD`` (0 to n-1) and
    ``REEL_SHARDS`` in its environment, and ``{shard}`` and ``{shards}`` in its args. Each machine is a launch of its
    own (``REQUEST-0ofN`` ...), with its own folder, limits and guard; ``budget_usd`` is for all of them together and
    is split evenly. ``launch_group`` then says how they all ended and whether their machines can be compared."""
    if not isinstance(shards, int) or not 2 <= shards <= 16:
        raise ReelError("shards is a whole number of machines from 2 to 16 (1 is an ordinary launch)")
    if rest.get("work") is not None or rest.get("follow_gpu"):
        raise ReelError("shards are for a launch of your own script or a template, without a following machine")
    if not request_id:
        raise ReelError("a launch on several machines needs a request_id: it is how the machines are found again")
    if (rest.get("cloud") or "").lower() == "modal":
        raise ReelError("shards are not built for Modal: a machine there is not told which shard it is. Use another cloud")
    out, ids = [], [f"{request_id}-{i}of{shards}" for i in range(shards)]
    path, renting = _group_file(request_id), bool(rest.get("confirm_spend")) and spend_allowed()
    if rest.get("check_here"):                                   # once for all the machines, not once each
        if rest.get("check_args") is None or not rest.get("script") or rest.get("template"):
            raise ReelError("check_here runs your own script's check on this machine before renting: give script and check_args")
        if renting and not index.job(request_id=ids[0]):
            _check_here(train.resolve_script(rest["script"], None), rest["check_args"])
        rest = dict(rest, check_here=False)
    if rest.get("script") and not rest.get("template") and rest.get("work") is None:
        # Run staged bundle smoke test once for the whole sharded group rather than N identical times.
        from . import preflight as pf
        if (rest.get("cloud") or "").lower() == "modal":
            raise ReelError("shards are not built for Modal: a machine there is not told which shard it is. Use another cloud")
        resolved_pins = _resolve_pins(rest.get("requirements"), rest.get("pins"))
        probe_work = _Work(train.resolve_script(rest["script"], None), rest.get("args"), files=rest.get("files"),
                           template=False, check=rest.get("check_args"), uploads=rest.get("uploads"),
                           workers=rest.get("workers", 1), merge_args=rest.get("merge_args"))
        pre_pf = pf.for_launch(index, None, probe_work.path, rest.get("args"), rest.get("files"), rest.get("packages"),
                               rest.get("setup"), rest.get("cloud"), gpu, rest.get("usd_per_hour"), pins=resolved_pins,
                               work=probe_work, smoke=rest.get("smoke"), smoke_timeout=rest.get("smoke_timeout", 30.0),
                               smoke_python=rest.get("smoke_python"), no_smoke=bool(rest.get("no_smoke")),
                               no_smoke_reason=rest.get("no_smoke_reason"), pass_env=rest.get("pass_env"))
        rest = dict(rest, _precomputed_preflight=pre_pf)

    def record():
        # Written before the first machine is asked for and after each one, so machines that did start are found by
        # launch_group even if a later one could not be started.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"request_id": request_id, "shards": shards, "request_ids": ids,
                                    "clusters": [x.plan.get("cluster") if x.started else None for x in out] + [None] * (shards - len(out))},
                                   indent=1) + "\n")
    for i, rid in enumerate(ids):
        if renting:
            record()
        try:
            out.append(launch(index, rid, gpu, max_hours, round(budget_usd / shards, 4), _shard=(i, shards), **rest))
        except ReelError as e:
            running = [r for r, x in zip(ids, out) if x.started]
            if running:
                raise ReelError(f"{e}. Machines already started before this: {', '.join(running)}; launch_group("
                                f"{request_id!r}) follows them, and terminate ends each by its cluster name") from e
            raise
    started = [x.started for x in out]
    if renting:
        record()
    plan = {"shards": shards, "request_ids": ids, "budget_usd": budget_usd,
            "started_request_ids": [r for r, x in zip(ids, out) if x.started],
            "max_cost_usd": round(sum(float(x.plan.get("max_cost_usd") or 0) for x in out), 2), "launches": [x.plan for x in out]}
    reason = next((x.reason for x in out if x.reason), None)
    if any(started) and not all(started):
        reason = f"only {sum(started)} of {shards} machines were started ({', '.join(plan['started_request_ids'])}); the rest: {reason}"
    return S.Launch(as_of=time.time(), started=all(started), plan=plan, job=None, reason=reason)


def launch_group(index: Index, request_id: str) -> dict:
    """How the machines of a launch with ``shards`` are doing, together: each one's job and launch record, what all of
    them have spent, whether every one ended well, and whether their machines can be compared (the same GPU, driver
    and software, as each machine printed them). Results from machines that differ may differ for that reason
    alone, so ``comparable`` false is a reason not to pool them without saying so."""
    try:
        group = json.loads(_group_file(request_id).read_text())
    except (OSError, ValueError):
        raise ReelError(f"no launch on several machines was started with request_id {request_id!r}") from None
    rows, earlier_usd = [], 0.0
    for i, (rid, cluster) in enumerate(zip(group["request_ids"], group["clusters"])):
        row = index.job(request_id=rid)
        job = jobs._shape(jobs.resolve(index, row)) if row else None
        folder = state_dir() / "rented" / str(cluster) if cluster else None     # None: that machine was never started
        try:
            record = json.loads((folder / "launch.json").read_text())
        except (OSError, ValueError, TypeError):
            record = {}
        # attempts before this one, for a machine that was rented again (relaunch): what each came to and what it cost
        before = []
        for old in (group.get("earlier") or {}).get(str(i)) or []:
            try:
                was = json.loads((state_dir() / "rented" / str(old["cluster"]) / "launch.json").read_text())
            except (OSError, ValueError, TypeError):
                was = {}
            before.append({"request_id": old["request_id"], "cluster": old["cluster"], "state": was.get("state"),
                           "ending": was.get("ending"), "estimated_usd": was.get("estimated_usd")})
            earlier_usd += float(was.get("estimated_usd") or 0)
        rows.append({"request_id": rid, "cluster": cluster, "folder": str(folder) if folder else None, "job_state": job.state if job else None,
                     **{k: record.get(k) for k in ("state", "ending", "note", "provider_status", "estimated_usd", "teardown", "machine")},
                     "attempt": len(before) + 1, "earlier": before})
    rows_started = [r for r in rows if r["cluster"]]
    machines = [r["machine"] for r in rows_started]
    if any(not m for m in machines):
        comparable, differ = None, []                            # a machine that has not said what it is yet
    else:
        differ = sorted(k for k in set().union(*machines) if len({json.dumps(m.get(k)) for m in machines}) > 1)
        comparable = not differ
    running = [r["request_id"] for r in rows if r["job_state"] in jobs.HOLDING]
    return {"schema": "reel.launch_group/1", "as_of": time.time(), "request_id": request_id, "shards": group["shards"],
            "launches": rows, "running": running, "not_started": [r["request_id"] for r in rows if not r["cluster"]],
            "all_done": not running and all(r["state"] == "done" for r in rows),
            "estimated_usd": round(sum(float(r["estimated_usd"] or 0) for r in rows) + earlier_usd, 4),
            "comparable": comparable, "machines_differ_in": differ}


def _never_started(job, record: dict) -> bool:
    """A launch whose job is over and whose machine never ran the work: the provider did not start it, or the launch
    was stopped while it waited."""
    return (bool(job) and job.state not in jobs.HOLDING and not record.get("machine_answered_unix")
            and not record.get("training_unix") and record.get("state") != "done")


def relaunch(index: Index, request_id: str, confirm_spend: bool = False) -> dict:
    """Rent again for the machines of a launch that never started, and for those only. ``request_id`` is a launch's,
    or the one a launch on several machines was started with.

    A provider can accept a rental and never start it: of four H100s asked for on 28 November 2026, one started and
    three sat "Pending" until the start limit ended them. Launching by hand then meant new request ids (so
    ``launch_group`` no longer saw the study as one), and code from a later commit (so its condition records said the
    machines had not run the same code, when they had). So this uses what the first launch saved: the same plan, the
    same copy of the script's folder, the same recorded commit and the same launch name in the script's environment.
    Only the machine is new: its name, its folder here and today's price, checked against the same budget. The new
    machine takes the old one's place in ``launch_group``, which keeps the earlier attempts and what they cost.

    Without ``confirm_spend`` it rents nothing and says which machines it would rent. Hyperbolic only."""
    from . import hyperjob
    try:
        group = json.loads(_group_file(request_id).read_text())
    except (OSError, ValueError):
        group = None
    slots = list(zip(group["request_ids"], group["clusters"])) if group else [(request_id, None)]
    todo, seen = [], []
    for i, (rid, _) in enumerate(slots):
        row = index.job(request_id=rid)
        if row is None:
            if group is None:
                raise ReelError(f"no launch was started with request_id {request_id!r}")
            seen.append({"request_id": rid, "state": "never asked for", "relaunch": False,
                         "why": "this machine was never rented at all: launch again with the same arguments"})
            continue
        job = jobs._shape(jobs.resolve(index, row))
        old_dir = Path(row["run_dir"])
        try:
            plan = json.loads((old_dir / "launch-plan.json").read_text())
            record = json.loads((old_dir / "launch.json").read_text())
        except (OSError, ValueError):
            plan, record = {}, {}
        if not _never_started(job, record) or not plan:
            seen.append({"request_id": rid, "state": record.get("state") or job.state, "relaunch": False,
                         "why": "still running" if job.state in jobs.HOLDING else
                         "its machine started; a launch whose machine answered is not launched again here, whatever came of it"})
            continue
        if plan.get("backend") != "hyperbolic":
            raise ReelError("relaunch is built for Hyperbolic only; on another cloud launch again with a new request_id")
        if plan.get("follow"):
            raise ReelError("relaunch is not built for a launch with a following machine; launch again with a new request_id")
        work = Path(plan["workdir"])
        if not work.is_dir():
            raise ReelError(f"the folder that launch uploaded is gone ({work}), so it cannot be launched again as it was")
        if old_dir not in work.parents:
            # no copy was made (a script with no files beside it is uploaded from where it is): the folder must still
            # be the code the first launch recorded
            from circuitreel.snapshots import code_of
            now = code_of(work) or {}
            was = plan.get("code") or {}
            if not was or now.get("git_commit") != was.get("git_commit") or now.get("git_dirty_files") or was.get("git_dirty_files"):
                raise ReelError(f"{work} was uploaded from where it is, with no copy kept, and it is not certain to be the code "
                                f"that launch recorded (then {str(was.get('git_commit'))[:12]}, now {str(now.get('git_commit'))[:12]}"
                                f"{', with uncommitted changes' if now.get('git_dirty_files') or was.get('git_dirty_files') else ''}). "
                                "Launch again with a new request_id, and expect the two launches to be reported as different code")
        _verify_staged_bundle_hash(work, plan.get("preflight"))
        try:
            offers = [o for o in hyperjob.options() if o["gpu"].lower() == str(plan["gpu_type"]).lower() and o["count"] == plan["gpu_count"]]
        except hyperjob.ApiError as e:
            raise ReelError(f"could not read Hyperbolic's rental options: {e}") from e
        if not offers:
            raise ReelError(f"Hyperbolic offers no {plan['gpu']} virtual machine right now")
        offer = min(offers, key=lambda o: o["usd_per_hour"])
        worst = round(offer["usd_per_hour"] * plan["max_hours"], 2)
        if worst > plan["budget_usd"]:
            raise ReelError(f"{plan['gpu']} on Hyperbolic is ${offer['usd_per_hour']}/h now; {plan['max_hours']} h could cost ${worst}, "
                            f"over the ${plan['budget_usd']} this machine was given. Launch again with a larger budget.")
        origin = plan.get("relaunch_of") or rid
        n = len((group or {}).get("earlier", {}).get(str(i)) or []) + 2 if group else int(plan.get("attempt") or 1) + 1
        new_rid = f"{origin}-again{n - 1}"
        while index.job(request_id=new_rid) is not None:
            n += 1
            new_rid = f"{origin}-again{n - 1}"
        cluster = "reel-" + uuid.uuid4().hex[:8]
        run_dir = state_dir() / "rented" / cluster
        todo.append((i, rid, new_rid, run_dir, {
            **plan, "cluster": cluster, "region": offer["region"], "usd_per_hour": offer["usd_per_hour"],
            "trainer_usd_per_hour": offer["usd_per_hour"], "max_cost_usd": worst, "local_run_dir": str(run_dir),
            "run": plan["run"].replace(f"CIRCUITREEL_RENTAL=hyperbolic:{plan['cluster']} ", f"CIRCUITREEL_RENTAL=hyperbolic:{cluster} "),
            "relaunch_of": origin, "attempt": n, "relaunched_from": plan["cluster"]}))
        seen.append({"request_id": rid, "state": record.get("state"), "relaunch": True, "as": new_rid, "cluster": cluster,
                     "why": str(record.get("ending"))[:160], "usd_per_hour": offer["usd_per_hour"], "max_cost_usd": worst})
    out = {"schema": "reel.relaunch/1", "as_of": time.time(), "request_id": request_id, "machines": seen, "started": False,
           "max_cost_usd": round(sum(p["max_cost_usd"] for *_, p in todo), 2), "follow_with": request_id if group else None}
    if not todo:
        return dict(out, reason="no machine of this launch failed to start, so there is nothing to launch again")
    if not (confirm_spend and spend_allowed()):
        return dict(out, reason="pass confirm_spend=true to rent these" if spend_allowed() else
                    "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment")
    from . import launchjob as guard_mod
    for i, rid, new_rid, run_dir, plan in todo:
        within_session_budget(index, plan, new_rid)
        rg_res = guard_mod.require_compatible_rentguard(
            "start", guard_mod.hyperbolic_required_flags(plan.get("hang_minutes")), cloud="hyperbolic"
        )
        _record_rentguard_in_plan(plan, rg_res)
        _check_rentguard_ceilings(plan["budget_usd"], plan["max_hours"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "launch-plan.json").write_text(json.dumps(plan, indent=1) + "\n")
        jobs.start(index, "launch", str(run_dir), [sys.executable, "-m", "reel.hyperjob", str(run_dir / "launch-plan.json")], new_rid,
                   {"gpu": plan["gpu"], "max_hours": plan["max_hours"], "budget_usd": plan["budget_usd"], "script": plan["script"],
                    "cloud": "hyperbolic", "weights": plan["weights"], "relaunch_of": plan["relaunch_of"]},
                   env={"REEL_RENTGUARD": rg_res["path"]})
        if group:
            group.setdefault("earlier", {}).setdefault(str(i), []).append({"request_id": rid, "cluster": group["clusters"][i]})
            group["request_ids"][i], group["clusters"][i] = new_rid, plan["cluster"]
            _group_file(request_id).write_text(json.dumps(group, indent=1) + "\n")     # after each: a later failure leaves these found
    return dict(out, started=True, reason=None,
                follow_with=request_id if group else todo[0][2])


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
    # A launch job that is still running for this machine is stopped first: it ends the rental itself and writes
    # how the launch ended. Left alone it would go on waiting for a machine that is gone, its record saying
    # "launching" or "training" and its estimate still counting, until its own time limit.
    # Hyperbolic only: there the launch job's own teardown and this one are both safe to repeat, and it has been
    # run for real. A SkyPilot launch job would run `sky down` at the same moment as this job does, which has not
    # been tried; on Modal both sides stop the app, also untried. Those two are left as they were.
    for held in jobs.for_run(index, str(run_dir)) if plan.get("backend") == "hyperbolic" else []:
        if held["kind"] == "launch":
            jobs.cancel(index, held["job_id"])
    return jobs.start(index, "terminate", str(run_dir), command, request_id, {"cluster": cluster}, env=env)


def _read_extensions_jsonl(run_dir: Path) -> list[dict]:
    path = run_dir / "extensions.jsonl"
    if not path.is_file():
        return []
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError):
        return []
    return rows


def _raising_count(exts: list[dict]) -> int:
    n = 0
    for e in exts:
        if not isinstance(e, dict):
            continue
        if "raises" in e:
            if e["raises"]:
                n += 1
        else:
            old, new = e.get("old") or {}, e.get("new") or {}
            if any(
                new.get(k) is not None and old.get(k) is not None and float(new[k]) > float(old[k]) + 1e-6
                for k in ("max_hours", "budget_usd", "hang_minutes")
            ):
                n += 1
    return n


def extend(
    index: Index,
    cluster: str,
    *,
    max_hours: Optional[float] = None,
    budget_usd: Optional[float] = None,
    hang_minutes: Optional[float] = None,
    reason: str = "",
    confirm_spend: bool = False,
    wait_seconds: float = 15.0,
) -> dict:
    """Update limits on a running Hyperbolic rental launched by this caller, within owner ceilings.

    Absolute new limits (not increments) so repeating the same call is idempotent. Never starts or relaunches
    a rental, never disables a watcher or hang guard, and never raises limits without rentguard acking first.
    """
    from . import hyperjob, launchjob as guard_mod

    if not re.fullmatch(r"[A-Za-z0-9-]{1,60}", cluster or ""):
        raise ReelError("cluster is the name launch gave, like reel-1a2b3c4d")
    reason_clean = (reason or "").strip()
    if not reason_clean:
        raise ReelError("--reason is required and must be non-empty")
    if len(reason_clean) > 240:
        raise ReelError("--reason must be at most 240 characters")
    if max_hours is None and budget_usd is None and hang_minutes is None:
        raise ReelError("pass at least one of --max-hours, --budget, --hang-minutes")
    for name, val in (("max_hours", max_hours), ("budget_usd", budget_usd), ("hang_minutes", hang_minutes)):
        if val is not None and (not math.isfinite(val) or val <= 0):
            raise ReelError(f"{name} must be finite and positive (cannot disable a limit with {val!r})")
    if not math.isfinite(wait_seconds) or wait_seconds <= 0:
        raise ReelError("wait_seconds must be finite and positive")

    run_dir = state_dir() / "rented" / cluster
    plan_path, record_path = run_dir / "launch-plan.json", run_dir / "launch.json"
    if not run_dir.is_dir() or not plan_path.is_file() or not record_path.is_file():
        raise ReelError(f"no launch record found for cluster {cluster!r} in {state_dir()}")
    try:
        if run_dir.stat().st_uid != os.getuid():
            raise ReelError(f"launch directory for {cluster!r} is owned by another OS user; refusing to extend")
    except OSError as e:
        raise ReelError(f"cannot inspect {run_dir}: {e}") from e

    # Ownership & liveness check against the caller's own index.db.
    launch_jobs = [
        jobs.resolve(index, r)
        for r in index.jobs(run_dir=str(run_dir))
        if r["kind"] == "launch"
    ]
    if not launch_jobs:
        raise ReelError(f"cluster {cluster!r} is not recorded as a launch job in this REEL_STATE ({state_dir()})")
    live_jobs = [j for j in launch_jobs if j["state"] in jobs.HOLDING]
    if not live_jobs:
        raise ReelError(
            f"launch job for {cluster!r} is no longer running (state={launch_jobs[-1]['state']!r}); "
            "extend never retries or relaunches (use `reel relaunch` or a new `reel launch`)"
        )
    launch_job = live_jobs[-1]

    try:
        plan = json.loads(plan_path.read_text())
        record = json.loads(record_path.read_text())
    except (OSError, ValueError) as e:
        raise ReelError(f"could not read launch record for {cluster!r}: {e}") from e

    caller = _caller_identity()
    launched_by = plan.get("launched_by") or record.get("launched_by")
    if isinstance(launched_by, dict) and launched_by.get("owner"):
        if caller.get("owner") != launched_by["owner"]:
            raise ReelError(
                f"cluster {cluster!r} was launched by owner {launched_by['owner']!r}, "
                f"not {caller.get('owner')!r}; refusing to extend another agent's rental"
            )

    if plan.get("backend") != "hyperbolic":
        raise ReelError(
            f"`reel extend` currently supports single-VM Hyperbolic launches only (got {plan.get('cloud') or plan.get('backend')!r})"
        )
    if plan.get("follow"):
        raise ReelError("`reel extend` does not yet support launches with a follower VM (--follow-gpu)")

    if record.get("ended_unix") is not None or record.get("ending") is not None or record.get("state") not in ("launching", "training"):
        raise ReelError(
            f"cluster {cluster!r} is already ending or ended (state={record.get('state')!r}, "
            f"ending={record.get('ending')!r}); extension not applied"
        )

    watch_dir = record.get("rentguard_watch_dir")
    rental_id = record.get("rentguard_rental_id") or record.get("rental_id")
    if not watch_dir or record.get("rentguard") != "watching" or not rental_id:
        raise ReelError(
            f"cluster {cluster!r} does not have an active rentguard watcher (rentguard={record.get('rentguard')!r}); cannot extend"
        )
    watch_path = Path(watch_dir)
    watch_json_path = watch_path / "watch.json"
    if watch_json_path.is_file():
        try:
            wd = json.loads(watch_json_path.read_text())
            w_rental = (wd.get("identity") or {}).get("rental")
            if w_rental and w_rental != rental_id:
                raise ReelError(f"watch directory {watch_dir} belongs to rental {w_rental!r}, not {rental_id!r}")
        except (OSError, ValueError):
            pass

    lim_cur = runs._json(run_dir / "limits.json") or {}
    old_max_h = float(lim_cur.get("max_hours", record.get("max_hours", plan["max_hours"])))
    old_budget = float(lim_cur.get("budget_usd", record.get("budget_usd", plan["budget_usd"])))
    old_hang_raw = lim_cur["hang_minutes"] if "hang_minutes" in lim_cur else record.get("hang_minutes", plan.get("hang_minutes"))
    old_hang = float(old_hang_raw) if old_hang_raw is not None else None

    new_max_h = float(max_hours) if max_hours is not None else old_max_h
    new_budget = float(budget_usd) if budget_usd is not None else old_budget
    new_hang = float(hang_minutes) if hang_minutes is not None else old_hang

    old_dict = {"max_hours": old_max_h, "budget_usd": old_budget, "hang_minutes": old_hang}
    new_dict = {"max_hours": new_max_h, "budget_usd": new_budget, "hang_minutes": new_hang}

    def _same(a, b) -> bool:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        return abs(float(a) - float(b)) <= 1e-6

    exts_existing = _read_extensions_jsonl(run_dir)
    if _same(old_max_h, new_max_h) and _same(old_budget, new_budget) and _same(old_hang, new_hang):
        return {
            "schema": "reel.extend/1",
            "as_of": time.time(),
            "applied": True,
            "idempotent": True,
            "partial": False,
            "cluster": cluster,
            "rental_id": rental_id,
            "old": old_dict,
            "new": new_dict,
            "effective": old_dict,
            "rentguard_applied": True,
            "hyperjob_ack": True,
            "extension_count": len(exts_existing),
            "raising_count": _raising_count(exts_existing),
            "reason": reason_clean,
        }

    if not 0 < new_max_h <= 72:
        raise ReelError("max_hours must be more than 0 and at most 72")
    owner_ceilings = _check_rentguard_ceilings(new_budget, new_max_h)
    remote_timeout_s = int(plan["remote_timeout_s"]) if plan.get("remote_timeout_s") is not None else int(float(plan["max_hours"]) * 3600)
    if max_hours is not None and new_max_h * 3600.0 > float(remote_timeout_s) + 1e-6:
        raise ReelError(
            f"cannot raise max_hours to {new_max_h:g} h: the remote job timeout is fixed at "
            f"{remote_timeout_s / 3600:g} h ({remote_timeout_s} s) and cannot be raised on a running job"
        )

    rate = float(plan.get("trainer_usd_per_hour") or plan["usd_per_hour"])
    if new_max_h > old_max_h + 1e-9:
        worst = round(rate * new_max_h, 2)
        if worst > new_budget + 1e-9:
            raise ReelError(
                f"at ${rate:g}/h, {new_max_h:g} h could cost ${worst:g}, over the budget of ${new_budget:g}; "
                "pass a higher --budget alongside --max-hours"
            )

    if hang_minutes is not None:
        max_hang_allowed = min(MAX_HANG_MINUTES, new_max_h * 60.0)
        if new_hang > max_hang_allowed + 1e-9:
            raise ReelError(
                f"hang_minutes ({new_hang:g} min) exceeds maximum allowed ({max_hang_allowed:g} min; "
                f"capped at min(MAX_HANG_MINUTES={MAX_HANG_MINUTES:g}, max_hours * 60))"
            )

    # Refuse lowering below already-elapsed time or already-spent USD (never terminate by side effect).
    elapsed_h = max(0.0, (time.time() - float(record["started_unix"])) / 3600.0)
    rg_status = runs._json(watch_path / "status.json") or {}
    already_spent = max(float(record.get("estimated_usd") or 0.0), float(rg_status.get("estimated_usd") or 0.0))
    if max_hours is not None and new_max_h <= elapsed_h:
        raise ReelError(
            f"new max_hours ({new_max_h:g} h) is at or below already-elapsed time ({elapsed_h * 60:.1f} min); "
            f"use `reel terminate {cluster}` to stop a running rental"
        )
    if budget_usd is not None and new_budget <= already_spent:
        raise ReelError(
            f"new budget (${new_budget:g}) is at or below already-spent amount (${already_spent:.2f}); "
            f"use `reel terminate {cluster}` to stop a running rental"
        )

    is_raise_spend = (new_max_h > old_max_h + 1e-9) or (new_budget > old_budget + 1e-9)
    is_raise_any = is_raise_spend or (old_hang is not None and new_hang is not None and new_hang > old_hang + 1e-9)
    prior_raises = _raising_count(exts_existing)
    if is_raise_any and prior_raises >= MAX_EXTENSIONS_PER_RENTAL:
        raise ReelError(
            f"cluster {cluster!r} already used {prior_raises} raising extensions "
            f"(maximum is {MAX_EXTENSIONS_PER_RENTAL} per rental)"
        )

    new_max_cost = max(new_budget, round(rate * new_max_h, 2), already_spent)
    within_session_budget(index, {"max_cost_usd": new_max_cost}, launch_job["request_id"])

    # Raising time or budget is a spend decision: require REEL_ALLOW_SPEND=1 and --confirm-spend.
    if is_raise_spend and not (confirm_spend and spend_allowed()):
        why = (
            "pass --confirm-spend to raise this rental's time or budget limits"
            if spend_allowed()
            else "this server is not allowed to spend: its owner has not set REEL_ALLOW_SPEND=1 in its environment"
        )
        return {
            "schema": "reel.extend/1",
            "as_of": time.time(),
            "applied": False,
            "idempotent": False,
            "partial": False,
            "cluster": cluster,
            "rental_id": rental_id,
            "old": old_dict,
            "new": new_dict,
            "effective": old_dict,
            "ceilings": owner_ceilings,
            "extension_count": len(exts_existing),
            "raising_count": prior_raises,
            "requested_reason": reason_clean,
            "reason": why,
        }

    # Resolve rentguard and verify `extend` compatibility before touching either enforcer.
    rg_res = guard_mod.resolve_rentguard()
    rg = rg_res["path"]
    rg_ver = rg_res["version"]
    rg_src = rg_res["source"]
    if not rg and rg_src != "disabled":
        rg = record.get("rentguard_bin") or plan.get("rentguard_bin")
        rg_ver = guard_mod.probe_rentguard_version(rg)
        rg_src = "record"
    chk = guard_mod.check_rentguard_compatibility(
        rg, "extend", guard_mod.RENTGUARD_EXTEND_FLAGS, version=rg_ver, cloud="hyperbolic", source=rg_src
    )
    if not chk["ok"]:
        raise ReelError(f"{chk['error']}; old limits remain in force. Fix: {chk['fix']}")

    rg_max_min = float(hyperjob.rentguard_max_minutes(new_max_h)) if max_hours is not None else None
    rg_budget = new_budget if budget_usd is not None else None
    rg_hang_min = None
    if hang_minutes is not None:
        cap_min = float(rg_max_min) if rg_max_min is not None else float(hyperjob.rentguard_max_minutes(new_max_h))
        rg_hang_min = min(MAX_HANG_MINUTES, cap_min, new_hang + 2.0)

    argv = guard_mod.build_rentguard_extend_argv(
        rg,
        watch_dir,
        max_minutes=rg_max_min,
        budget=rg_budget,
        hang_minutes=rg_hang_min,
        reason=reason_clean,
        wait_seconds=wait_seconds,
        via="reel",
    )

    def _run_rg() -> tuple[bool, dict, str]:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=wait_seconds + 15.0, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as e:
            return False, {}, f"could not run rentguard extend ({type(e).__name__}: {e})"
        lines = (proc.stdout or "").strip().splitlines()
        parsed = {}
        if lines:
            try:
                parsed = json.loads(lines[-1])
            except ValueError:
                parsed = {}
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
            return False, parsed, err
        return True, parsed if isinstance(parsed, dict) else {}, ""

    rg_ok, rg_rec, rg_err = _run_rg()
    if is_raise_any and not rg_ok:
        # Tighter limit wins: never loosen hyperjob when rentguard refused or failed to ack.
        raise ReelError(f"rentguard did not apply extension ({rg_err}); old limits remain in force on both enforcers")

    request_id = str(rg_rec.get("request_id") or ("ext-" + uuid.uuid4().hex[:12]))
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with (run_dir / "extend.lock").open("a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        lim_payload = {
            "schema": "reel.limits/1",
            "request_id": request_id,
            "updated_at": time.time(),
            "max_hours": new_max_h,
            "budget_usd": new_budget,
            "hang_minutes": new_hang,
        }
        tmp = run_dir / f"limits.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(lim_payload, indent=1) + "\n")
        os.replace(tmp, run_dir / "limits.json")
        audit_row = {
            "at": now_iso,
            "request_id": request_id,
            "old": old_dict,
            "new": new_dict,
            "raises": is_raise_any,
            "reason": reason_clean,
            "requested_by": caller,
            "ceilings": rg_rec.get("ceilings") or owner_ceilings,
            "rentguard_applied": rg_ok,
        }
        with (run_dir / "extensions.jsonl").open("a") as ef:
            ef.write(json.dumps(audit_row) + "\n")
            ef.flush()

    # Nudge hyperjob to reload limits.json immediately, then wait briefly for launch.json ack.
    hj_pid = record.get("pid")
    if isinstance(hj_pid, int) and hj_pid > 0 and hj_pid != os.getpid() and hasattr(signal, "SIGUSR1"):
        try:
            os.kill(hj_pid, signal.SIGUSR1)
        except OSError:
            pass
    hyperjob_ack = False
    ack_deadline = time.monotonic() + min(wait_seconds, 5.0)
    while time.monotonic() < ack_deadline:
        cur_rec = runs._json(record_path) or {}
        if cur_rec.get("last_extend_id") == request_id:
            hyperjob_ack = True
            break
        if cur_rec.get("ended_unix") is not None or cur_rec.get("ending") is not None:
            break
        time.sleep(0.1)

    partial = not (rg_ok and hyperjob_ack)
    effective = new_dict if not partial else {
        "max_hours": min(old_max_h, new_max_h),
        "budget_usd": min(old_budget, new_budget),
        "hang_minutes": (
            min(old_hang, new_hang)
            if (old_hang is not None and new_hang is not None)
            else (new_hang if new_hang is not None else old_hang)
        ),
    }
    out = {
        "schema": "reel.extend/1",
        "as_of": time.time(),
        "applied": rg_ok and hyperjob_ack,
        "idempotent": False,
        "partial": partial,
        "request_id": request_id,
        "cluster": cluster,
        "rental_id": rental_id,
        "old": old_dict,
        "new": new_dict,
        "effective": effective,
        "rentguard_applied": rg_ok,
        "hyperjob_ack": hyperjob_ack,
        "ceilings": rg_rec.get("ceilings") or owner_ceilings,
        "extension_count": len(exts_existing) + 1,
        "raising_count": prior_raises + (1 if is_raise_any else 0),
        "reason": reason_clean,
    }
    if partial:
        problems = []
        if not rg_ok:
            problems.append(f"rentguard failed ({rg_err})")
        if not hyperjob_ack:
            problems.append("launch job did not acknowledge limits.json within 5 s")
        out["warning"] = "; ".join(problems) + " — tighter limit remains in force"
    return out
