"""Check a fine-tune before anything is rented or started: the ``preflight`` tool and the app's New run check.

The look at the data is circuitreel's (``circuitreel dry-run``): rows as the model will see them, the input checks
a run would only report from its first batch, lengths, and the schedule. This adds what only the launcher knows:
whether the model fits the GPU that was chosen, and how long and how much the run is likely to take, read from
earlier runs of the same model recorded here. Where there is no earlier run it says so and estimates nothing.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import orchestrate, runs
from .index import Index
from .runs import ReelError

# GPU memory in GB, for the fit check
GPU_GB = {"T4": 16, "L4": 24, "A10": 24, "A10G": 24, "L40S": 48, "A100": 40, "A100-40GB": 40, "A100-80GB": 80, "H100": 80,
          "H200": 141, "B200": 180}
FLAGS = {"--batch": ("batch", int), "--max-length": ("max_length", int), "--dtype": ("dtype", str), "--format": ("fmt", str),
         "--answer-marker": ("answer_marker", str), "--steps": ("steps", int), "--model": ("model", str), "--data": ("data", str),
         "--probes": ("probes", str)}


def from_args(args: Optional[list]) -> dict:
    """The template settings that matter to the check, read from a template's argument list."""
    out, args = {}, [str(a) for a in (args or [])]
    for i, a in enumerate(args[:-1]):
        if a in FLAGS:
            name, cast = FLAGS[a]
            try:
                out[name] = cast(args[i + 1])
            except ValueError:
                raise ReelError(f"{a} takes a number, not {args[i + 1]!r}") from None
    return out


def here() -> dict:
    """What this machine can train on: ``{"device", "name", "memory_gb"}``."""
    try:
        import torch                                            # noqa: F401  asked only which device exists, as analyse does
    except ImportError:
        return {"device": None, "name": "torch is not installed here", "memory_gb": None}
    from .analyse import pick_device
    device = pick_device(None)
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    if device == "cuda":
        import torch
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "memory_gb": round(p.total_memory / 1e9, 1)}
    return {"device": device, "name": "the Apple GPU (it shares the machine's memory)" if device == "mps" else "the CPU", "memory_gb": ram}


def fit(size: Optional[dict], gpu: Optional[str], cloud: Optional[str]) -> dict:
    """Will the model fit? A rough rule, said as one: the weights plus a third for a LoRA run on short rows."""
    if (cloud or "") == "here":
        machine = here()
        memory, where = machine["memory_gb"], f"this machine ({machine['name']})"
    else:
        memory, where = GPU_GB.get((gpu or "").split(":")[0].upper()), gpu
    if not size:
        return {"verdict": "unknown", "why": "the model's size is not known (it is not on the Hub, or the Hub could not be reached)"}
    weights = size["weight_bytes"] / 1e9
    need = round(weights * 1.35 + 1.0, 1)
    if memory is None:
        return {"verdict": "unknown", "need_gb": need, "why": f"reel does not know how much memory {where} has"}
    rule = "a rough rule: the weights plus a third; long rows or a large batch need more"
    if weights > memory:
        return {"verdict": "does not fit", "need_gb": need, "memory_gb": memory,
                "why": f"the weights alone are {weights:.1f} GB in {size['dtype']} and {where} has {memory} GB"}
    if need > memory:
        return {"verdict": "tight", "need_gb": need, "memory_gb": memory,
                "why": f"about {need} GB is needed and {where} has {memory} GB ({rule})"}
    return {"verdict": "fits", "need_gb": need, "memory_gb": memory, "why": f"about {need} GB of {memory} GB on {where} ({rule})"}


def history(index: Index, model: str) -> list:
    """Earlier finished runs of this model recorded here, newest first: how fast each trained and on what."""
    out = []
    for row in index.runs():
        spool = Path(row["path"]) / "spool"
        recipe, training = runs._json(spool / "recipe.json") or {}, runs._json(spool / "training.json") or {}
        if ((recipe.get("base") or {}).get("name_or_path")) != model:
            continue
        rows = runs._rows(spool / "loss.jsonl")
        timed = [r for r in rows if r.get("unix") and r.get("step") is not None]
        if len(timed) < 2 or timed[-1]["unix"] <= timed[0]["unix"]:
            continue
        rate = (timed[-1]["step"] - timed[0]["step"]) / (timed[-1]["unix"] - timed[0]["unix"])
        launch = runs._json(Path(row["path"]) / "launch.json") or {}
        manifest = runs._json(spool / "spool.json") or {}
        out.append({"run": row["name"], "steps_per_second": round(rate, 2), "ended_unix": timed[-1]["unix"],
                    "batch": (training.get("arguments") or {}).get("per_device_train_batch_size"),
                    "gpu": launch.get("gpu") or manifest.get("trainer_device"), "cloud": launch.get("cloud") or manifest.get("trainer_host")})
    return sorted(out, key=lambda r: -r["ended_unix"])


def estimate(index: Index, model: str, steps: Optional[int], batch: int, gpu: Optional[str], usd_per_hour: Optional[float],
             cloud: Optional[str] = None) -> dict:
    """Training time and cost from an earlier run of the same model, preferring the same GPU; or why there is none."""
    if not steps:
        return {"minutes": None, "why": "the number of steps was not given"}
    seen = history(index, model)
    if not seen:
        return {"minutes": None, "why": "no earlier run of this model is recorded here, so nothing is estimated"}
    local = (cloud or "") == "here"
    if local:
        gpu = here()["device"]                                  # an earlier run on this machine's device is the like-for-like one
    name = (gpu or "").split(":")[0].lower()
    same = [r for r in seen if str(r["gpu"] or "").split(":")[0].lower() == name]
    basis = (same or seen)[0]
    rate = basis["steps_per_second"] * ((basis["batch"] or batch) / batch)       # a larger batch is that much slower per step
    minutes = round(steps / rate / 60, 1)
    out = {"minutes": minutes, "basis": basis, "same_gpu": bool(same),
           "why": f"{basis['run']} trained this model at {basis['steps_per_second']} steps a second on {basis['gpu']}"
                  + ("" if same else f", which is not {gpu or 'the GPU chosen'}: treat this as a guess")
                  + ("; it does not count loading the model or the probe, and another job on this machine slows it"
                     if local else "; it does not count renting, setup or the probe")}
    if usd_per_hour:
        out["usd"] = round(minutes / 60 * usd_per_hour, 2)
    return out


def dry_run(model: str, data: str, **more) -> dict:
    """circuitreel's look at the data, run as its own command."""
    cmd = [sys.executable, "-m", "circuitreel", "dry-run", "--model", model, "--data", str(data), "--json"]
    for flag, key in (("--format", "fmt"), ("--max-length", "max_length"), ("--batch", "batch"), ("--steps", "steps"),
                      ("--answer-marker", "answer_marker"), ("--dtype", "dtype"), ("--probes", "probes")):
        if more.get(key) is not None:
            cmd += [flag, str(more[key])]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise ReelError("circuitreel's dry run did not finish in five minutes") from e
    start = out.stdout.find("{")
    try:
        return json.loads(out.stdout[start:])
    except ValueError:
        tail = (out.stderr or out.stdout).strip()[-300:]
        if "No module named 'transformers'" in tail:
            raise ReelError("the check needs transformers in reel's environment to read the model's tokenizer: "
                            "install reel with the `local` extra (install.sh does)") from None
        raise ReelError(f"circuitreel's dry run failed: {tail}") from None


def check(index: Index, model: str, data: str, steps: Optional[int] = None, cloud: Optional[str] = None, gpu: Optional[str] = None,
          usd_per_hour: Optional[float] = None, args: Optional[list] = None, probes: Optional[str] = None) -> dict:
    """The whole check for one planned fine-tune with the LoRA template. ``probes``: the probe file the run will be
    judged on, on this machine; its rows are compared with the training data."""
    path = Path(str(data)).expanduser()
    if not path.is_file():
        raise ReelError(f"{path} is not a file on this machine")
    given = from_args(args)
    steps = steps or given.get("steps")
    batch = given.get("batch", 8)
    if probes and not Path(str(probes)).expanduser().is_file():
        raise ReelError(f"{probes} is not a file on this machine")
    report = dry_run(model, str(path), fmt=given.get("fmt"), max_length=given.get("max_length"), batch=batch, steps=steps,
                     answer_marker=given.get("answer_marker"), dtype=given.get("dtype"),
                     probes=str(Path(str(probes)).expanduser()) if probes else None)
    if (cloud or "") == "modal" and usd_per_hour is None and gpu:
        try:
            usd_per_hour = orchestrate.modal_price(gpu, None)[0]
        except ReelError:
            pass
    fits = fit(report.get("model_size"), gpu, cloud)
    blocking = list(report.get("problems", []))
    if fits["verdict"] == "does not fit":
        blocking.append("the model does not fit: " + fits["why"])
    return {"schema": "reel.preflight/1", "ok": not blocking, "blocking": blocking,
            "warnings": [f["message"] for f in report.get("findings", []) if f.get("severity") == "warning"] +
                        (["it may not fit: " + fits["why"]] if fits["verdict"] == "tight" else []),
            "data": report, "fit": fits, "estimate": estimate(index, model, steps, batch, gpu, usd_per_hour, cloud)}


# ---------------------------------------------------------------------------------- the check a launch makes itself

# A module's name is not always its package's. The few that are common in training scripts:
PACKAGE_OF = {"sklearn": "scikit-learn", "PIL": "pillow", "yaml": "pyyaml", "cv2": "opencv-python", "bs4": "beautifulsoup4",
              "dateutil": "python-dateutil", "dotenv": "python-dotenv", "attr": "attrs", "google.protobuf": "protobuf",
              "skimage": "scikit-image", "Levenshtein": "levenshtein", "faiss": "faiss-cpu", "OpenSSL": "pyopenssl"}
HERE = {"circuitreel"}                                           # uploaded with every launch
_CHECKED: dict = {}                                              # for_launch results, by what was asked and the files' times


def _name(package: str) -> str:
    return re.split(r"[\[=<>!~]", str(package))[0].strip().lower().replace("_", "-").replace(".", "-")


def top_imports(tree: ast.Module) -> list:
    """The modules a script imports at its top level, which is what runs the moment it starts. An import inside a
    function, or inside ``try``, is the script's own business: it may never run, or may be handled."""
    out = []
    for node in tree.body:
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
        for name in names:
            top = name.split(".")[0]
            if top not in out:
                out.append("google.protobuf" if name.startswith("google.protobuf") else top)
    return out


def script_check(path: Path, packages: Optional[list] = None, setup: Optional[str] = None, cloud: Optional[str] = None,
                 pins: Optional[list] = None) -> dict:
    """What can be known about a script of your own without running it: that it parses, and that what it imports at
    its top is in the environment the machine will have. Both fail in the first second of a rented job otherwise."""
    from . import environment
    out = {"blocking": [], "warnings": [], "script": {"file": path.name}}
    if path.suffix == ".sh":
        chk = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout or "").strip().splitlines()[-1:]
            detail = f" ({err[0]})" if err else ""
            out["blocking"].append(f"{path.name} fails bash -n{detail}, so the job would fail the moment the rented machine started it")
        return out
    try:
        tree = ast.parse(path.read_text(), filename=path.name)
    except SyntaxError as e:
        out["blocking"].append(f"{path.name} does not parse (line {e.lineno}: {e.msg}), so the job would fail the moment the "
                               "rented machine started it")
        return out
    except (OSError, ValueError) as e:
        out["script"]["not_checked"] = f"{path.name} could not be read as Python source ({type(e).__name__})"
        return out
    mods = top_imports(tree)
    out["script"]["imports"] = mods
    if setup:
        out["script"]["not_checked"] = ("a setup of your own replaces the pinned environment, so what the machine will have "
                                        "installed is not known here and the imports were not checked")
        return out
    if pins is not None:
        have = {_name(p) for p in pins}
    else:
        have = {_name(n) for n in environment.pins()} | {_name(p) for p in packages or []}
    local = {p.stem for p in path.parent.glob("*.py")} | {p.name for p in path.parent.iterdir() if p.is_dir()}
    std = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    missing = [m for m in mods if m not in std and m not in local and m not in HERE
               and _name(m) not in have and _name(PACKAGE_OF.get(m, m)) not in have]
    if missing:
        fix = ("have the script install it, since packages are not built for Modal" if (cloud or "").lower() == "modal" else
               "add packages=[" + ", ".join(json.dumps(PACKAGE_OF.get(m, m)) for m in missing) + "]")
        out["script"]["imports_not_in_the_environment"] = missing
        out["warnings"].append(f"{path.name} imports {', '.join(missing)} at its top, and neither reel's pinned environment nor "
                               f"packages installs {'it' if len(missing) == 1 else 'them'}. If that is right the job fails on "
                               f"that line after the machine is rented: {fix}. (A module whose package has another name is "
                               "the usual false alarm.)")
    return out


def _on_this_machine(name: str, files: Optional[list], beside: Optional[Path] = None) -> Optional[Path]:
    """The file an argument names: one of ``files`` by its name (they are uploaded beside the script), or a path
    that exists here (``beside``: the folder a job on this machine runs in, for a name with no folder)."""
    for f in files or []:
        if Path(str(f)).name == Path(str(name)).name and Path(str(f)).expanduser().is_file():
            return Path(str(f)).expanduser()
    path = Path(str(name)).expanduser()
    if not path.is_absolute() and beside is not None and (beside / path).is_file():
        return beside / path
    return path if path.is_file() else None


def script_check_here(path: Path, python: str) -> dict:
    """A script that will run on this machine: that it parses, and that the interpreter it will run under can find
    what it imports at its top. That is asked of the interpreter itself, so unlike the guess made for a rented
    machine it is an answer, and a module it cannot find stops the start."""
    out = {"blocking": [], "warnings": [], "script": {"file": path.name, "python": python}}
    try:
        tree = ast.parse(path.read_text(), filename=path.name)
    except SyntaxError as e:
        out["blocking"].append(f"{path.name} does not parse (line {e.lineno}: {e.msg}), so it would fail the moment it started")
        return out
    except (OSError, ValueError) as e:
        out["script"]["not_checked"] = f"{path.name} could not be read as Python source ({type(e).__name__})"
        return out
    mods = [m for m in top_imports(tree) if m != "__future__"]
    out["script"]["imports"] = mods
    ask = "import importlib.util, json, sys\nmissing = []\nfor m in sys.argv[1:]:\n    try:\n        found = importlib.util.find_spec(m)\n" \
          "    except Exception:\n        found = None\n    if found is None:\n        missing.append(m)\nprint(json.dumps(missing))"
    try:
        asked = subprocess.run([python, "-c", ask, *mods], capture_output=True, text=True, timeout=60, cwd=str(path.parent),
                               stdin=subprocess.DEVNULL)
        missing = json.loads(asked.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        out["script"]["not_checked"] = f"{python} could not be asked what it can import"
        return out
    if missing:
        out["script"]["imports_not_found"] = missing
        out["blocking"].append(f"{path.name} imports {', '.join(missing)} at its top, and {python} cannot find "
                               f"{'it' if len(missing) == 1 else 'them'}: the script would stop on that line. Install "
                               f"{'it' if len(missing) == 1 else 'them'} there, or give python= the interpreter of the "
                               "environment the script needs")
    return out


def for_local(index: Index, template: Optional[str], script: Path, args: Optional[list], python: str) -> dict:
    """The check ``start_training`` makes before it starts a run on this machine: the same as a launch's, with
    this machine as the place and its own interpreter as the environment."""
    if not template:
        return {"schema": "reel.launch_check/1", "ran": True, **script_check_here(Path(script), python)}
    return for_launch(index, template, None, args, None, None, None, "here", None, None, beside=Path(script).parent)


def for_launch(index: Index, template: Optional[str], script: Optional[Path], args: Optional[list], files: Optional[list],
               packages: Optional[list], setup: Optional[str], cloud: Optional[str], gpu: Optional[str],
               usd_per_hour: Optional[float], beside: Optional[Path] = None, pins: Optional[list] = None) -> dict:
    """The check ``launch`` makes before it rents: ``blocking`` is what would waste the rental (the launch is refused
    unless ``skip_preflight``), ``warnings`` is what to read first. For the LoRA template this is the whole
    pre-flight: the data as the model will see it, the input checks, the probe file against the training data,
    and whether the model fits. For a script of your own it is what can be known without running it."""
    out = {"schema": "reel.launch_check/1", "ran": False, "blocking": [], "warnings": []}
    if not template:
        if script is None:
            return dict(out, why="nothing to check")
        return dict(out, ran=True, **script_check(Path(script), packages, setup, cloud, pins=pins))
    try:
        given = from_args(args)
    except ReelError as e:
        return dict(out, why=str(e))
    model, data = given.get("model"), given.get("data")
    if not (model and data):
        return dict(out, why="--model and --data were not both in args, so the data was not looked at")
    path = _on_this_machine(data, files, beside)
    if path is None:
        if (cloud or "") == "here":
            return dict(out, blocking=[f"--data {data} is not a file on this machine, so the template would stop at once"],
                        why="the data was not found on this machine, so it was not looked at")
        return dict(out, warnings=[f"--data {data} is not among files and is not a file on this machine. A rented machine "
                                   "has only the files the launch was given, so the template will stop at once: pass it "
                                   "with files=[...]"], why="the data was not found on this machine, so it was not looked at")
    probes = _on_this_machine(given["probes"], files, beside) if given.get("probes") else None
    key = (model, str(path), path.stat().st_mtime_ns, str(probes), probes.stat().st_mtime_ns if probes else None,
           tuple(str(a) for a in args or []), cloud, gpu, usd_per_hour)
    if key not in _CHECKED:
        try:
            report = check(index, model, str(path), cloud=cloud, gpu=gpu, usd_per_hour=usd_per_hour, args=args,
                           probes=str(probes) if probes else None)
        except ReelError as e:
            return dict(out, why=f"the check could not be run ({e}), so the data was not looked at")
        found = report["data"].get("findings", [])
        if len(_CHECKED) > 64:
            _CHECKED.clear()
        _CHECKED[key] = dict(out, ran=True,
                             blocking=report["blocking"] + [f"{f['id'].replace('_', ' ')}: {f['message']}" for f in found
                                                            if f.get("severity") == "warning"],
                             warnings=(["it may not fit: " + report["fit"]["why"]] if report["fit"]["verdict"] == "tight" else [])
                                      + [f"{f['id'].replace('_', ' ')}: {f['message']}" for f in found if f.get("severity") != "warning"],
                             not_checked=report["data"].get("not_checked", []), rows=report["data"].get("rows"),
                             held_out=report["data"].get("held_out"), fit=report["fit"], estimate=report["estimate"])
        if given.get("probes") and probes is None:
            _CHECKED[key]["warnings"].append(f"--probes {given['probes']} is not among files and is not a file on this machine, "
                                             "so it was not compared with the training data")
    return json.loads(json.dumps(_CHECKED[key], default=str))


def refusal(checked: dict, here: bool = False) -> str:
    """Why a launch (or, with ``here``, a run on this machine) was not started, from its check."""
    n = len(checked["blocking"])
    found = ("a problem" if n == 1 else f"{n} problems") + " that would waste the "
    listed = " | ".join(f"({i}) {b}" for i, b in enumerate(checked["blocking"], 1))
    if here:
        return (f"not started: the check before training found {found}run. {listed} | Fix it and start again. To start "
                "anyway, pass skip_preflight=true.")
    return (f"not rented: the check before renting found {found}rental. {listed} | Fix the data or the settings "
            "and launch again. To rent anyway, pass skip_preflight=true (--skip-preflight).")
