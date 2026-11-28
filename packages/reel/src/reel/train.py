"""Training as a job on this machine. The script is the user's own, or one of circuitreel's templates."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from . import jobs, runs, shapes as S
from .index import Index
from .runs import ReelError


def templates() -> dict:
    """circuitreel's training templates, by name. The scripts are circuitreel's: reel only starts them."""
    from circuitreel import templates as shipped
    return shipped.available()


def resolve_script(script: Optional[str], template: Optional[str]) -> Path:
    if bool(script) == bool(template):
        raise ReelError(f"give either script (a path to your training script) or template (one of: {', '.join(templates())})")
    if template:
        known = templates()
        if template not in known:
            raise ReelError(f"no template {template!r}; there is: {', '.join(known)}")
        return known[template]
    path = Path(script).expanduser().resolve()
    if not path.is_file():
        raise ReelError(f"{path} is not a file on this machine")
    return path


def check_run_dir(run_dir: str) -> Path:
    path = Path(run_dir).expanduser().resolve()
    for name in (runs.SPOOL_MANIFEST, runs.WEIGHTS_RECORD):
        if (path / "spool" / name).exists():
            raise ReelError(f"{path} already holds a recorded run; circuitreel needs a new directory for each run")
    return path


def start_training(index: Index, run_dir: str, request_id: str, script: Optional[str] = None, template: Optional[str] = None,
                   args: Optional[list[str]] = None, python: Optional[str] = None, env: Optional[dict] = None,
                   skip_preflight: bool = False) -> S.Job:
    """Start a training script here. It gets ``REEL_RUN_DIR`` in its environment and must record itself with
    ``circuitreel.watch(trainer, os.environ["REEL_RUN_DIR"])``; the run registers itself once its record appears.

    The start is checked first, as a launch is (``preflight.for_local``): the template's data as the model will see it
    and the input checks, or for a script of your own that it parses and that its interpreter can find what it
    imports. Nothing is rented here, but a run that cannot work still costs the hours until someone looks. What the
    check found is kept as ``preflight.json`` in the run's folder; ``skip_preflight`` starts it anyway."""
    path = resolve_script(script, template)
    earlier = index.job(request_id=request_id) if request_id else None
    target = Path(run_dir).expanduser().resolve() if earlier else check_run_dir(run_dir)
    interpreter = python or sys.executable
    if python and not Path(python).expanduser().is_file():
        raise ReelError(f"{python} is not a Python interpreter on this machine")
    extra = {str(k): str(v) for k, v in (env or {}).items()}
    command = [interpreter, str(path), *[str(x) for x in (args or [])]]
    job_args = {"run_dir": str(target), "script": str(path), "args": [str(x) for x in (args or [])], "python": interpreter,
                "env": sorted(extra)}
    checked = None
    if earlier is None:                                          # a repeated request is the run already started
        from . import preflight as pf
        checked = pf.for_local(index, template, path, args, interpreter)
        if checked["blocking"] and not skip_preflight:
            raise ReelError(pf.refusal(checked, here=True))
        checked["skipped"] = bool(skip_preflight and checked["blocking"])
    job = jobs.start(index, "train", str(target), command, request_id, job_args,
                     env={**extra, "REEL_RUN_DIR": str(target), "TOKENIZERS_PARALLELISM": "false"}, cwd=str(path.parent),
                     caveats=(checked or {}).get("warnings") or None)
    if checked is not None:
        (target / "preflight.json").write_text(json.dumps(checked, indent=1, default=str) + "\n")
    return job
