"""Training as a job on this machine. The script is the user's own, or reel's LoRA template."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from . import jobs, runs, shapes as S
from .index import Index
from .runs import ReelError

TEMPLATES = {"lora": Path(__file__).parent / "templates" / "lora.py"}


def resolve_script(script: Optional[str], template: Optional[str]) -> Path:
    if bool(script) == bool(template):
        raise ReelError(f"give either script (a path to your training script) or template (one of: {', '.join(TEMPLATES)})")
    if template:
        if template not in TEMPLATES:
            raise ReelError(f"no template {template!r}; there is: {', '.join(TEMPLATES)}")
        return TEMPLATES[template]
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
                   args: Optional[list[str]] = None, python: Optional[str] = None, env: Optional[dict] = None) -> S.Job:
    """Start a training script here. It gets ``REEL_RUN_DIR`` in its environment and must record itself with
    ``circuitreel.watch(trainer, os.environ["REEL_RUN_DIR"])``; the run registers itself once its record appears."""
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
    return jobs.start(index, "train", str(target), command, request_id, job_args,
                      env={**extra, "REEL_RUN_DIR": str(target), "TOKENIZERS_PARALLELISM": "false"}, cwd=str(path.parent))
