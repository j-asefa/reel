"""Probing, following and exporting a run (as jobs), and reading verdicts from a full probe."""
from __future__ import annotations

import socket
import sys
import time
from pathlib import Path
from typing import Optional

from . import jobs, runs, shapes as S
from .index import Index
from .runs import ReelError

WHERE = ("local", "trainer", "second_gpu")


def pick_device(device: Optional[str] = None) -> str:
    """circuitreel's own default is CUDA or else the CPU; it never picks the Apple GPU. This does: CUDA, else the
    Apple GPU, else the CPU, unless the caller names one."""
    if device:
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def caveats(spool: Path, manifest: dict, device: str) -> list[str]:
    """Why this job's numbers may not equal what the training process would have computed. Not errors."""
    out = []
    args = ((runs._json(spool / "training.json") or {}).get("arguments") or {})
    for flag in ("bf16", "fp16"):
        if args.get(flag):
            out.append(f"trainer_ran_under_autocast_{flag}")
    trainer = manifest.get("trainer_device")
    if trainer is None:
        out.append("trainer_device_unknown")
    elif trainer != device.split(":")[0]:
        out.append(f"probe_on_{device.split(':')[0]}_trainer_on_{trainer}")
    elif trainer == "cuda":
        out.append("trainer_gpu_model_unknown")
    return out


def _probe_command(run_dir: Path, device: str, mode: str, follow: bool, checkpoints_dir, retention: bool, stopping: bool) -> list[str]:
    cmd = [sys.executable, "-m", "circuitreel", "probe", str(run_dir), "--device", device]
    if mode == "full":
        cmd.append("--full")
    if follow:
        cmd.append("--follow")
    if checkpoints_dir:
        cmd += ["--checkpoints", str(checkpoints_dir)]
    if not retention:
        cmd.append("--no-retention")
    if not stopping:
        cmd.append("--no-stopping")
    return cmd


def start_probe(index: Index, run_id: str, request_id: str, mode: str = "answers", device: Optional[str] = None,
                checkpoints_dir: Optional[str] = None, retention: bool = True, stopping: bool = True) -> S.Job:
    if mode not in ("answers", "full"):
        raise ReelError('mode is "answers" or "full"')
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    if kind == "checkpoint":
        where = Path(checkpoints_dir or manifest.get("checkpoint_dir") or "")
        if not where.is_dir():
            raise ReelError(f"this run's weights are the Trainer's checkpoints, recorded at {manifest.get('checkpoint_dir')}, "
                            "which is not on this machine. Pass checkpoints_dir with where they are now.")
    elif checkpoints_dir:
        raise ReelError("checkpoints_dir applies only to a run whose weights are the Trainer's checkpoints")
    dev = pick_device(device)
    args = {"run_id": run_id, "mode": mode, "device": dev, "checkpoints_dir": checkpoints_dir, "retention": retention,
            "stopping": stopping}
    return jobs.start(index, "probe", str(run_dir), _probe_command(run_dir, dev, mode, False, checkpoints_dir, retention, stopping),
                      request_id, args, run_id=run_id, caveats=caveats(spool, manifest, dev))


def start_following(index: Index, run_id: str, request_id: str, where: str = "local", device: Optional[str] = None,
                    trainer_elsewhere: bool = False) -> S.Job:
    if where not in WHERE:
        raise ReelError(f"where is one of {', '.join(WHERE)}")
    if where != "local":
        raise ReelError(f'where="{where}" is not available yet; only "local" (this machine reads the snapshots) is')
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    if kind == "checkpoint":
        raise ReelError("this run's weights are the Trainer's checkpoints, which circuitreel cannot follow while it trains. "
                        'Probe it after training, or record with watch(..., weights="spool").')
    host = manifest.get("trainer_host")
    if manifest.get("state") == "running" and not trainer_elsewhere:
        if host is None:
            raise ReelError("this run's record does not say which machine trains it, so following it here could slow the "
                            "training it is following. Pass trainer_elsewhere=true if it trains on another machine or GPU.")
        if host == socket.gethostname():
            raise ReelError(f"this run is training on this machine ({host}); probing here would compete with it. Probe "
                            "after training, or pass trainer_elsewhere=true if the probe has its own GPU.")
    dev = pick_device(device)
    args = {"run_id": run_id, "where": where, "device": dev, "trainer_elsewhere": trainer_elsewhere}
    return jobs.start(index, "follow", str(run_dir), _probe_command(run_dir, dev, "answers", True, None, False, False),
                      request_id, args, run_id=run_id, caveats=caveats(spool, manifest, dev))


GGUF_TYPES = ("f16", "q8_0", "bf16", "f32")


def start_replies(index: Index, run_id: str, request_id: str, prompts: Optional[list] = None, how: str = "raw",
                  max_new_tokens: int = 48, device: Optional[str] = None) -> S.Job:
    """circuitreel's ``replies`` as a job: what the model says to the same prompts at the first and the last
    recorded step. The result is ``replies.json`` in the run's folder, read by ``replies``."""
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    if kind == "checkpoint":
        raise ReelError("replies need a run recorded with circuitreel.watch: this one is the Trainer's checkpoints only")
    if not runs._rows(spool / "index.jsonl"):
        raise ReelError("this run has no snapshots yet")
    if how not in ("raw", "chat"):
        raise ReelError('how is "raw" (the prompt as written) or "chat" (one user turn in the model\'s chat template)')
    if not 1 <= max_new_tokens <= 512:
        raise ReelError("max_new_tokens must be between 1 and 512")
    prompts = [str(p) for p in (prompts or []) if str(p).strip()]
    if len(prompts) > 20:
        raise ReelError("at most 20 prompts at a time")
    dev = pick_device(device)
    cmd = [sys.executable, "-m", "circuitreel", "replies", str(run_dir), "--as", how, "--max-new-tokens", str(max_new_tokens),
           "--device", dev, "--json"]
    for p in prompts:
        cmd += ["--prompt", p]
    args = {"run_id": run_id, "prompts": prompts, "how": how, "max_new_tokens": max_new_tokens, "device": dev}
    return jobs.start(index, "replies", str(run_dir), cmd, request_id, args, run_id=run_id, caveats=caveats(spool, manifest, dev))


def replies(index: Index, run_id: str) -> dict:
    """The last replies asked of this run, or ``replies: None`` when none were."""
    _, run_dir, _, _, _ = runs._open(index, run_id)
    got = runs._json(run_dir / "replies.json")
    running = [j["job_id"] for j in index.jobs(run_dir=str(run_dir), states=jobs.HOLDING) if j["kind"] == "replies"]
    return {"schema": "reel.replies/1", "run_id": run_id, "replies": got, "job_in_progress": running[0] if running else None}


def exports(index: Index, run_id: str) -> dict:
    """Every export asked of this run: where it was written, what kind, and whether it finished."""
    _, run_dir, _, _, _ = runs._open(index, run_id)
    out = []
    for j in index.jobs(run_dir=str(run_dir)):
        if j["kind"] != "export":
            continue
        j = jobs.resolve(index, j)
        a = j["args"]
        folder = Path(str(a.get("out_dir"))).expanduser()
        files = sorted(p.name for p in folder.glob("*.gguf")) if j["state"] == "done" and folder.is_dir() else []
        out.append({"job_id": j["job_id"], "state": j["state"], "out_dir": str(folder), "step": a.get("step"),
                    "what": "GGUF " + a["gguf"] if a.get("gguf") else ("merged model" if a.get("merge") else "adapter"),
                    "gguf_files": files, "ended_unix": j.get("ended_unix")})
    return {"schema": "reel.exports/1", "run_id": run_id, "exports": out[::-1]}


def start_export(index: Index, run_id: str, request_id: str, out_dir: str, step: Optional[int] = None, merge: bool = True,
                 device: Optional[str] = None, gguf: Optional[str] = None) -> S.Job:
    row, run_dir, spool, kind, manifest = runs._open(index, run_id)
    if kind == "checkpoint":
        raise ReelError("nothing to export: this run's weights are the Trainer's checkpoints, and each checkpoint-N folder "
                        f"under {manifest.get('checkpoint_dir')} is already an adapter any tool can load")
    steps = [r["step"] for r in runs._rows(spool / "index.jsonl")]
    if not steps:
        raise ReelError("this run has no snapshots yet")
    if step is not None and step not in steps:
        raise ReelError(f"step {step} was not recorded. Recorded steps: {steps}")
    if gguf is not None:
        if gguf not in GGUF_TYPES:
            raise ReelError(f"gguf is one of {', '.join(GGUF_TYPES)}; a 4-bit file is made from the f16 one with llama.cpp's llama-quantize")
        if not merge:
            raise ReelError("a GGUF file needs the adapter merged in: leave merge on")
        from circuitreel import gguf as converter              # only asked whether llama.cpp's converter is here
        if converter.converter() is None:
            raise ReelError(f"llama.cpp's {converter.SCRIPT} was not found on this machine: {converter.HOW}")
    dev = pick_device(device)
    cmd = [sys.executable, "-m", "circuitreel", "checkpoint", str(run_dir), "--out", str(Path(out_dir).expanduser()),
           "--device", dev] + (["--step", str(step)] if step is not None else []) + ([] if merge else ["--no-merge"]) \
        + (["--gguf", gguf] if gguf else [])
    args = {"run_id": run_id, "out_dir": out_dir, "step": step, "merge": merge, "device": dev}
    if gguf:
        args["gguf"] = gguf
    extra = caveats(spool, manifest, dev)
    quant = (((runs._json(spool / "recipe.json") or {}).get("base") or {}).get("quantization"))
    if merge and quant:
        extra.append("merged_into_quantised_base")
    return jobs.start(index, "export", str(run_dir), cmd, request_id, args, run_id=run_id, caveats=extra)


def verdicts(index: Index, run_id: str, step: Optional[int] = None, kind: str = "zero", metric: str = "logprob",
             min_effect: float = 0.1, limit: int = 50, offset: int = 0) -> S.Verdicts:
    """Per-target verdicts at one step of the last finished full probe, largest effects first."""
    if not 1 <= limit <= 200 or offset < 0:
        raise ReelError("limit must be between 1 and 200 and offset 0 or more")
    row, run_dir, spool, _, _ = runs._open(index, run_id)
    from circuitreel import stats
    path = run_dir / "run.json"
    if not path.exists():
        raise ReelError("this run has not been probed; start_probe with mode=\"full\" first")
    run = stats.load(str(path))
    measurement = (run.get("probe") or {}).get("measurement")
    if measurement == "answers_only" or (measurement is None and not (run.get("interventions") or {}).get("list")):
        raise ReelError('the last probe of this run recorded answers only, which has no interventions to judge; '
                        'start_probe with mode="full" first')
    steps = [int(s) for s in run["steps"]]
    step = steps[-1] if step is None else step
    if step not in steps:
        raise ReelError(f"step {step} was not probed. Probed steps: {steps}")
    kinds = sorted({d.get("kind") for d in (run.get("interventions") or {}).get("list", [])})
    if kind not in kinds:
        raise ReelError(f"this probe has no {kind!r} interventions. It has: {', '.join(kinds)}")
    try:
        out = stats.run_stats(run, kind, metric, min_effect, steps=[step], changes=False)
    except (KeyError, ValueError) as e:
        raise ReelError(f"could not compute verdicts with metric {metric!r}: {e}") from e
    cells = sorted(out["cells"], key=lambda c: -abs(c.get("mean") or 0.0))
    counts: dict[str, int] = {}
    for c in cells:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    page = [S.Verdict(**{k: c.get(k) for k in S.Verdict.model_fields}) for c in cells[offset:offset + limit]]
    return S.Verdicts(run_id=run_id, as_of=time.time(), step=step, kind=kind, metric=metric, min_effect=min_effect,
                      total=len(cells), counts=counts, verdicts=page, scope=out["scope"])
