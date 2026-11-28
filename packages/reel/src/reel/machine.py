"""The machine half of a run: what rentguard saw of a rented machine, or what reel's own launch job recorded."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import runs

GPU_LINE = re.compile(r"^(\S+) gpu (\d+), *([\d.]+|\[N/A\]), *([\d.]+|\[N/A\]), *([\d.]+|\[N/A\]), *([\d.]+|\[N/A\])"
                      r"(?:, *[^,]*, *[^,]*, *([\d.]+|\[N/A\]))?")
GPU_NAMES = ("utilization", "memory_used_mb", "temperature_c", "power_w")


def view(run_dir: Path, rental: Optional[dict], launch_job: Optional[dict] = None) -> Optional[dict]:
    """rentguard's status for a linked rental, else reel's launch record, else None. ``launch_job`` is the job
    row of the launch that wrote the record, when there is one: a record that still says "training" after its job
    has gone is reported as lost, not as training."""
    watch = Path(rental["watch_dir"]) if rental and rental.get("watch_dir") else None
    status = runs._json(watch / "status.json") if watch else None
    if status and status.get("schema") == "rentguard.status/v1":
        keep = ("provider", "rental_id", "name", "provider_state", "phase", "outcome", "estimated_usd", "rate_usd_per_hour",
                "gpu_count", "updated_at", "last_job_output_at", "provider_error", "note")
        out = {"source": "rentguard", **{k: status.get(k) for k in keep}}
        out["gpus"] = [{k: g.get(k) for k in ("index", "utilization", "state", "idle_seconds")} for g in status.get("gpus", [])]
        launch = _launch(run_dir, launch_job)
        if launch:
            out["launch"] = launch                              # reel's own record of the same rental, beside rentguard's
        return out
    launch = _launch(run_dir, launch_job)
    return {"source": "reel.launch", **launch} if launch else None


def _launch(run_dir: Path, launch_job: Optional[dict] = None) -> Optional[dict]:
    launched = runs._json(run_dir / "launch.json")
    if not launched:
        return None
    keep = ("cluster", "cloud", "gpu", "state", "usd_per_hour", "estimated_usd", "budget_usd", "max_hours", "started_unix",
            "ended_unix", "ending", "teardown", "rentguard", "probed", "snapshots_here", "follow")
    out = {k: launched.get(k) for k in keep}
    gone = launch_job is not None and launch_job["state"] not in ("queued", "running", "unknown")
    if gone and out["state"] in ("launching", "training") and out["ended_unix"] is None:
        # The launch job was killed before it could write an ending (found by killing one for real). Its record is
        # the last thing it wrote, not what is true now, and it did not tear anything down.
        out.update(state="lost", estimated_usd=None,
                   ending=f"the launch job is gone ({launch_job.get('note') or launch_job['state']}) and recorded no ending",
                   teardown="not done by the launch job: the provider's own limit or rentguard ends the run; "
                            "call terminate to end it now and to be sure")
    from . import advice
    out["advice"] = advice.for_run(run_dir, out)                # what to do next, when it did not end well
    return out


def gpu_series(rental: Optional[dict]) -> dict[str, list[tuple[float, float]]]:
    """``{"gpu0.utilization": [(unix, value), ...], ...}`` from rentguard's GPU log, read off the rented machine."""
    if not (rental and rental.get("watch_dir")):
        return {}
    out: dict[str, list] = {}
    try:
        text = (Path(rental["watch_dir"]) / "gpu.log").read_text(errors="replace")
    except OSError:
        return {}
    for line in text.splitlines():
        m = GPU_LINE.match(line)
        if not m:
            continue
        try:
            at = datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
        for name, raw in zip(GPU_NAMES, m.groups()[2:6]):
            if raw != "[N/A]":
                out.setdefault(f"gpu{m.group(2)}.{name}", []).append((at, float(raw)))
    return out
