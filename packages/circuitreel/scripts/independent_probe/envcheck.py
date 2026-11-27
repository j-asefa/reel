"""One GPU type, one NVIDIA driver and one torch build for every run.

`environment.lock.json` (frozen in the manifest) names them. `check()` runs on each rental BEFORE
any training and exits with code 42 when the machine does not match, so the orchestrator releases
that machine and tries another. Records store the same three fields (`run.gpu_model`,
`run.nvidia_driver`, `run.torch_version`), so a mismatch that slipped through would also be visible
in `circuitreel changes`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LOCK = Path(__file__).with_name("environment.lock.json")
EXIT_MISMATCH = 42


def observed() -> dict:
    import torch

    from circuitreel import environment
    info = environment.capture(torch.device("cuda", 0))
    info["cuda_runtime"] = torch.version.cuda
    return info


def check(lock_path: Path = LOCK, obs: dict | None = None) -> list:
    lock = json.loads(lock_path.read_text())["expected"]
    obs = obs or observed()
    bad = [f"{k}: expected {lock[k]!r}, machine has {obs.get(k)!r}" for k in ("gpu_model", "nvidia_driver", "torch_version")
           if obs.get(k) != lock[k]]
    return bad


if __name__ == "__main__":
    mismatches = check()
    print(json.dumps({"observed": observed(), "mismatches": mismatches}))
    sys.exit(EXIT_MISMATCH if mismatches else 0)
