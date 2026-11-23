"""Where a record was measured: GPU model, NVIDIA driver, torch build and cuDNN version.

Verdicts change with the hardware (about 10% of verdicts moved between GPU models in one
run), so records from different environments must not be pooled silently. Every record stores
the fields under ``run``; a record that predates them has none, and a missing field is
*unknown*, which is reported, not assumed equal. ``cudnn_version`` was added later (2026-11-23,
after cuDNN 9.24's attention kernel made two processes on an H200 disagree and 9.28.1.4 did not;
docs/cross-process-repro.md): when no pooled record has it, that is not reported, since every
older record lacks it; when some do and some do not, it is.
"""
from __future__ import annotations

import subprocess
import warnings
from typing import Optional, Sequence

import torch

FIELDS = ("gpu_model", "nvidia_driver", "torch_version", "cudnn_version")
LATER_FIELDS = ("cudnn_version",)        # silent when unknown in every record (older records never had it)
# Measured in docs/cross-process-repro.md (2026-11-23, second run): moving between GPU models changed
# about 10% of prompt-averaged verdicts; moving between torch builds on one GPU changed about 2%.
NOTE = ("A different GPU model changes about 10% of verdicts and a different torch build about 2% "
        "(docs/cross-process-repro.md); the GPU model matters about five times more. Do not read "
        "pooled results as one environment, and do not compare per-prompt numbers across GPU models.")
LABELS = {"gpu_model": "GPU model", "nvidia_driver": "NVIDIA driver", "torch_version": "torch build",
          "cudnn_version": "cuDNN version"}


def _driver() -> Optional[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    versions = sorted({line.strip() for line in out.stdout.splitlines() if line.strip()})
    return ", ".join(versions) if out.returncode == 0 and versions else None


def _cudnn() -> str:
    """torch.backends.cudnn.version() as "9.24.0" (major, minor, patch), or "none" without cuDNN."""
    try:
        v = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except Exception:                                       # noqa: BLE001  (a broken install is recorded as none)
        v = None
    return f"{v // 10000}.{v // 100 % 100}.{v % 100}" if v else "none"


def capture(device: Optional[torch.device] = None) -> dict:
    """The fields for the device the model runs on. On CPU: gpu_model "cpu", driver and cuDNN
    "none". On CUDA when the driver cannot be read, the driver is left out (unknown)."""
    info = {"torch_version": torch.__version__}
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        info["gpu_model"] = torch.cuda.get_device_name(idx)
        info["cudnn_version"] = _cudnn()
        driver = _driver()
        if driver is not None:
            info["nvidia_driver"] = driver
    else:
        info.update(gpu_model="cpu", nvidia_driver="none", cudnn_version="none")
    return info


def of(record: dict) -> dict:
    """The environment fields of a record; absent or empty ones are None (unknown)."""
    run = record.get("run") if isinstance(record, dict) else None
    run = run if isinstance(run, dict) else {}
    return {k: (run.get(k) if isinstance(run.get(k), str) and run.get(k) else None) for k in FIELDS}


def differences(envs: Sequence[dict], names: Optional[Sequence[str]] = None) -> list:
    """Warnings (strings) for fields that differ across ``envs`` or that some record lacks.
    ``envs`` are dicts from :func:`of`."""
    names = list(names) if names is not None else [f"record {i + 1}" for i in range(len(envs))]
    out = []
    for f in FIELDS:
        values = [e.get(f) for e in envs]
        known = sorted({v for v in values if v is not None})
        unknown = [n for n, v in zip(names, values) if v is None]
        if len(known) > 1:
            by = "; ".join(f"{v} ({sum(x == v for x in values)} of {len(values)})" for v in known)
            out.append(f"{LABELS[f]} differs between records: {by}"
                       + (f"; unknown in {len(unknown)}" if unknown else ""))
        elif unknown and known:
            out.append(f"{LABELS[f]} is unknown for {len(unknown)} of {len(values)} records (recorded before "
                       f"this field existed or without a driver reading); the rest are {known[0]}")
        elif unknown and f not in LATER_FIELDS:
            out.append(f"{LABELS[f]} is unknown for all {len(values)} records")
    if out:
        out.append(NOTE)
    return out


def warn(envs: Sequence[dict], names: Optional[Sequence[str]] = None) -> list:
    msgs = differences(envs, names)
    for m in msgs:
        warnings.warn("circuitreel: " + m, stacklevel=3)
    return msgs


def format_warnings(msgs: Sequence[str]) -> str:
    return "\n".join("WARNING: " + m for m in msgs)
