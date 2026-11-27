"""The one Python environment every rented run trains in, with every package pinned.

``environment.lock`` beside this file names each package and its exact version, torch included (a CUDA 12.6 build,
which carries its own CUDA libraries and needs only an NVIDIA driver of the 525 series or later on the machine).
It was resolved once, for Python 3.12 on Linux x86-64, from ``environment.in``:

    uv pip compile environment.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 \\
        --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu126 \\
        --index-strategy unsafe-best-match --emit-index-url --no-header -o environment.lock

On Modal the lock is installed into the container image. On a rented virtual machine, which is not a container, the
same lock is installed into a virtual environment that uv builds with a Python 3.12 of its own, so nothing depends on
the Python, the pip or the packages the provider's disk image happens to have. The Python must be uv's and not
the machine's: torch 2.14 compiles a small C helper for some GPU kernels the first time they run, which needs
Python's headers and a C compiler. The first real run of this setup, on a Hyperbolic H100 whose own Python 3.12
had no headers, aborted at its first training step for that reason. So the setup requires uv's Python, which
ships its headers, and installs gcc when the machine has no C compiler.

The lock has no hashes: a package republished under the same version would not be noticed.
"""
from __future__ import annotations

import re
from pathlib import Path

LOCK = Path(__file__).parent / "environment.lock"
PYTHON = "3.12"
UV = "0.13.7"
INSTALL = "uv pip install --index-strategy unsafe-best-match"
NAMED = ("torch", "transformers", "peft", "accelerate", "safetensors", "numpy")


def lock_text() -> str:
    return LOCK.read_text()


def pins() -> dict:
    """``{package: version}`` for every line of the lock."""
    return dict(m.groups() for m in re.finditer(r"^([A-Za-z0-9_.-]+)==(\S+)$", lock_text(), re.M))


def summary() -> dict:
    """What a plan says about the environment: enough to see at a glance what the run will train with."""
    all_pins = pins()
    return {"python": PYTHON, "uv": UV, "packages": len(all_pins), **{name: all_pins[name] for name in NAMED}}


def setup_script() -> str:
    """Shell for a rented machine: uv at a fixed version, its Python 3.12, and the lock, in ``~/reel_venv``.
    It stops at the first failure and says which driver the machine has, since that is the one thing it does not
    control."""
    return "\n".join([
        "set -e",
        'export PATH="$HOME/.local/bin:$PATH"',
        f'if [ "$(uv --version 2>/dev/null | cut -d" " -f2)" != "{UV}" ]; then',
        f"  (curl -LsSf https://astral.sh/uv/{UV}/install.sh || wget -qO- https://astral.sh/uv/{UV}/install.sh) | sh",
        "fi",
        "cat > ~/reel_environment.lock <<'REEL_LOCK'",
        lock_text().rstrip("\n"),
        "REEL_LOCK",
        "rm -rf ~/reel_venv",
        f"uv venv --quiet --managed-python --python {PYTHON} ~/reel_venv",
        "command -v cc >/dev/null 2>&1 || { SUDO=$(command -v sudo || true); $SUDO apt-get update -qq; "
        "$SUDO apt-get install -y -qq gcc libc6-dev; }",
        f"{INSTALL} --quiet --python ~/reel_venv/bin/python -r ~/reel_environment.lock",
        'echo "reel: driver $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>/dev/null | head -1)"',
        "~/reel_venv/bin/python -c 'import os, sys, sysconfig, torch, transformers, peft; "
        'print("reel: python", sys.version.split()[0], sys.base_prefix, "headers:", '
        'os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h"))); '
        'print("reel: torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)\'',
    ])
