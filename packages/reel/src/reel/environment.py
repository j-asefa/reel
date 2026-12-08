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
import shlex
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


def lock_id() -> str:
    """A short name for this exact lock, so an environment built from it can be kept and found again."""
    import hashlib
    return hashlib.sha256((lock_text() + PYTHON + UV).encode()).hexdigest()[:12]


def _build(venv: str) -> list:
    return [
        f"rm -rf {venv}",
        f"uv venv --quiet --managed-python --python {PYTHON} {venv}",
        "command -v cc >/dev/null 2>&1 || { SUDO=$(command -v sudo || true); "
        "for _ in $(seq 30); do $SUDO DEBIAN_FRONTEND=noninteractive apt-get update -qq -o DPkg::Lock::Timeout=600 && break; sleep 10; done; "
        "$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev -o DPkg::Lock::Timeout=600; }",
        f"{INSTALL} --quiet --python {venv}/bin/python -r ~/reel_environment.lock",
    ]


CHECK = [
    'echo "reel: driver $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>/dev/null | head -1)"',
    "~/reel_venv/bin/python -c 'import os, sys, sysconfig, torch, transformers, peft; "
    'print("reel: python", sys.version.split()[0], sys.base_prefix, "headers:", '
    'os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h"))); '
    'print("reel: torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)\'',
]


def setup_script(shared: bool = False) -> str:
    """Shell for a rented machine: uv at a fixed version, its Python 3.12, and the lock, in ``~/reel_venv``.
    It stops at the first failure and says which driver the machine has, since that is the one thing it does not
    control.

    ``shared``: for a Slurm cluster, where the home directory outlives the job and SkyPilot gives each launch a
    home of its own that it removes afterwards. The environment is then built once per lock in the account's real
    home (``~/.reel/venv-LOCKID``, with uv and its Python beside it) and each launch links to it, so only the first
    launch pays for the install. Two launches at once wait for one build."""
    head = ["set -e"]
    if shared:
        head += [
            # SkyPilot points HOME at a folder of this launch; the account's own home is what lasts
            'REEL_HOME="$(getent passwd "$(id -un)" | cut -d: -f6)/.reel"',
            'mkdir -p "$REEL_HOME"',
            'export UV_PYTHON_INSTALL_DIR="$REEL_HOME/python" UV_UNMANAGED_INSTALL="$REEL_HOME/bin"',
            'export UV_CACHE_DIR="${UV_CACHE_DIR:-$REEL_HOME/uv-cache}"',
            'export PATH="$REEL_HOME/bin:$PATH"',
        ]
    else:
        head += ['export PATH="$HOME/.local/bin:$PATH"']
    head += [
        f'if [ "$(uv --version 2>/dev/null | cut -d" " -f2)" != "{UV}" ]; then',
        f"  (curl -LsSf https://astral.sh/uv/{UV}/install.sh || wget -qO- https://astral.sh/uv/{UV}/install.sh) | sh",
        "fi",
        "cat > ~/reel_environment.lock <<'REEL_LOCK'",
        lock_text().rstrip("\n"),
        "REEL_LOCK",
    ]
    if not shared:
        return "\n".join(head + _build("~/reel_venv") + CHECK)
    venv = f'"$REEL_HOME/venv-{lock_id()}"'
    return "\n".join(head + [
        "(",
        "  flock 9",
        f"  if [ ! -f {venv}/.reel-ready ]; then",
        '    echo "reel: building the environment once for this cluster account; later launches reuse it"',
        *["    " + line for line in _build(venv)],
        f"    touch {venv}/.reel-ready",
        "  else",
        f'    echo "reel: reusing the environment in" {venv}',
        "  fi",
        ') 9>"$REEL_HOME/venv.lock"',
        f"ln -sfn {venv} ~/reel_venv",
    ] + CHECK)


def pins_setup_script(specs: list[str], gpu_count: int | None = None) -> str:
    """Clean study-pins node bootstrap (replaces environment.lock when --requirements/--pin is given).

    Waits on apt locks (DPkg::Lock::Timeout=600 + update retry loop), checks ensurepip/venv before
    touching apt, builds ~/reel_venv, installs exact study pins fail-fast, records
    ~/reel_run/pip-freeze.txt, and verifies GPU count/homogeneity when gpu_count is given.
    """
    lines = [
        "set -eo pipefail",
        "mkdir -p ~/reel_run ~/reel_hf",
        'echo "reel: driver $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>/dev/null | head -1)"',
        'echo "reel: host $(hostname); $(free -g 2>/dev/null | sed -n 2p); disk $(df -h . 2>/dev/null | tail -1)"',
    ]
    if gpu_count is not None and gpu_count > 0:
        lines += [
            '__ngpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)"',
            '__nmodels="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort -u | wc -l)"',
            f'[ "$__ngpu" -ge {int(gpu_count)} ] || {{ echo "reel: expected {int(gpu_count)} GPUs, got $__ngpu"; exit 9; }}',
            '[ "$__nmodels" -eq 1 ] || { echo "reel: GPUs are not of one model"; exit 9; }',
        ]
    lines += [
        'if ! python3 -c "import venv, ensurepip" 2>/dev/null; then',
        '  SUDO=$(command -v sudo || true)',
        '  for _ in $(seq 30); do $SUDO DEBIAN_FRONTEND=noninteractive apt-get update -qq -o DPkg::Lock::Timeout=600 && break; sleep 10; done',
        '  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git curl -o DPkg::Lock::Timeout=600',
        "fi",
        "[ -x ~/reel_venv/bin/pip ] || { rm -rf ~/reel_venv; python3 -m venv ~/reel_venv; }",
        "~/reel_venv/bin/pip install -q --upgrade pip",
    ]
    if specs:
        quoted = " ".join(shlex.quote(s) for s in specs)
        lines.append(f"~/reel_venv/bin/pip install -q {quoted}")
    lines += [
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=~/reel_hf "
        "TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1",
        "~/reel_venv/bin/pip freeze > ~/reel_run/pip-freeze.txt",
        "~/reel_venv/bin/python -c 'import sys; print(\"reel: python\", sys.version.split()[0], sys.base_prefix)'",
    ]
    return "\n".join(lines)
