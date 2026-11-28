"""Write a saved model folder as one GGUF file, for llama.cpp, Ollama and LM Studio.

The conversion is llama.cpp's own ``convert_hf_to_gguf.py``; circuitreel finds it and runs it, and does not
copy it. It is looked for in ``LLAMA_CPP_DIR`` and then on ``PATH``. The types it can write without llama.cpp's
compiled tools are the unquantised ones and 8-bit; a 4-bit file (Q4_K_M and the like) is made afterwards with
llama.cpp's ``llama-quantize`` from the f16 file written here, and the message on success says so.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .offline import SetupError

SCRIPT = "convert_hf_to_gguf.py"
TYPES = ("f16", "q8_0", "bf16", "f32")
HOW = ("get llama.cpp (git clone --depth 1 https://github.com/ggml-org/llama.cpp) and set LLAMA_CPP_DIR to its folder")


def converter(env=None) -> Optional[Path]:
    env = os.environ if env is None else env
    home = env.get("LLAMA_CPP_DIR")
    if home and (Path(home).expanduser() / SCRIPT).is_file():
        return Path(home).expanduser() / SCRIPT
    found = shutil.which(SCRIPT, path=env.get("PATH"))
    return Path(found) if found else None


def convert(model_dir, out_file=None, outtype: str = "f16", env=None, run=subprocess.run) -> dict:
    """Convert ``model_dir`` (a merged model, as ``circuitreel checkpoint`` writes) and return what was written."""
    env = dict(os.environ if env is None else env)
    if outtype not in TYPES:
        raise SetupError(f"GGUF type {outtype!r} is not one this can write ({', '.join(TYPES)}); for a 4-bit file write "
                         "f16 here and run llama.cpp's llama-quantize on it")
    model_dir = Path(model_dir)
    if (model_dir / "adapter_config.json").exists():
        raise SetupError(f"{model_dir} holds an adapter, not a whole model: GGUF needs the adapter merged in (leave out --no-merge)")
    script = converter(env)
    if script is None:
        raise SetupError(f"llama.cpp's {SCRIPT} was not found: {HOW}")
    out_file = Path(out_file) if out_file else model_dir / f"model-{outtype}.gguf"
    gguf_py = script.parent / "gguf-py"                          # llama.cpp carries the gguf package beside the script
    if gguf_py.is_dir():
        env["PYTHONPATH"] = str(gguf_py) + os.pathsep + env.get("PYTHONPATH", "")
    done = run([sys.executable, str(script), str(model_dir), "--outfile", str(out_file), "--outtype", outtype],
               capture_output=True, text=True, env=env)
    if done.returncode != 0 or not out_file.exists():
        tail = (done.stderr or done.stdout or "").strip()[-400:]
        missing = re.search(r"No module named '([\w.]+)'", tail)
        if missing:                                              # the converter's own needs, not circuitreel's
            raise SetupError(f"llama.cpp's converter needs the Python package {missing.group(1)!r}, which is not in this "
                             f"environment: pip install {missing.group(1).split('.')[0]} (its full list is in "
                             f"{script.parent / 'requirements'})")
        raise SetupError(f"{SCRIPT} failed (exit {done.returncode}): {tail}")
    return {"file": str(out_file), "type": outtype, "bytes": out_file.stat().st_size, "converter": str(script)}
