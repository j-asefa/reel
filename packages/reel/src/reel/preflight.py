"""Check a fine-tune before anything is rented or started: the ``preflight`` tool and the app's New run check.

The look at the data is circuitreel's (``circuitreel dry-run``): rows as the model will see them, the input checks
a run would only report from its first batch, lengths, and the schedule. This adds what only the launcher knows:
whether the model fits the GPU that was chosen, and how long and how much the run is likely to take, read from
earlier runs of the same model recorded here. Where there is no earlier run it says so and estimates nothing.
"""
from __future__ import annotations

import ast
import atexit
import fnmatch
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from . import mirror, orchestrate, runs
from .index import Index, state_dir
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
              "skimage": "scikit-image", "Levenshtein": "levenshtein", "faiss": "faiss-cpu", "OpenSSL": "pyopenssl",
              "easy_dataset_share": "easy-dataset-share", "huggingface_hub": "huggingface-hub",
              "pkg_resources": "setuptools"}
HERE = {"circuitreel"}                                           # uploaded with every launch
_CHECKED: dict = {}                                              # for_launch results, by what was asked and the files' times

SMOKE_LINK_ABOVE = 1024 * 1024                                   # 1 MiB: non-code files at/above this are zero-copy linked in smoke stage
SMOKE_CODE_SUFFIXES = frozenset({".py", ".sh", ".pth"})
SMOKE_DEFAULT_TIMEOUT_S = 30.0
SMOKE_MAX_TIMEOUT_S = 120.0
SMOKE_SLOW_WARN_S = 15.0
BUNDLE_EXCLUDE_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules", "trainer"})
BUNDLE_EXCLUDE_GLOBS = ("job-*", "*.pyc", "*.lock")

_SECRET_EXACT = frozenset({
    "HYPERBOLIC_API_TOKEN", "HYPERBOLIC_API_KEY", "HYPERBOLIC_ENV",
    "LAMBDA_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "DEEPSEEK_API_KEY", "XAI_API_KEY",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
})
_SECRET_SUFFIXES = ("_API_KEY", "_API_TOKEN", "_SECRET", "_PASSWORD", "_TOKEN")
_SECRET_SAFE = frozenset({"TOKENIZERS_PARALLELISM"})

_SITECUSTOMIZE_SRC = """
import atexit, json, os, sys, sysconfig

_STAGE = os.environ.get("_REEL_SMOKE_STAGE_ROOT")
_AUDIT = os.environ.get("_REEL_SMOKE_AUDIT_FILE")
_ACTIVE = os.environ.get("_REEL_SMOKE_ACTIVE_FILE")
_ESCAPES = {}


def _allowed_roots():
    roots = []
    for p in (
        _STAGE,
        sysconfig.get_paths().get("stdlib"),
        sysconfig.get_paths().get("platstdlib"),
        sys.prefix,
        sys.base_prefix,
    ):
        if p:
            rp = os.path.realpath(p)
            if rp not in roots:
                roots.append(rp)
    if os.path.realpath(sys.prefix) == os.path.realpath(sys.base_prefix):
        for p in ("/usr/lib", "/usr/share", "/lib"):
            if os.path.isdir(p):
                rp = os.path.realpath(p)
                if rp not in roots:
                    roots.append(rp)
    return roots


_ALLOWED = _allowed_roots()


def _is_allowed(path):
    rp = os.path.realpath(path)
    for root in _ALLOWED:
        if rp == root or rp.startswith(root + os.sep):
            return True
    return False


def _record(mod_name, path):
    if not path or not isinstance(path, str):
        return
    if not os.path.exists(path):
        return
    if not _is_allowed(path):
        _ESCAPES[str(mod_name)] = os.path.realpath(path)


def _sweep():
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        f = getattr(mod, "__file__", None)
        if f:
            _record(name, f)
        else:
            p = getattr(mod, "__path__", None)
            if p:
                try:
                    for entry in list(p):
                        _record(name, entry)
                except Exception:
                    pass
    if _AUDIT and _ESCAPES:
        try:
            with open(_AUDIT, "w", encoding="utf-8") as fh:
                for name, rp in sorted(_ESCAPES.items()):
                    fh.write(json.dumps({"module": name, "path": rp}) + "\\n")
        except OSError:
            pass


def _audit_hook(event, args):
    if event == "import" and args:
        name = args[0]
        filename = args[1] if len(args) > 1 else None
        if isinstance(filename, str) and filename:
            _record(name, filename)


if _ACTIVE:
    try:
        with open(_ACTIVE, "w", encoding="utf-8") as fh:
            fh.write("1\\n")
    except OSError:
        pass

if _STAGE and _AUDIT:
    try:
        sys.addaudithook(_audit_hook)
    except Exception:
        pass
    atexit.register(_sweep)
""".lstrip()


def _is_bundle_excluded(name: str, is_dir: bool) -> bool:
    if is_dir and name in BUNDLE_EXCLUDE_DIRS:
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in BUNDLE_EXCLUDE_GLOBS)


def bundle_digest(work_dir: Path) -> dict:
    """Hybrid deterministic SHA-256 over a staged upload directory.

    Code files (.py, .sh, .pth) and all files < 1 MiB are content-hashed with SHA-256;
    non-code files >= 1 MiB are fingerprinted by (relpath, 'stat', size, mtime_ns) so
    multi-GB checkpoint bundles hash in milliseconds without reading gigabytes.
    """
    entries: list[tuple[str, Path]] = []
    root = Path(work_dir)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not _is_bundle_excluded(d, True))
        for fn in sorted(filenames):
            if _is_bundle_excluded(fn, False):
                continue
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            entries.append((rel, full))
    entries.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    total_bytes = 0
    content_count = 0
    stat_count = 0
    for rel, full in entries:
        try:
            st = full.stat()
        except OSError:
            continue
        total_bytes += st.st_size
        is_code = full.suffix.lower() in SMOKE_CODE_SUFFIXES
        if is_code or st.st_size < SMOKE_LINK_ABOVE:
            with full.open("rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
            row = [rel, "content", st.st_size, digest]
            content_count += 1
        else:
            row = [rel, "stat", st.st_size, st.st_mtime_ns]
            stat_count += 1
        h.update(json.dumps(row, separators=(",", ":")).encode("utf-8") + b"\n")
    return {
        "bundle_sha256": h.hexdigest(),
        "bundle_hash_mode": "hybrid_1mib",
        "bundle_total_bytes": total_bytes,
        "content_hashed_files": content_count,
        "stat_fingerprinted_files": stat_count,
    }


def smoke_summary(smoke: Optional[dict], *, preflight_skipped: bool = False) -> Optional[dict]:
    """Compact smoke summary written into launch.json."""
    if not isinstance(smoke, dict):
        return None
    return {
        "mode": smoke.get("mode"),
        "ok": smoke.get("ok"),
        "command": smoke.get("command"),
        "exit_code": smoke.get("exit_code"),
        "status": smoke.get("status"),
        "duration_s": smoke.get("duration_s"),
        "bundle_sha256": smoke.get("bundle_sha256"),
        "bundle_hash_mode": smoke.get("bundle_hash_mode"),
        "interpreter": smoke.get("interpreter"),
        "import_audit": smoke.get("import_audit"),
        "opt_out_reason": smoke.get("opt_out_reason"),
        "preflight_skipped": bool(preflight_skipped),
    }


def _smoke_stage_root() -> Path:
    preferred = state_dir() / "smoke-tmp"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "reel-smoke-tmp"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _sweep_dead_smoke_dirs(root: Path) -> None:
    try:
        items = list(root.iterdir())
    except OSError:
        return
    me = os.getpid()
    for d in items:
        if not d.is_dir() or not d.name.startswith("smoke-"):
            continue
        pid_file = d / ".pid"
        try:
            pid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            continue
        if pid <= 0 or pid == me:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _kill_proc_group(proc: subprocess.Popen, grace_s: float = 2.0) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


class _SmokeStage:
    """Ephemeral smoke directory with guaranteed cleanup on normal exit, timeout, and signals."""

    def __init__(self) -> None:
        self.root = _smoke_stage_root()
        self.stage_dir: Optional[Path] = None
        self.active_proc: Optional[subprocess.Popen] = None
        self._old_handlers: dict = {}
        self._atexit_fn = None

    def cleanup(self) -> None:
        if self.active_proc is not None and self.active_proc.poll() is None:
            _kill_proc_group(self.active_proc, grace_s=0.5)
        if self.stage_dir is not None and self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)

    def __enter__(self) -> Path:
        _sweep_dead_smoke_dirs(self.root)
        self.stage_dir = Path(tempfile.mkdtemp(prefix=f"smoke-{os.getpid()}-", dir=str(self.root)))
        (self.stage_dir / ".pid").write_text(f"{os.getpid()}\n")
        self._atexit_fn = self.cleanup
        atexit.register(self._atexit_fn)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev = signal.getsignal(sig)
                    self._old_handlers[sig] = prev

                    def _handler(signum, frame, _prev=prev):
                        self.cleanup()
                        if callable(_prev):
                            _prev(signum, frame)
                        elif signum == signal.SIGINT:
                            raise KeyboardInterrupt
                        else:
                            raise SystemExit(128 + signum)

                    signal.signal(sig, _handler)
                except (ValueError, OSError):
                    pass
        return self.stage_dir

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()
        if self._atexit_fn is not None:
            try:
                atexit.unregister(self._atexit_fn)
            except Exception:
                pass
        if threading.current_thread() is threading.main_thread():
            for sig, prev in self._old_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass


def _dist_map() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for mod, pkg in PACKAGE_OF.items():
        out.setdefault(mod, []).append(pkg)
    try:
        for mod, dists in importlib.metadata.packages_distributions().items():
            for d in dists:
                out.setdefault(mod, []).append(d)
    except Exception:
        pass
    return out


def _is_inside(path: Path, root: Path) -> bool:
    try:
        rp = path.resolve()
        rr = root.resolve()
        return rp == rr or rr in rp.parents
    except OSError:
        return False


def _resolve_in_bundle(mod_name: str, search_roots: list[Path], work_dir: Path, pkgs_dir: Path,
                       current_file: Optional[Path] = None, level: int = 0) -> tuple[Optional[Path], Optional[str]]:
    """Resolve an import strictly within staged bundle roots. Returns (py_path, 'work'|'pkgs'|None)."""
    if level > 0:
        if current_file is None:
            return None, None
        base = current_file.parent
        for _ in range(level - 1):
            base = base.parent
        if not _is_inside(base, work_dir):
            return None, None
        parts = [p for p in (mod_name or "").split(".") if p]
        target = base.joinpath(*parts) if parts else base
        for cand in (target.with_suffix(".py") if parts else None, target / "__init__.py"):
            if cand is not None and cand.is_file() and _is_inside(cand, work_dir):
                return cand, "work"
        return None, None

    parts = [p for p in mod_name.split(".") if p]
    if not parts:
        return None, None
    for root in search_roots:
        kind = "pkgs" if _is_inside(root, pkgs_dir) else "work"
        # Try full dotted path down to top-level package
        for end in range(len(parts), 0, -1):
            sub = root.joinpath(*parts[:end])
            for cand in (sub.with_suffix(".py"), sub / "__init__.py"):
                if cand.is_file() and _is_inside(cand, root):
                    return cand, kind
    return None, None


def _exists_in_repo_outside_bundle(top_mod: str, source_parent: Optional[Path]) -> bool:
    if source_parent is None or not source_parent.is_dir():
        return False
    dirs = [source_parent]
    if source_parent.parent.is_dir():
        dirs.append(source_parent.parent)
        try:
            for child in source_parent.parent.iterdir():
                if child.is_dir() and child.name not in BUNDLE_EXCLUDE_DIRS:
                    dirs.append(child)
        except OSError:
            pass
    for d in dirs:
        if (d / f"{top_mod}.py").is_file() or (d / top_mod / "__init__.py").is_file():
            return True
    return False


def _eval_path_expr(node: ast.AST, env: dict[str, Path], file_path: Path) -> Optional[Path]:
    """Conservatively resolve simple Path(__file__) expressions used in sys.path edits."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return Path(node.value)
    if isinstance(node, ast.Name):
        if node.id == "__file__":
            return file_path
        return env.get(node.id)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _eval_path_expr(node.value, env, file_path)
        return base.parent if base is not None else None
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("str", "Path") and len(node.args) == 1:
            return _eval_path_expr(node.args[0], env, file_path)
        if isinstance(fn, ast.Attribute) and fn.attr == "resolve" and not node.args:
            return _eval_path_expr(fn.value, env, file_path)
        if isinstance(fn, ast.Attribute) and fn.attr == "dirname" and len(node.args) == 1:
            base = _eval_path_expr(node.args[0], env, file_path)
            return base.parent if base is not None else None
        if isinstance(fn, ast.Attribute) and fn.attr == "abspath" and len(node.args) == 1:
            return _eval_path_expr(node.args[0], env, file_path)
        if isinstance(fn, ast.Attribute) and fn.attr == "join" and node.args:
            base = _eval_path_expr(node.args[0], env, file_path)
            if base is None:
                return None
            cur = base
            for arg in node.args[1:]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    cur = cur / arg.value
                else:
                    return None
            return cur
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _eval_path_expr(node.left, env, file_path)
        if left is not None and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
            return left / node.right.value
    return None


def _is_sys_path(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys"


def _inspect_sys_path_edits(tree: ast.Module, py_path: Path, work_dir: Path) -> tuple[list[Path], list[dict], list[str]]:
    """Inspect module-level sys.path mutations; follow in-bundle subdirs and flag escapes."""
    env: dict[str, Path] = {}
    in_bundle_dirs: list[Path] = []
    escapes: list[dict] = []
    warnings: list[str] = []
    rel = py_path.relative_to(work_dir).as_posix()

    def _record_target(target_node: ast.AST, lineno: int) -> None:
        resolved = _eval_path_expr(target_node, env, py_path)
        expr_txt = ast.unparse(target_node) if hasattr(ast, "unparse") else "<expr>"
        if resolved is None:
            escapes.append({"file": rel, "line": lineno, "expr": expr_txt})
            warnings.append(f"{rel}:{lineno} mutates sys.path dynamically ({expr_txt}); only uploaded paths exist on the rented node")
            return
        cand = resolved if resolved.is_absolute() else (py_path.parent / resolved)
        if _is_inside(cand, work_dir):
            rp = cand.resolve()
            if rp.is_dir():
                if rp not in in_bundle_dirs:
                    in_bundle_dirs.append(rp)
            else:
                escapes.append({"file": rel, "line": lineno, "expr": expr_txt, "reason": "missing_in_bundle"})
                warnings.append(f"{rel}:{lineno} adds {cand.relative_to(work_dir).as_posix() if _is_inside(cand, work_dir) else expr_txt} "
                                "to sys.path, which does not exist in the staged bundle")
        else:
            escapes.append({"file": rel, "line": lineno, "expr": expr_txt, "reason": "outside_bundle"})
            warnings.append(f"{rel}:{lineno} adds path outside the staged bundle to sys.path ({expr_txt}); "
                            "on the rented node only uploaded files exist")

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = _eval_path_expr(stmt.value, env, py_path)
            if val is not None:
                env[stmt.targets[0].id] = val
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute) and _is_sys_path(call.func.value):
                if call.func.attr == "insert" and len(call.args) >= 2:
                    _record_target(call.args[1], stmt.lineno)
                elif call.func.attr == "append" and len(call.args) >= 1:
                    _record_target(call.args[0], stmt.lineno)
        elif isinstance(stmt, ast.AugAssign) and _is_sys_path(stmt.target):
            if isinstance(stmt.value, (ast.List, ast.Tuple)):
                for elt in stmt.value.elts:
                    _record_target(elt, stmt.lineno)
        elif isinstance(stmt, ast.For) and isinstance(stmt.iter, (ast.Tuple, ast.List)):
            # Common pattern: for _p in (str(HERE), str(RC_DIR), ...): if _p not in sys.path: sys.path.insert(0, _p)
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and _is_sys_path(sub.func.value):
                    if sub.func.attr in ("insert", "append"):
                        for elt in stmt.iter.elts:
                            _record_target(elt, stmt.lineno)
                        break
    return in_bundle_dirs, escapes, warnings


def _extract_imports_from_ast(tree: ast.Module) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]], list[dict]]:
    """Return (top_level, non_top_level, dynamic_non_literal).

    Each import tuple is (module_name, level, lineno). Skips `if TYPE_CHECKING:` and `try/except ImportError`.
    """
    top: list[tuple[str, int, int]] = []
    nested: list[tuple[str, int, int]] = []
    dynamic: list[dict] = []

    def _is_type_checking(test: ast.AST) -> bool:
        return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )

    def _handles_import_error(node: ast.Try) -> bool:
        for h in node.handlers:
            if h.type is None:
                return True
            names = [h.type] if not isinstance(h.type, ast.Tuple) else list(h.type.elts)
            for t in names:
                if isinstance(t, ast.Name) and t.id in ("ImportError", "ModuleNotFoundError", "Exception"):
                    return True
        return False

    def _record_call(call: ast.Call, is_top: bool) -> None:
        fn = call.func
        is_dyn = (isinstance(fn, ast.Name) and fn.id == "__import__") or (
            isinstance(fn, ast.Attribute) and fn.attr == "import_module"
            and isinstance(fn.value, ast.Name) and fn.value.id == "importlib"
        )
        if not is_dyn or not call.args:
            return
        arg0 = call.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            (top if is_top else nested).append((arg0.value, 0, call.lineno))
        else:
            expr = ast.unparse(call) if hasattr(ast, "unparse") else "import_module(...)"
            dynamic.append({"line": call.lineno, "expr": expr})

    def _walk_block(stmts: list[ast.stmt], is_top: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    (top if is_top else nested).append((alias.name, 0, stmt.lineno))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.module:
                    (top if is_top else nested).append((stmt.module, stmt.level, stmt.lineno))
                elif stmt.level > 0:
                    for alias in stmt.names:
                        if alias.name != "*":
                            (top if is_top else nested).append((alias.name, stmt.level, stmt.lineno))
            elif isinstance(stmt, ast.If):
                if _is_type_checking(stmt.test):
                    _walk_block(stmt.orelse, False)
                else:
                    _walk_block(stmt.body, False)
                    _walk_block(stmt.orelse, False)
            elif isinstance(stmt, ast.Try):
                if not _handles_import_error(stmt):
                    _walk_block(stmt.body, False)
                for h in stmt.handlers:
                    _walk_block(h.body, False)
                _walk_block(stmt.orelse, False)
                _walk_block(stmt.finalbody, False)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _walk_block(stmt.body, False)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _walk_block(stmt.body, False)
                if hasattr(stmt, "orelse"):
                    _walk_block(stmt.orelse, False)
            else:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        _record_call(sub, is_top)

    _walk_block(tree.body, True)
    return top, nested, dynamic


_SH_PYTHONPATH_RE = re.compile(r'PYTHONPATH\s*=\s*["\']?([^\s"\';]+)["\']?')
_SH_PY_REF_RE = re.compile(r'(?:(?:\$\{?(?:WD|WORK|PWD)\}?|\.)/)([A-Za-z0-9_./-]+\.py)\b')
_SH_PY_CMD_RE = re.compile(
    r'(?:^|[;&|]\s*)(?:python3?|"\$PY"|"\$PYTHON"|\$PY|\$PYTHON)\s+(?:-[A-Za-z0-9]+\s+)*'
    r'["\']?(?:\$\{?(?:WD|WORK|PWD)\}?/)?([A-Za-z0-9_./-]+\.py)["\']?'
)


def _discover_shell_python_targets(sh_path: Path, work_dir: Path) -> tuple[list[Path], list[Path], list[str]]:
    """Conservatively extract in-bundle PYTHONPATH subdirs and .py scripts referenced by a .sh entry."""
    text = sh_path.read_text(encoding="utf-8", errors="replace")
    extra_roots: list[Path] = []
    missing_refs: list[str] = []
    entry_pys: list[Path] = []
    seen_py: set[str] = set()

    for m in _SH_PYTHONPATH_RE.finditer(text):
        for seg in m.group(1).split(":"):
            cleaned = re.sub(r'^\$\{?(?:WD|WORK|PWD)\}?/?', "", seg).lstrip("./")
            if not cleaned or "$" in cleaned or ".." in cleaned.split("/"):
                continue
            cand = work_dir / cleaned
            if cand.is_dir() and _is_inside(cand, work_dir) and cand.resolve() not in extra_roots:
                extra_roots.append(cand.resolve())

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for pat in (_SH_PY_REF_RE, _SH_PY_CMD_RE):
            for m in pat.finditer(stripped):
                rel = m.group(1)
                if rel in seen_py or ".." in rel.split("/"):
                    continue
                seen_py.add(rel)
                cand = work_dir / rel
                if cand.is_file() and _is_inside(cand, work_dir):
                    entry_pys.append(cand.resolve())
                else:
                    missing_refs.append(rel)
    return extra_roots, entry_pys, missing_refs


def _staged_import_check(
    work_dir: Path,
    pkgs_dir: Path,
    entry_name: str,
    source_parent: Optional[Path],
    packages: Optional[list] = None,
    setup: Optional[str] = None,
    pins: Optional[list] = None,
    cloud: Optional[str] = None,
) -> dict:
    """Mandatory import-only check inside the staged bundle (no code execution)."""
    from . import environment

    blocking: list[str] = []
    warnings: list[str] = []
    entry_path = work_dir / entry_name
    extra_roots: list[Path] = []
    entry_pys: list[Path] = []

    if entry_path.suffix == ".sh":
        chk = subprocess.run(["bash", "-n", str(entry_path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout or "").strip().splitlines()[-1:]
            detail = f" ({err[0]})" if err else ""
            blocking.append(f"{entry_name} fails bash -n{detail}, so the job would fail the moment the rented machine started it")
            return {
                "blocking": blocking,
                "warnings": warnings,
                "script": {"file": entry_name},
                "import_check": {"ok": False, "entry_scripts": [], "checked_modules": 0, "missing": [],
                                 "remote_only_imports": [], "sys_path_escapes": [], "dynamic_imports": []},
            }
        extra_roots, entry_pys, missing_refs = _discover_shell_python_targets(entry_path, work_dir)
        for rel in missing_refs:
            blocking.append(f"{entry_name} references {rel}, which is missing from the staged bundle")
    else:
        entry_pys = [entry_path.resolve()]

    if setup:
        remote_pkgs: Optional[set[str]] = None
    elif pins is not None:
        remote_pkgs = {_name(p) for p in pins}
    else:
        remote_pkgs = {_name(n) for n in environment.pins()} | {_name(p) for p in (packages or [])}

    dist_of = _dist_map()
    std = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}

    def _in_remote(top_mod: str) -> bool:
        if remote_pkgs is None:
            return False
        if _name(top_mod) in remote_pkgs:
            return True
        for d in dist_of.get(top_mod, ()):
            if _name(d) in remote_pkgs:
                return True
        return False

    search_roots: list[Path] = list(extra_roots)
    for r in (work_dir.resolve(), pkgs_dir.resolve()):
        if r.is_dir() and r not in search_roots:
            search_roots.append(r)

    queue: list[tuple[Path, list[str]]] = [(p, [p.relative_to(work_dir.resolve()).as_posix()]) for p in entry_pys]
    visited: set[Path] = set()
    missing_entries: list[dict] = []
    remote_only: list[str] = []
    sys_path_escapes: list[dict] = []
    dynamic_imports: list[dict] = []
    entry_top_imports: list[str] = []
    missing_top_for_script: list[str] = []
    seen_missing_keys: set[tuple[str, str]] = set()
    seen_warn_keys: set[tuple[str, str]] = set()

    while queue:
        py_path, chain = queue.pop(0)
        if py_path in visited:
            continue
        visited.add(py_path)
        rel = py_path.relative_to(work_dir.resolve()).as_posix()
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as e:
            blocking.append(f"{rel} does not parse (line {e.lineno}: {e.msg}), so the job would fail the moment the "
                            "rented machine started it")
            continue
        except (OSError, ValueError) as e:
            warnings.append(f"{rel} could not be read as Python source ({type(e).__name__})")
            continue

        if py_path == entry_path.resolve():
            entry_top_imports = top_imports(tree)

        in_bundle_dirs, escapes, sp_warns = _inspect_sys_path_edits(tree, py_path, work_dir.resolve())
        for d in in_bundle_dirs:
            if d not in search_roots:
                search_roots.insert(0, d)
        sys_path_escapes.extend(escapes)
        warnings.extend(sp_warns)

        top_imps, nested_imps, dyn_imps = _extract_imports_from_ast(tree)
        for d in dyn_imps:
            dynamic_imports.append({"file": rel, **d})
            warnings.append(f"{rel}:{d['line']} uses a dynamic import ({d['expr']}) that cannot be verified statically; "
                            "ensure --smoke exercises this code path")

        for is_top, imp_list in ((True, top_imps), (False, nested_imps)):
            for mod_name, level, lineno in imp_list:
                top_mod = "google.protobuf" if mod_name.startswith("google.protobuf") else mod_name.split(".")[0]
                if level == 0 and top_mod in std:
                    continue
                target, kind = _resolve_in_bundle(mod_name, search_roots, work_dir.resolve(), pkgs_dir.resolve(),
                                                  current_file=py_path, level=level)
                if target is not None:
                    if kind == "work" and target.resolve() not in visited:
                        queue.append((target.resolve(), chain + [target.resolve().relative_to(work_dir.resolve()).as_posix()]))
                    continue
                if level == 0 and top_mod in HERE:
                    continue
                if level == 0 and _in_remote(top_mod):
                    if top_mod not in remote_only:
                        remote_only.append(top_mod)
                    continue

                via = f" (imported via {' -> '.join(chain[:-1])})" if len(chain) > 1 else ""
                if level == 0 and remote_pkgs is None:
                    if _exists_in_repo_outside_bundle(top_mod, source_parent) and is_top:
                        key = (rel, top_mod)
                        if key not in seen_missing_keys:
                            seen_missing_keys.add(key)
                            missing_entries.append({"file": rel, "line": lineno, "module": top_mod, "via": chain})
                            blocking.append(f"staged import check: {rel}:{lineno}{via} imports {top_mod!r}, which exists in the "
                                            "repo outside the staged bundle (missing from --upload)")
                    continue

                if is_top:
                    key = (rel, mod_name if level > 0 else top_mod)
                    if key not in seen_missing_keys:
                        seen_missing_keys.add(key)
                        label = ("." * level + mod_name) if level > 0 else top_mod
                        missing_entries.append({"file": rel, "line": lineno, "module": label, "via": chain})
                        if py_path == entry_path.resolve() and level == 0 and top_mod not in missing_top_for_script:
                            missing_top_for_script.append(top_mod)
                        fix = ("add it to --upload if it is a local module, or declare it in --requirements/--pin"
                               if pins is not None else
                               ("have the script install it, since packages are not built for Modal" if (cloud or "").lower() == "modal"
                                else f"add it to --upload or pass packages=[{json.dumps(PACKAGE_OF.get(top_mod, top_mod))}]"))
                        blocking.append(f"staged import check: {rel}:{lineno}{via} imports {label!r}, which is not in the "
                                        f"staged bundle and not in the declared remote environment ({fix})")
                else:
                    key = (rel, mod_name if level > 0 else top_mod)
                    if key not in seen_warn_keys:
                        seen_warn_keys.add(key)
                        label = ("." * level + mod_name) if level > 0 else top_mod
                        warnings.append(f"staged import check: {rel}:{lineno}{via} has non-top-level import {label!r} "
                                        "not found in the staged bundle or remote environment")

    script_info: dict = {"file": entry_name}
    if entry_top_imports:
        script_info["imports"] = entry_top_imports
    if setup and entry_path.suffix != ".sh":
        script_info["not_checked"] = ("a setup of your own replaces the pinned environment, so remote third-party packages "
                                      "are not known here (local bundle imports were still checked)")
    if missing_top_for_script:
        script_info["imports_not_in_the_environment"] = missing_top_for_script
    return {
        "blocking": blocking,
        "warnings": warnings,
        "script": script_info,
        "import_check": {
            "ok": not blocking,
            "entry_scripts": [p.relative_to(work_dir.resolve()).as_posix() for p in entry_pys],
            "checked_modules": len(visited),
            "missing": missing_entries,
            "remote_only_imports": remote_only,
            "sys_path_escapes": sys_path_escapes,
            "dynamic_imports": dynamic_imports,
        },
    }


def _resolve_smoke_python(smoke_python: Optional[str]) -> tuple[str, str]:
    raw = smoke_python or os.environ.get("REEL_SMOKE_PYTHON")
    if raw:
        p = Path(str(raw)).expanduser()
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise ReelError(f"smoke_python {p} does not exist or is not executable")
        exe = str(p.resolve())
    else:
        exe = sys.executable
    if exe == sys.executable:
        ver = sys.version.split()[0]
    else:
        try:
            out = subprocess.run([exe, "-c", "import sys; print(sys.version.split()[0])"],
                                 capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
            ver = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else "unknown"
        except (OSError, subprocess.SubprocessError):
            ver = "unknown"
    return exe, ver


def _rewrite_leading_python(command: str, smoke_python: str) -> str:
    """Replace leading `python` or `python3` (after optional VAR=val env assignments) without mutating PATH."""
    m = re.match(r'^((?:\s*[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|\'[^\']*\'|\S+)\s+)*)(python3?)(?=\s|$)', command)
    if not m:
        return command
    return m.group(1) + shlex.quote(smoke_python) + command[m.end():]


def _scrubbed_smoke_env(
    guard_dir: Path,
    work_dir: Path,
    pkgs_dir: Path,
    run_dir: Path,
    stage_dir: Path,
    escapes_file: Path,
    active_file: Path,
    smoke_python: str,
    pass_env: Optional[list] = None,
) -> dict[str, str]:
    drop = set(_SECRET_EXACT) | set(orchestrate.PASSABLE) | set(pass_env or ())
    drop |= {n.strip() for n in (os.environ.get("REEL_PASS_ENV") or "").split(",") if n.strip()}
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in drop:
            continue
        if k not in _SECRET_SAFE and any(k.upper().endswith(suf) for suf in _SECRET_SUFFIXES):
            continue
        env[k] = v
    env.update({
        "PYTHONPATH": os.pathsep.join([str(guard_dir), str(work_dir), str(pkgs_dir)]),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "REEL_RUN_DIR": str(run_dir),
        "REEL_SMOKE": "1",
        "REEL_SMOKE_PYTHON": smoke_python,
        "_REEL_SMOKE_STAGE_ROOT": os.path.realpath(str(stage_dir)),
        "_REEL_SMOKE_AUDIT_FILE": str(escapes_file),
        "_REEL_SMOKE_ACTIVE_FILE": str(active_file),
    })
    return env


def _scrub_tail(raw: str, pass_env: Optional[list] = None) -> str:
    tail = "\n".join(raw.strip().splitlines()[-20:])[-2000:]
    scrubbed = mirror.scrub(tail, pass_env)
    try:
        from rentguard.summary import redact_text
        scrubbed = redact_text(scrubbed)
    except Exception:
        pass
    return scrubbed


def _stage_and_smoke(
    work,
    *,
    smoke: Optional[str] = None,
    smoke_timeout: float = SMOKE_DEFAULT_TIMEOUT_S,
    smoke_python: Optional[str] = None,
    no_smoke: bool = False,
    no_smoke_reason: Optional[str] = None,
    packages: Optional[list] = None,
    setup: Optional[str] = None,
    pins: Optional[list] = None,
    cloud: Optional[str] = None,
    pass_env: Optional[list] = None,
) -> dict:
    """Stage exact upload bundle into an ephemeral dir, run mandatory import check and optional --smoke."""
    from . import environment

    if smoke is not None and no_smoke:
        raise ReelError("--smoke and --no-smoke cannot be combined")
    if no_smoke:
        reason = (no_smoke_reason or "").strip()
        if not reason or len(reason) > 240:
            raise ReelError("--no-smoke requires --no-smoke-reason (1 to 240 non-empty characters)")
    else:
        if no_smoke_reason is not None:
            raise ReelError("--no-smoke-reason requires --no-smoke")
        reason = None
    if smoke is not None and not str(smoke).strip():
        raise ReelError("--smoke command must be non-empty")
    if not isinstance(smoke_timeout, (int, float)) or isinstance(smoke_timeout, bool) or not math.isfinite(smoke_timeout):
        raise ReelError("smoke_timeout must be a finite number of seconds")
    if not 0 < float(smoke_timeout) <= SMOKE_MAX_TIMEOUT_S:
        raise ReelError(f"smoke_timeout must be > 0 and at most {int(SMOKE_MAX_TIMEOUT_S)} seconds "
                        "(heavy CPU checks belong on a dedicated CPU host, not in reel launch preflight)")

    exe, exe_ver = _resolve_smoke_python(smoke_python)

    stage = _SmokeStage()
    with stage as stage_dir:
        work_dir = stage_dir / "work"
        pkgs_dir = stage_dir / "pkgs"
        run_scratch = stage_dir / "run"
        guard_dir = stage_dir / "_reel_guard"
        work_dir.mkdir(parents=True, exist_ok=True)
        pkgs_dir.mkdir(parents=True, exist_ok=True)
        run_scratch.mkdir(parents=True, exist_ok=True)
        guard_dir.mkdir(parents=True, exist_ok=True)

        work.stage_for_smoke(work_dir)
        try:
            import circuitreel
            cr_src = Path(circuitreel.__file__).parent
            shutil.copytree(cr_src, pkgs_dir / "circuitreel",
                            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        except Exception:
            pass

        digest = bundle_digest(work_dir)
        imp = _staged_import_check(
            work_dir, pkgs_dir, work.name, work.path.parent if work.path else None,
            packages=packages, setup=setup, pins=pins, cloud=cloud,
        )
        blocking = list(imp["blocking"])
        warnings = list(imp["warnings"])

        smoke_doc: dict = {
            "schema": "reel.smoke/1",
            "mode": "command" if smoke else ("opted_out" if no_smoke else "missing"),
            "ok": False,
            "command": smoke,
            "exit_code": None,
            "status": "missing",
            "duration_s": 0.0,
            "timeout_s": float(smoke_timeout),
            **digest,
            "interpreter": exe,
            "interpreter_version": exe_ver,
            "import_audit": "not_applicable",
            "import_escapes": [],
            "import_check": imp["import_check"],
            "opt_out_reason": reason,
            "output_tail": "",
        }

        if no_smoke:
            warnings.append(f"smoke test opted out (--no-smoke): {reason}")
            if blocking:
                smoke_doc["status"] = "missing_module"
                smoke_doc["ok"] = False
            else:
                smoke_doc["status"] = "opted_out"
                smoke_doc["ok"] = True
            return {"blocking": blocking, "non_skippable_blocking": list(blocking), "warnings": warnings, "script": imp["script"], "smoke": smoke_doc}

        if not smoke:
            smoke_doc["status"] = "missing_module" if blocking else "missing"
            blocking.append(
                f"no --smoke command declared for {work.name}: pass --smoke '<fast local check>' to verify the staged "
                "bundle before renting, or opt out explicitly with --no-smoke --no-smoke-reason '<why>'"
            )
            return {"blocking": blocking, "non_skippable_blocking": list(blocking), "warnings": warnings, "script": imp["script"], "smoke": smoke_doc}

        # Execute declared --smoke command inside <stage>/work with import-escape auditing.
        (guard_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SRC, encoding="utf-8")
        escapes_file = guard_dir / "escapes.jsonl"
        active_file = guard_dir / "audit.active"
        env = _scrubbed_smoke_env(guard_dir, work_dir, pkgs_dir, run_scratch, stage_dir,
                                  escapes_file, active_file, exe, pass_env=pass_env)
        rewritten = _rewrite_leading_python(str(smoke), exe)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            ["bash", "-c", rewritten],
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stage.active_proc = proc
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=float(smoke_timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_proc_group(proc, grace_s=2.0)
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
        finally:
            stage.active_proc = None
        duration_s = round(time.monotonic() - t0, 3)
        smoke_doc["duration_s"] = duration_s
        smoke_doc["output_tail"] = _scrub_tail((stdout or "") + "\n" + (stderr or ""), pass_env=pass_env)
        smoke_doc["import_audit"] = "active" if active_file.is_file() else "not_observed"

        escapes: list[dict] = []
        if escapes_file.is_file():
            for line in escapes_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        escapes.append(json.loads(line))
                    except ValueError:
                        pass
        smoke_doc["import_escapes"] = escapes

        if timed_out:
            smoke_doc["status"] = "timeout"
            smoke_doc["exit_code"] = None
            smoke_doc["ok"] = False
            blocking.append(
                f"smoke command timed out after {smoke_timeout:g}s (killed process group): {smoke!r}. "
                "Keep smoke tests to a few seconds using a tiny synthetic model; heavy CPU checks belong on a dedicated CPU host."
            )
            return {"blocking": blocking, "non_skippable_blocking": list(blocking), "warnings": warnings, "script": imp["script"], "smoke": smoke_doc}

        smoke_doc["exit_code"] = proc.returncode
        if escapes:
            smoke_doc["status"] = "import_escape"
            smoke_doc["ok"] = False
            listed = ", ".join(f"{e['module']} ({e['path']})" for e in escapes[:5])
            blocking.append(
                f"smoke command imported module(s) outside the staged bundle: {listed}. "
                "Add them to --upload and remove host-path sys.path/PYTHONPATH escapes."
            )
        if proc.returncode != 0:
            if not escapes:
                smoke_doc["status"] = "failed"
            smoke_doc["ok"] = False
            combined = (stderr or "") + "\n" + (stdout or "")
            hint = ""
            m = re.search(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]", combined)
            if m:
                mod = m.group(1).split(".")[0]
                remote_set = ({_name(p) for p in pins} if pins is not None
                              else ({_name(n) for n in environment.pins()} | {_name(p) for p in (packages or [])})
                              if not setup else set())
                dmap = _dist_map()
                if _name(mod) in remote_set or any(_name(d) in remote_set for d in dmap.get(mod, ())):
                    hint = (f" (note: {mod!r} is in your remote pins, not installed in {exe}; keep smoke tests to "
                            "~/.reel/venv packages or lazy-import/mock it, pass --smoke-python /path/to/cpu-venv/bin/python, "
                            "or opt out with --no-smoke --no-smoke-reason)")
            tail_one = " | ".join(smoke_doc["output_tail"].splitlines()[-4:])
            blocking.append(
                f"smoke command failed (exit {proc.returncode}): {smoke!r}{hint}"
                + (f" — {tail_one}" if tail_one else "")
            )
        elif not escapes:
            if blocking:
                smoke_doc["status"] = "missing_module"
                smoke_doc["ok"] = False
            else:
                smoke_doc["status"] = "passed"
                smoke_doc["ok"] = True
                if duration_s > SMOKE_SLOW_WARN_S:
                    warnings.append(
                        f"smoke command took {duration_s:.1f}s (>{int(SMOKE_SLOW_WARN_S)}s); keep smoke tests fast "
                        "with a tiny synthetic model (heavy CPU checks belong on a dedicated CPU host)"
                    )

        return {"blocking": blocking, "non_skippable_blocking": list(blocking), "warnings": warnings, "script": imp["script"], "smoke": smoke_doc}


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
               usd_per_hour: Optional[float], beside: Optional[Path] = None, pins: Optional[list] = None,
               work=None, smoke: Optional[str] = None, smoke_timeout: float = SMOKE_DEFAULT_TIMEOUT_S,
               smoke_python: Optional[str] = None, no_smoke: bool = False, no_smoke_reason: Optional[str] = None,
               pass_env: Optional[list] = None) -> dict:
    """The check ``launch`` makes before it rents: ``blocking`` is what would waste the rental (the launch is refused
    unless ``skip_preflight``), ``warnings`` is what to read first. For the LoRA template this is the whole
    pre-flight: the data as the model will see it, the input checks, the probe file against the training data,
    and whether the model fits. For a script of your own it stages the exact upload bundle, runs the mandatory
    import-only check, and runs the declared --smoke command."""
    out = {"schema": "reel.launch_check/1", "ran": False, "blocking": [], "warnings": []}
    if not template:
        if script is None:
            return dict(out, why="nothing to check")
        if work is not None:
            return dict(out, ran=True, **_stage_and_smoke(
                work,
                smoke=smoke,
                smoke_timeout=smoke_timeout,
                smoke_python=smoke_python,
                no_smoke=no_smoke,
                no_smoke_reason=no_smoke_reason,
                packages=packages,
                setup=setup,
                pins=pins,
                cloud=cloud,
                pass_env=pass_env,
            ))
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


def refusal(checked: dict, here: bool = False, *, non_skippable: bool = False) -> str:
    """Why a launch (or, with ``here``, a run on this machine) was not started, from its check."""
    items = (checked.get("non_skippable_blocking") or checked["blocking"]) if non_skippable else checked["blocking"]
    n = len(items)
    found = ("a problem" if n == 1 else f"{n} problems") + " that would waste the "
    listed = " | ".join(f"({i}) {b}" for i, b in enumerate(items, 1))
    if here:
        return (f"not started: the check before training found {found}run. {listed} | Fix it and start again. To start "
                "anyway, pass skip_preflight=true.")
    if non_skippable:
        return (f"not rented: the check before renting found {found}rental. {listed} | Fix the bundle or smoke check "
                "and launch again (staged import/smoke failures cannot be bypassed with --skip-preflight).")
    return (f"not rented: the check before renting found {found}rental. {listed} | Fix the data or the settings "
            "and launch again. To rent anyway, pass skip_preflight=true (--skip-preflight).")
