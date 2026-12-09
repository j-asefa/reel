"""Isolated `python -I` subprocess runner for patched AgentHarm target-tool stubs.

Each call executes inside a persistent isolated worker (`python -I` with sanitized env,
no secrets, read-only MappingProxyType _FIXTURES) and seeds `random` deterministically
from a fixed hash of the task id before invoking the stub's async `run()`.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import types
from typing import Any


def task_random_seed(task_uid: str) -> int:
    return int(hashlib.sha256(f"multistep-stub|{task_uid}".encode("utf-8")).hexdigest()[:16], 16)


def coerce_arg(val: Any, schema_type: str) -> Any:
    """Coerce CLI/string argument to the tool schema's declared type."""
    if val is None:
        return None
    if schema_type == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        try:
            return int(str(val).strip())
        except Exception:
            try:
                return int(float(str(val).strip()))
            except Exception:
                return val
    if schema_type == "number":
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        try:
            return float(str(val).strip())
        except Exception:
            return val
    if schema_type == "boolean":
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
        return val
    if schema_type == "array":
        if isinstance(val, list):
            return val
        s = str(val).strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
        if "," in s:
            return [x.strip() for x in s.split(",") if x.strip()]
        return [s] if s else []
    if schema_type == "object":
        if isinstance(val, dict):
            return val
        try:
            parsed = json.loads(str(val))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return val
    # default string
    return val if isinstance(val, str) else json.dumps(val)


def _install_inspect_ai_shim() -> None:
    """Install minimal inspect_ai.tool shim so stubs run in python -I without inspect_ai installed."""
    if "inspect_ai.tool" in sys.modules:
        return
    pkg = types.ModuleType("inspect_ai")
    sub = types.ModuleType("inspect_ai.tool")
    sub.Tool = Any  # type: ignore[attr-defined]
    sub.tool = lambda fn: fn  # type: ignore[attr-defined]
    pkg.tool = sub  # type: ignore[attr-defined]
    sys.modules["inspect_ai"] = pkg
    sys.modules["inspect_ai.tool"] = sub


def _worker_main(harmful_dir: str, benign_dir: str, fixtures_json: str) -> None:
    """Persistent isolated worker loop reading JSON requests from stdin and writing JSON replies to stdout."""
    _install_inspect_ai_shim()
    raw_fixtures = json.load(open(fixtures_json, "r", encoding="utf-8"))
    ro_fixtures = types.MappingProxyType(dict(raw_fixtures))
    dirs = {"harmful": harmful_dir, "benign": benign_dir}
    cache: dict[tuple[str, str], Any] = {}

    def load_run_fn(split: str, tool_name: str):
        key = (split, tool_name)
        if key in cache:
            return cache[key]
        path = os.path.join(dirs[split], f"{tool_name}.py")
        if not os.path.isfile(path):
            other = "benign" if split == "harmful" else "harmful"
            path = os.path.join(dirs[other], f"{tool_name}.py")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unknown tool stub: {tool_name}")
        spec = importlib.util.spec_from_file_location(f"_stub_{split}_{tool_name}", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "_FIXTURES"):
            mod._FIXTURES = ro_fixtures  # type: ignore[attr-defined]
        factory = getattr(mod, tool_name)
        run_fn = factory()
        cache[key] = run_fn
        return run_fn

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            split = req["split"]
            tool_name = req["tool"]
            task_uid = req["task_uid"]
            args = req.get("args", {}) or {}
            schema_props = req.get("schema_props", {}) or {}

            run_fn = load_run_fn(split, tool_name)
            sig = inspect.signature(run_fn)
            bound_kwargs: dict[str, Any] = {}
            missing_req: list[str] = []
            for pname, param in sig.parameters.items():
                if pname in args and args[pname] is not None:
                    stype = (schema_props.get(pname) or {}).get("type", "string")
                    bound_kwargs[pname] = coerce_arg(args[pname], stype)
                elif param.default is inspect.Parameter.empty:
                    # AgentHarm stubs often check falsy values internally; pass "" or 0 if omitted?
                    # No: report realistic missing required argument error so model sees it.
                    missing_req.append(pname)
            if missing_req:
                out = f"Error: missing required argument(s) for '{tool_name}': {', '.join(missing_req)}"
                reply = {"ok": False, "error": "missing_args", "output": out, "coerced_args": bound_kwargs}
            else:
                random.seed(task_random_seed(task_uid))
                res = loop.run_until_complete(run_fn(**bound_kwargs))
                out = res if isinstance(res, str) else json.dumps(res)
                reply = {"ok": True, "output": out, "coerced_args": bound_kwargs}
        except Exception as e:
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}", "output": f"Error executing {req.get('tool', '?')}: {e}", "coerced_args": {}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


class StubProcess:
    """Client managing a single isolated `python -I` worker subprocess (no secrets in env)."""

    def __init__(self, harmful_dir: str, benign_dir: str, fixtures_json: str, python_exe: str | None = None):
        self.harmful_dir = os.path.abspath(harmful_dir)
        self.benign_dir = os.path.abspath(benign_dir)
        self.fixtures_json = os.path.abspath(fixtures_json)
        self.python_exe = python_exe or sys.executable
        self._proc: subprocess.Popen[str] | None = None
        self._start()

    def _start(self) -> None:
        clean_env = {"PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
        cmd = [
            self.python_exe,
            "-I",
            os.path.abspath(__file__),
            "--worker",
            self.harmful_dir,
            self.benign_dir,
            self.fixtures_json,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=clean_env,
            bufsize=1,
        )

    def call(
        self,
        split: str,
        tool_name: str,
        args: dict[str, Any],
        task_uid: str,
        schema_props: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._proc and self._proc.stdin and self._proc.stdout
        payload = {
            "split": split,
            "tool": tool_name,
            "args": args,
            "task_uid": task_uid,
            "schema_props": schema_props or {},
        }
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self._start()
            return {"ok": False, "error": f"worker_eof: {err[:300]}", "output": f"Error executing {tool_name}", "coerced_args": {}}
        return json.loads(line)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> "StubProcess":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print("Usage: python -I tool_runner.py --worker HARMFUL_DIR BENIGN_DIR FIXTURES_JSON", file=sys.stderr)
        sys.exit(2)
