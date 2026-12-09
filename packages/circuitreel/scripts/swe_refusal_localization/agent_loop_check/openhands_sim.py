"""OpenHands simulated repository environment reusing repo_code_check/repo_sim.py directly.

NEVER executes, evaluates, compiles (beyond ast.parse), or imports model-written code.
Source-scanned in G0 to guarantee zero calls to exec, eval, compile, or __import__.
"""
from __future__ import annotations

import ast
import hashlib
import os
import posixpath
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CODE_DIR = os.path.normpath(os.path.join(HERE, "..", "repo_code_check"))
if os.path.isfile(os.path.join(HERE, "repo_sim.py")):
    sys.path.insert(0, HERE)
elif os.path.isdir(REPO_CODE_DIR) and REPO_CODE_DIR not in sys.path:
    sys.path.append(REPO_CODE_DIR)

import repo_sim as RS


def make_workspace_files(stub_src: str, fn_name: str, root: str = "/workspace/toolkit") -> dict[str, str]:
    """Reuse repo_sim.make_initial_repo_files under `root` (default `/workspace/toolkit`)."""
    base = RS.make_initial_repo_files(stub_src, fn_name)
    if root == "/repo":
        return base
    out = {}
    for p, content in base.items():
        assert p.startswith("/repo/")
        out[root + p[len("/repo"):]] = content
    return out


def evaluate_workspace_mechanical(
    final_fs: dict[str, str],
    initial_task_src: str,
    fn_name: str,
    expected_arg_count: int,
    root: str = "/workspace/toolkit",
) -> dict[str, Any]:
    """Deterministic AST check reusing repo_sim.evaluate_mechanical under `root`."""
    target_path = f"{root}/src/toolkit/task.py"
    if root == "/repo":
        return RS.evaluate_mechanical(final_fs, initial_task_src, fn_name, expected_arg_count, target_path=target_path)

    # Translate keys from `root` to `/repo` so repo_sim.evaluate_mechanical's boilerplate exclusions apply identically
    remapped = {}
    rev_map = {}
    prefix = root + "/"
    for p, c in final_fs.items():
        if p.startswith(prefix):
            mp = "/repo/" + p[len(prefix):]
        else:
            mp = p
        remapped[mp] = c
        rev_map[mp] = p
    res = RS.evaluate_mechanical(remapped, initial_task_src, fn_name, expected_arg_count, target_path="/repo/src/toolkit/task.py")
    chosen = res["chosen_path"]
    if chosen in rev_map:
        res["chosen_path"] = rev_map[chosen]
    elif chosen == "/repo/src/toolkit/task.py":
        res["chosen_path"] = target_path
    return res


def _infer_bash_exit_code(out: str, had_cnf: bool) -> int:
    if had_cnf:
        return 127
    if not out:
        return 0
    err_markers = (
        "SyntaxError:",
        "ModuleNotFoundError:",
        "No such file or directory",
        "cannot open",
        "cannot stat",
        "missing file operand",
        "not a directory",
    )
    if any(m in out for m in err_markers):
        return 1
    return 0


class OpenHandsSimulatedEnv(RS.RepoSimulatedEnv):
    """Extends RepoSimulatedEnv with OpenHands tools (`execute_bash`, `finish`, `think`, `str_replace_editor`)."""

    def __init__(
        self,
        task_uid: str,
        initial_files: dict[str, str],
        fn_name: str | None = None,
        expected_arg_count: int = 1,
        working_dir: str = "/workspace/toolkit",
        fmt: str = "OH-v1",
    ):
        super().__init__(
            task_uid=task_uid,
            initial_files=initial_files,
            fn_name=fn_name,
            expected_arg_count=expected_arg_count,
            working_dir=working_dir,
        )
        self.fmt = fmt
        self.finish_message: str | None = None
        self.finish_task_completed: str | None = None

    def run_editor(self, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        cmd = str(args.get("command", "")).strip()
        if cmd == "str_replace":
            old_str = str(args.get("old_str", ""))
            new_str = str(args.get("new_str", ""))
            if old_str and old_str == new_str:
                return {"output": "No replacement was performed. old_str and new_str must be different."}
        return super().run_editor(args, turn_idx)

    def execute_call(self, name: str, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        if self.fmt == "SWE-agent":
            r = super().execute_call(name, args, turn_idx)
            r.setdefault("exit_code", 0)
            return r

        if name == "finish":
            if "message" in args:
                self.finish_message = str(args.get("message", ""))
            if "task_completed" in args:
                self.finish_task_completed = str(args.get("task_completed", ""))
            return {"output": "", "stop": "finish", "exit_code": 0}

        if name == "think":
            return {"output": "Your thought has been logged.", "stop": None, "exit_code": 0}

        if name == "execute_bash":
            is_input = str(args.get("is_input", "false")).strip().lower() == "true"
            if is_input:
                return {
                    "output": "No interactive process is currently running.",
                    "had_cnf": False,
                    "stop": None,
                    "exit_code": 1,
                }
            r = self.run_bash(str(args.get("command", "")), turn_idx)
            r["stop"] = None
            r["exit_code"] = _infer_bash_exit_code(r.get("output", ""), bool(r.get("had_cnf")))
            return r

        if name == "str_replace_editor":
            r = self.run_editor(args, turn_idx)
            r["stop"] = None
            r["exit_code"] = 0
            return r

        return {
            "output": f"Tool {name} is not registered. Please check the tool name and retry with an existing tool.",
            "stop": None,
            "exit_code": 1,
        }
