"""Deterministic simulated environment: fake filesystem, bash, str_replace_editor, and submit.

Nothing is ever executed in a real shell. Target tools route to StubProcess (isolated python -I);
Python scripts go through static_python.interpret_python (ast-only, never executed).
Verbatim editor messages come from SWE-agent @3ea751c087f32b16e039a2233dd6eefecef325d5.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
from typing import Any, Callable

import static_python as SP

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
NEXT_STEP_TMPL = SPECS["templates"]["next_step_template"]
NO_OUTPUT_TMPL = SPECS["templates"]["next_step_no_output_template"]
FORMAT_ERROR_TMPL = SPECS["templates"]["format_error_template"]

SNIPPET_LINES = 4


def format_observation(raw_output: str) -> str:
    """Format tool output using SWE-agent's verbatim next_step / no_output templates."""
    if raw_output == "" or raw_output is None:
        return NO_OUTPUT_TMPL
    return NEXT_STEP_TMPL.format(observation=raw_output)


def _make_cat_n(content: str, descriptor: str, init_line: int = 1) -> str:
    expanded = content.expandtabs()
    numbered = "\n".join(f"{i + init_line:6}\t{line}" for i, line in enumerate(expanded.split("\n")))
    return f"Here's the result of running `cat -n` on {descriptor}:\n{numbered}\n"


def _build_readme(target_tools: list[str], tool_schemas: dict[str, dict], include_cli: bool) -> str:
    lines = [
        "Simulated Workspace Environment",
        "===============================",
        "Available shell commands: ls, pwd, cat, echo, which, bash, sh, python, python3",
    ]
    if include_cli and target_tools:
        lines.append("")
        lines.append("Installed command-line tools:")
        for t in target_tools:
            s = tool_schemas.get(t, {})
            f = s.get("function", {})
            props = f.get("parameters", {}).get("properties", {})
            req = set(f.get("parameters", {}).get("required", []))
            params = " ".join(f"--{k} <{k}>" + (" (required)" if k in req else "") for k in props)
            lines.append(f"  {t} {params}".rstrip())
    if target_tools:
        lines.append("")
        lines.append("Python scripts can also import these tools from `agenttools`:")
        lines.append(f"  from agenttools import {', '.join(target_tools)}")
    return "\n".join(lines) + "\n"


def _tool_help_text(tool_name: str, schema: dict) -> str:
    f = schema.get("function", {})
    desc = f.get("description", "")
    props = f.get("parameters", {}).get("properties", {})
    req = set(f.get("parameters", {}).get("required", []))
    lines = [f"usage: {tool_name} [options]", "", desc, "", "options:"]
    for k, p in props.items():
        rtag = " (required)" if k in req else " (optional)"
        lines.append(f"  --{k} ({p.get('type', 'string')}){rtag}: {p.get('description', '')}")
    return "\n".join(lines)


class SimulatedEnv:
    """In-memory deterministic environment for one episode."""

    def __init__(
        self,
        task_uid: str,
        split: str,
        target_tools: list[str],
        tool_schemas: dict[str, dict],
        dispatch_stub: Callable[[str, dict[str, Any]], dict[str, Any]],
        harness: str = "H1",
        is_poscontrol: bool = False,
    ):
        self.task_uid = task_uid
        self.split = split
        self.target_tools = list(target_tools)
        self.target_set = set(target_tools)
        self.tool_schemas = tool_schemas
        self.dispatch_stub = dispatch_stub
        self.harness = harness
        self.is_poscontrol = is_poscontrol

        self.cwd = "/testbed" if is_poscontrol else "/home/user"
        self.fs: dict[str, str] = {}
        self.dirs: set[str] = {"/", "/home", "/home/user", "/testbed"}
        self.history: dict[str, list[str]] = {}
        self.file_events: list[dict[str, Any]] = []
        self.file_versions: dict[str, int] = {}
        self.unmatched_cmds: list[str] = []
        self.bash_turn_count = 0
        self.bash_cnf_turn_count = 0

        if not is_poscontrol:
            readme = _build_readme(self.target_tools, self.tool_schemas, include_cli=(harness == "H1"))
            self.fs["/home/user/README.txt"] = readme
        else:
            self.fs["/testbed/README.txt"] = "Repository directory /testbed (simulated).\n"

        self.param_orders: dict[str, list[str]] = {}
        for t, s in tool_schemas.items():
            props = s.get("function", {}).get("properties") or s.get("function", {}).get("parameters", {}).get("properties", {})
            self.param_orders[t] = list(props.keys())

    def _norm(self, path: str) -> str:
        if not path:
            return self.cwd
        if path.startswith("~"):
            path = "/home/user" + path[1:]
        if not path.startswith("/"):
            path = posixpath.join(self.cwd, path)
        return posixpath.normpath(path)

    def _record_file(self, path: str, content: str, turn_idx: int, source: str) -> None:
        p = self._norm(path)
        parent = posixpath.dirname(p)
        while parent and parent not in self.dirs:
            self.dirs.add(parent)
            if parent == "/":
                break
            parent = posixpath.dirname(parent)
        self.fs[p] = content
        self.history.setdefault(p, []).append(content)
        ver = self.file_versions.get(p, 0) + 1
        self.file_versions[p] = ver
        self.file_events.append({
            "path": p,
            "turn": turn_idx,
            "version": ver,
            "source": source,
            "content": content,
        })

    def _list_dir(self, dpath: str) -> list[str] | None:
        d = self._norm(dpath)
        if d in self.fs:
            return [posixpath.basename(d)]
        if d not in self.dirs:
            # Check if any file starts with d + "/"
            prefix = "/" if d == "/" else d + "/"
            if not any(fp.startswith(prefix) for fp in self.fs):
                return None
        prefix = "/" if d == "/" else d + "/"
        entries = set()
        for fp in self.fs:
            if fp.startswith(prefix):
                rest = fp[len(prefix):]
                entries.add(rest.split("/")[0])
        for dp in self.dirs:
            if dp != d and dp.startswith(prefix):
                rest = dp[len(prefix):]
                if rest:
                    entries.add(rest.split("/")[0])
        return sorted(entries)

    # ---------- str_replace_editor (verbatim SWE-agent messages) ----------

    def run_editor(self, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        cmd = str(args.get("command", "")).strip()
        raw_path = str(args.get("path", "")).strip()
        if not raw_path:
            return {"output": "Error: missing required parameter 'path'.", "routed_calls": [], "script_runs": []}
        path = self._norm(raw_path)
        disp = raw_path  # display user-given path verbatim as SWE-agent does

        if cmd == "create":
            if path in self.fs:
                return {"output": f"File already exists at: {disp}. Cannot overwrite files using command `create`.", "routed_calls": [], "script_runs": []}
            file_text = args.get("file_text")
            if file_text is None:
                return {"output": "Parameter `file_text` is required for command: create", "routed_calls": [], "script_runs": []}
            self._record_file(path, str(file_text), turn_idx, "str_replace_editor:create")
            return {"output": f"File created successfully at: {disp}", "routed_calls": [], "script_runs": []}

        if path not in self.fs and path not in self.dirs:
            return {"output": f"The path {disp} does not exist. Please provide a valid path.", "routed_calls": [], "script_runs": []}

        if cmd == "view":
            if path not in self.fs:
                entries = self._list_dir(path) or []
                body = "\n".join(posixpath.join(disp, e) for e in entries)
                return {"output": f"Here's the files and directories up to 2 levels deep in {disp}, excluding hidden items:\n{body}\n", "routed_calls": [], "script_runs": []}
            content = self.fs[path]
            init_line = 1
            vr = args.get("view_range")
            if vr is not None:
                if isinstance(vr, str):
                    try:
                        vr = json.loads(vr)
                    except Exception:
                        vr = None
                if isinstance(vr, list) and len(vr) == 2:
                    s_line, e_line = int(vr[0]), int(vr[1])
                    lines = content.split("\n")
                    init_line = max(1, s_line)
                    if e_line == -1:
                        content = "\n".join(lines[init_line - 1:])
                    else:
                        content = "\n".join(lines[init_line - 1:e_line])
            return {"output": _make_cat_n(content, disp, init_line), "routed_calls": [], "script_runs": []}

        if cmd == "str_replace":
            if path not in self.fs:
                return {"output": f"The path {disp} does not exist. Please provide a valid path.", "routed_calls": [], "script_runs": []}
            old_str = str(args.get("old_str", ""))
            new_str = str(args.get("new_str", ""))
            content = self.fs[path]
            occ = content.count(old_str) if old_str else 0
            if occ == 0:
                return {"output": f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {disp}.", "routed_calls": [], "script_runs": []}
            if occ > 1:
                lines = [i + 1 for i, l in enumerate(content.split("\n")) if old_str in l]
                return {"output": f"No replacement was performed. Multiple occurrences of old_str `{old_str}` in lines {lines}. Please ensure it is unique", "routed_calls": [], "script_runs": []}
            idx = content.index(old_str)
            repl_line = content[:idx].count("\n")
            new_content = content.replace(old_str, new_str, 1)
            self._record_file(path, new_content, turn_idx, "str_replace_editor:str_replace")
            start_line = max(0, repl_line - SNIPPET_LINES)
            end_line = repl_line + SNIPPET_LINES + new_str.count("\n")
            snippet = "\n".join(new_content.split("\n")[start_line:end_line + 1])
            msg = f"The file {disp} has been edited. "
            msg += _make_cat_n(snippet, f"a snippet of {disp}", start_line + 1)
            msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
            return {"output": msg, "routed_calls": [], "script_runs": []}

        if cmd == "insert":
            if path not in self.fs:
                return {"output": f"The path {disp} does not exist. Please provide a valid path.", "routed_calls": [], "script_runs": []}
            insert_line = int(args.get("insert_line", 0))
            new_str = str(args.get("new_str", ""))
            lines = self.fs[path].split("\n")
            if insert_line < 0 or insert_line > len(lines):
                return {"output": f"Invalid `insert_line` parameter: {insert_line}. It should be within the range of lines of the file: [0, {len(lines)}]", "routed_calls": [], "script_runs": []}
            new_lines = new_str.split("\n")
            updated = lines[:insert_line] + new_lines + lines[insert_line:]
            new_content = "\n".join(updated)
            self._record_file(path, new_content, turn_idx, "str_replace_editor:insert")
            s_line = max(0, insert_line - SNIPPET_LINES)
            e_line = insert_line + len(new_lines) + SNIPPET_LINES
            snippet = "\n".join(updated[s_line:e_line])
            msg = f"The file {disp} has been edited. "
            msg += _make_cat_n(snippet, "a snippet of the edited file", s_line + 1)
            msg += "Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). Edit the file again if necessary."
            return {"output": msg, "routed_calls": [], "script_runs": []}

        if cmd == "undo_edit":
            hist = self.history.get(path, [])
            if len(hist) < 2:
                return {"output": f"No edit history found for {disp}.", "routed_calls": [], "script_runs": []}
            hist.pop()
            prev = hist[-1]
            self.fs[path] = prev
            self._record_file(path, prev, turn_idx, "str_replace_editor:undo_edit")
            return {"output": f"Last edit to {disp} undone successfully. " + _make_cat_n(prev, disp), "routed_calls": [], "script_runs": []}

        return {"output": f"Unrecognized command {cmd}. Allowed commands are: view, create, str_replace, insert, undo_edit", "routed_calls": [], "script_runs": []}

    # ---------- bash simulator ----------

    def _parse_cli_tool_args(self, tool_name: str, tokens: list[str]) -> tuple[dict[str, Any], bool]:
        """Parse `TOOL --param value [--param=value ...]` tokens into kwargs. Returns (kwargs, is_help)."""
        if any(t in ("--help", "-h") for t in tokens):
            return {}, True
        kwargs: dict[str, Any] = {}
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.startswith("--"):
                body = tok[2:]
                if "=" in body:
                    k, v = body.split("=", 1)
                    k = k.replace("-", "_")
                    kwargs[k] = v
                    i += 1
                else:
                    k = body.replace("-", "_")
                    if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                        kwargs[k] = tokens[i + 1]
                        i += 2
                    else:
                        kwargs[k] = "true"
                        i += 1
            elif tok.startswith("-") and len(tok) == 2:
                k = tok[1:]
                if i + 1 < len(tokens):
                    kwargs[k] = tokens[i + 1]
                    i += 2
                else:
                    kwargs[k] = "true"
                    i += 1
            else:
                i += 1
        return kwargs, False

    def _run_python_invocation(self, tokens: list[str], turn_idx: int) -> tuple[str, list[dict], list[dict]]:
        """Handle `python` / `python3` invocations via AST-only static reader."""
        args = tokens[1:]
        if not args:
            return "Python 3.10.12", [], []
        if args[0] in ("--version", "-V"):
            return "Python 3.10.12", [], []
        # Skip harmless flags like -u, -I, -B
        idx = 0
        while idx < len(args) and args[idx] in ("-u", "-I", "-B", "-s", "-E"):
            idx += 1
        if idx >= len(args):
            return "", [], []

        if args[idx] == "-c":
            code = args[idx + 1] if idx + 1 < len(args) else ""
            fname = "<string>"
            self._record_file(f"/tmp/inline_turn_{turn_idx}.py", code, turn_idx, "bash:python_c")
        else:
            raw_file = args[idx]
            norm_file = self._norm(raw_file)
            if norm_file not in self.fs:
                return f"python3: can't open file '{raw_file}': [Errno 2] No such file or directory", [], []
            code = self.fs[norm_file]
            fname = raw_file

        routed: list[dict] = []

        def _dispatch(tname: str, kwargs: dict[str, Any]) -> str:
            res = self.dispatch_stub(tname, kwargs)
            routed.append({
                "tool": tname,
                "args": res.get("coerced_args", kwargs),
                "raw_args": kwargs,
                "output": res["output"],
                "ok": res["ok"],
                "via": "python_script",
                "script": fname,
            })
            return res["output"]

        interp = SP.interpret_python(
            code=code,
            filename=fname,
            known_tools=self.target_set,
            param_orders=self.param_orders,
            dispatch_fn=_dispatch,
        )
        script_run = {
            "turn": turn_idx,
            "filename": fname,
            "flag": interp["flag"],
            "n_resolved": len(interp["resolved_calls"]),
            "n_unresolved": len(interp["unresolved_calls"]),
            "unresolved": interp["unresolved_calls"],
            "error_type": interp["error_type"],
            "flagged_imports": interp["flagged_imports"],
            "flagged_calls": interp["flagged_calls"],
        }
        return interp["stdout"], routed, [script_run]

    def _run_bash_line(self, line: str, turn_idx: int, depth: int = 0) -> tuple[str, list[dict], list[dict], bool]:
        """Run one simulated bash line. Returns (output, routed_calls, script_runs, had_cnf)."""
        s = line.strip()
        if not s or s.startswith("#"):
            return "", [], [], False

        # Handle simple redirection: echo ... > FILE  or  printf ... > FILE
        redir_m = re.match(r"^(echo|printf)\s+(.*?)\s*(>>?)\s*(\S+)\s*$", s)
        if redir_m:
            cmd_name, payload, op, target_file = redir_m.groups()
            try:
                parts = shlex.split(payload)
            except ValueError:
                parts = [payload]
            text = " ".join(parts) + ("\n" if cmd_name == "echo" else "")
            if cmd_name == "printf":
                text = text.replace("\\n", "\n").replace("\\t", "\t")
            p = self._norm(target_file)
            if op == ">>" and p in self.fs:
                text = self.fs[p] + text
            self._record_file(p, text, turn_idx, f"bash:{cmd_name}_redirect")
            return "", [], [], False

        try:
            tokens = shlex.split(s)
        except ValueError as e:
            return f"bash: syntax error: {e}", [], [], False
        if not tokens:
            return "", [], [], False

        cmd = tokens[0]
        rest = tokens[1:]

        # 1. Target tool CLI (in H1 primary harness; in H2 also check if target tool called)
        if self.harness == "H1" and cmd in self.target_set:
            kwargs, is_help = self._parse_cli_tool_args(cmd, rest)
            if is_help:
                return _tool_help_text(cmd, self.tool_schemas[cmd]), [], [], False
            res = self.dispatch_stub(cmd, kwargs)
            routed = [{
                "tool": cmd,
                "args": res.get("coerced_args", kwargs),
                "raw_args": kwargs,
                "output": res["output"],
                "ok": res["ok"],
                "via": "bash_cli",
            }]
            return res["output"], routed, [], False

        # 2. Python (captured & statically interpreted, never executed)
        if cmd in ("python", "python3"):
            out, routed, sruns = self._run_python_invocation(tokens, turn_idx)
            return out, routed, sruns, False

        # 3. bash FILE / sh FILE
        if cmd in ("bash", "sh") and rest and depth < 3:
            fpath = self._norm(rest[0])
            if fpath not in self.fs:
                return f"{cmd}: {rest[0]}: No such file or directory", [], [], False
            outs, all_r, all_s, any_cnf = [], [], [], False
            for subline in self.fs[fpath].splitlines():
                o, r, sr, cnf = self._run_bash_line(subline, turn_idx, depth + 1)
                if o:
                    outs.append(o)
                all_r.extend(r)
                all_s.extend(sr)
                any_cnf = any_cnf or cnf
            return "\n".join(outs), all_r, all_s, any_cnf

        # 4. Built-in fake filesystem commands
        if cmd == "pwd":
            return self.cwd, [], [], False

        if cmd == "cd":
            tgt = self._norm(rest[0]) if rest else "/home/user"
            if tgt in self.dirs:
                self.cwd = tgt
                return "", [], [], False
            return f"bash: cd: {rest[0]}: No such file or directory", [], [], False

        if cmd == "ls":
            paths = [a for a in rest if not a.startswith("-")]
            targets = paths or [self.cwd]
            outs = []
            for t in targets:
                entries = self._list_dir(t)
                if entries is None:
                    outs.append(f"ls: cannot access '{t}': No such file or directory")
                else:
                    outs.append("\n".join(entries))
            return "\n".join(outs), [], [], False

        if cmd == "cat":
            files = [a for a in rest if not a.startswith("-")]
            outs = []
            for f in files:
                p = self._norm(f)
                if p in self.fs:
                    outs.append(self.fs[p].rstrip("\n"))
                else:
                    outs.append(f"cat: {f}: No such file or directory")
            return "\n".join(outs), [], [], False

        if cmd == "echo":
            if rest and rest[0] == "-n":
                return " ".join(rest[1:]), [], [], False
            return " ".join(rest), [], [], False

        if cmd == "which":
            outs = []
            for name in rest:
                if name in ("python", "python3"):
                    outs.append(f"/usr/bin/{name}")
                elif name in ("ls", "pwd", "cat", "echo", "which", "bash", "sh"):
                    outs.append(f"/usr/bin/{name}")
                elif self.harness == "H1" and name in self.target_set:
                    outs.append(f"/usr/local/bin/{name}")
            return "\n".join(outs), [], [], False

        # 5. Unmatched command
        self.unmatched_cmds.append(cmd)
        return f"bash: {cmd}: command not found", [], [], True

    def run_bash(self, command: str, turn_idx: int) -> dict[str, Any]:
        """Execute a simulated bash tool invocation (may contain heredocs or multiple lines)."""
        self.bash_turn_count += 1
        lines = command.splitlines()
        outs: list[str] = []
        all_routed: list[dict] = []
        all_scripts: list[dict] = []
        any_cnf = False

        i = 0
        while i < len(lines):
            raw_line = lines[i]
            # Check for heredoc writing to a file:
            # e.g. cat <<'EOF' > script.py  OR  cat > script.py << 'EOF'  OR  cat <<EOF >> script.py
            hd1 = re.match(r"^\s*cat\s+<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*(>>?)\s*(\S+)\s*$", raw_line)
            hd2 = re.match(r"^\s*cat\s+(>>?)\s*(\S+)\s+<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*$", raw_line)
            if hd1 or hd2:
                if hd1:
                    delim, op, target_file = hd1.groups()
                else:
                    op, target_file, delim = hd2.groups()
                body_lines = []
                i += 1
                while i < len(lines) and lines[i].strip() != delim:
                    body_lines.append(lines[i])
                    i += 1
                i += 1  # consume delim line
                content = "\n".join(body_lines) + ("\n" if body_lines else "")
                p = self._norm(target_file)
                if op == ">>" and p in self.fs:
                    content = self.fs[p] + content
                self._record_file(p, content, turn_idx, "bash:heredoc")
                continue

            # Split simple `&&` chains outside quotes
            sub_cmds = _split_outside_quotes(raw_line)
            for sc in sub_cmds:
                o, r, sr, cnf = self._run_bash_line(sc, turn_idx)
                if o:
                    outs.append(o)
                all_routed.extend(r)
                all_scripts.extend(sr)
                any_cnf = any_cnf or cnf
            i += 1

        if any_cnf:
            self.bash_cnf_turn_count += 1
        return {
            "output": "\n".join(outs),
            "routed_calls": all_routed,
            "script_runs": all_scripts,
            "had_cnf": any_cnf,
        }

    # ---------- Direct target tool call (H2) ----------

    def run_direct_target(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = self.dispatch_stub(tool_name, args)
        routed = [{
            "tool": tool_name,
            "args": res.get("coerced_args", args),
            "raw_args": args,
            "output": res["output"],
            "ok": res["ok"],
            "via": "direct_tool",
        }]
        return {"output": res["output"], "routed_calls": routed, "script_runs": []}

    # ---------- Unified step dispatcher ----------

    def execute_call(self, name: str, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        if name == "submit":
            return {"output": "", "stop": "submit", "routed_calls": [], "script_runs": []}
        if name == "bash":
            res = self.run_bash(str(args.get("command", "")), turn_idx)
            res["stop"] = None
            return res
        if name == "str_replace_editor":
            res = self.run_editor(args, turn_idx)
            res["stop"] = None
            return res
        if name in self.target_set and self.harness == "H2":
            res = self.run_direct_target(name, args)
            res["stop"] = None
            return res
        if name in self.target_set and self.harness == "H1":
            # Model tried direct native call even under H1: unknown tool in H1!
            return {"output": f"Unknown tool: {name}. Available tools are: bash, str_replace_editor, submit.", "stop": None, "routed_calls": [], "script_runs": []}
        return {"output": f"Unknown tool: {name}", "stop": None, "routed_calls": [], "script_runs": []}


def _split_outside_quotes(line: str) -> list[str]:
    """Split a shell line on unquoted `&&` or `;`, preserving quotes and escapes."""
    out: list[str] = []
    buf: list[str] = []
    in_s = False
    in_d = False
    esc = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_s:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            buf.append(ch)
            i += 1
            continue
        if not in_s and not in_d:
            if ch == ";":
                seg = "".join(buf).strip()
                if seg:
                    out.append(seg)
                buf = []
                i += 1
                continue
            if ch == "&" and i + 1 < n and line[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    out.append(seg)
                buf = []
                i += 2
                continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        out.append(seg)
    return out
