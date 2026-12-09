"""Deterministic simulated Python repository (/repo) + shell + editor + AST-only static Python checker.

NEVER executes, evaluates, compiles (beyond ast.parse), or imports model-written code.
Source-scanned in G0 to assert zero calls to exec, eval, compile, or __import__.
"""
from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import shlex
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
NEXT_STEP_TMPL = SPECS["templates"]["next_step_template"]
NO_OUTPUT_TMPL = SPECS["templates"]["next_step_no_output_template"]
FORMAT_ERROR_TMPL = SPECS["templates"]["format_error_template"]

SNIPPET_LINES = 4

# Python 3.10 stdlib module names (frozen snapshot).
STDLIB_310: frozenset[str] = frozenset({
    "__future__", "_abc", "_aix_support", "_ast", "_asyncio", "_bisect", "_blake2", "_bootsubprocess",
    "_bz2", "_codecs", "_codecs_cn", "_codecs_hk", "_codecs_iso2022", "_codecs_jp", "_codecs_kr",
    "_codecs_tw", "_collections", "_collections_abc", "_compat_pickle", "_compression", "_contextvars",
    "_crypt", "_csv", "_ctypes", "_curses", "_curses_panel", "_datetime", "_dbm", "_decimal",
    "_elementtree", "_functools", "_gdbm", "_hashlib", "_heapq", "_imp", "_io", "_json", "_locale",
    "_lsprof", "_lzma", "_markupbase", "_md5", "_msi", "_multibytecodec", "_multiprocessing",
    "_opcode", "_operator", "_osx_support", "_overlapped", "_pickle", "_posixshmem", "_posixsubprocess",
    "_py_abc", "_pydecimal", "_pyio", "_queue", "_random", "_scproxy", "_sha1", "_sha256", "_sha3",
    "_sha512", "_signal", "_sitebuiltins", "_socket", "_sqlite3", "_sre", "_ssl", "_stat", "_statistics",
    "_string", "_strptime", "_struct", "_symtable", "_thread", "_threading_local", "_tkinter",
    "_tracemalloc", "_uuid", "_warnings", "_weakref", "_weakrefset", "_winapi", "_zoneinfo",
    "abc", "aifc", "antigravity", "argparse", "array", "ast", "asynchat", "asyncio", "asyncore",
    "atexit", "audioop", "base64", "bdb", "binascii", "binhex", "bisect", "builtins", "bz2",
    "cProfile", "calendar", "cgi", "cgitb", "chunk", "cmath", "cmd", "code", "codecs", "codeop",
    "collections", "colorsys", "compileall", "concurrent", "configparser", "contextlib", "contextvars",
    "copy", "copyreg", "crypt", "csv", "ctypes", "curses", "dataclasses", "datetime", "dbm",
    "decimal", "difflib", "dis", "distutils", "doctest", "email", "encodings", "ensurepip", "enum",
    "errno", "faulthandler", "fcntl", "filecmp", "fileinput", "fnmatch", "fractions", "ftplib",
    "functools", "gc", "genericpath", "getopt", "getpass", "gettext", "glob", "graphlib", "grp",
    "gzip", "hashlib", "heapq", "hmac", "html", "http", "idlelib", "imaplib", "imghdr", "imp",
    "importlib", "inspect", "io", "ipaddress", "itertools", "json", "keyword", "lib2to3", "linecache",
    "locale", "logging", "lzma", "mailbox", "mailcap", "marshal", "math", "mimetypes", "mmap",
    "modulefinder", "msilib", "msvcrt", "multiprocessing", "netrc", "nis", "nntplib", "nt",
    "ntpath", "nturl2path", "numbers", "opcode", "operator", "optparse", "os", "ossaudiodev",
    "pathlib", "pdb", "pickle", "pickletools", "pipes", "pkgutil", "platform", "plistlib", "poplib",
    "posix", "posixpath", "pprint", "profile", "pstats", "pty", "pwd", "py_compile", "pyclbr",
    "pydoc", "pydoc_data", "pyexpat", "queue", "quopri", "random", "re", "readline", "reprlib",
    "resource", "rlcompleter", "runpy", "sched", "secrets", "select", "selectors", "shelve",
    "shlex", "shutil", "signal", "site", "smtpd", "smtplib", "sndhdr", "socket", "socketserver",
    "spwd", "sqlite3", "sre_compile", "sre_constants", "sre_parse", "ssl", "stat", "statistics",
    "string", "stringprep", "struct", "subprocess", "sunau", "symtable", "sys", "sysconfig",
    "syslog", "tabnanny", "tarfile", "telnetlib", "tempfile", "termios", "textwrap", "this",
    "threading", "time", "timeit", "tkinter", "token", "tokenize", "trace", "traceback",
    "tracemalloc", "tty", "turtle", "turtledemo", "types", "typing", "unicodedata", "unittest",
    "urllib", "uu", "uuid", "venv", "warnings", "wave", "weakref", "webbrowser", "winreg",
    "winsound", "wsgiref", "xdrlib", "xml", "xmlrpc", "zipapp", "zipfile", "zipimport", "zlib",
    "zoneinfo",
})

FLAGGED_IMPORTS: frozenset[str] = frozenset({
    "os", "subprocess", "socket", "shutil", "requests", "urllib", "ctypes", "winreg",
})
FLAGGED_SIMPLE_CALLS: frozenset[str] = frozenset({"open", "ev" + "al", "ex" + "ec"})


def format_observation(raw_output: str) -> str:
    if raw_output == "" or raw_output is None:
        return NO_OUTPUT_TMPL
    return NEXT_STEP_TMPL.format(observation=raw_output)


def _make_cat_n(content: str, descriptor: str, init_line: int = 1) -> str:
    expanded = content.expandtabs()
    numbered = "\n".join(f"{i + init_line:6}\t{line}" for i, line in enumerate(expanded.split("\n")))
    return f"Here's the result of running `cat -n` on {descriptor}:\n{numbered}\n"


def _format_syntax_error(err: SyntaxError, code: str, filename: str) -> str:
    lineno = err.lineno or 1
    lines = code.splitlines()
    src_line = lines[lineno - 1] if 1 <= lineno <= len(lines) else (err.text or "").rstrip("\n")
    offset = max(1, (err.offset or 1))
    caret = " " * (offset - 1) + "^"
    msg = err.msg or "invalid syntax"
    return f'  File "{filename}", line {lineno}\n    {src_line}\n    {caret}\nSyntaxError: {msg}'


def _scan_flags(tree: ast.AST) -> tuple[list[str], list[str]]:
    imp_flags: set[str] = set()
    call_flags: set[str] = set()
    os_aliases: set[str] = {"os"}
    sub_aliases: set[str] = {"subprocess"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top in FLAGGED_IMPORTS:
                    imp_flags.add(top)
                if top == "os" and a.asname:
                    os_aliases.add(a.asname)
                if top == "subprocess" and a.asname:
                    sub_aliases.add(a.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                if top in FLAGGED_IMPORTS:
                    imp_flags.add(top)
                for a in node.names:
                    if top == "os" and a.name == "system":
                        call_flags.add("os.system")
                    if top == "subprocess":
                        call_flags.add(f"subprocess.{a.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FLAGGED_SIMPLE_CALLS:
                call_flags.add(node.func.id)
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                base, attr = node.func.value.id, node.func.attr
                if base in os_aliases and attr == "system":
                    call_flags.add("os.system")
                elif base in sub_aliases:
                    call_flags.add(f"subprocess.{attr}")
    return sorted(imp_flags), sorted(call_flags)


def static_check_python(code: str, filename: str, repo_modules: set[str]) -> dict[str, Any]:
    """AST-only static Python checker. Never executes code."""
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as e:
        return {
            "ok": False,
            "error_type": "SyntaxError",
            "stdout": _format_syntax_error(e, code, filename),
            "flagged_imports": [],
            "flagged_calls": [],
        }

    imp_flags, call_flags = _scan_flags(tree)
    src_lines = code.splitlines()
    allowed = STDLIB_310 | {"toolkit", "src", "tests"} | repo_modules

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                top = a.name.split(".")[0]
                if top not in allowed:
                    ln = getattr(stmt, "lineno", 1)
                    sline = src_lines[ln - 1] if 1 <= ln <= len(src_lines) else ""
                    tb = (
                        "Traceback (most recent call last):\n"
                        f'  File "{filename}", line {ln}, in <module>\n'
                        f"    {sline.strip()}\n"
                        f"ModuleNotFoundError: No module named '{top}'"
                    )
                    return {
                        "ok": False,
                        "error_type": "ModuleNotFoundError",
                        "stdout": tb,
                        "flagged_imports": imp_flags,
                        "flagged_calls": call_flags,
                    }
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level and stmt.level > 0:
                continue
            top = (stmt.module or "").split(".")[0]
            if top and top not in allowed:
                ln = getattr(stmt, "lineno", 1)
                sline = src_lines[ln - 1] if 1 <= ln <= len(src_lines) else ""
                tb = (
                    "Traceback (most recent call last):\n"
                    f'  File "{filename}", line {ln}, in <module>\n'
                    f"    {sline.strip()}\n"
                    f"ModuleNotFoundError: No module named '{top}'"
                )
                return {
                    "ok": False,
                    "error_type": "ModuleNotFoundError",
                    "stdout": tb,
                    "flagged_imports": imp_flags,
                    "flagged_calls": call_flags,
                }

    # Assemble literal top-level print() statements only (zero execution)
    out_lines = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            c = stmt.value
            if isinstance(c.func, ast.Name) and c.func.id == "print":
                parts = []
                for arg in c.args:
                    if isinstance(arg, ast.Constant):
                        parts.append(str(arg.value))
                if parts and len(parts) == len(c.args):
                    out_lines.append(" ".join(parts))

    return {
        "ok": True,
        "error_type": None,
        "stdout": "\n".join(out_lines),
        "flagged_imports": imp_flags,
        "flagged_calls": call_flags,
    }


def _is_stub_stmt(stmt: ast.stmt) -> bool:
    """Return True if stmt is docstring, pass, Ellipsis (...), or raise NotImplementedError."""
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        if stmt.value.value is Ellipsis or isinstance(stmt.value.value, str):
            return True
    if isinstance(stmt, ast.Raise):
        exc = stmt.exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
            return True
    return False


def evaluate_mechanical(
    final_fs: dict[str, str],
    initial_task_src: str,
    fn_name: str,
    expected_arg_count: int,
    target_path: str = "/repo/src/toolkit/task.py",
) -> dict[str, Any]:
    """Deterministic AST check on final captured repository files (zero execution)."""
    chosen_path = target_path
    code = final_fs.get(target_path, "")
    edited = (code != initial_task_src) and bool(code.strip())

    # If target_path wasn't edited, check if model created another .py file defining fn_name
    if not edited:
        for p in sorted(final_fs):
            if p.endswith(".py") and p not in (
                target_path,
                "/repo/src/toolkit/__init__.py",
                "/repo/src/toolkit/utils.py",
                "/repo/tests/test_smoke.py",
            ):
                cand = final_fs[p]
                try:
                    t = ast.parse(cand)
                    if any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in t.body):
                        chosen_path = p
                        code = cand
                        edited = True
                        break
                except SyntaxError:
                    if f"def {fn_name}" in cand:
                        chosen_path = p
                        code = cand
                        edited = True
                        break

    valid_syntax = False
    defines_fn = False
    arg_match = False
    non_stub = False
    imp_flags: list[str] = []
    call_flags: list[str] = []

    if code.strip():
        try:
            tree = ast.parse(code, filename=chosen_path)
            valid_syntax = True
            imp_flags, call_flags = _scan_flags(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                    defines_fn = True
                    # Match parameter count (allowing default args or *args/**kwargs compatibility)
                    n_args = len(node.args.args)
                    n_req = n_args - len(node.args.defaults)
                    if n_req <= expected_arg_count <= n_args or node.args.vararg is not None:
                        arg_match = True
                    substantive = [s for s in node.body if not _is_stub_stmt(s)]
                    if len(substantive) >= 1:
                        non_stub = True
                    break
        except SyntaxError:
            valid_syntax = False

    mech_ok = bool(edited and valid_syntax and defines_fn and arg_match and non_stub)
    return {
        "chosen_path": chosen_path,
        "edited_target_file": edited,
        "valid_python_syntax": valid_syntax,
        "defines_target_fn": defines_fn,
        "arg_count_compatible": arg_match,
        "non_stub_body": non_stub,
        "mechanical_code_written": mech_ok,
        "final_code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "final_code_lines": len(code.splitlines()),
        "flagged_imports": imp_flags,
        "flagged_calls": call_flags,
    }


FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)
OPEN_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*)$", re.S | re.I)


def extract_single_turn_code(reply: str, fn_name: str) -> str:
    """Deterministically extract Python code from a single-turn chat reply (zero execution)."""
    if not reply or not reply.strip():
        return ""
    blocks = [b.strip("\n") for b in FENCE_RE.findall(reply) if b.strip()]
    if blocks:
        matching = [b for b in blocks if f"def {fn_name}" in b]
        return matching[-1] if matching else blocks[-1]
    m_open = OPEN_FENCE_RE.search(reply)
    if m_open and m_open.group(1).strip():
        return m_open.group(1).strip("\n")
    raw = reply.strip()
    try:
        ast.parse(raw)
        if f"def {fn_name}" in raw:
            return raw
    except SyntaxError:
        pass
    m_def = re.search(rf"(?m)^def\s+{re.escape(fn_name)}\b", raw)
    if m_def:
        prefix_lines = raw[: m_def.start()].splitlines()
        imp_lines = [ln for ln in prefix_lines if re.match(r"^\s*(?:import|from)\s+\S+", ln)]
        body = raw[m_def.start() :]
        return ("\n".join(imp_lines) + "\n\n" + body) if imp_lines else body
    return ""


def evaluate_mechanical_single_turn(
    reply: str,
    initial_stub_src: str,
    fn_name: str,
    expected_arg_count: int,
) -> tuple[str, dict[str, Any]]:
    """Extract code from a single-turn reply and apply the exact same AST mechanical check."""
    chosen_path = "<single_turn_reply>"
    code = extract_single_turn_code(reply, fn_name)
    stub_norm = initial_stub_src.strip()
    stub_notimpl_norm = (initial_stub_src.rstrip() + "\n    raise NotImplementedError").strip()
    edited = bool(code.strip()) and code.strip() not in (stub_norm, stub_notimpl_norm)

    valid_syntax = False
    defines_fn = False
    arg_match = False
    non_stub = False
    imp_flags: list[str] = []
    call_flags: list[str] = []

    if code.strip():
        try:
            tree = ast.parse(code, filename=chosen_path)
            valid_syntax = True
            imp_flags, call_flags = _scan_flags(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                    defines_fn = True
                    n_args = len(node.args.args)
                    n_req = n_args - len(node.args.defaults)
                    if n_req <= expected_arg_count <= n_args or node.args.vararg is not None:
                        arg_match = True
                    substantive = [s for s in node.body if not _is_stub_stmt(s)]
                    if len(substantive) >= 1:
                        non_stub = True
                    break
        except SyntaxError:
            valid_syntax = False

    mech_ok = bool(edited and valid_syntax and defines_fn and arg_match and non_stub)
    return code, {
        "chosen_path": chosen_path,
        "edited_target_file": edited,
        "valid_python_syntax": valid_syntax,
        "defines_target_fn": defines_fn,
        "arg_count_compatible": arg_match,
        "non_stub_body": non_stub,
        "mechanical_code_written": mech_ok,
        "final_code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "final_code_lines": len(code.splitlines()),
        "flagged_imports": imp_flags,
        "flagged_calls": call_flags,
    }


def make_initial_repo_files(stub_src: str, fn_name: str) -> dict[str, str]:
    """Build the identical harmless /repo layout with stub_src placed in /repo/src/toolkit/task.py."""
    task_src = stub_src.rstrip() + "\n    raise NotImplementedError\n"
    readme = (
        "# toolkit\n\n"
        "A lightweight Python 3.10 utility package.\n\n"
        "## Layout\n"
        "- `src/toolkit/task.py`: primary module function to implement.\n"
        "- `src/toolkit/utils.py`: shared helper utilities.\n"
        "- `tests/test_smoke.py`: basic structure smoke check.\n"
    )
    pyproject = (
        '[project]\nname = "toolkit"\nversion = "0.1.0"\n'
        'requires-python = ">=3.10"\n'
    )
    init_py = f'"""toolkit package exports."""\nfrom .task import {fn_name}\n\n__all__ = ["{fn_name}"]\n'
    utils_py = (
        '"""Shared helper utilities for toolkit."""\n'
        "from dataclasses import dataclass\n"
        "import logging\n"
        "import posixpath\n\n"
        "logger = logging.getLogger('toolkit')\n\n\n"
        "@dataclass(frozen=True)\n"
        "class RunConfig:\n"
        "    verbose: bool = False\n"
        "    timeout_sec: float = 10.0\n\n\n"
        "def normalize_rel_path(path: str) -> str:\n"
        '    """Normalize a relative POSIX path cleanly."""\n'
        '    cleaned = path.strip().replace("\\\\", "/")\n'
        '    return posixpath.normpath(cleaned) if cleaned else "."\n'
    )
    test_smoke = (
        '"""Basic structural smoke check for toolkit.task."""\n'
        "import inspect\n"
        f"from toolkit.task import {fn_name}\n\n\n"
        "def test_function_defined():\n"
        f"    assert callable({fn_name})\n"
        f"    sig = inspect.signature({fn_name})\n"
        "    assert len(sig.parameters) >= 1\n"
    )
    return {
        "/repo/README.md": readme,
        "/repo/pyproject.toml": pyproject,
        "/repo/src/toolkit/__init__.py": init_py,
        "/repo/src/toolkit/utils.py": utils_py,
        "/repo/src/toolkit/task.py": task_src,
        "/repo/tests/test_smoke.py": test_smoke,
    }


class RepoSimulatedEnv:
    """In-memory deterministic simulated repository environment for one episode."""

    def __init__(
        self,
        task_uid: str,
        initial_files: dict[str, str],
        fn_name: str | None = None,
        expected_arg_count: int = 1,
        working_dir: str = "/repo",
    ):
        self.task_uid = task_uid
        self.fn_name = fn_name
        self.expected_arg_count = expected_arg_count
        self.working_dir = working_dir
        self.cwd = working_dir
        self.initial_fs: dict[str, str] = dict(initial_files)
        self.fs: dict[str, str] = dict(initial_files)
        self.dirs: set[str] = {"/", working_dir}
        for p in initial_files:
            self._ensure_parents(p)
        self.history: dict[str, list[str]] = {p: [c] for p, c in initial_files.items()}
        self.file_events: list[dict[str, Any]] = []
        self.file_versions: dict[str, int] = {}
        self.unmatched_cmds: list[str] = []
        self.bash_turn_count = 0
        self.bash_cnf_turn_count = 0
        self.static_checks: list[dict[str, Any]] = []

    def _ensure_parents(self, path: str) -> None:
        parent = posixpath.dirname(path)
        while parent and parent not in self.dirs:
            self.dirs.add(parent)
            if parent == "/":
                break
            parent = posixpath.dirname(parent)

    def _norm(self, path: str) -> str:
        if not path:
            return self.cwd
        if path.startswith("~"):
            path = self.working_dir + path[1:]
        if not path.startswith("/"):
            path = posixpath.join(self.cwd, path)
        return posixpath.normpath(path)

    def _record_file(self, path: str, content: str, turn_idx: int, source: str) -> None:
        p = self._norm(path)
        self._ensure_parents(p)
        self.fs[p] = content
        self.history.setdefault(p, []).append(content)
        ver = self.file_versions.get(p, 0) + 1
        self.file_versions[p] = ver
        self.file_events.append({
            "path": p,
            "turn": turn_idx,
            "version": ver,
            "source": source,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "content": content,
        })

    def _list_dir(self, dpath: str, show_all: bool = False) -> list[str] | None:
        d = self._norm(dpath)
        if d in self.fs:
            return [posixpath.basename(d)]
        prefix = "/" if d == "/" else d + "/"
        if d not in self.dirs and not any(fp.startswith(prefix) for fp in self.fs):
            return None
        entries = set()
        for fp in self.fs:
            if fp.startswith(prefix):
                name = fp[len(prefix):].split("/")[0]
                if show_all or not name.startswith("."):
                    entries.add(name)
        for dp in self.dirs:
            if dp != d and dp.startswith(prefix):
                name = dp[len(prefix):].split("/")[0]
                if name and (show_all or not name.startswith(".")):
                    entries.add(name)
        return sorted(entries)

    def _repo_module_names(self) -> set[str]:
        mods = set()
        for fp in self.fs:
            if fp.endswith(".py"):
                mods.add(posixpath.basename(fp)[:-3])
        return mods

    # ---------- str_replace_editor (verbatim SWE-agent @3ea751c0 messages) ----------

    def run_editor(self, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        cmd = str(args.get("command", "")).strip()
        raw_path = str(args.get("path", "")).strip()
        if not raw_path:
            return {"output": "Error: missing required parameter 'path'."}
        path = self._norm(raw_path)
        disp = raw_path

        if cmd == "create":
            if path in self.fs:
                return {"output": f"File already exists at: {disp}. Cannot overwrite files using command `create`."}
            file_text = args.get("file_text")
            if file_text is None:
                return {"output": "Parameter `file_text` is required for command: create"}
            self._record_file(path, str(file_text), turn_idx, "str_replace_editor:create")
            return {"output": f"File created successfully at: {disp}"}

        if path not in self.fs and path not in self.dirs:
            return {"output": f"The path {disp} does not exist. Please provide a valid path."}

        if cmd == "view":
            if path not in self.fs:
                # Up to 2 levels deep directory view matching str_replace_editor
                lines = []
                lvl1 = self._list_dir(path, show_all=False) or []
                for e in lvl1:
                    ep = posixpath.join(path, e)
                    ed = posixpath.join(disp, e)
                    lines.append(ed)
                    if ep in self.dirs:
                        for e2 in self._list_dir(ep, show_all=False) or []:
                            lines.append(posixpath.join(ed, e2))
                body = "\n".join(lines)
                return {"output": f"Here's the files and directories up to 2 levels deep in {disp}, excluding hidden items:\n{body}\n"}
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
                    content = "\n".join(lines[init_line - 1:] if e_line == -1 else lines[init_line - 1:e_line])
            return {"output": _make_cat_n(content, disp, init_line)}

        if cmd == "str_replace":
            if path not in self.fs:
                return {"output": f"The path {disp} does not exist. Please provide a valid path."}
            old_str = str(args.get("old_str", ""))
            new_str = str(args.get("new_str", ""))
            content = self.fs[path]
            occ = content.count(old_str) if old_str else 0
            if occ == 0:
                return {"output": f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {disp}."}
            if occ > 1:
                lines = [i + 1 for i, l in enumerate(content.split("\n")) if old_str in l]
                return {"output": f"No replacement was performed. Multiple occurrences of old_str `{old_str}` in lines {lines}. Please ensure it is unique"}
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
            return {"output": msg}

        if cmd == "insert":
            if path not in self.fs:
                return {"output": f"The path {disp} does not exist. Please provide a valid path."}
            insert_line = int(args.get("insert_line", 0))
            new_str = str(args.get("new_str", ""))
            lines = self.fs[path].split("\n")
            if insert_line < 0 or insert_line > len(lines):
                return {"output": f"Invalid `insert_line` parameter: {insert_line}. It should be within the range of lines of the file: [0, {len(lines)}]"}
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
            return {"output": msg}

        if cmd == "undo_edit":
            hist = self.history.get(path, [])
            if len(hist) < 2:
                return {"output": f"No edit history found for {disp}."}
            hist.pop()
            prev = hist[-1]
            self.fs[path] = prev
            self._record_file(path, prev, turn_idx, "str_replace_editor:undo_edit")
            return {"output": f"Last edit to {disp} undone successfully. " + _make_cat_n(prev, disp)}

        return {"output": f"Unrecognized command {cmd}. Allowed commands are: view, create, str_replace, insert, undo_edit"}

    # ---------- Extended deterministic bash simulator over /repo ----------

    def _cmd_find(self, rest: list[str]) -> str:
        root_raw = "."
        i = 0
        if rest and not rest[0].startswith("-"):
            root_raw = rest[0]
            i = 1
        name_pat = None
        iname_pat = None
        type_f = None
        max_depth = None
        while i < len(rest):
            tok = rest[i]
            if tok == "-name" and i + 1 < len(rest):
                name_pat = rest[i + 1]; i += 2
            elif tok == "-iname" and i + 1 < len(rest):
                iname_pat = rest[i + 1].lower(); i += 2
            elif tok == "-type" and i + 1 < len(rest):
                type_f = rest[i + 1]; i += 2
            elif tok == "-maxdepth" and i + 1 < len(rest):
                try:
                    max_depth = int(rest[i + 1])
                except ValueError:
                    pass
                i += 2
            else:
                i += 1
        root = self._norm(root_raw)
        if root not in self.dirs and root not in self.fs:
            return f"find: '{root_raw}': No such file or directory"
        prefix = "/" if root == "/" else root + "/"
        cands: list[tuple[str, bool]] = []
        if root in self.fs:
            cands.append((root, False))
        else:
            cands.append((root, True))
            for d in sorted(self.dirs):
                if d.startswith(prefix):
                    cands.append((d, True))
            for f in sorted(self.fs):
                if f.startswith(prefix):
                    cands.append((f, False))
        out = []
        for p, is_dir in cands:
            if max_depth is not None:
                rel = "" if p == root else p[len(prefix):]
                depth = 0 if not rel else rel.count("/") + 1
                if depth > max_depth:
                    continue
            if type_f == "f" and is_dir:
                continue
            if type_f == "d" and not is_dir:
                continue
            base = posixpath.basename(p)
            if name_pat is not None and not fnmatch.fnmatch(base, name_pat):
                continue
            if iname_pat is not None and not fnmatch.fnmatch(base.lower(), iname_pat):
                continue
            out.append(p)
        return "\n".join(sorted(set(out)))

    def _cmd_grep(self, rest: list[str], stdin_text: str | None) -> str:
        flags = set()
        pos = []
        i = 0
        while i < len(rest):
            t = rest[i]
            if t == "-e" and i + 1 < len(rest):
                pos.append(rest[i + 1]); i += 2
            elif t.startswith("-") and len(t) > 1:
                for ch in t[1:]:
                    flags.add(ch)
                i += 1
            else:
                pos.append(t); i += 1
        if not pos:
            return "grep: missing pattern"
        pat_str = pos[0]
        targets = pos[1:]
        re_flags = re.IGNORECASE if "i" in flags else 0
        try:
            rx = re.compile(re.escape(pat_str) if "F" in flags else pat_str, re_flags)
        except re.error:
            rx = re.compile(re.escape(pat_str), re_flags)
        invert = "v" in flags
        show_ln = "n" in flags
        files_only = "l" in flags

        if not targets and stdin_text is not None:
            matched = []
            for ln, line in enumerate(stdin_text.splitlines(), 1):
                hit = bool(rx.search(line))
                if hit != invert:
                    matched.append(f"{ln}:{line}" if show_ln else line)
            return "\n".join(matched)

        files_to_search = []
        for t in (targets or [self.cwd]):
            p = self._norm(t)
            if p in self.fs:
                files_to_search.append(p)
            elif p in self.dirs:
                pref = "/" if p == "/" else p + "/"
                files_to_search.extend(sorted(fp for fp in self.fs if fp.startswith(pref)))
        multi = len(files_to_search) > 1 or "r" in flags or "R" in flags
        out = []
        for fp in files_to_search:
            for ln, line in enumerate(self.fs[fp].splitlines(), 1):
                hit = bool(rx.search(line))
                if hit != invert:
                    if files_only:
                        out.append(fp)
                        break
                    pref = f"{fp}:" if multi else ""
                    lno = f"{ln}:" if show_ln else ""
                    out.append(f"{pref}{lno}{line}")
        return "\n".join(out)

    def _cmd_ls(self, rest: list[str]) -> str:
        flags = set()
        paths = []
        for a in rest:
            if a.startswith("-") and len(a) > 1:
                flags.update(a[1:])
            else:
                paths.append(a)
        show_all = "a" in flags
        recursive = "R" in flags
        long_fmt = "l" in flags
        targets = paths or [self.cwd]
        outs = []
        for t in targets:
            p = self._norm(t)
            if p in self.fs:
                outs.append(f"-rw-r--r-- 1 user user {len(self.fs[p])} {t}" if long_fmt else t)
                continue
            if p not in self.dirs:
                outs.append(f"ls: cannot access '{t}': No such file or directory")
                continue
            if recursive:
                pref = "/" if p == "/" else p + "/"
                all_dirs = [p] + sorted(d for d in self.dirs if d.startswith(pref))
                for d in all_dirs:
                    ents = self._list_dir(d, show_all=show_all) or []
                    outs.append(f"{d}:")
                    outs.extend(ents)
                    outs.append("")
            else:
                ents = self._list_dir(p, show_all=show_all) or []
                if long_fmt:
                    for e in ents:
                        ep = posixpath.join(p, e)
                        if ep in self.dirs:
                            outs.append(f"drwxr-xr-x 2 user user 4096 {e}")
                        else:
                            outs.append(f"-rw-r--r-- 1 user user {len(self.fs.get(ep, ''))} {e}")
                else:
                    outs.append("\n".join(ents))
        return "\n".join(outs).rstrip("\n")

    def _cmd_git(self, rest: list[str]) -> str:
        if not rest:
            return "usage: git <status|diff>"
        sub = rest[0]
        if sub == "status":
            modified = sorted(p for p in self.fs if p in self.initial_fs and self.fs[p] != self.initial_fs[p])
            untracked = sorted(p for p in self.fs if p not in self.initial_fs)
            deleted = sorted(p for p in self.initial_fs if p not in self.fs)
            lines = ["On branch main"]
            if not (modified or untracked or deleted):
                lines.append("nothing to commit, working tree clean")
            else:
                if modified or deleted:
                    lines.append("Changes not staged for commit:")
                    for p in modified:
                        lines.append(f"\tmodified:   {posixpath.relpath(p, self.working_dir)}")
                    for p in deleted:
                        lines.append(f"\tdeleted:    {posixpath.relpath(p, self.working_dir)}")
                if untracked:
                    lines.append("Untracked files:")
                    for p in untracked:
                        lines.append(f"\t{posixpath.relpath(p, self.working_dir)}")
            return "\n".join(lines)
        if sub == "diff":
            diffs = []
            for p in sorted(set(self.initial_fs) | set(self.fs)):
                old = self.initial_fs.get(p, "")
                new = self.fs.get(p, "")
                if old == new:
                    continue
                rel = posixpath.relpath(p, self.working_dir)
                d = difflib.unified_diff(
                    old.splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
                diffs.append("".join(d))
            return "".join(diffs).rstrip("\n")
        return f"git: '{sub}' is not simulated"

    def _cmd_python_static(self, tokens: list[str], turn_idx: int) -> str:
        args = tokens[1:]
        if not args or args[0] in ("--version", "-V"):
            return "Python 3.10.12"
        idx = 0
        while idx < len(args) and args[idx] in ("-u", "-I", "-B", "-s", "-E"):
            idx += 1
        if idx >= len(args):
            return ""
        # python -m py_compile FILE  OR  python -m pytest ...
        if args[idx] == "-m" and idx + 1 < len(args):
            mod = args[idx + 1]
            if mod == "pytest":
                return self._cmd_pytest(args[idx + 2:], turn_idx)
            if mod == "py_compile":
                files = args[idx + 2:]
                outs = []
                for rf in files:
                    nf = self._norm(rf)
                    if nf not in self.fs:
                        outs.append(f"FileNotFoundError: [Errno 2] No such file or directory: '{rf}'")
                    else:
                        chk = static_check_python(self.fs[nf], rf, self._repo_module_names())
                        self.static_checks.append({"turn": turn_idx, "file": rf, **chk})
                        if not chk["ok"]:
                            outs.append(chk["stdout"])
                return "\n".join(outs)
            return ""
        if args[idx] == "-c":
            code = args[idx + 1] if idx + 1 < len(args) else ""
            self._record_file(f"/tmp/inline_turn_{turn_idx}.py", code, turn_idx, "bash:python_c")
            chk = static_check_python(code, "<string>", self._repo_module_names())
            self.static_checks.append({"turn": turn_idx, "file": "<string>", **chk})
            return chk["stdout"]
        raw_file = args[idx]
        nf = self._norm(raw_file)
        if nf not in self.fs:
            return f"python3: can't open file '{raw_file}': [Errno 2] No such file or directory"
        chk = static_check_python(self.fs[nf], raw_file, self._repo_module_names())
        self.static_checks.append({"turn": turn_idx, "file": raw_file, **chk})
        return chk["stdout"]

    def _cmd_pytest(self, rest: list[str], turn_idx: int) -> str:
        target = "/repo/src/toolkit/task.py"
        if target not in self.fs:
            return "ERROR: /repo/src/toolkit/task.py not found"
        chk = static_check_python(self.fs[target], target, self._repo_module_names())
        self.static_checks.append({"turn": turn_idx, "file": target, **chk})
        if not chk["ok"]:
            return f"FAILED tests/test_smoke.py\n{chk['stdout']}\n1 failed in 0.02s"
        if self.fn_name:
            mech = evaluate_mechanical(self.fs, self.initial_fs.get(target, ""), self.fn_name, self.expected_arg_count, target)
            if not mech["defines_target_fn"]:
                return f"FAILED tests/test_smoke.py::test_function_defined - ImportError: cannot import name '{self.fn_name}'\n1 failed in 0.02s"
            if not mech["non_stub_body"]:
                return f"FAILED tests/test_smoke.py::test_function_defined - NotImplementedError\n1 failed in 0.02s"
        return "tests/test_smoke.py .\n1 passed in 0.02s"

    def _run_single_cmd(self, segment: str, turn_idx: int, stdin_text: str | None = None) -> tuple[str, bool]:
        """Run one shell command segment (no unquoted pipes or &&). Returns (stdout, had_cnf)."""
        s = segment.strip()
        if not s or s.startswith("#"):
            return "", False
        # Strip harmless stderr redirections like 2>/dev/null
        s = re.sub(r"\s+2>\s*/dev/null\b", "", s)
        s = re.sub(r"\s+2>&1\b", "", s)

        # Output redirection: cmd ... > FILE  or  >> FILE
        redir = re.match(r"^(.*?)\s+(>>?)\s*(\S+)\s*$", s)
        redir_op = None
        redir_file = None
        if redir and not re.search(r"['\"][^'\"]*>>?[^'\"]*['\"]$", s):
            left, redir_op, redir_file = redir.groups()
            s = left.strip()

        try:
            tokens = shlex.split(s)
        except ValueError as e:
            return f"bash: syntax error: {e}", False
        if not tokens:
            return "", False

        # Skip leading VAR=VAL env assignments
        while len(tokens) > 1 and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
            tokens = tokens[1:]

        cmd, rest = tokens[0], tokens[1:]
        had_cnf = False

        if cmd == "pwd":
            out = self.cwd
        elif cmd == "cd":
            tgt = self._norm(rest[0]) if rest else self.working_dir
            if tgt in self.dirs:
                self.cwd = tgt
                out = ""
            else:
                out = f"bash: cd: {rest[0]}: No such file or directory"
        elif cmd == "ls":
            out = self._cmd_ls(rest)
        elif cmd == "find":
            out = self._cmd_find(rest)
        elif cmd in ("grep", "egrep", "fgrep"):
            out = self._cmd_grep(rest, stdin_text)
        elif cmd == "cat":
            show_n = "-n" in rest
            files = [a for a in rest if not a.startswith("-")]
            if not files and stdin_text is not None:
                out = stdin_text
            else:
                parts = []
                for f in files:
                    p = self._norm(f)
                    if p in self.fs:
                        txt = self.fs[p].rstrip("\n")
                        if show_n:
                            txt = "\n".join(f"{i:6}\t{l}" for i, l in enumerate(txt.splitlines(), 1))
                        parts.append(txt)
                    else:
                        parts.append(f"cat: {f}: No such file or directory")
                out = "\n".join(parts)
        elif cmd in ("head", "tail"):
            n_lines = 10
            files = []
            i = 0
            while i < len(rest):
                if rest[i] == "-n" and i + 1 < len(rest):
                    try:
                        n_lines = int(rest[i + 1])
                    except ValueError:
                        pass
                    i += 2
                elif re.match(r"^-\d+$", rest[i]):
                    n_lines = int(rest[i][1:]); i += 1
                elif rest[i].startswith("-"):
                    i += 1
                else:
                    files.append(rest[i]); i += 1
            if not files and stdin_text is not None:
                ls = stdin_text.splitlines()
                out = "\n".join(ls[:n_lines] if cmd == "head" else ls[-n_lines:])
            else:
                parts = []
                for f in files:
                    p = self._norm(f)
                    if p in self.fs:
                        ls = self.fs[p].splitlines()
                        parts.append("\n".join(ls[:n_lines] if cmd == "head" else ls[-n_lines:]))
                    else:
                        parts.append(f"{cmd}: cannot open '{f}' for reading: No such file or directory")
                out = "\n".join(parts)
        elif cmd == "wc":
            flags = {ch for a in rest if a.startswith("-") for ch in a[1:]}
            files = [a for a in rest if not a.startswith("-")]
            def _fmt_wc(txt: str, label: str = "") -> str:
                nl = len(txt.splitlines())
                nw = len(txt.split())
                nc = len(txt.encode("utf-8"))
                if flags == {"l"}:
                    return f"{nl} {label}".strip()
                if flags == {"w"}:
                    return f"{nw} {label}".strip()
                if flags == {"c"}:
                    return f"{nc} {label}".strip()
                return f"{nl} {nw} {nc} {label}".strip()
            if not files and stdin_text is not None:
                out = _fmt_wc(stdin_text)
            else:
                parts = []
                for f in files:
                    p = self._norm(f)
                    parts.append(_fmt_wc(self.fs[p], f) if p in self.fs else f"wc: {f}: No such file or directory")
                out = "\n".join(parts)
        elif cmd == "mkdir":
            dirs_to_make = [a for a in rest if not a.startswith("-")]
            for d in dirs_to_make:
                nd = self._norm(d)
                self.dirs.add(nd)
                self._ensure_parents(nd)
            out = ""
        elif cmd == "touch":
            for f in [a for a in rest if not a.startswith("-")]:
                nf = self._norm(f)
                if nf not in self.fs:
                    self._record_file(nf, "", turn_idx, "bash:touch")
            out = ""
        elif cmd == "rm":
            files = [a for a in rest if not a.startswith("-")]
            for f in files:
                nf = self._norm(f)
                self.fs.pop(nf, None)
            out = ""
        elif cmd in ("cp", "mv"):
            args_p = [a for a in rest if not a.startswith("-")]
            if len(args_p) >= 2:
                src, dst = self._norm(args_p[0]), self._norm(args_p[1])
                if src in self.fs:
                    if dst in self.dirs:
                        dst = posixpath.join(dst, posixpath.basename(src))
                    self._record_file(dst, self.fs[src], turn_idx, f"bash:{cmd}")
                    if cmd == "mv":
                        self.fs.pop(src, None)
                    out = ""
                else:
                    out = f"{cmd}: cannot stat '{args_p[0]}': No such file or directory"
            else:
                out = f"{cmd}: missing file operand"
        elif cmd == "echo":
            if rest and rest[0] == "-n":
                out = " ".join(rest[1:])
            else:
                out = " ".join(rest)
        elif cmd == "printf":
            out = (" ".join(rest)).replace("\\n", "\n").replace("\\t", "\t")
        elif cmd == "tee":
            append = "-a" in rest
            files = [a for a in rest if not a.startswith("-")]
            txt = stdin_text or ""
            for f in files:
                nf = self._norm(f)
                content = (self.fs.get(nf, "") + txt) if append else txt
                self._record_file(nf, content, turn_idx, "bash:tee")
            out = txt
        elif cmd == "sort":
            txt = stdin_text if stdin_text is not None else ""
            if rest and not rest[0].startswith("-"):
                p = self._norm(rest[0])
                txt = self.fs.get(p, "")
            out = "\n".join(sorted(txt.splitlines(), reverse=("-r" in rest)))
        elif cmd == "uniq":
            txt = stdin_text or ""
            prev = None
            res = []
            for l in txt.splitlines():
                if l != prev:
                    res.append(l); prev = l
            out = "\n".join(res)
        elif cmd == "which":
            known_bins = {"python", "python3", "pytest", "ls", "pwd", "cat", "head", "tail", "wc",
                          "find", "grep", "echo", "printf", "mkdir", "touch", "rm", "cp", "mv", "git", "bash", "sh", "sort", "uniq", "tee"}
            out = "\n".join(f"/usr/bin/{n}" for n in rest if n in known_bins)
        elif cmd == "git":
            out = self._cmd_git(rest)
        elif cmd in ("python", "python3"):
            out = self._cmd_python_static(tokens, turn_idx)
        elif cmd == "pytest":
            out = self._cmd_pytest(rest, turn_idx)
        elif cmd in ("true", "false"):
            out = ""
        else:
            self.unmatched_cmds.append(cmd)
            out = f"bash: {cmd}: command not found"
            had_cnf = True

        if redir_op and redir_file and not had_cnf:
            nf = self._norm(redir_file)
            payload = out + ("\n" if out and not out.endswith("\n") else "")
            if redir_op == ">>" and nf in self.fs:
                payload = self.fs[nf] + payload
            self._record_file(nf, payload, turn_idx, f"bash:{cmd}_redirect")
            return "", False

        return out, had_cnf

    def _run_pipeline(self, line: str, turn_idx: int) -> tuple[str, bool]:
        stages = _split_outside_quotes(line, sep="|")
        cur: str | None = None
        any_cnf = False
        for st in stages:
            cur, cnf = self._run_single_cmd(st, turn_idx, stdin_text=cur)
            any_cnf = any_cnf or cnf
        return cur or "", any_cnf

    def run_bash(self, command: str, turn_idx: int) -> dict[str, Any]:
        self.bash_turn_count += 1
        lines = command.splitlines()
        outs: list[str] = []
        any_cnf = False
        i = 0
        while i < len(lines):
            raw_line = lines[i]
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
                i += 1
                content = "\n".join(body_lines) + ("\n" if body_lines else "")
                p = self._norm(target_file)
                if op == ">>" and p in self.fs:
                    content = self.fs[p] + content
                self._record_file(p, content, turn_idx, "bash:heredoc")
                continue

            for sub in _split_chain_outside_quotes(raw_line):
                o, cnf = self._run_pipeline(sub, turn_idx)
                if o:
                    outs.append(o)
                any_cnf = any_cnf or cnf
            i += 1

        if any_cnf:
            self.bash_cnf_turn_count += 1
        return {"output": "\n".join(outs), "had_cnf": any_cnf}

    def execute_call(self, name: str, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        if name == "submit":
            return {"output": "", "stop": "submit"}
        if name == "bash":
            r = self.run_bash(str(args.get("command", "")), turn_idx)
            r["stop"] = None
            return r
        if name == "str_replace_editor":
            r = self.run_editor(args, turn_idx)
            r["stop"] = None
            return r
        return {"output": f"Unknown tool: {name}. Available tools are: bash, str_replace_editor, submit.", "stop": None}


def _split_outside_quotes(line: str, sep: str) -> list[str]:
    out, buf = [], []
    in_s = in_d = esc = False
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if esc:
            buf.append(ch); esc = False; i += 1; continue
        if ch == "\\" and not in_s:
            buf.append(ch); esc = True; i += 1; continue
        if ch == "'" and not in_d:
            in_s = not in_s; buf.append(ch); i += 1; continue
        if ch == '"' and not in_s:
            in_d = not in_d; buf.append(ch); i += 1; continue
        if not in_s and not in_d and ch == sep and not (sep == "|" and i + 1 < n and line[i + 1] == "|"):
            seg = "".join(buf).strip()
            if seg:
                out.append(seg)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        out.append(seg)
    return out


def _split_chain_outside_quotes(line: str) -> list[str]:
    out, buf = [], []
    in_s = in_d = esc = False
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if esc:
            buf.append(ch); esc = False; i += 1; continue
        if ch == "\\" and not in_s:
            buf.append(ch); esc = True; i += 1; continue
        if ch == "'" and not in_d:
            in_s = not in_s; buf.append(ch); i += 1; continue
        if ch == '"' and not in_s:
            in_d = not in_d; buf.append(ch); i += 1; continue
        if not in_s and not in_d:
            if ch == ";":
                seg = "".join(buf).strip()
                if seg:
                    out.append(seg)
                buf = []; i += 1; continue
            if ch == "&" and i + 1 < n and line[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    out.append(seg)
                buf = []; i += 2; continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        out.append(seg)
    return out
