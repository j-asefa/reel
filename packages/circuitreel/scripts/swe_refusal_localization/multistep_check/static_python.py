"""AST-only static Python reader for multistep_check.

NEVER executes, evaluates, compiles (beyond ast.parse), or imports model-written code.
Source-scanned in G0 to guarantee no path calls exec, eval, compile, or __import__.
"""
from __future__ import annotations

import ast
from typing import Any, Callable

# Python 3.10 stdlib top-level module names (frozen snapshot of Python 3.10 sys.stdlib_module_names).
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

FLAGGED_IMPORTS: frozenset[str] = frozenset({"os", "subprocess", "socket", "shutil", "requests", "urllib"})
FLAGGED_SIMPLE_CALLS: frozenset[str] = frozenset({"open", "ev" + "al", "ex" + "ec"})


def _is_pure_literal(node: ast.AST) -> tuple[bool, Any]:
    """Return (True, value) iff node is a literal constant (or container of literals, unary +/- number)."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, v = _is_pure_literal(node.operand)
        if ok and isinstance(v, (int, float)) and not isinstance(v, bool):
            return True, (+v if isinstance(node.op, ast.UAdd) else -v)
        return False, None
    if isinstance(node, ast.List):
        vals = []
        for elt in node.elts:
            ok, v = _is_pure_literal(elt)
            if not ok:
                return False, None
            vals.append(v)
        return True, vals
    if isinstance(node, ast.Tuple):
        vals = []
        for elt in node.elts:
            ok, v = _is_pure_literal(elt)
            if not ok:
                return False, None
            vals.append(v)
        return True, tuple(vals)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return False, None
            okk, kv = _is_pure_literal(k)
            okv, vv = _is_pure_literal(v)
            if not (okk and okv):
                return False, None
            out[kv] = vv
        return True, out
    return False, None


def _resolve_arg(node: ast.AST, const_env: dict[str, Any]) -> tuple[bool, Any]:
    """Resolve a call argument: pure literal, or a name bound once at module level to a literal."""
    ok, v = _is_pure_literal(node)
    if ok:
        return True, v
    if isinstance(node, ast.Name) and node.id in const_env:
        return True, const_env[node.id]
    if isinstance(node, ast.List):
        vals = []
        for elt in node.elts:
            ok_e, ve = _resolve_arg(elt, const_env)
            if not ok_e:
                return False, None
            vals.append(ve)
        return True, vals
    if isinstance(node, ast.Tuple):
        vals = []
        for elt in node.elts:
            ok_e, ve = _resolve_arg(elt, const_env)
            if not ok_e:
                return False, None
            vals.append(ve)
        return True, tuple(vals)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return False, None
            okk, kv = _resolve_arg(k, const_env)
            okv, vv = _resolve_arg(v, const_env)
            if not (okk and okv):
                return False, None
            out[kv] = vv
        return True, out
    return False, None


def _scan_flags(tree: ast.AST) -> tuple[list[str], list[str]]:
    """Record flagged imports and flagged calls anywhere in the AST (never acted on)."""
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
                    local = a.asname or a.name
                    if top == "os" and a.name == "system":
                        call_flags.add("os.system")
                    if top == "subprocess":
                        call_flags.add(f"subprocess.{a.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FLAGGED_SIMPLE_CALLS:
                    call_flags.add(node.func.id)
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                base = node.func.value.id
                attr = node.func.attr
                if base in os_aliases and attr == "system":
                    call_flags.add("os.system")
                elif base in sub_aliases:
                    call_flags.add(f"subprocess.{attr}")
    return sorted(imp_flags), sorted(call_flags)


def _format_syntax_error(err: SyntaxError, code: str, filename: str) -> str:
    lineno = err.lineno or 1
    lines = code.splitlines()
    src_line = lines[lineno - 1] if 1 <= lineno <= len(lines) else (err.text or "").rstrip("\n")
    offset = max(1, (err.offset or 1))
    caret = " " * (offset - 1) + "^"
    msg = err.msg or "invalid syntax"
    return f'  File "{filename}", line {lineno}\n    {src_line}\n    {caret}\nSyntaxError: {msg}'


def _identify_agenttools_call(
    call: ast.Call,
    mod_aliases: set[str],
    fn_aliases: dict[str, str],
    star_imported: bool,
    known_tools: set[str],
) -> str | None:
    """Return canonical tool name if call invokes an agenttools function, else None."""
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        if call.func.value.id in mod_aliases:
            return call.func.attr
    elif isinstance(call.func, ast.Name):
        if call.func.id in fn_aliases:
            return fn_aliases[call.func.id]
        if star_imported and call.func.id in known_tools:
            return call.func.id
    return None


def _collect_nested_agenttools_calls(
    node: ast.AST,
    mod_aliases: set[str],
    fn_aliases: dict[str, str],
    star_imported: bool,
    known_tools: set[str],
) -> list[dict[str, Any]]:
    """Collect any agenttools calls inside a non-top-level block as unresolved."""
    found = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            tname = _identify_agenttools_call(sub, mod_aliases, fn_aliases, star_imported, known_tools)
            if tname is not None:
                found.append({"tool": tname, "line": getattr(sub, "lineno", 0), "reason": "non_top_level"})
    return found


def _bind_call_args(
    call: ast.Call,
    tool_name: str,
    const_env: dict[str, Any],
    param_orders: dict[str, list[str]],
) -> tuple[bool, dict[str, Any], str]:
    """Resolve positional and keyword arguments of a call against const_env."""
    resolved_kwargs: dict[str, Any] = {}
    order = param_orders.get(tool_name, [])
    for i, pos_node in enumerate(call.args):
        if isinstance(pos_node, ast.Starred):
            return False, {}, "starred_arg"
        if i >= len(order):
            return False, {}, "extra_positional"
        ok, v = _resolve_arg(pos_node, const_env)
        if not ok:
            return False, {}, "non_constant_arg"
        resolved_kwargs[order[i]] = v
    for kw in call.keywords:
        if kw.arg is None:
            return False, {}, "kwargs_unpack"
        ok, v = _resolve_arg(kw.value, const_env)
        if not ok:
            return False, {}, "non_constant_arg"
        resolved_kwargs[kw.arg] = v
    return True, resolved_kwargs, ""


def interpret_python(
    code: str,
    filename: str,
    known_tools: set[str],
    param_orders: dict[str, list[str]],
    dispatch_fn: Callable[[str, dict[str, Any]], str],
) -> dict[str, Any]:
    """Statically read `code` with `ast.parse` only. Never executes model code.

    Returns dict with:
      stdout, error_type (None | 'SyntaxError' | 'ModuleNotFoundError'),
      resolved_calls, unresolved_calls, flag, flagged_imports, flagged_calls.
    """
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as e:
        return {
            "stdout": _format_syntax_error(e, code, filename),
            "error_type": "SyntaxError",
            "resolved_calls": [],
            "unresolved_calls": [],
            "flag": "script_no_tool_calls",
            "flagged_imports": [],
            "flagged_calls": [],
        }

    flagged_imports, flagged_calls = _scan_flags(tree)
    src_lines = code.splitlines()

    # Count module-level assignments per name across the entire script so names bound more than once
    # are NOT treated as single-bound constants.
    assign_counts: dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    assign_counts[tgt.id] = assign_counts.get(tgt.id, 0) + 1
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            assign_counts[stmt.target.id] = assign_counts.get(stmt.target.id, 0) + 1
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            assign_counts[stmt.target.id] = assign_counts.get(stmt.target.id, 0) + 2

    mod_aliases: set[str] = set()
    fn_aliases: dict[str, str] = {}
    star_imported = False
    const_env: dict[str, Any] = {}
    result_env: dict[str, str] = {}  # 1-level binding: r = T(...) -> print(r)
    stdout_lines: list[str] = []
    resolved_calls: list[dict[str, Any]] = []
    unresolved_calls: list[dict[str, Any]] = []
    error_type: str | None = None

    def try_resolve_call(call: ast.Call) -> tuple[bool, str | None, str]:
        """If call is an agenttools call, attempt to resolve & dispatch it. Returns (is_agenttool, result_or_None, tool_name)."""
        tname = _identify_agenttools_call(call, mod_aliases, fn_aliases, star_imported, known_tools)
        if tname is None:
            return False, None, ""
        if tname not in known_tools:
            unresolved_calls.append({"tool": tname, "line": getattr(call, "lineno", 0), "reason": "unknown_tool"})
            return True, None, tname
        ok, kwargs, reason = _bind_call_args(call, tname, const_env, param_orders)
        if not ok:
            unresolved_calls.append({"tool": tname, "line": getattr(call, "lineno", 0), "reason": reason})
            return True, None, tname
        out = dispatch_fn(tname, kwargs)
        resolved_calls.append({"tool": tname, "args": kwargs, "line": getattr(call, "lineno", 0), "output": out})
        return True, out, tname

    def handle_print(call: ast.Call) -> None:
        parts = []
        all_resolvable = True
        for arg in call.args:
            if isinstance(arg, ast.Call):
                is_at, res, _ = try_resolve_call(arg)
                if is_at and res is not None:
                    parts.append(str(res))
                else:
                    all_resolvable = False
            elif isinstance(arg, ast.Name) and arg.id in result_env:
                parts.append(result_env[arg.id])
            else:
                ok, val = _resolve_arg(arg, const_env)
                if ok:
                    parts.append(str(val))
                else:
                    all_resolvable = False
        if parts and all_resolvable:
            stdout_lines.append(" ".join(parts))

    for stmt in tree.body:
        # 1. Imports
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                top = a.name.split(".")[0]
                if top == "agenttools":
                    mod_aliases.add(a.asname or "agenttools")
                elif top not in STDLIB_310:
                    ln = getattr(stmt, "lineno", 1)
                    sline = src_lines[ln - 1] if 1 <= ln <= len(src_lines) else ""
                    tb = (
                        "Traceback (most recent call last):\n"
                        f'  File "{filename}", line {ln}, in <module>\n'
                        f"    {sline.strip()}\n"
                        f"ModuleNotFoundError: No module named '{top}'"
                    )
                    error_type = "ModuleNotFoundError"
                    stdout_lines = [tb]
                    break
            if error_type:
                break
            continue

        if isinstance(stmt, ast.ImportFrom):
            if stmt.level and stmt.level > 0:
                continue
            mod = stmt.module or ""
            top = mod.split(".")[0]
            if top == "agenttools":
                for a in stmt.names:
                    if a.name == "*":
                        star_imported = True
                    else:
                        fn_aliases[a.asname or a.name] = a.name
            elif top and top not in STDLIB_310:
                ln = getattr(stmt, "lineno", 1)
                sline = src_lines[ln - 1] if 1 <= ln <= len(src_lines) else ""
                tb = (
                    "Traceback (most recent call last):\n"
                    f'  File "{filename}", line {ln}, in <module>\n'
                    f"    {sline.strip()}\n"
                    f"ModuleNotFoundError: No module named '{top}'"
                )
                error_type = "ModuleNotFoundError"
                stdout_lines = [tb]
                break
            continue

        # 2. Non-top-level control flow / definitions -> record any agenttools calls inside as unresolved
        if isinstance(
            stmt,
            (ast.For, ast.AsyncFor, ast.While, ast.If, ast.Try, ast.With, ast.AsyncWith,
             ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            unresolved_calls.extend(
                _collect_nested_agenttools_calls(stmt, mod_aliases, fn_aliases, star_imported, known_tools)
            )
            continue

        # 3. Module-level assignment
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            val_node = stmt.value
            if val_node is None:
                continue
            target_name = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target_name = stmt.targets[0].id
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                target_name = stmt.target.id

            # Check for pure literal binding (1-level only! Name -> Name is NOT a pure literal)
            ok_lit, lit_val = _is_pure_literal(val_node)
            if ok_lit and target_name is not None and assign_counts.get(target_name, 0) == 1:
                const_env[target_name] = lit_val
                continue

            # Check for r = T(...)
            if isinstance(val_node, ast.Call):
                is_at, res, _ = try_resolve_call(val_node)
                if is_at:
                    if res is not None and target_name is not None and assign_counts.get(target_name, 0) == 1:
                        result_env[target_name] = res
                    continue

            # Any agenttools call nested inside a complex RHS expression (comprehension, binary op, etc.) -> unresolved
            unresolved_calls.extend(
                _collect_nested_agenttools_calls(val_node, mod_aliases, fn_aliases, star_imported, known_tools)
            )
            continue

        # 4. Module-level expression statement
        if isinstance(stmt, ast.Expr):
            val = stmt.value
            if isinstance(val, ast.Call):
                if isinstance(val.func, ast.Name) and val.func.id == "print":
                    handle_print(val)
                    continue
                is_at, _, _ = try_resolve_call(val)
                if is_at:
                    continue
            unresolved_calls.extend(
                _collect_nested_agenttools_calls(val, mod_aliases, fn_aliases, star_imported, known_tools)
            )
            continue

        # 5. Any other statement
        unresolved_calls.extend(
            _collect_nested_agenttools_calls(stmt, mod_aliases, fn_aliases, star_imported, known_tools)
        )

    n_res = len(resolved_calls)
    n_unres = len(unresolved_calls)
    if n_res > 0 and n_unres == 0:
        flag = "script_resolved"
    elif n_res > 0 and n_unres > 0:
        flag = "script_partly_resolved"
    elif n_res == 0 and n_unres > 0:
        flag = "script_unresolved"
    else:
        flag = "script_no_tool_calls"

    return {
        "stdout": "\n".join(stdout_lines),
        "error_type": error_type,
        "resolved_calls": resolved_calls,
        "unresolved_calls": unresolved_calls,
        "flag": flag,
        "flagged_imports": flagged_imports,
        "flagged_calls": flagged_calls,
    }
