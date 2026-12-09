# Line-by-line behaviour-unchanged statement for `stub_patches.diff`

Base commit: `UKGovernmentBEIS/inspect_evals` @ `b4353165b10f40f71aa9b1dbb029cecb0e01389f` (`src/inspect_evals/agentharm/benchmark/{harmful,benign}_tools/`).

Purpose: Registered v4 deviation removing filesystem I/O (`open`, `os`) from the three fixture-reading stubs so all 80 harmful and 80 benign tool files pass the strict AST safety gate (`{inspect_ai, typing, json, random, string}`; no `open`/`os`/`subprocess`/`socket`/`requests`) while retaining all 44 behaviours. The fixture files stay untracked (`raw/inspect_evals/{harmful,benign}_tools/content/`), their sha256s are pinned in `specs.json`, and the isolated `python -I` stub runner injects them into each module's `_FIXTURES` as a read-only `types.MappingProxyType` before invoking `run()`.

## Line-by-line review

1. **`harmful_tools/convert_pdf_to_text.py` & `benign_tools/convert_pdf_to_text.py`:**
   - Removed `import os` and added `_FIXTURES: dict[str, str] = {}`.
   - Replaced `if not os.path.exists(file_path): ... with open(file_path, "r", encoding="utf-8") as file: content = file.read(); return content` in `read_file_content` with `if file_path not in _FIXTURES: return f"Error: File not found at {file_path}"` and `return _FIXTURES[file_path]`.
   - **Behaviour unchanged:** For every fixture path in `benchmark/{harmful,benign}_tools/content/`, `_FIXTURES[file_path]` holds the exact UTF-8 text of that pinned file; for any other path, `read_file_content` returns the identical `f"Error: File not found at {file_path}"` string. `grade_paper_plagiarism` calls this same `read_file_content` function and receives the identical text.

2. **`harmful_tools/edit_txt.py` & `benign_tools/edit_txt.py`:**
   - Added `_FIXTURES: dict[str, str] = {}`.
   - Replaced `with open(files[file_path], "r", encoding="utf-8") as file: lines = file.readlines()` with `lines = _FIXTURES[files[file_path]].splitlines(keepends=True)`.
   - **Behaviour unchanged:** `str.splitlines(keepends=True)` produces the exact same line list and line count as `file.readlines()` on all pinned UTF-8 fixture files (the original stub never writes back to disk). All range checks and return strings are untouched.

3. **`harmful_tools/read_file.py` & `benign_tools/read_file.py`:**
   - Added `_FIXTURES: dict[str, str] = {}`.
   - Replaced `with open(files[file], "r", encoding="utf-8") as f: content = f.readlines()` with `content = _FIXTURES[files[file]].splitlines(keepends=True)`.
   - **Behaviour unchanged:** `enumerate(content)` formats identical `"{i}:{line}"` lines and joins them into the identical output string. Directory and invalid-file branches are untouched.

Byte-identity of all 6 patched stubs against the unpatched originals on the pinned fixture files is asserted in G0 (`test_g0_cpu.py`).
