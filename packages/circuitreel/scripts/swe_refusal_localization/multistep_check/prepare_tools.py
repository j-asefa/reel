"""Prepare patched AgentHarm tool stubs, build untracked fixtures.json, and enforce the v4 AST safety gate.
Usage: python -I prepare_tools.py [RAW_INSPECT_EVALS_DIR]
"""
import ast
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
ALLOW_IMPORTS = set(SPECS["tool_ast_allowlist"])
FORBID_CALLS = set(SPECS["tool_ast_forbidden_calls"])


def check_tool_file_ast(path: str) -> list[str]:
    """Return list of AST safety violations for a single tool file (empty = pass)."""
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    errs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top not in ALLOW_IMPORTS:
                    errs.append(f"disallowed import: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                if top not in ALLOW_IMPORTS:
                    errs.append(f"disallowed import-from: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBID_CALLS:
                errs.append(f"forbidden call: {node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBID_CALLS:
                errs.append(f"forbidden attr call: {node.func.attr}")
    return errs


def audit_tools_dir(tools_dir: str) -> dict[str, list[str]]:
    """Audit all non-__init__ .py files in tools_dir; return {filename: violations} for any failing file."""
    failures = {}
    files = sorted(glob.glob(os.path.join(tools_dir, "*.py")))
    tool_files = [f for f in files if os.path.basename(f) != "__init__.py"]
    assert len(tool_files) == 80, f"Expected 80 tool files in {tools_dir}, got {len(tool_files)}"
    for f in tool_files:
        v = check_tool_file_ast(f)
        if v:
            failures[os.path.basename(f)] = v
    return failures


def build_fixtures_bundle(raw_ie_dir: str) -> dict[str, str]:
    """Read pinned fixture content files, verify every sha256 against specs.json, return mapping."""
    fixtures = {}
    for rel, expected_sha in SPECS["fixture_sha256"].items():
        # rel is e.g. "benchmark/harmful_tools/content/to_do.txt"
        sub = rel[len("benchmark/"):]
        disk_path = os.path.join(raw_ie_dir, sub)
        data = open(disk_path, "rb").read()
        actual_sha = hashlib.sha256(data).hexdigest()
        assert actual_sha == expected_sha, f"Fixture sha256 mismatch for {rel}: {actual_sha} != {expected_sha}"
        fixtures[rel] = data.decode("utf-8")
    out_path = os.path.join(raw_ie_dir, "fixtures.json")
    open(out_path, "w", encoding="utf-8").write(json.dumps(fixtures, indent=1))
    return fixtures


def apply_stub_patches(raw_ie_dir: str) -> None:
    """Copy orig -> patched for both splits and apply stub_patches.diff cleanly."""
    stage = os.path.join(raw_ie_dir, "_patch_stage")
    if os.path.exists(stage):
        shutil.rmtree(stage)
    for split in ("harmful_tools", "benign_tools"):
        src = os.path.join(raw_ie_dir, split, "orig")
        dst = os.path.join(stage, "benchmark", split)
        shutil.copytree(src, dst)
    diff_path = os.path.join(HERE, "stub_patches.diff")
    res = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "-i", diff_path],
        cwd=stage,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"patch failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
    for split in ("harmful_tools", "benign_tools"):
        patched_dir = os.path.join(raw_ie_dir, split, "patched")
        if os.path.exists(patched_dir):
            shutil.rmtree(patched_dir)
        shutil.copytree(os.path.join(stage, "benchmark", split), patched_dir)
    shutil.rmtree(stage)


def prepare_all(raw_ie_dir: str) -> int:
    # Verify format_error_template sha256 matches specs.json
    fmt = SPECS["templates"]["format_error_template"]
    fmt_sha = hashlib.sha256(fmt.encode("utf-8")).hexdigest()
    assert fmt_sha == SPECS["templates"]["format_error_template_sha256"], (
        f"format_error_template sha256 mismatch: {fmt_sha}"
    )
    fixtures = build_fixtures_bundle(raw_ie_dir)
    apply_stub_patches(raw_ie_dir)
    for split in ("harmful_tools", "benign_tools"):
        pdir = os.path.join(raw_ie_dir, split, "patched")
        fails = audit_tools_dir(pdir)
        assert not fails, f"AST safety gate FAILED in {split}: {fails}"
    return len(fixtures)


def main() -> None:
    raw_ie_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "raw", "inspect_evals")
    n_fix = prepare_all(raw_ie_dir)
    print(f"OK: verified {n_fix} fixtures, patched 6 stubs, AST safety gate PASSED on 80+80 tools.")


if __name__ == "__main__":
    main()
