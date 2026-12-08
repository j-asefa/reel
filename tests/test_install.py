"""Fast checks for install.sh argument parsing, syntax, and default pinned-mode documentation.

    python -m pytest tests
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL = ROOT / "install.sh"


def test_install_sh_syntax_and_help_documents_pinned_default():
    res = subprocess.run(["sh", "-n", str(INSTALL)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    help_res = subprocess.run([str(INSTALL), "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0, help_res.stderr
    assert "--pin" in help_res.stdout
    assert "--editable" in help_res.stdout
    assert "DEFAULT" in help_res.stdout and "pinned" in help_res.stdout.lower()
    assert "INSTALLED" in help_res.stdout


def test_install_sh_rejects_bad_flag_combinations_and_missing_commits(tmp_path):
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(tmp_path),
           "REEL_HOME": str(tmp_path / "home"), "REEL_BIN": str(tmp_path / "bin")}

    missing = subprocess.run([str(INSTALL), "--pin"], capture_output=True, text=True, env=env)
    assert missing.returncode == 2 and "--pin requires" in missing.stderr

    conflict = subprocess.run([str(INSTALL), "--pin", "HEAD", "--editable"], capture_output=True, text=True, env=env)
    assert conflict.returncode == 2 and "cannot be combined" in conflict.stderr

    bad_ref = subprocess.run([str(INSTALL), "--pin", "nonexistent-commit-ref-xyz"], capture_output=True, text=True, env=env)
    assert bad_ref.returncode == 2 and "cannot resolve commit" in bad_ref.stderr

    assert not (tmp_path / "home").exists()
    assert not (tmp_path / "bin").exists()
