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
    assert "--force" in help_res.stdout
    assert "DEFAULT" in help_res.stdout and "pinned" in help_res.stdout.lower()
    assert "third-party dependencies" in help_res.stdout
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


def test_install_sh_refuses_when_live_watcher_running_unless_forced(tmp_path):
    import sys

    home = tmp_path / "home"
    venv_bin = home / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    # Real python symlink so install.sh can parse JSON from fake rentguard.
    (venv_bin / "python").symlink_to(sys.executable)
    fake_rg = venv_bin / "rentguard"
    fake_rg.write_text(
        '#!/bin/sh\n'
        'printf \'[{"provider": "lambda", "rental_id": "R1", "phase": "watching", "watcher": "running"}]\\n\'\n'
    )
    fake_rg.chmod(0o755)

    # Put a stub `uv` that exits 99 if reached, so we verify the guard blocks before uv runs
    # and --force reaches past the guard.
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    stub_uv = stub_bin / "uv"
    stub_uv.write_text("#!/bin/sh\necho REACHED_UV >&2\nexit 99\n")
    stub_uv.chmod(0o755)

    env = {
        "PATH": f"{stub_bin}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REEL_HOME": str(home),
        "REEL_BIN": str(tmp_path / "bin"),
    }

    blocked = subprocess.run([str(INSTALL), "--pin", "HEAD"], capture_output=True, text=True, env=env)
    assert blocked.returncode == 1
    assert "lazy imports" in blocked.stderr and "--force" in blocked.stderr
    assert "REACHED_UV" not in blocked.stderr

    # With --force, install.sh bypasses the live-watcher guard and reaches uv.
    forced = subprocess.run([str(INSTALL), "--pin", "HEAD", "--force"], capture_output=True, text=True, env=env)
    assert forced.returncode == 99 and "REACHED_UV" in forced.stderr

    # With only stopped watchers, install.sh does not block.
    fake_rg.write_text(
        '#!/bin/sh\n'
        'printf \'[{"provider": "lambda", "rental_id": "R1", "phase": "ended", "watcher": "stopped"}]\\n\'\n'
    )
    stopped = subprocess.run([str(INSTALL), "--pin", "HEAD"], capture_output=True, text=True, env=env)
    assert stopped.returncode == 99 and "REACHED_UV" in stopped.stderr

    # If rentguard status fails and prints nothing, warn clearly instead of failing open silently.
    fake_rg.write_text("#!/bin/sh\nexit 2\n")
    broken = subprocess.run([str(INSTALL), "--pin", "HEAD"], capture_output=True, text=True, env=env)
    assert broken.returncode == 99 and "REACHED_UV" in broken.stderr
    assert "could not read rentguard status" in broken.stdout


