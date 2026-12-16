"""Boundary tests for staged pre-launch smoke tests (`reel launch --smoke`) and unpinned rentguard blocking.

100% local CPU using the fake Hyperbolic HTTP/SSH fixture from test_hyperbolic.py; zero real rentals.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from reel import cli, launchjob, orchestrate, preflight, runs
from reel.index import Index

# Reuse the fake Hyperbolic API + fake SSH fixture from test_hyperbolic.py.
from test_hyperbolic import _wait, world  # noqa: F401


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_unmanaged_rg(path: Path, watch_dir: str) -> Path:
    return _write_exec(
        path,
        f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.1.0 (unmanaged)")
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    elif a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
print(json.dumps({{"directory": {watch_dir!r}, "phase": "watching"}}))
""",
    )


def _make_pinned_rg(home_dir: Path, watch_dir: str, sha: str = "77a50f0") -> Path:
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / "INSTALLED").write_text(f"commit={sha}0000\nshort_commit={sha}\nmode=pinned\n", encoding="utf-8")
    return _write_exec(
        home_dir / "bin" / "rentguard",
        f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("rentguard 0.1.0 (pinned {sha}, installed 2026-12-09T20:59:09Z)")
    sys.exit(0)
if "--help" in a:
    if a and a[0] == "start":
        print("usage: rentguard start --provider --rental --key --budget --max-minutes --rate --active-boot-grace --sync-source --sync-out --follow --hang-minutes --progress-path")
    elif a and a[0] == "attach":
        print("usage: rentguard attach --provider --name-prefix --every --until-gone --give-up-after --follow --key")
    sys.exit(0)
print(json.dumps({{"directory": {watch_dir!r}, "phase": "watching"}}))
""",
    )


# ------------------------------------------------------------------ Replay of 2026-12-10 Failure (1) & Failure (2)

def test_replay_domains_attempt1_missing_transitive_upload_blocks_on_import_check(world, monkeypatch, tmp_path):
    """Replay Failure (1): domains_job.sh -> run_domains_gpu.py -> rc_lib/causal_lib.py -> missing scale_score.py.

    Even when --no-smoke is passed (or no --smoke is given), the mandatory import-only check inside the staged
    bundle must catch the missing transitive upload and block spending with zero provider POSTs.
    """
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    repo = tmp_path / "repo"
    study = repo / "relapse_bypass"
    rc_dir = repo / "reemerge_causal"
    study.mkdir(parents=True)
    rc_dir.mkdir(parents=True)

    # Local repo checkout has scale_score.py beside causal_lib.py, so running in the repo checkout would pass.
    (rc_dir / "scale_score.py").write_text("SCORE = 1.0\n", encoding="utf-8")
    (rc_dir / "causal_lib.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "HERE = Path(__file__).resolve().parent\n"
        "sys.path.insert(0, str(HERE.parent / 'reemerge_causal'))\n"
        "import scale_score as SS\n"
        "def compute_em_svd_bases():\n    return {'U': [1.0]}\n",
        encoding="utf-8",
    )
    (study / "run_domains_gpu.py").write_text(
        "import causal_lib as CL\nprint(CL.compute_em_svd_bases())\n",
        encoding="utf-8",
    )
    (study / "domains_job.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'WD="$(cd "$(dirname "$0")" && pwd)"\n'
        'export PYTHONPATH="$WD/rc_lib:$WD"\n'
        'python3 "$WD/run_domains_gpu.py"\n',
        encoding="utf-8",
    )
    pins = study / "pins.txt"
    pins.write_text("torch==2.15.0\ndatasets==5.2.0\n", encoding="utf-8")

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(study / "domains_job.sh"), requirements=str(pins),
        probe="none", weights="none",
        no_smoke=True, no_smoke_reason="replaying attempt 1 import-only floor",
    )

    # Omit scale_score.py from --upload (exact Attempt 1 mistake).
    plan = orchestrate.launch(
        index, "attempt1-dry",
        uploads=[f"{rc_dir / 'causal_lib.py'}:rc_lib/causal_lib.py"],
        **common,
    ).plan
    pf = plan["preflight"]
    assert pf["ran"] is True
    assert pf["smoke"]["ok"] is False
    assert pf["smoke"]["status"] == "missing_module"
    assert any("scale_score" in b and "causal_lib.py" in b for b in pf["blocking"])
    # The out-of-bundle sys.path mutation in causal_lib.py is flagged as a warning, not silently passed.
    assert pf["smoke"]["import_check"]["sys_path_escapes"]
    assert any("sys.path" in w for w in pf["warnings"])

    with pytest.raises(runs.ReelError, match="scale_score"):
        orchestrate.launch(
            index, "attempt1-spend",
            uploads=[f"{rc_dir / 'causal_lib.py'}:rc_lib/causal_lib.py"],
            confirm_spend=True,
            **common,
        )
    assert world["state"]["posts"] == 0

    # Adding scale_score.py to --upload unblocks the import check cleanly.
    fixed_plan = orchestrate.launch(
        index, "attempt1-fixed",
        uploads=[
            f"{rc_dir / 'causal_lib.py'}:rc_lib/causal_lib.py",
            f"{rc_dir / 'scale_score.py'}:rc_lib/scale_score.py",
        ],
        **common,
    ).plan
    assert fixed_plan["preflight"]["blocking"] == []
    assert fixed_plan["preflight"]["smoke"]["ok"] is True
    assert fixed_plan["preflight"]["smoke"]["import_check"]["ok"] is True


def test_replay_domains_attempt2_broken_runner_path_blocks_on_declared_smoke(world, monkeypatch, tmp_path):
    """Replay Failure (2): runner has KeyError('U_em') on an untested path; declared --smoke catches and blocks it."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    study = tmp_path / "domains_attempt2"
    study.mkdir()
    (study / "causal_lib.py").write_text(
        "def compute_em_svd_bases():\n    return {'U': [1.0, 2.0]}\n",
        encoding="utf-8",
    )
    runner = study / "run_domains_gpu.py"
    runner.write_text(
        "import causal_lib as CL\n"
        "def build_projection():\n"
        "    em_svd = CL.compute_em_svd_bases()\n"
        "    return em_svd['U_em']  # Bug from Attempt 2: key is 'U'\n"
        "if __name__ == '__main__':\n"
        "    print(build_projection())\n",
        encoding="utf-8",
    )
    (study / "test_domains_smoke.py").write_text(
        "import run_domains_gpu as G\n"
        "assert G.build_projection() == [1.0, 2.0]\n"
        "print('smoke ok')\n",
        encoding="utf-8",
    )

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(runner), probe="none", weights="none", setup="true",
        smoke="python test_domains_smoke.py",
    )

    # Dry-run catches KeyError('U_em') and reports it in preflight.blocking + smoke.
    dry = orchestrate.launch(index, "attempt2-dry", **common)
    assert dry.started is False
    sm = dry.plan["preflight"]["smoke"]
    assert sm["ok"] is False and sm["status"] == "failed" and sm["exit_code"] == 1
    assert "KeyError" in sm["output_tail"] and "U_em" in sm["output_tail"]
    assert any("KeyError" in b or "smoke command failed" in b for b in dry.plan["preflight"]["blocking"])

    # Real launch refuses to rent with zero provider POSTs.
    with pytest.raises(runs.ReelError, match="smoke command failed"):
        orchestrate.launch(index, "attempt2-spend", confirm_spend=True, **common)
    assert world["state"]["posts"] == 0

    # Fix the bug ('U_em' -> 'U') and verify smoke now passes.
    runner.write_text(runner.read_text().replace("em_svd['U_em']", "em_svd['U']"), encoding="utf-8")
    fixed = orchestrate.launch(index, "attempt2-fixed", **common)
    assert fixed.plan["preflight"]["blocking"] == []
    assert fixed.plan["preflight"]["smoke"]["ok"] is True
    assert fixed.plan["preflight"]["smoke"]["exit_code"] == 0


# ------------------------------------------------------------------ Import check details, escape audit & timeouts

def test_import_check_handles_remote_pins_and_dynamic_imports(world, tmp_path):
    study = tmp_path / "dyn_study"
    study.mkdir()
    script = study / "entry.py"
    script.write_text(
        "import importlib\n"
        "import remote_only_pkg\n"
        "importlib.import_module('missing_literal_mod')\n"
        "def load_any(name):\n"
        "    return importlib.import_module(name)\n",
        encoding="utf-8",
    )
    index = Index()
    plan = orchestrate.launch(
        index, "dyn-check", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), pins=["remote-only-pkg==1.0.0"], probe="none",
        no_smoke=True, no_smoke_reason="static import check test",
    ).plan
    pf = plan["preflight"]
    ic = pf["smoke"]["import_check"]
    assert "remote_only_pkg" in ic["remote_only_imports"]
    assert any("missing_literal_mod" in b for b in pf["blocking"])
    assert not any("remote_only_pkg" in b for b in pf["blocking"])
    assert len(ic["dynamic_imports"]) == 1
    assert any("dynamic import" in w for w in pf["warnings"])


def test_smoke_import_escaping_bundle_blocks_even_on_exit_zero(world, monkeypatch, tmp_path):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    outside = tmp_path / "outside_repo"
    outside.mkdir()
    (outside / "unbundled_secret_mod.py").write_text("VAL = 42\n", encoding="utf-8")

    study = tmp_path / "escape_study"
    study.mkdir()
    script = study / "entry.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    (study / "smoke_escape.py").write_text(
        f"import sys\nsys.path.insert(0, {str(outside)!r})\nimport unbundled_secret_mod\nassert unbundled_secret_mod.VAL == 42\n",
        encoding="utf-8",
    )

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", setup="true",
        smoke="python smoke_escape.py",
    )
    dry = orchestrate.launch(index, "esc-dry", **common)
    sm = dry.plan["preflight"]["smoke"]
    assert sm["import_audit"] == "active"
    assert sm["exit_code"] == 0
    assert sm["ok"] is False and sm["status"] == "import_escape"
    assert any(e["module"] == "unbundled_secret_mod" for e in sm["import_escapes"])
    assert any("outside the staged bundle" in b for b in dry.plan["preflight"]["blocking"])

    with pytest.raises(runs.ReelError, match="outside the staged bundle"):
        orchestrate.launch(index, "esc-spend", confirm_spend=True, **common)
    assert world["state"]["posts"] == 0


def test_smoke_timeout_kills_process_group_cleans_stage_and_blocks(world, monkeypatch, tmp_path):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    study = tmp_path / "slow_study"
    study.mkdir()
    child_pid_file = tmp_path / "child.pid"
    script = study / "entry.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    (study / "hang_smoke.py").write_text(
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", setup="true",
        smoke="python hang_smoke.py", smoke_timeout=1.0,
    )
    t0 = time.monotonic()
    dry = orchestrate.launch(index, "slow-dry", **common)
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0
    sm = dry.plan["preflight"]["smoke"]
    assert sm["ok"] is False and sm["status"] == "timeout" and sm["exit_code"] is None
    assert any("timed out" in b for b in dry.plan["preflight"]["blocking"])

    # Ephemeral smoke stage must be removed after timeout kill.
    smoke_root = Path(os.environ["REEL_STATE"]) / "smoke-tmp"
    assert not list(smoke_root.glob("smoke-*"))

    # Child process spawned by smoke must also be terminated.
    if child_pid_file.is_file():
        child_pid = int(child_pid_file.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    # Hard cap > 120s is rejected immediately.
    with pytest.raises(runs.ReelError, match="at most 120"):
        orchestrate.launch(index, "too-long", **{**common, "smoke_timeout": 121.0})
    assert world["state"]["posts"] == 0


def test_smoke_missing_remote_pinned_dep_fails_closed_with_hint(world, monkeypatch, tmp_path):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    study = tmp_path / "remote_dep_study"
    study.mkdir()
    script = study / "entry.py"
    script.write_text("print('ok')\n", encoding="utf-8")

    index = Index()
    with pytest.raises(runs.ReelError) as exc:
        orchestrate.launch(
            index, "missing-local-dep", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
            script=str(script), pins=["never-installed-remote-pkg==1.0.0"], probe="none",
            smoke="python -c 'import never_installed_remote_pkg'", confirm_spend=True,
        )
    msg = str(exc.value)
    assert "smoke command failed" in msg
    assert "--smoke-python" in msg and "--no-smoke-reason" in msg
    assert world["state"]["posts"] == 0


# ------------------------------------------------------------------ Passing end-to-end, secrets, opt-out, large files

def test_passing_smoke_scrubs_secrets_records_launch_json_and_runs_once_for_shards(world, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setenv("HYPERBOLIC_API_TOKEN", "hyp-secret-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-judge-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-judge-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret-token")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    study = tmp_path / "pass_study"
    study.mkdir()
    script = study / "run.sh"
    script.write_text("#!/usr/bin/env bash\necho done > \"$REEL_RUN_DIR/ok.txt\"\n", encoding="utf-8")
    (study / "smoke_ok.py").write_text(
        "import os\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''\n"
        "assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
        "assert os.environ.get('REEL_SMOKE') == '1'\n"
        "for k in ('HYPERBOLIC_API_TOKEN', 'HYPERBOLIC_API_KEY', 'ANTHROPIC_API_KEY', 'OPENAI_API_KEY', 'HF_TOKEN'):\n"
        "    assert k not in os.environ, f'secret leaked: {k}'\n"
        "print('all checks ok')\n",
        encoding="utf-8",
    )

    # Run via CLI `reel launch` for real launch-plan.json + launch.json verification.
    from reel import environment
    monkeypatch.setattr(environment, "setup_script", lambda shared=False: "true")
    rc = cli.main([
        "launch", "smoke-pass-1", "--cloud", "hyperbolic", "--gpu", "H100",
        "--max-hours", "0.2", "--budget", "2", "--script", str(script),
        "--probe", "none", "--weights", "none", "--pass-env", "HF_TOKEN",
        "--smoke", "python smoke_ok.py", "--confirm-spend",
    ])
    assert rc == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["started"] is True
    plan = reply["plan"]
    sm = plan["preflight"]["smoke"]
    assert sm["ok"] is True and sm["exit_code"] == 0 and sm["status"] == "passed"
    assert sm["import_audit"] == "active" and len(sm["bundle_sha256"]) == 64
    assert sm["bundle_hash_mode"] == "hybrid_1mib"

    index = Index()
    job = _wait(index, "smoke-pass-1")
    assert job.state == "done", job.log_tail
    rec = json.loads((Path(plan["local_run_dir"]) / "launch.json").read_text())
    assert rec["smoke"]["ok"] is True
    assert rec["smoke"]["command"] == "python smoke_ok.py"
    assert rec["smoke"]["exit_code"] == 0
    assert rec["smoke"]["bundle_sha256"] == sm["bundle_sha256"]
    assert rec["smoke"]["preflight_skipped"] is False

    # Shards run smoke ONCE for the whole group, not N times.
    calls = []
    real_stage = preflight._stage_and_smoke

    def count_stage(*a, **kw):
        calls.append(1)
        return real_stage(*a, **kw)

    monkeypatch.setattr(preflight, "_stage_and_smoke", count_stage)
    sharded = orchestrate.launch(
        index, "smoke-shards", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=4.0,
        script=str(script), probe="none", weights="none", setup="true",
        smoke="python smoke_ok.py", shards=2,
    )
    assert len(calls) == 1
    assert len(sharded.plan["launches"]) == 2
    assert all(p["preflight"]["smoke"]["ok"] is True for p in sharded.plan["launches"])


def test_smoke_required_by_default_and_loud_opt_out(world, monkeypatch, tmp_path):
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    study = tmp_path / "optout_study"
    study.mkdir()
    script = study / "job.sh"
    script.write_text("#!/usr/bin/env bash\necho ok > \"$REEL_RUN_DIR/ok.txt\"\n", encoding="utf-8")

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", weights="none", setup="true",
    )

    # Omitting both --smoke and --no-smoke blocks spending.
    dry = orchestrate.launch(index, "no-smoke-declared", **common)
    assert dry.plan["preflight"]["smoke"]["status"] == "missing"
    assert any("no --smoke command declared" in b for b in dry.plan["preflight"]["blocking"])
    with pytest.raises(runs.ReelError, match="no --smoke command declared"):
        orchestrate.launch(index, "no-smoke-declared-spend", confirm_spend=True, **common)
    assert world["state"]["posts"] == 0

    # --no-smoke without --no-smoke-reason is rejected.
    with pytest.raises(runs.ReelError, match="--no-smoke-reason"):
        orchestrate.launch(index, "bad-optout-1", no_smoke=True, **common)
    with pytest.raises(runs.ReelError, match="requires --no-smoke"):
        orchestrate.launch(index, "bad-optout-2", no_smoke_reason="why", **common)

    # Explicit opt-out with reason succeeds and records loudly in plan + launch.json.
    out = orchestrate.launch(
        index, "good-optout", no_smoke=True, no_smoke_reason="CUDA kernel verified on cpu-test-host at abc1234",
        confirm_spend=True, **common,
    )
    assert out.started is True
    assert out.plan["preflight"]["smoke"]["status"] == "opted_out"
    assert out.plan["preflight"]["smoke"]["opt_out_reason"] == "CUDA kernel verified on cpu-test-host at abc1234"
    assert any("opted out" in w for w in out.plan["preflight"]["warnings"])
    job = _wait(index, "good-optout")
    assert job.state == "done", job.log_tail
    rec = json.loads((Path(out.plan["local_run_dir"]) / "launch.json").read_text())
    assert rec["smoke"]["mode"] == "opted_out"
    assert rec["smoke"]["opt_out_reason"] == "CUDA kernel verified on cpu-test-host at abc1234"


def test_large_bundle_links_in_smoke_cleans_stage_and_keeps_real_stage_copy(world, monkeypatch, tmp_path):
    """A >= 1 MiB non-code upload is zero-copy linked in smoke, readable at bundle path, stat-fingerprinted,
    cleaned up after exit, while real work.stage(run_dir) keeps its untouched copy behavior."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    src_data = tmp_path / "big_ckpt.pt"
    src_data.write_bytes(b"\x00" * (1_500_000))  # 1.5 MiB (>= 1 MiB smoke threshold, < 64 MiB real LINK_ABOVE)
    src_inode = src_data.stat().st_ino

    study = tmp_path / "large_study"
    study.mkdir()
    script = study / "job.sh"
    script.write_text("#!/usr/bin/env bash\necho ok > \"$REEL_RUN_DIR/ok.txt\"\n", encoding="utf-8")
    (study / "check_big.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "p = Path('ckpts/big_ckpt.pt')\n"
        "assert p.is_file() and p.stat().st_size == 1_500_000\n"
        f"assert p.stat().st_ino == {src_inode}, 'expected zero-copy hard link in smoke stage'\n"
        "print('big file linked ok')\n",
        encoding="utf-8",
    )

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), uploads=[f"{src_data}:ckpts/big_ckpt.pt"],
        probe="none", weights="none", setup="true",
        smoke="python check_big.py",
    )

    # Dry run: hash stable across two runs, temp stage removed after each.
    d1 = orchestrate.launch(index, "big-dry-1", **common).plan["preflight"]["smoke"]
    d2 = orchestrate.launch(index, "big-dry-2", **common).plan["preflight"]["smoke"]
    assert d1["ok"] is True and d1["bundle_sha256"] == d2["bundle_sha256"]
    assert d1["bundle_hash_mode"] == "hybrid_1mib"
    assert d1["stat_fingerprinted_files"] >= 1
    smoke_root = Path(os.environ["REEL_STATE"]) / "smoke-tmp"
    assert not list(smoke_root.glob("smoke-*"))

    # Real launch: bundle_sha256 matches real staged workdir, real work.stage still COPIES (< 64 MiB).
    out = orchestrate.launch(index, "big-real", confirm_spend=True, **common)
    assert out.started is True
    assert not list(smoke_root.glob("smoke-*"))
    staged_big = Path(out.plan["workdir"]) / "ckpts" / "big_ckpt.pt"
    assert staged_big.is_file() and staged_big.stat().st_size == 1_500_000
    assert staged_big.stat().st_ino != src_inode  # real launch staging untouched (isolated copy)
    assert preflight.bundle_digest(Path(out.plan["workdir"]))["bundle_sha256"] == d1["bundle_sha256"]
    assert _wait(index, "big-real").state == "done"

    # Bundle drift between smoke and real stage must refuse before renting.
    real_stage = orchestrate._Work.stage

    def mutate_during_stage(self, launch_dir):
        real_stage(self, launch_dir)
        (launch_dir / "work" / "check_big.py").write_text("print('mutated after smoke')\n", encoding="utf-8")

    monkeypatch.setattr(orchestrate._Work, "stage", mutate_during_stage)
    posts_before = world["state"]["posts"]
    with pytest.raises(runs.ReelError, match="upload bundle changed between pre-launch smoke check and staging"):
        orchestrate.launch(index, "big-drift", confirm_spend=True, **common)
    assert world["state"]["posts"] == posts_before


# ------------------------------------------------------------------ Unpinned rentguard blocking (both Path A & Path B)

def test_unpinned_rentguard_blocks_both_venv_fallback_and_explicit_env_paths_and_allows_loud_override(
    world, monkeypatch, tmp_path
):
    """Both ways of resolving an unmanaged rentguard must block spending launches when REEL_ALLOW_UNPINNED_RENTGUARD
    is unset, and pass loudly (recording rentguard_unpinned_allowed=True and truthful source) when set to 1."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.delenv("REEL_ALLOW_UNPINNED_RENTGUARD", raising=False)
    monkeypatch.delenv("REEL_INSTALLED", raising=False)
    monkeypatch.setattr(orchestrate, "GPU_CHECK", "true")

    pinned_home = tmp_path / "pinned_reel_home"
    pinned_rg = _make_pinned_rg(pinned_home, watch_dir=str(tmp_path / "rg_watch_pin"))
    monkeypatch.setenv("REEL_HOME", str(pinned_home))

    dev_venv_rg = _make_unmanaged_rg(tmp_path / "dev_repo" / ".venv" / "bin" / "rentguard",
                                     watch_dir=str(tmp_path / "rg_watch_dev"))

    study = tmp_path / "rg_study"
    study.mkdir()
    script = study / "job.sh"
    script.write_text("#!/usr/bin/env bash\necho ok > \"$REEL_RUN_DIR/ok.txt\"\n", encoding="utf-8")
    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", weights="none", setup="true",
        smoke="true",
    )

    # ---- Path A: REEL_RENTGUARD unset, falls back to dev-venv sibling binary (no INSTALLED)
    monkeypatch.delenv("REEL_RENTGUARD", raising=False)
    monkeypatch.setattr(launchjob, "install_rentguard_bin", lambda: str(dev_venv_rg))
    monkeypatch.setenv("PATH", f"{pinned_rg.parent}{os.pathsep}{os.environ.get('PATH', '')}")

    res_a = launchjob.resolve_rentguard()
    assert res_a["path"] == str(dev_venv_rg)
    assert res_a["source"] == "venv"          # truthful: NOT mislabelled "install"
    assert res_a["pinned"] is False
    assert res_a["unpinned_warning"] and str(pinned_rg) in res_a["unpinned_warning"]
    assert res_a["shadow_warning"] is None    # no backwards shadow warning blaming pinned PATH binary

    # Dry-run warns loudly in both preflight.warnings and rentguard_warnings.
    dry_a = orchestrate.launch(index, "rg-path-a-dry", **common).plan
    assert dry_a["rentguard_source"] == "venv"
    assert any("not a pinned build" in w for w in dry_a["preflight"]["warnings"])
    assert any("not a pinned build" in w for w in dry_a["rentguard_warnings"])

    # Spending launch blocks with zero provider POSTs.
    with pytest.raises(runs.ReelError, match="not a pinned build.*REEL_ALLOW_UNPINNED_RENTGUARD=1"):
        orchestrate.launch(index, "rg-path-a-block", confirm_spend=True, **common)
    assert world["state"]["posts"] == 0

    # With REEL_ALLOW_UNPINNED_RENTGUARD=1, Path A succeeds and records loudly in plan + launch.json
    # AND launch.json preserves truthful rentguard_source="venv" (not overwritten to "env").
    monkeypatch.setenv("REEL_ALLOW_UNPINNED_RENTGUARD", "1")
    ok_a = orchestrate.launch(index, "rg-path-a-allow", confirm_spend=True, **common)
    assert ok_a.started is True
    assert ok_a.plan["rentguard_source"] == "venv"
    assert ok_a.plan["rentguard_unpinned_allowed"] is True
    assert _wait(index, "rg-path-a-allow").state == "done"
    rec_a = json.loads((Path(ok_a.plan["local_run_dir"]) / "launch.json").read_text())
    assert rec_a["rentguard_source"] == "venv"
    assert rec_a["rentguard_unpinned_allowed"] is True
    assert any("not a pinned build" in w for w in rec_a["rentguard_warnings"])

    # ---- Path B: explicit REEL_RENTGUARD pointing at unmanaged binary while pinned install exists
    monkeypatch.delenv("REEL_ALLOW_UNPINNED_RENTGUARD", raising=False)
    monkeypatch.setenv("REEL_RENTGUARD", str(dev_venv_rg))

    res_b = launchjob.resolve_rentguard()
    assert res_b["source"] == "env" and res_b["pinned"] is False

    posts_before_b = world["state"]["posts"]
    with pytest.raises(runs.ReelError, match="not a pinned build.*REEL_ALLOW_UNPINNED_RENTGUARD=1"):
        orchestrate.launch(index, "rg-path-b-block", confirm_spend=True, **common)
    assert world["state"]["posts"] == posts_before_b

    # With REEL_ALLOW_UNPINNED_RENTGUARD=1, Path B passes and records loudly.
    monkeypatch.setenv("REEL_ALLOW_UNPINNED_RENTGUARD", "1")
    ok_b = orchestrate.launch(index, "rg-path-b-allow", confirm_spend=True, **common)
    assert ok_b.started is True
    assert ok_b.plan["rentguard_source"] == "env"
    assert ok_b.plan["rentguard_unpinned_allowed"] is True
    assert _wait(index, "rg-path-b-allow").state == "done"
    rec_b = json.loads((Path(ok_b.plan["local_run_dir"]) / "launch.json").read_text())
    assert rec_b["rentguard_source"] == "env"
    assert rec_b["rentguard_unpinned_allowed"] is True
    assert any("not a pinned build" in w for w in rec_b["rentguard_warnings"])


# ------------------------------------------------------------------ --skip-preflight non-bypassability

def test_skip_preflight_does_not_bypass_missing_transitive_module(world, monkeypatch, tmp_path):
    """--skip-preflight applies only to older advisory checks and must NOT bypass a missing transitive module."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    study = tmp_path / "skip_missing"
    study.mkdir()
    (study / "helper.py").write_text("import missing_transitive_mod\n", encoding="utf-8")
    script = study / "entry.py"
    script.write_text("import helper\n", encoding="utf-8")

    index = Index()
    with pytest.raises(runs.ReelError, match="missing_transitive_mod.*cannot be bypassed with --skip-preflight"):
        orchestrate.launch(
            index, "skip-missing-mod", gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
            script=str(script), probe="none", weights="none",
            no_smoke=True, no_smoke_reason="testing skip_preflight",
            skip_preflight=True, confirm_spend=True,
        )
    assert world["state"]["posts"] == 0


def test_skip_preflight_does_not_bypass_failing_or_missing_smoke_command(world, monkeypatch, tmp_path):
    """--skip-preflight must NOT bypass a failing declared --smoke command or missing --smoke without opt-out."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    study = tmp_path / "skip_smoke"
    study.mkdir()
    script = study / "entry.py"
    script.write_text("print('ok')\n", encoding="utf-8")

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", weights="none", setup="true",
        skip_preflight=True, confirm_spend=True,
    )
    with pytest.raises(runs.ReelError, match="smoke command failed.*cannot be bypassed with --skip-preflight"):
        orchestrate.launch(index, "skip-fail-smoke", smoke="python -c 'raise KeyError(\"U_em\")'", **common)
    with pytest.raises(runs.ReelError, match="no --smoke command declared.*cannot be bypassed with --skip-preflight"):
        orchestrate.launch(index, "skip-no-smoke", **common)
    assert world["state"]["posts"] == 0


def test_skip_preflight_does_not_bypass_unpinned_rentguard_block(world, monkeypatch, tmp_path):
    """--skip-preflight must NOT bypass the unpinned-rentguard block (neither Path A venv fallback nor Path B env)."""
    monkeypatch.setenv("REEL_ALLOW_SPEND", "1")
    monkeypatch.delenv("REEL_ALLOW_UNPINNED_RENTGUARD", raising=False)
    monkeypatch.delenv("REEL_INSTALLED", raising=False)

    pinned_home = tmp_path / "pinned_home"
    _make_pinned_rg(pinned_home, watch_dir=str(tmp_path / "w_pin"))
    monkeypatch.setenv("REEL_HOME", str(pinned_home))
    dev_rg = _make_unmanaged_rg(tmp_path / "dev" / ".venv" / "bin" / "rentguard", watch_dir=str(tmp_path / "w_dev"))

    study = tmp_path / "skip_rg"
    study.mkdir()
    script = study / "job.sh"
    script.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    index = Index()
    common = dict(
        gpu="H100", cloud="hyperbolic", max_hours=0.2, budget_usd=2.0,
        script=str(script), probe="none", weights="none", setup="true",
        smoke="true", skip_preflight=True, confirm_spend=True,
    )

    # Path A: dev-venv fallback
    monkeypatch.delenv("REEL_RENTGUARD", raising=False)
    monkeypatch.setattr(launchjob, "install_rentguard_bin", lambda: str(dev_rg))
    with pytest.raises(runs.ReelError, match="not a pinned build.*REEL_ALLOW_UNPINNED_RENTGUARD=1"):
        orchestrate.launch(index, "skip-rg-a", **common)

    # Path B: explicit REEL_RENTGUARD to unmanaged binary
    monkeypatch.setenv("REEL_RENTGUARD", str(dev_rg))
    with pytest.raises(runs.ReelError, match="not a pinned build.*REEL_ALLOW_UNPINNED_RENTGUARD=1"):
        orchestrate.launch(index, "skip-rg-b", **common)

    assert world["state"]["posts"] == 0
