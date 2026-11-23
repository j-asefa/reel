"""``circuitreel preflight`` at the command boundary: exit 0 identical, 1 differ, 2 no verdict.
Workers are stubbed here; the real two-process run on CPU and GPU is reported in docs/cross-process-repro.md."""
import json

import pytest

from circuitreel import preflight
from circuitreel.cli import main as cli

ARGS = ["preflight", "--model", "m", "--loader", "peft", "--device", "cpu"]


from test_stats import _runs  # noqa: E402


@pytest.fixture
def stubbed(monkeypatch):
    state = {"cmp": None, "hashes": ("h", "h")}

    def fake_worker(name, a, out, env):
        return {**state.get("gpu", {}), "pid": 1 if name == "pf_a" else 2, "model": a.model, "loader": a.loader, "dtype": a.dtype, "device": "cpu",
                "gpu_name": None, "torch": "x", "deterministic": a.deterministic, "probes": 3, "wall_s": 1.0,
                "probe_s": {"0": 1.0}, "adapter_sha256": state["hashes"][0 if name == "pf_a" else 1]}

    def fake_compare(a, b, name="pf"):
        return state["cmp"]
    monkeypatch.setattr(preflight, "_run_worker", fake_worker)
    monkeypatch.setattr(preflight, "compare_records", fake_compare)
    return state


SAME = {"steps_equal": True, "focus_equal": True, "observations": [6, 6], "observations_with_different_effect_sets": 0,
        "max_abs_difference": {k: 0.0 for k in preflight.ZERO},
        "prompt_averaged": {"cells_compared": 4, "same_verdict_share": 1.0}}


def test_exit_0_when_identical(stubbed, tmp_path, capsys):
    stubbed["cmp"] = SAME
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")
    assert cli([*ARGS, "--out", str(tmp_path)]) == 0
    assert "PREFLIGHT OK" in capsys.readouterr().out


def test_exit_1_prints_the_largest_differences_and_the_advice(stubbed, tmp_path, capsys):
    stubbed["cmp"] = {**SAME, "max_abs_difference": {**SAME["max_abs_difference"], "effect_margin": 3.9}}
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")
    assert cli([*ARGS, "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "PREFLIGHT MISMATCH" in out and "effect_margin 3.9" in out and preflight.MISMATCH_ADVICE in out
    assert "sdpa_kernel" in out and "--dtype float32" not in out
    assert preflight.CUDNN_UPGRADE not in out          # a CPU worker record: no cuDNN advice


def test_exit_1_when_adapter_bytes_differ(stubbed, tmp_path):
    stubbed["cmp"], stubbed["hashes"] = SAME, ("h1", "h2")
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")
    assert cli([*ARGS, "--out", str(tmp_path)]) == 1


def test_exit_2_when_a_process_fails(monkeypatch, tmp_path, capsys):
    def boom(*a):
        raise SystemExit("preflight: process pf_a failed (exit 1)")
    monkeypatch.setattr(preflight, "_run_worker", boom)
    assert cli([*ARGS, "--out", str(tmp_path)]) == 2
    assert "process pf_a failed" in capsys.readouterr().err


def test_exit_2_when_the_comparison_breaks(stubbed, monkeypatch, tmp_path, capsys):
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")

    def broken(a, b, name="pf"):
        raise KeyError("observations")
    monkeypatch.setattr(preflight, "compare_records", broken)
    assert cli([*ARGS, "--out", str(tmp_path)]) == 2
    assert "comparison failed" in capsys.readouterr().err


def test_a_real_worker_failure_is_exit_2(tmp_path):
    """No stubs: a model that cannot be loaded makes the worker exit non-zero, which is no verdict."""
    assert cli(["preflight", "--model", "/nonexistent/model", "--loader", "peft", "--device", "cpu", "--out", str(tmp_path)]) == 2
    assert (tmp_path / "pf_a.log").exists()


def test_compare_records_passes_identical_records_and_names_a_difference():
    a, same, other = _runs(-1.0, 1)[0], _runs(-1.0, 1)[0], _runs(-1.0, 1, seed0=5)[0]
    for r in (a, same, other):
        r["probe"] = {"heads": [{"id": "L0H0"}]}
    assert preflight.verdict(preflight.compare_records(a, same), ["h", "h"])[0]
    ok, why = preflight.verdict(preflight.compare_records(a, other), ["h", "h"])
    assert not ok and any("largest differences" in w for w in why)


def test_command_requires_model_and_loader():
    with pytest.raises(SystemExit):
        cli(["preflight"])


def test_advice_does_not_suggest_float32_to_someone_already_running_it(stubbed, tmp_path, capsys):
    stubbed["cmp"] = {**SAME, "max_abs_difference": {**SAME["max_abs_difference"], "direct": 2.0}}
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")
    assert cli(["preflight", "--model", "m", "--loader", "peft", "--dtype", "float32", "--device", "cpu", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert preflight.FLOAT32_STILL_DIFFERS in out and "rerun with" not in out


H200_924 = {"capability": [9, 0], "cudnn": 92400, "cuda": "13.0"}


def test_hopper_on_cudnn_924_is_told_the_measured_upgrade(stubbed, tmp_path, capsys):
    stubbed["cmp"] = {**SAME, "max_abs_difference": {**SAME["max_abs_difference"], "effect_margin": 0.9}}
    stubbed["gpu"] = H200_924
    (tmp_path / "pf_a.run.json").write_text("{}"); (tmp_path / "pf_b.run.json").write_text("{}")
    assert cli([*ARGS, "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert preflight.CUDNN_UPGRADE in out and "cuDNN 9.24.0" in out and preflight.MISMATCH_ADVICE in out


@pytest.mark.parametrize("gpu", [
    {"capability": [9, 0], "cudnn": 92801, "cuda": "13.0"},     # already on the version that agreed
    {"capability": [8, 6], "cudnn": 92400, "cuda": "13.0"},     # not Hopper: never measured
    {"capability": [9, 0], "cudnn": 91002, "cuda": "12.8"},     # a CUDA 12 build: the cu13 wheel does not apply
])
def test_the_upgrade_is_only_suggested_where_it_was_measured(gpu):
    text = preflight.advice("peft", "bfloat16", False, gpu)
    assert preflight.CUDNN_UPGRADE not in text and text == preflight.MISMATCH_ADVICE


def test_cudnn_version_text():
    assert preflight._cudnn_text(92400) == "9.24.0" and preflight._cudnn_text(92801) == "9.28.1"
