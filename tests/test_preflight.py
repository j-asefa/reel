"""The two-process preflight (scripts/process_repro/preflight.py): its verdict logic and its exit codes.
The end-to-end CPU run with a real model is in docs/cross-process-repro.md; here the processes are stubs."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "process_repro" / "preflight.py"
spec = importlib.util.spec_from_file_location("preflight", SCRIPT)
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)

SAME = {"steps_equal": True, "focus_equal": True, "observations": [120, 120], "observations_with_different_effect_sets": 0,
        "max_abs_difference": {k: 0.0 for k in pf.ZERO}}


def test_identical_records_pass():
    assert pf.verdict(SAME, ["h", "h"]) == (True, [])


@pytest.mark.parametrize("change,needle", [
    ({"focus_equal": False}, "focus"),
    ({"steps_equal": False}, "steps"),
    ({"observations": [120, 119]}, "counts"),
    ({"observations_with_different_effect_sets": 2}, "interventions"),
    ({"max_abs_difference": {**SAME["max_abs_difference"], "effect_margin": 3.9}}, "effect_margin 3.9"),
    ({"max_abs_difference": {**SAME["max_abs_difference"], "baseline_margin": 1e-9}}, "baseline_margin"),
])
def test_any_difference_fails_and_is_named(change, needle):
    ok, why = pf.verdict({**SAME, **change}, ["h", "h"])
    assert not ok and any(needle in w for w in why)


def test_different_adapter_bytes_fail():
    ok, why = pf.verdict(SAME, ["h1", "h2"])
    assert not ok and "adapter bytes" in why[0]


def test_exit_codes_with_stub_processes(tmp_path, monkeypatch):
    def stub(identical):
        def run_process(name, out, env):
            return {"pid": 1, "deterministic": False, "loader": "stub", "gpu_name": "stub", "env": {"torch": "x"},
                    "first": {"adapter_sha256": {"0": "h"}, "probe_s": {"0": 1.0}}, "wall_s": 1.0}

        class P:
            returncode, stderr = 0, ""
            stdout = "noise\n" + json.dumps({**SAME, "prompt_averaged": {"cells_compared": 4, "same_verdict_share": 1.0}}
                                              if identical else
                                              {**SAME, "max_abs_difference": {**SAME["max_abs_difference"], "direct": 2.0},
                                               "prompt_averaged": {"cells_compared": 4, "same_verdict_share": 0.5}})
        monkeypatch.setattr(pf, "run_process", run_process)
        monkeypatch.setattr(pf.subprocess, "run", lambda *a, **k: P())
    stub(True)
    assert pf.main(["--out", str(tmp_path / "a")]) == 0
    stub(False)
    assert pf.main(["--out", str(tmp_path / "b")]) == 1
    monkeypatch.setattr(pf, "run_process", lambda *a: (_ for _ in ()).throw(SystemExit("boom")))
    assert pf.main(["--out", str(tmp_path / "c")]) == 2
