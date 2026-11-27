"""GPU model, NVIDIA driver and torch build: stored in every record, warned about when runs pooled differ."""
import json
import warnings
from unittest.mock import patch

import pytest
import torch

from circuitreel import Recorder, environment
from circuitreel.cli import main as cli
from circuitreel.compare import changed_heads, replicated_changes
from circuitreel.format import validate_run
from test_recorder import PROMPTS, TARGETS, make
from test_stats import _runs

ENV = {"gpu_model": "NVIDIA RTX 6000", "nvidia_driver": "580.105.08", "torch_version": "2.14.1+cu130",
       "cudnn_version": "9.28.1"}


def with_env(record, **env):
    record["run"] = {"id": "x", **env}
    record["probe"] = {"heads": [{"id": "L0H0"}]}
    return record


def pooled(envs):
    return [with_env(r, **e) for r, e in zip(_runs(-1.0, n_runs=len(envs)), envs)]


def test_recorder_stores_all_three_fields_and_the_record_validates():
    rec = Recorder(make(), PROMPTS, TARGETS, every=2, vocab=[f"t{i}" for i in range(12)], run_info={"seed": 0})
    rec.probe(0)
    run = rec.to_dict()["run"]
    assert run["torch_version"] == torch.__version__
    assert (run["gpu_model"], run["nvidia_driver"], run["cudnn_version"]) == ("cpu", "none", "none")   # CPU run
    assert environment.of(rec.to_dict()) == {"gpu_model": "cpu", "nvidia_driver": "none",
                                              "torch_version": torch.__version__, "cudnn_version": "none"}
    validate_run(rec.to_dict())


def test_cuda_capture_reads_model_and_driver_and_leaves_an_unreadable_driver_unknown():
    dev = torch.device("cuda", 0)
    with patch("torch.cuda.get_device_name", return_value="NVIDIA A10"), \
            patch("circuitreel.environment._driver", return_value="570.148.08"), \
            patch("torch.backends.cudnn.is_available", return_value=True), \
            patch("torch.backends.cudnn.version", return_value=92801):
        assert environment.capture(dev) == {"torch_version": torch.__version__, "gpu_model": "NVIDIA A10",
                                            "nvidia_driver": "570.148.08", "cudnn_version": "9.28.1"}
    with patch("torch.cuda.get_device_name", return_value="NVIDIA A10"), \
            patch("circuitreel.environment._driver", return_value=None):
        assert "nvidia_driver" not in environment.capture(dev)


def test_same_environment_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert replicated_changes(pooled([ENV] * 3))
        assert changed_heads(pooled([ENV] * 3), threshold=0.5)


@pytest.mark.parametrize("field,other", [("gpu_model", "NVIDIA A10"), ("nvidia_driver", "570.148.08"),
                                         ("torch_version", "2.11.0+cu128"), ("cudnn_version", "9.24.0")])
def test_each_differing_field_warns_and_still_pools(field, other):
    envs = [ENV, ENV, {**ENV, field: other}]
    with pytest.warns(UserWarning, match=f"circuitreel: .*differs between records") as w:
        rows = replicated_changes(pooled(envs))
    text = " ".join(str(x.message) for x in w)
    assert environment.LABELS[field] in text and other in text and ENV[field] in text
    assert rows                                                          # still computed
    with pytest.warns(UserWarning, match="differs between records"):
        changed_heads(pooled(envs), threshold=0.5)
    assert len(environment.differences([environment.of(r) for r in pooled(envs)])) == 2   # one field + the note


def test_old_records_load_and_are_reported_as_unknown_not_equal():
    old = _runs(-1.0)                                                    # no run.* fields at all
    with pytest.warns(UserWarning, match="GPU model is unknown for all 3 records"):
        assert replicated_changes(old)
    mixed = pooled([ENV, ENV]) + [with_env(_runs(-1.0, 1, seed0=7)[0])]
    with pytest.warns(UserWarning) as w:
        replicated_changes(mixed)
    text = " ".join(str(x.message) for x in w)
    assert "NVIDIA driver is unknown for 1 of 3 records" in text and "the rest are 580.105.08" in text
    assert environment.of({"run": {"gpu_model": ""}}) == {f: None for f in environment.FIELDS}
    assert environment.of({}) == {f: None for f in environment.FIELDS}


def test_changes_cli_warns_about_mixed_records(tmp_path):
    paths = []
    for i, r in enumerate(pooled([ENV, ENV, {**ENV, "gpu_model": "NVIDIA A10"}])):
        p = tmp_path / f"r{i}.json"
        p.write_text(json.dumps(r))
        paths.append(str(p))
    with pytest.warns(UserWarning) as w:
        assert cli(["changes", *paths]) == 0
    assert any("GPU model differs between records: NVIDIA A10 (1 of 3); NVIDIA RTX 6000 (2 of 3)"
               in str(x.message) for x in w)


def test_warning_ranks_gpu_model_above_torch_build_and_cites_the_measurement():
    msgs = environment.differences([environment.of(r) for r in pooled([ENV, {**ENV, "gpu_model": "NVIDIA A10"}])])
    note = msgs[-1]
    assert "docs/cross-process-repro.md" in note
    assert "10%" in note and "2%" in note and "five times" in note
    assert note.index("GPU model") < note.index("torch build")


def test_cudnn_version_missing_everywhere_is_silent_but_missing_in_some_is_reported():
    old_env = {k: v for k, v in ENV.items() if k != "cudnn_version"}
    msgs = environment.differences([environment.of(r) for r in pooled([old_env, old_env])])
    assert msgs == []                                          # records from before the field existed
    msgs = environment.differences([environment.of(r) for r in pooled([ENV, old_env])])
    assert any("cuDNN version is unknown for 1 of 2 records" in m for m in msgs)


def test_cudnn_text_without_cudnn():
    with patch("torch.backends.cudnn.is_available", return_value=False):
        assert environment._cudnn() == "none"
