"""Explicit and log-spaced probe steps, and the dashboard's per-prompt-group layer panel."""
import re

import pytest
import torch

from circuitreel import Recorder, log_steps, validate_run, write_dashboard
from tiny_model import Tiny

P = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1], [4, 2, 9, 3, 4]]
T = [5, 8, 10, 2]
LABELS = ["facts: a", "facts: b", "copies: c", "copies: d"]


def make():
    torch.manual_seed(0)
    return Tiny(dropout=0.0)


def test_log_steps():
    s = log_steps(1000, 20)
    assert s[0] == 1 and s[-1] == 1000 and s == sorted(set(s)) and 12 <= len(s) <= 20
    assert sum(x <= 100 for x in s) >= len(s) // 2               # at least half the probes in the first tenth
    assert log_steps(5, 20) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        log_steps(0)


def test_recorder_probes_exactly_the_listed_steps():
    rec = Recorder(make().eval(), P, T, steps=[1, 2, 5, 5], cost_budget=None, answer_group_k=0, ablations=("zero",))
    took = [s for s in range(1, 13) if rec.after_step(s)]
    assert took == [1, 2, 5] and sorted(rec.observations) == [0, 1, 2, 5]
    run = rec.to_dict()
    validate_run(run)
    assert run["probe"]["interval"] is None and run["probe"]["schedule"] == {"kind": "explicit", "steps": [1, 2, 5]}
    for bad in (dict(every=2), dict(probes=2, total_steps=10)):
        with pytest.raises(ValueError, match="exactly one"):
            Recorder(make(), P, T, steps=[1], **bad)
    with pytest.raises(ValueError, match="above 0"):
        Recorder(make(), P, T, steps=[0])


def test_snapshot_writer_takes_listed_steps(tmp_path):
    pytest.importorskip("safetensors")
    from circuitreel.snapshots import SnapshotWriter, read_spool
    snap = SnapshotWriter(make(), tmp_path / "s", steps=log_steps(12, 5), total_steps=12, background=False)
    took = [s for s in range(1, 13) if snap.after_step(s)]
    snap.close()
    assert took == log_steps(12, 5) == [1, 2, 3, 6, 12]
    manifest, rows = read_spool(tmp_path / "s")
    assert [r["step"] for r in rows] == [0, 1, 2, 3, 6, 12] and manifest["every"] is None
    with pytest.raises(ValueError, match="exactly one"):
        SnapshotWriter(make(), tmp_path / "t", steps=[1], every=2)


def test_dashboard_splits_layers_by_prompt_group(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    from test_dashboard_browser import open_page
    rec = Recorder(make().eval(), P, T, steps=[1, 3], cost_budget=None, answer_group_k=0, prompt_labels=LABELS,
                   vocab=[f"t{i}" for i in range(12)])
    rec.after_step(1); rec.after_step(3)
    run = rec.to_dict(state="finished")
    html = write_dashboard(run, tmp_path / "d.html")
    plain = Recorder(make().eval(), P, T, every=3, cost_budget=None, answer_group_k=0, vocab=[f"t{i}" for i in range(12)]).to_dict(state="finished")
    html2 = write_dashboard(plain, tmp_path / "plain.html")
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    requests, errors = [], []
    with pw.sync_playwright() as p:
        page = open_page(p, html.as_uri(), requests, errors)
        assert "probed at chosen optimiser steps" in page.inner_text("#sampling-text")
        assert page.locator("#bygroup-panel").is_visible()
        for g, pids in (("facts", ["p0", "p1"]), ("copies", ["p2", "p3"])):
            box = f"[data-testid=bygroup-{g}]"
            assert page.locator(f"{box} rect[data-head]").count() == 3 * 2        # 3 recorded steps x 2 layers
            want = sum(obs[(3, pid)]["effects"]["mean/layer_L1"]["margin"] - obs[(3, pid)]["null"][obs[(3, pid)]["effects"]["mean/layer_L1"]["ref"]]["margin"]
                       for pid in pids) / 2
            page.locator(f"{box} rect[data-head=layer_L1][data-step='3']").hover()
            shown = re.search(r"= ([+−]\d+\.\d{3})", page.inner_text("#tooltip")).group(1).replace("−", "-")
            assert float(shown) == pytest.approx(want, abs=6e-4), g
        page2 = open_page(p, html2.as_uri(), requests, errors)
        assert not page2.locator("#bygroup-panel").is_visible()                    # no labelled groups: no split
        assert "probed every 3 optimiser steps" in page2.inner_text("#sampling-text")
    assert errors == []
