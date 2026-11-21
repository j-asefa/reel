import copy
import json
import re

import pytest
import torch

from circuitreel import Recorder, RunFormatError, render_dashboard, render_html, upgrade_run, validate_run
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3]]
TARGETS = [5, 8]


@pytest.fixture(scope="module")
def run():
    torch.manual_seed(0)
    rec = Recorder(Tiny(), PROMPTS, TARGETS, every=2, vocab=[f"t{i}" for i in range(12)], run_info={"seed": 0},
                   answer_group_k=1)
    for s in range(1, 5):
        rec.after_step(s)
    return rec.to_dict()


def test_valid_run_summary(run):
    s = validate_run(run)
    # (4 heads + 2 layers + answer_top1 + random1) x (zero, mean); k=1 is the cap for 4 heads
    assert s == {"steps": 3, "prompts": 2, "heads": 4, "observations": 6, "expected_observations": 6,
                 "interventions": 16, "missing_effects": 0}
    assert run["steps"] == [0, 2, 4]


def test_json_roundtrip_is_plain_data(run):
    assert validate_run(json.loads(json.dumps(run)))["observations"] == 6


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r["observations"][0]["attention"]["L0H0"]["weights"].append(0.0), "weights"),
    (lambda r: r["observations"][0]["attention"]["L0H0"].__setitem__("weights", [0.5] * 5), "sum"),
    (lambda r: r["observations"][0]["effects"].__setitem__("zero/L9H9", {"logprob": -1.0, "margin": 0.0}), "unknown intervention"),
    (lambda r: r["observations"][0]["effects"]["mean/L0H0"].__setitem__("logprob", 0.5), "logprob"),
    (lambda r: r["observations"][0]["baseline"].__setitem__("margin", float("nan")), "margin"),
    (lambda r: r["interventions"]["list"][0].__setitem__("heads", ["L7H7"]), "known head"),
    (lambda r: r["interventions"]["list"].append(dict(r["interventions"]["list"][0])), "duplicate intervention"),
    (lambda r: r["group_members"][0]["members"].__setitem__("answer_top1", ["L9H0"]), "known head"),
    (lambda r: r["group_members"][0]["members"].__setitem__("nonsense", ["L0H0"]), "unknown dynamic group"),
    (lambda r: r["observations"].append(copy.deepcopy(r["observations"][0])), "duplicate"),
    (lambda r: r["observations"][0].__setitem__("step", 1), "not in steps"),
    (lambda r: r["observations"][0]["baseline"].__setitem__("p_target", 1.5), "probability"),
    (lambda r: r.__setitem__("steps", [0, 4, 2]), "increasing"),
    (lambda r: r["prompts"][0]["tokens"].pop(), "length"),
    (lambda r: r["prompts"][0].__setitem__("query_position", 1), "final position"),
    (lambda r: r.__setitem__("version", 99), "version"),
])
def test_validator_rejects(run, mutate, msg):
    bad = copy.deepcopy(run)
    mutate(bad)
    with pytest.raises(RunFormatError, match=msg):
        validate_run(bad)


def test_null_means_missing_not_zero(run):
    r = copy.deepcopy(run)
    r["observations"][0]["effects"]["zero/L0H0"] = None                       # not observed
    r["observations"][1]["effects"]["zero/L0H0"] = {"logprob": 0.0, "margin": 0.0}   # measured: P = 1
    s = validate_run(r)
    assert s["missing_effects"] == 1


def v1_record():
    """A minimal record in the v1 layout (P only, single-head zero ablations)."""
    return {
        "format": "circuitreel.run", "version": 1, "run": {"id": "old"}, "vocab": None,
        "probe": {"interval": 1, "heads": [{"id": "L0H0", "layer": 0, "head": 0}, {"id": "L0H1", "layer": 0, "head": 1}]},
        "intervention": {"kind": "zero_head_output"},
        "prompts": [{"id": "p0", "token_ids": [1, 2, 1], "tokens": ["a", "b", "a"], "target_id": 2, "target": "b", "query_position": 2}],
        "steps": [0],
        "observations": [{"step": 0, "prompt": "p0", "baseline": {"p_target": 0.25, "top_id": 2, "p_top": 0.25},
                          "ablated": {"L0H0": 0.125, "L0H1": None},
                          "attention": {"L0H0": {"query_position": 2, "weights": [0.5, 0.25, 0.25]}}}],
    }


def test_v1_records_upgrade_and_render():
    old = v1_record()
    assert validate_run(old)["interventions"] == 2                # validated via an upgraded copy
    assert old["version"] == 1 and "ablated" in old["observations"][0]   # input untouched
    new = upgrade_run(old)
    assert new["version"] == 2 and validate_run(new)["missing_effects"] == 1
    o = new["observations"][0]
    assert o["baseline"]["logprob"] == pytest.approx(-1.3862944) and o["baseline"]["margin"] is None
    assert o["effects"]["zero/L0H0"]["logprob"] == pytest.approx(-2.0794415)
    assert o["effects"]["zero/L0H1"]["logprob"] is None           # missing stays missing
    assert "circuitreel" in render_dashboard(old) and "circuitreel" in render_html(old)


def test_html_is_self_contained(run):
    r = copy.deepcopy(run)
    r["prompts"][0]["tokens"][0] = "</script><b>x"          # hostile display string must not break out
    html = render_html(r)
    assert "{{" not in html and "/*{{" not in html
    assert not re.search(r"""<(script|link|img|iframe)[^>]+(src|href)\s*=""", html, re.I)
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html
    assert html.count("</script>") == 3                     # record, verdicts, code
    stats = re.search(r'<script type="application/json" id="stats-data">(.*?)</script>', html, re.S).group(1)
    assert isinstance(json.loads(stats), dict)
    blob = re.search(r'<script type="application/json" id="run-data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(blob)["prompts"][0]["tokens"][0] == "</script><b>x"
