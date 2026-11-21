import copy
import json
import re

import pytest
import torch

from circuitreel import Recorder, RunFormatError, render_html, validate_run
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3]]
TARGETS = [5, 8]


@pytest.fixture(scope="module")
def run():
    torch.manual_seed(0)
    rec = Recorder(Tiny(), PROMPTS, TARGETS, every=2, vocab=[f"t{i}" for i in range(12)], run_info={"seed": 0})
    for s in range(1, 5):
        rec.after_step(s)
    return rec.to_dict()


def test_valid_run_summary(run):
    s = validate_run(run)
    assert s == {"steps": 3, "prompts": 2, "heads": 4, "observations": 6, "expected_observations": 6, "missing_ablations": 0}
    assert run["steps"] == [0, 2, 4]


def test_json_roundtrip_is_plain_data(run):
    assert validate_run(json.loads(json.dumps(run)))["observations"] == 6


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r["observations"][0]["attention"]["L0H0"]["weights"].append(0.0), "weights"),
    (lambda r: r["observations"][0]["attention"]["L0H0"].__setitem__("weights", [0.5] * 5), "sum"),
    (lambda r: r["observations"][0]["ablated"].__setitem__("L9H9", 0.1), "unknown head"),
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
    r["observations"][0]["ablated"]["L0H0"] = None       # not observed
    r["observations"][1]["ablated"]["L0H0"] = 0.0        # measured zero
    s = validate_run(r)
    assert s["missing_ablations"] == 1


def test_html_is_self_contained(run):
    r = copy.deepcopy(run)
    r["prompts"][0]["tokens"][0] = "</script><b>x"          # hostile display string must not break out
    html = render_html(r)
    assert "{{" not in html and "/*{{" not in html
    assert not re.search(r"""<(script|link|img|iframe)[^>]+(src|href)\s*=""", html, re.I)
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html
    assert html.count("</script>") == 2
    blob = re.search(r'<script type="application/json" id="run-data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(blob)["prompts"][0]["tokens"][0] == "</script><b>x"
