"""circuitreel.stats verdicts and `circuitreel stats`, on hand-built records with known numbers."""
import gzip
import json

import pytest

from circuitreel.cli import main as cli
from circuitreel.stats import load, run_stats


def make_run(effects, steps=(0, 10), paired=True, repeat=0.0, labels=None):
    """effects: {step: {target: [per-prompt Δ logprob]}}. The baseline pass sits at -1.0 and
    the paired copy at -1.0 + 0.5 (a batch offset), so a reader that subtracts the wrong
    reference is off by 0.5."""
    n = len(next(iter(next(iter(effects.values())).values())))
    labels = labels or [f"fact:0: p{i}" for i in range(n)]
    targets = sorted({t for per in effects.values() for t in per})
    obs = []
    for s in steps:
        for i in range(n):
            o = {"step": s, "prompt": f"p{i}", "baseline": {"p_target": 0.37, "logprob": -1.0, "margin": 1.0},
                 "effects": {}}
            ref = -1.0 + (0.5 if paired else 0.0)
            if paired:
                o["null"] = [{"logprob": ref, "margin": 1.0}]
                o["noise"] = {"logprob_repeat": repeat, "margin_repeat": repeat}
            for t in targets:
                vals = (effects.get(s) or {}).get(t)
                if vals is None or vals[i] is None:
                    continue
                o["effects"][f"zero/{t}"] = {"logprob": ref + vals[i], "margin": 1.0, **({"ref": 0} if paired else {})}
            obs.append(o)
    return {"steps": list(steps), "prompts": [{"id": f"p{i}", "label": labels[i]} for i in range(n)],
            "interventions": {"list": [{"id": f"zero/{t}", "kind": "zero"} for t in targets]},
            "observations": obs}


def cell(out, step, target, group="fact"):
    return next(r for r in out["cells"] if r["step"] == step and r["target"] == target and r["group"] == group)


def test_paired_reference_is_subtracted_and_reported():
    run = make_run({0: {"L0H0": [-2.0] * 30}, 10: {"L0H0": [-2.0] * 30}})
    r = cell(run_stats(run), 0, "L0H0")
    assert r["reference"] == "paired" and r["mean"] == pytest.approx(-2.0)
    assert r["noise_measured"] and r["floor"] == 0.0 and r["verdict"] == "detected"


def test_baseline_fallback_has_no_noise_measurement():
    run = make_run({0: {"L0H0": [-2.0] * 30}, 10: {"L0H0": [-2.0] * 30}}, paired=False)
    r = cell(run_stats(run), 0, "L0H0")
    assert r["reference"] == "baseline" and r["mean"] == pytest.approx(-2.0)
    assert not r["noise_measured"] and r["floor"] is None and r["verdict"] == "detected"


def test_verdicts_in_order():
    alt = [(-1) ** i for i in range(30)]                          # mean 0, wide interval
    run = make_run({0: {"big": [-1.0 + 0.01 * i for i in range(30)],
                        "noisy": [x * 3 for x in alt],
                        "tiny": [-0.05 + 0.001 * x for x in alt],
                        "floor": [-0.3] * 30,
                        "gone": [None] * 30}}, steps=(0,), repeat=0.0)
    out = run_stats(run, min_effect=0.1)
    assert cell(out, 0, "big")["verdict"] == "detected"
    assert cell(out, 0, "noisy")["verdict"] == "uncertain"
    assert cell(out, 0, "tiny")["verdict"] == "small"
    assert cell(out, 0, "gone")["verdict"] == "not_recorded"
    # a repeat floor larger than the mean makes it within_noise, before any other check
    out = run_stats(make_run({0: {"floor": [-0.3] * 30}}, steps=(0,), repeat=0.4))
    assert cell(out, 0, "floor")["verdict"] == "within_noise"


def test_floor_is_mean_repeat_over_prompts():
    run = make_run({0: {"h": [-2.0] * 4}}, steps=(0,))
    for o, rep in zip(run["observations"], (0.0, 0.0, 0.0, 0.8)):
        o["noise"]["logprob_repeat"] = rep
    assert cell(run_stats(run), 0, "h")["floor"] == pytest.approx(0.2)


def test_change_is_paired_per_prompt_and_groups_follow_labels():
    labels = [f"fact:0: f{i}" for i in range(25)] + [f"sum:0: s{i}" for i in range(25)]
    first = [-1.0 - 0.1 * i for i in range(50)]                    # varies a lot across prompts
    last = [x - 0.5 for x in first]                                # every prompt moves by -0.5
    out = run_stats(make_run({0: {"h": first}, 10: {"h": last}}, labels=labels))
    ch = {r["group"]: r for r in out["changes"]}
    assert set(ch) == {"fact", "sum"}
    for r in ch.values():
        assert r["steps"] == [0, 10] and r["mean"] == pytest.approx(-0.5)
        assert r["ci"] == pytest.approx([-0.5, -0.5]) and r["verdict"] == "detected"


def test_few_prompts_flagged_and_bootstrap_is_seeded():
    run = make_run({0: {"h": [-1.0, -2.0, -0.5, -1.5, -3.0, -0.2, -1.1, -0.9]}}, steps=(0,))
    a, b = run_stats(run, seed=3), run_stats(run, seed=3)
    assert cell(a, 0, "h")["few_prompts"] and cell(a, 0, "h")["ci"] == cell(b, 0, "h")["ci"]
    assert not cell(run_stats(run, min_prompts=8), 0, "h")["few_prompts"]


def test_rejects_bad_settings():
    run = make_run({0: {"h": [-1.0] * 3}}, steps=(0,))
    with pytest.raises(ValueError):
        run_stats(run, metric="p_target")
    with pytest.raises(ValueError):
        run_stats(run, min_effect=-1)


def test_cli_reads_gz_and_writes_json(tmp_path, capsys):
    run = make_run({0: {"L0H0": [-2.0] * 30}, 10: {"L0H0": [-1.0] * 30}})
    p = tmp_path / "run.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        json.dump(run, f)
    assert load(str(p))["steps"] == [0, 10]
    j = tmp_path / "stats.json"
    assert cli(["stats", str(p), "--json", str(j)]) == 0
    text = capsys.readouterr().out
    assert "reference: paired untouched copy in the same pass" in text
    assert "L0H0 -1.000" in text and "L0H0 +1.000" in text
    assert "do not cover training seeds" in text
    out = json.loads(j.read_text())
    assert out["settings"]["min_effect"] == 0.1 and len(out["changes"]) == 1


def test_changes_subtract_the_paired_copy():
    """`circuitreel changes` must measure against the same-pass copy, not the baseline pass:
    make_run puts them 0.5 apart, and both steps share that offset, so only a reader that
    pairs gets each step's effect right."""
    from circuitreel.compare import changed_heads, run_changes
    run = make_run({0: {"L0H0": [-1.0] * 30}, 10: {"L0H0": [-4.0] * 30}})
    run["probe"] = {"heads": [{"id": "L0H0"}]}
    run["observations"] = [o if o["step"] == 0 else {**o, "null": [{"logprob": -1.0 + 0.9, "margin": 1.0}],
                                                       "effects": {"zero/L0H0": {"logprob": -1.0 + 0.9 - 4.0,
                                                                                 "margin": 1.0, "ref": 0}}}
                           for o in run["observations"]]
    first, last = run_changes(run)[("fact", "L0H0")]
    assert first == pytest.approx(-1.0) and last == pytest.approx(-4.0)
    rows = changed_heads([run, run], threshold=2.0)
    assert [r["head"] for r in rows] == ["L0H0"] and rows[0]["changes"] == pytest.approx([-3.0, -3.0])


def _runs(change, n_runs=3, spread=0.05, seed0=0):
    """Records whose L0H0 effect moves by ``change`` from step 0 to 10 (per-prompt noise)."""
    import random
    out = []
    for s in range(n_runs):
        rnd = random.Random(seed0 + s)
        first = [-1.0 + rnd.gauss(0, spread) for _ in range(30)]
        last = [x + change + rnd.gauss(0, spread) for x in first]
        out.append(make_run({0: {"L0H0": first}, 10: {"L0H0": last}}))
    return out


def test_replicated_changes_need_every_run_and_compare_with_control():
    from circuitreel.compare import replicated_changes
    runs = _runs(-1.0)
    rows = replicated_changes(runs)
    assert [(r["group"], r["target"], r["direction"]) for r in rows] == [("fact", "L0H0", -1)]
    assert rows[0]["mean"] == pytest.approx(-1.0, abs=0.05) and rows[0]["interval"][1] < 0
    # one run without the change: no longer replicated
    assert replicated_changes(runs[:2] + _runs(0.0, 1, seed0=9)) == []
    # control without the change: beyond control; control with it: also in control
    assert replicated_changes(runs, _runs(0.0, 3, seed0=20))[0]["control"] == "beyond_control"
    assert replicated_changes(runs, _runs(-1.0, 3, seed0=20))[0]["control"] == "also_in_control"


def test_changes_cli_uses_intervals_and_keeps_the_threshold_rule(tmp_path, capsys):
    paths = []
    for i, r in enumerate(_runs(-1.0) + _runs(0.0, 2, seed0=30)):
        p = tmp_path / f"r{i}.json"
        r["probe"] = {"heads": [{"id": "L0H0"}]}
        p.write_text(json.dumps(r))
        paths.append(str(p))
    assert cli(["changes", *paths[:3], "--control", *paths[3:]]) == 0
    out = capsys.readouterr().out
    assert "BEYOND CONTROL" in out and "1 of 1 replicated changes are beyond control" in out
    assert cli(["changes", *paths[:3], "--control", *paths[3:], "--threshold", "0.5"]) == 0
    assert "in all 3 runs" in capsys.readouterr().out
