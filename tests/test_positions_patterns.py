"""Patching at chosen positions, and attention patterns from a second model, each against a reference computed
another way."""
import pytest
import torch

from circuitreel import Recorder, validate_run
from circuitreel import weightswap as W
from circuitreel.integrations.hf_attention import attach
from circuitreel.recorder import effect_delta
from test_twomodel import IDS, queries_only
from test_weightswap import PLANTED, PROBES, pair

TARGETS, FOILS = [p["target"] for p in PROBES], [[p["foil"]] for p in PROBES]


def record(host, donor, **kw):
    adapter = attach(host)
    try:
        run = Recorder(host, IDS, TARGETS, every=1, ablations=(), base_model=donor, answer_group_k=0, foils=FOILS, **kw).to_dict()
    finally:
        adapter.detach()
    validate_run(run)
    return run, [next(o for o in run["observations"] if o["prompt"] == f"p{i}") for i in range(len(PROBES))]


def by_hook(host, donor, layer, head, positions):
    """The host's margins with one head's pre-projection output taken from the donor at ``positions`` only:
    two plain forward hooks on the output projection's input, no circuitreel."""
    hd = W.layout(host)["head_dim"]
    cols, out = slice(head * hd, (head + 1) * hd), []
    a, b = W.attention_layers(host)[layer], W.attention_layers(donor)[layer]
    for p in PROBES:
        ids, got = torch.tensor([p["ids"]]), {}
        h = b.o_proj.register_forward_pre_hook(lambda m, x: got.__setitem__("z", x[0]))
        with torch.no_grad():
            donor(input_ids=ids)
        h.remove()

        def swap(m, x):
            z = x[0].clone()
            where = range(z.shape[1]) if positions is None else [q if q >= 0 else z.shape[1] + q for q in positions]
            for q in where:
                z[:, q, cols] = got["z"][:, q, cols]
            return (z,)
        h = a.o_proj.register_forward_pre_hook(swap)
        with torch.no_grad():
            logits = host(input_ids=ids).logits[0, -1]
        h.remove()
        out.append(float(logits[p["target"]] - logits[p["foil"]]))
    return out


def test_a_patch_at_the_last_position_only(tmp_path):
    host, donor = queries_only(tmp_path)
    mine = W.margins(host, PROBES)
    run, obs = record(host, donor, patch_positions="last")
    assert run["interventions"]["patch_positions"]["positions"] == [-1]
    last = [effect_delta(o, "base/L0H1", "margin") for o in obs]
    want = [x - y for x, y in zip(by_hook(host, donor, 0, 1, [-1]), mine)]
    assert last == pytest.approx(want, abs=1e-4) and max(abs(x) for x in want) > 1e-4
    _, obs_all = record(host, donor)
    everywhere = [effect_delta(o, "base/L0H1", "margin") for o in obs_all]
    assert everywhere == pytest.approx([x - y for x, y in zip(by_hook(host, donor, 0, 1, None), mine)], abs=1e-4)
    assert everywhere != pytest.approx(last, abs=1e-4)             # a first-layer head matters at earlier positions too
    _, obs_two = record(host, donor, patch_positions=[0, -2])
    two = [effect_delta(o, "base/L0H1", "margin") for o in obs_two]
    assert two == pytest.approx([x - y for x, y in zip(by_hook(host, donor, 0, 1, [0, -2]), mine)], abs=1e-4)
    with pytest.raises(ValueError, match="applies to patching"):
        adapter = attach(host)
        try:
            Recorder(host, IDS, TARGETS, every=1, patch_positions="last")
        finally:
            adapter.detach()


def test_a_pattern_from_the_second_model(tmp_path):
    host, donor = queries_only(tmp_path)                    # only the planted heads' queries differ: their patterns, not their values
    mine, theirs = W.margins(host, PROBES), W.margins(donor, PROBES)
    before = {n: p.clone() for n, p in host.named_parameters()}
    run, obs = record(host, donor, base_patterns=True)
    assert set(run["interventions"]["kinds"]) == {"base", "base_pattern"}
    assert not [d for d in run["interventions"]["list"] if d["kind"] == "base_pattern" and d["target"] == "mlp"]
    # a first-layer head reads the same input in both models, so the donor's pattern there is what the host computes
    # with the donor's query weights for that head: the weight transplant of that one head
    with W.transplant(host, donor, [(0, 1)]):
        want = W.margins(host, PROBES)
    got = [effect_delta(o, "base_pattern/L0H1", "margin") for o in obs]
    assert [a + b for a, b in zip(mine, got)] == pytest.approx(want, abs=1e-4) and max(abs(g) for g in got) > 1e-4
    # with only queries changed, the pattern is all that differs in the head: the pattern patch equals the output patch
    assert got == pytest.approx([effect_delta(o, "base/L0H1", "margin") for o in obs], abs=1e-4)
    # an unchanged first-layer head has the same pattern in both models
    assert [effect_delta(o, "base_pattern/L0H0", "margin") for o in obs] == pytest.approx([0.0] * len(PROBES), abs=1e-5)
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())

    # both planted heads by pattern: the host then computes exactly as the donor
    run, obs = record(host, donor, base_patterns=True, groups={"planted": PLANTED})
    both = [effect_delta(o, "base_pattern/group_planted", "margin") for o in obs]
    assert [a + b for a, b in zip(mine, both)] == pytest.approx(theirs, abs=1e-3)

    # when the donor's output projection differs, the pattern still moves, and it is not the whole difference
    host, donor = pair(tmp_path)
    run, obs = record(host, donor, base_patterns=True, groups={"planted": PLANTED})
    both = [effect_delta(o, "base_pattern/group_planted", "margin") for o in obs]
    assert [a + b for a, b in zip(W.margins(host, PROBES), both)] != pytest.approx(W.margins(donor, PROBES), abs=1e-3)

    adapter = attach(host)
    try:
        with pytest.raises(ValueError, match="base_patterns needs"):
            Recorder(host, IDS, TARGETS, every=1, base_patterns=True)
    finally:
        adapter.detach()


def test_the_swap_prints_patterns_and_positions(tmp_path, capsys):
    host, donor = queries_only(tmp_path)
    res = W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED}, controls=1, seed=1, n_boot=100, outputs=True, patterns=True)
    row = next(r for r in res["effects"] if r["name"] == "planted")
    assert row["share_of_gap"] == pytest.approx(1.0, abs=1e-3) and row["output_share_of_gap"] == pytest.approx(1.0, abs=1e-3)
    assert row["pattern_share_of_gap"] == pytest.approx(1.0, abs=1e-3)
    text = "\n".join(W.lines(res))
    assert "by weight" in text and "by output" in text and "by pattern" in text
    last = W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED}, n_boot=100, outputs=True, positions="last")
    row_last = next(r for r in last["effects"] if r["name"] == "planted")
    assert row_last["patch_positions"] == "last" and abs(row_last["output_share_of_gap"] - 1.0) > 1e-3
    assert "at the last position" in "\n".join(W.lines(last))


def test_accuracy_beside_the_margin_and_prompts_in_chunks(tmp_path, monkeypatch):
    host, donor = queries_only(tmp_path)
    plain = [{"ids": p["ids"], "target": p["target"]} for p in PROBES]            # no foil: the margin is log P(target)
    kw = dict(heads=[(0, 1), (1, 2)], groups={"planted": PLANTED}, controls=1, seed=1, n_boot=100, outputs=True, patterns=True)
    res = W.weight_swap(host, donor, plain, **kw)
    _, host_top = W.scores(host, plain)
    _, donor_top = W.scores(donor, plain)
    assert res["host"]["accuracy"] == sum(host_top) / 4 and res["donor"]["accuracy"] == sum(donor_top) / 4
    assert res["margin_is"] == "log P(target)"
    row = next(r for r in res["effects"] if r["name"] == "planted")
    # by weight, by output and by pattern the planted heads make the host the donor, so each accuracy is the donor's
    assert row["accuracy"] == row["output_accuracy"] == row["pattern_accuracy"] == res["donor"]["accuracy"]
    assert all("output_accuracy" in r and 0.0 <= r["output_accuracy"] <= 1.0 for r in res["effects"])
    assert "accuracy host" in "\n".join(W.lines(res)) and ", accuracy " in W.line(row)
    # the same measurement with one prompt to a recorder pass
    monkeypatch.setattr(W, "PASS_TOKENS", 1)
    again = W.weight_swap(host, donor, plain, **kw)
    for a, b in zip(sorted(res["effects"], key=lambda r: r["name"]), sorted(again["effects"], key=lambda r: r["name"])):
        assert a["name"] == b["name"] and a["output_accuracy"] == b["output_accuracy"] and a["pattern_accuracy"] == b["pattern_accuracy"]
        assert a["output_change"] == pytest.approx(b["output_change"], abs=1e-4) and a["pattern_change"] == pytest.approx(b["pattern_change"], abs=1e-4)
    # with a foil the recorder's margin is against the foil, so no accuracy is claimed for the patched rows
    with_foil = W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED}, n_boot=50, outputs=True)
    assert "output_accuracy" not in with_foil["effects"][0] and "accuracy" in with_foil["effects"][0]
