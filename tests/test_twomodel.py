"""A second model as the source of the recorder's base interventions, and the output column of the weight swap."""
import json

import pytest
import torch

from circuitreel import Recorder
from circuitreel import weightswap as W
from circuitreel.cli import main
from circuitreel.integrations.hf_attention import attach
from circuitreel.recorder import effect_delta
from circuitreel.twomodel import TwoModelError, as_model
from test_weightswap import PLANTED, PROBES, pair

IDS = [p["ids"] for p in PROBES]


def test_inside_the_context_the_model_is_the_other_model_and_afterwards_itself(tmp_path):
    host, donor = pair(tmp_path)
    ids = torch.tensor(IDS[:2])
    with torch.no_grad():
        mine, theirs = host(input_ids=ids).logits, donor(input_ids=ids).logits
    assert not torch.allclose(mine, theirs, atol=1e-4)
    before = [{n: p.clone() for n, p in m.named_parameters()} for m in (host, donor)]
    flags = [p.requires_grad for p in host.parameters()]
    ctx = as_model(host, donor)
    with ctx(), torch.no_grad():
        assert torch.equal(host(input_ids=ids).logits, theirs)
    with pytest.raises(ZeroDivisionError):                                  # restored after an exception too
        with ctx():
            1 / 0
    for m, saved in zip((host, donor), before):
        assert all(torch.equal(p, saved[n]) for n, p in m.named_parameters())
    assert [p.requires_grad for p in host.parameters()] == flags
    with torch.no_grad():
        assert torch.equal(host(input_ids=ids).logits, mine)
    with pytest.raises(TwoModelError, match="same object"):
        as_model(host, host)
    with pytest.raises(TwoModelError, match="do not have the same parameters"):
        as_model(host, torch.nn.Linear(2, 2))
    adapter = attach(host)
    with pytest.raises(ValueError, match="not both"):
        Recorder(host, IDS, [p["target"] for p in PROBES], every=1, base_model=donor, base_context=ctx)
    adapter.detach()


def queries_only(tmp_path):
    """A host and a donor that differ only in the query weights of the planted heads: what those heads compute
    before the output projection differs, and the projection itself does not."""
    host, donor = pair(tmp_path)
    with torch.no_grad():
        for a_, b_ in zip(W.attention_layers(host), W.attention_layers(donor)):
            b_.o_proj.weight.copy_(a_.o_proj.weight)
    return host, donor


def test_the_recorder_takes_head_outputs_from_a_second_model(tmp_path):
    host, donor = queries_only(tmp_path)                     # the donor differs in L0H1 and L1H2 only
    before = {n: p.clone() for n, p in host.named_parameters()}
    want_host, want_donor = W.margins(host, PROBES), W.margins(donor, PROBES)
    adapter = attach(host)
    run = Recorder(host, IDS, [p["target"] for p in PROBES], every=1, ablations=(), base_model=donor, answer_group_k=0,
                   groups={"planted": PLANTED, "other": [(0, 0), (1, 0)]}, foils=[[p["foil"]] for p in PROBES]).to_dict()
    assert set(run["interventions"]["kinds"]) == {"base"}
    obs = [next(o for o in run["observations"] if o["prompt"] == f"p{i}") for i in range(len(PROBES))]
    assert [o["baseline"]["margin"] for o in obs] == pytest.approx(want_host, abs=1e-4)
    # L1H2 is in the last layer: with its output taken from the donor, everything above layer 0's change is the donor's
    with W.transplant(host, donor, [(1, 2)]):
        only_last = W.margins(host, PROBES)
    got = [effect_delta(o, "base/L1H2", "margin") for o in obs]
    assert got != pytest.approx([0.0] * len(PROBES), abs=1e-3)
    # both planted heads by output: layer 0 then leaves the donor's residual stream, and every other head has the same
    # weights reading the same input, so the host computes exactly as the donor
    both = [effect_delta(o, "base/group_planted", "margin") for o in obs]
    assert [a + b for a, b in zip(want_host, both)] == pytest.approx(want_donor, abs=1e-3)
    # a head whose weights are the same, in the first layer, has the same output in both models: nothing to patch
    assert [effect_delta(o, "base/L0H0", "margin") for o in obs] == pytest.approx([0.0] * len(PROBES), abs=1e-5)
    # unchanged heads of the last layer do carry something by output: they read what layer 0's changed head wrote
    assert max(abs(effect_delta(o, "base/group_other", "margin")) for o in obs) > 1e-4
    assert only_last != pytest.approx(want_donor, abs=1e-3)                # the weights of L1H2 alone are not the donor
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())
    adapter.detach()

    # the patch replaces what a head computes before its output projection (TransformerLens's hook_z). When the
    # donor's output projection differs too, the same patch does not make the host the donor: that part is weights.
    host, donor = pair(tmp_path)
    want_host, want_donor = W.margins(host, PROBES), W.margins(donor, PROBES)
    adapter = attach(host)
    run = Recorder(host, IDS, [p["target"] for p in PROBES], every=1, ablations=(), base_model=donor, answer_group_k=0,
                   groups={"planted": PLANTED}, foils=[[p["foil"]] for p in PROBES]).to_dict()
    adapter.detach()
    both = [effect_delta(next(o for o in run["observations"] if o["prompt"] == f"p{i}"), "base/group_planted", "margin") for i in range(len(PROBES))]
    assert [a + b for a, b in zip(want_host, both)] != pytest.approx(want_donor, abs=1e-3)


def test_the_swap_prints_outputs_beside_weights(tmp_path, capsys):
    host, donor = pair(tmp_path)
    res = W.weight_swap(host, donor, PROBES, heads="all", groups={"planted": PLANTED}, controls=2, seed=1, n_boot=200, outputs=True)
    by = {r["name"]: r for r in res["effects"]}
    assert by["planted"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3)   # by weight the planted heads are everything
    assert all("output_change" in r and len(r["output_interval"]) == 2 for r in res["effects"])
    assert by["L0H0"]["output_change"] == pytest.approx(0.0, abs=1e-5) and by["L0H0"]["change"] == 0.0
    # a last-layer head that was not changed still carries part of the difference by output: it reads layer 0's change
    downstream = [by[f"L1H{h}"] for h in (0, 1, 3)]
    assert all(r["change"] == 0.0 for r in downstream) and any(abs(r["output_change"]) > 1e-3 for r in downstream)
    text = "\n".join(W.lines(res))
    assert "by weight" in text and "by output" in text
    host2, donor2 = pair(tmp_path)
    plain = W.weight_swap(host2, donor2, PROBES, groups={"planted": PLANTED}, n_boot=50)
    assert "output_change" not in plain["effects"][0] and "by output" not in "\n".join(W.lines(plain))

    probes = tmp_path / "p.jsonl"
    probes.write_text("".join(json.dumps({"ids": p["ids"], "target_id": p["target"], "foil_id": p["foil"]}) + "\n" for p in PROBES))
    donor.save_pretrained(tmp_path / "donor")
    from test_offline import base_dir
    capsys.readouterr()
    assert main(["swap", str(base_dir(tmp_path)), str(tmp_path / "donor"), "--probes", str(probes), "--device", "cpu",
                 "--group", "g=L0H1+L1H2", "--outputs"]) == 0
    assert "by output" in capsys.readouterr().out
