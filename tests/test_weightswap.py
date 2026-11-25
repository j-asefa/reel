"""The weight swap on a tiny Llama with grouped-query attention (4 heads, 2 key/value heads per layer)."""
import json

import pytest
import torch

from circuitreel import weightswap as W
from circuitreel.cli import main
from test_offline import base_dir

PROBES = [{"ids": [1, 5, 2, 7, 1], "target": 5, "foil": 7}, {"ids": [3, 8, 4, 9, 3], "target": 8, "foil": 9},
          {"ids": [2, 6, 1, 10, 5], "target": 10, "foil": 6}, {"ids": [4, 4, 9, 2, 8], "target": 2, "foil": 3}]
PLANTED = [(0, 1), (1, 2)]


def pair(tmp_path):
    from transformers import AutoModelForCausalLM
    host = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path)).eval()
    donor = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path)).eval()
    lay = W.layout(donor)
    torch.manual_seed(3)
    with torch.no_grad():                                  # the donor differs from the host in two heads' q and o only
        for layer, head in PLANTED:
            att = W.attention_layers(donor)[layer]
            rows = slice(head * lay["head_dim"], (head + 1) * lay["head_dim"])
            att.q_proj.weight[rows] += torch.randn_like(att.q_proj.weight[rows])
            att.o_proj.weight[:, rows] += torch.randn_like(att.o_proj.weight[:, rows])
    return host, donor


def test_layout_and_where_the_weights_differ(tmp_path):
    host, donor = pair(tmp_path)
    assert W.layout(host) == {"layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 8}
    c = W.changed(host, donor)
    assert set(c["per_head"]) == {"L0H1", "L1H2"} and c["heads_changed"] == 2 and c["share_in_heads"] == 1.0
    assert c["share_elsewhere"] == 0.0 and not c["elsewhere"] and not c["identical"]
    assert W.changed(host, host)["identical"]
    assert W.parse_heads("L0H1, l1h2+L1H3") == [(0, 1), (1, 2), (1, 3)]
    with pytest.raises(W.SwapError):
        W.parse_heads("head 3")


def test_the_planted_heads_carry_everything_and_the_host_is_restored(tmp_path):
    host, donor = pair(tmp_path)
    before = {n: p.clone() for n, p in host.named_parameters()}
    want = W.margins(donor, PROBES)
    with W.transplant(host, donor, PLANTED) as left:
        got = W.margins(host, PROBES)
        assert left == []                                  # the shared keys and values are the same in both models
    assert got == pytest.approx(want, abs=1e-5)            # every weight that differs is in those heads: the host is now the donor
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())
    with W.transplant(host, donor, [(0, 1)]):
        assert W.margins(host, PROBES) != pytest.approx(want, abs=1e-3)
    with W.transplant(host, donor, [(0, 0)]):              # a head whose weights are the same in both: nothing happens
        assert W.margins(host, PROBES) == pytest.approx(W.margins(donor.__class__.from_pretrained(base_dir(tmp_path)).eval(), PROBES), abs=1e-6)

    res = W.weight_swap(host, donor, PROBES, heads="all", groups={"planted": PLANTED}, controls=2, seed=1, n_boot=200)
    by = {r["name"]: r for r in res["effects"]}
    assert by["planted"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3) and by["planted"]["kind"] == "group"
    assert "shared_keys_values_left_behind" not in by["planted"]
    assert by["L0H0"]["change"] == 0.0 and by["L0H0"]["interval"] == [0.0, 0.0]
    controls = [r for r in res["effects"] if r["kind"] == "control"]
    assert len(controls) == 2 and all(not set(r["heads"]) & {"L0H1", "L1H2"} and r["change"] == 0.0 for r in controls)
    assert res["noise"] == 0.0 and len([r for r in res["effects"] if r["kind"] == "head"]) == 8
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())
    text = "\n".join(W.lines(res))
    assert "weights differ in 2 of 8 heads" in text and "group planted (L0H1 L1H2)" in text and "100% of the gap" in text


def test_whole_key_value_groups_move_and_the_command_runs(tmp_path, capsys):
    host, donor = pair(tmp_path)
    with torch.no_grad():
        W.attention_layers(donor)[0].k_proj.weight[:8] += 1.0      # the keys heads 0 and 1 of layer 0 share
    c = W.changed(host, donor)
    assert c["shared_keys_values"] == {"L0": pytest.approx(8 * 32)} and 0 < c["share_in_shared_keys_values"] < 1
    with W.transplant(host, donor, [(0, 0), (0, 1), (1, 2)]) as left:
        assert left == []                                  # layer 0's group is whole, so its keys moved; layer 1's are the same
        assert W.margins(host, PROBES) == pytest.approx(W.margins(donor, PROBES), abs=1e-5)
    with W.transplant(host, donor, [(0, 1)]) as left:
        assert left == [(0, 1)]                            # half a group: the keys that differ stay behind, and it says so
    host.save_pretrained(tmp_path / "host")
    donor.save_pretrained(tmp_path / "donor")
    probes = tmp_path / "p.jsonl"
    probes.write_text("".join(json.dumps({"ids": p["ids"], "target_id": p["target"], "foil_id": p["foil"]}) + "\n" for p in PROBES))
    args = ["swap", str(tmp_path / "host"), str(tmp_path / "donor"), "--probes", str(probes), "--device", "cpu"]
    assert main(args + ["--group", "g=L0H0+L0H1+L1H2", "--controls", "1", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "group g (L0H0 L0H1 L1H2)" in out and "control control1_for_g" in out
    assert json.loads((tmp_path / "o" / W.FILE).read_text())["format"] == W.FORMAT
    assert main(args) == 2 and "give --heads, --group, or both" in capsys.readouterr().err
