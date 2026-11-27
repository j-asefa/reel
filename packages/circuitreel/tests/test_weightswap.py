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
    # no control holds a head of another named group or a head it was told to avoid
    two = W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED, "other": [(0, 0), (1, 0)]}, controls=4, seed=2, n_boot=50,
                        avoid=[(0, 3), (1, 1)])
    drawn = {h for r in two["effects"] if r["kind"] == "control" for h in r["heads"]}
    assert len([r for r in two["effects"] if r["kind"] == "control"]) == 8 and not drawn & {"L0H1", "L1H2", "L0H0", "L1H0", "L0H3", "L1H1"}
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
    assert main(args) == 2 and "give --heads, --group, --neurons, --changed-neurons or --parts" in capsys.readouterr().err


NEURONS = [(0, 3), (0, 40), (1, 7)]


def neuron_pair(tmp_path):
    from transformers import AutoModelForCausalLM
    host = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path)).eval()
    donor = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path)).eval()
    with torch.no_grad():                                  # as a merged (IA)3 adapter does: one column of down_proj per neuron
        for layer, j in NEURONS:
            W.mlp_layers(donor)[layer].down_proj.weight[:, j] *= 3.0
    return host, donor


def test_neurons_whose_weights_changed_are_found_and_carry_everything(tmp_path):
    host, donor = neuron_pair(tmp_path)
    d = W.neuron_changes(host, donor)
    assert d.shape == (2, 64) and {(int(a), int(b)) for a, b in (d > 0).nonzero().tolist()} == set(NEURONS)
    assert set(W.most_changed_neurons(host, donor, 0.5)) == set(NEURONS)          # never a neuron that did not change
    assert len(W.most_changed_neurons(host, donor, 2 / 128)) == 2
    c = W.changed(host, donor)
    assert (c["neurons_changed"], c["neurons"], c["heads_changed"]) == (3, 128, 0)
    assert c["share_in_neurons"] == 1.0 and c["share_elsewhere"] == 0.0 and c["share_in_heads"] == 0.0
    before = {n: p.clone() for n, p in host.named_parameters()}
    with W.transplant_neurons(host, donor, NEURONS):
        assert W.margins(host, PROBES) == pytest.approx(W.margins(donor, PROBES), abs=1e-5)
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())
    with W.transplant_neurons(host, donor, [(0, 5), (1, 9)]):                     # neurons that are the same in both
        assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())

    res = W.weight_swap(host, donor, PROBES, neuron_groups={"changed": NEURONS}, controls=2, seed=4, n_boot=200)
    by = {r["name"]: r for r in res["effects"]}
    assert by["changed"]["kind"] == "neurons" and (by["changed"]["neurons"], by["changed"]["layers"]) == (3, 2)
    assert by["changed"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3)
    controls = [r for r in res["effects"] if r["kind"] == "control"]
    assert len(controls) == 2 and all(r["neurons"] == 3 and r["change"] == 0.0 for r in controls)
    assert sum(r["kind"] == "control" for r in W.weight_swap(host, donor, PROBES, neuron_groups={"changed": NEURONS}, n_boot=50)["effects"]) == W.NEURON_CONTROLS
    assert not [r for r in W.weight_swap(host, donor, PROBES, groups={"g": [(0, 0)]}, n_boot=50)["effects"] if r["kind"] == "control"]
    text = "\n".join(W.lines(res))
    assert "3 of 128 MLP neurons' own weights 100.0%" in text and "no set of heads can carry" in text
    assert "neurons changed (3 neurons in 2 layers)" in text
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())


def test_an_ia3_adapter_is_merged_and_its_neurons_are_the_ones_that_changed(tmp_path, capsys):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    base = base_dir(tmp_path)
    m = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(base),
                            peft.IA3Config(target_modules=["down_proj"], feedforward_modules=["down_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "ia3_l" in name and ".layers.0." in name:
                p.view(-1)[[3, 40]] = 2.5                  # two neurons of layer 0 rescaled; every other scale stays 1
    m.save_pretrained(tmp_path / "ia3")
    donor = W.load(str(tmp_path / "ia3"), base=str(base), device="cpu")
    host = W.load(str(base), device="cpu")
    assert {(int(a), int(b)) for a, b in (W.neuron_changes(host, donor) > 0).nonzero().tolist()} == {(0, 3), (0, 40)}
    with pytest.raises(W.SwapError, match="give --base"):
        W.load(str(tmp_path / "ia3"))
    probes = tmp_path / "p.jsonl"
    probes.write_text("".join(json.dumps({"ids": p["ids"], "target_id": p["target"], "foil_id": p["foil"]}) + "\n" for p in PROBES))
    args = ["swap", str(base), str(tmp_path / "ia3"), "--base", str(base), "--probes", str(probes), "--device", "cpu"]
    assert main(args + ["--changed-neurons", "0.05", "--controls", "1"]) == 0
    out = capsys.readouterr().out
    assert "2 of 128 MLP neurons" in out and "neurons most_changed_0.05 (2 neurons in 1 layers)" in out and "100% of the gap" in out
    (tmp_path / "n.json").write_text("[[0, 3]]")
    assert main(args + ["--neurons", f"one={tmp_path / 'n.json'}"]) == 0 and "neurons one (1 neurons" in capsys.readouterr().out
    assert main(args + ["--neurons", "one=/nowhere.json"]) == 2


def test_gpt2_heads_and_neurons_move_the_same_way():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=16, n_positions=16)
    host = GPT2LMHeadModel(cfg).eval()
    donor = GPT2LMHeadModel(cfg).eval()
    donor.load_state_dict(host.state_dict())
    lay = W.layout(host)
    assert lay == {"layers": 2, "heads": 4, "kv_heads": 4, "head_dim": 8}
    with torch.no_grad():                                  # the donor differs in two heads (q, k, v, their biases, output rows)
        for layer, head in PLANTED:
            for p, idx in W._slices(W.attention_layers(donor)[layer], lay, head, True):
                p[idx] += torch.randn_like(p[idx])
    c = W.changed(host, donor)
    assert set(c["per_head"]) == {"L0H1", "L1H2"} and c["share_in_heads"] == 1.0 and c["neurons_changed"] == 0
    before = {n: p.clone() for n, p in host.named_parameters()}
    with W.transplant(host, donor, PLANTED) as left:
        assert left == [] and W.margins(host, PROBES) == pytest.approx(W.margins(donor, PROBES), abs=1e-5)
    with W.transplant(host, donor, [(0, 1)]):
        assert W.margins(host, PROBES) != pytest.approx(W.margins(donor, PROBES), abs=1e-3)
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())

    donor.load_state_dict(host.state_dict())
    with torch.no_grad():                                  # now one MLP neuron: its input column, bias and output row
        mlp = W.mlp_layers(donor)[1]
        mlp.c_fc.weight[:, 5] += 1.0
        mlp.c_fc.bias[5] += 1.0
        mlp.c_proj.weight[5] += 1.0
    assert (W.neuron_changes(host, donor) > 0).nonzero().tolist() == [[1, 5]]
    assert W.changed(host, donor)["share_in_neurons"] == 1.0
    with W.transplant_neurons(host, donor, [(1, 5)]):
        assert W.margins(host, PROBES) == pytest.approx(W.margins(donor, PROBES), abs=1e-5)
    assert all(torch.equal(p, before[n]) for n, p in host.named_parameters())


def test_whole_parts_and_the_query_key_against_value_output_split(tmp_path):
    host, donor = pair(tmp_path)                           # the donor differs in two heads' queries and outputs: attention only
    before = [{n: p.clone() for n, p in m.named_parameters()} for m in (host, donor)]
    parts = W.parameter_parts(host)
    assert set(parts.values()) <= set(W.PARTS) and len(parts) == len(before[0])
    assert {"attention", "mlp", "norms", "embeddings"} <= set(parts.values())
    assert all(v == "attention" for n, v in parts.items() if "self_attn" in n) and all(v == "mlp" for n, v in parts.items() if ".mlp." in n)
    res = W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED}, n_boot=100, parts=True)
    by = {r["name"]: r for r in res["effects"]}
    assert by["attention"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3) and by["attention"]["kind"] == "part"
    assert all(by[k]["change"] == 0.0 for k in ("mlp", "norms", "embeddings") if k in by)
    qk, ov = by["planted:queries_and_keys"], by["planted:values_and_outputs"]
    assert qk["kind"] == ov["kind"] == "split" and abs(qk["change"]) > 1e-4 and abs(ov["change"]) > 1e-4
    assert qk["shared_keys_values_left_behind"] == ["L0H1", "L1H2"]          # this tiny Llama's heads share keys and values
    text = "\n".join(W.lines(res))
    assert "part attention" in text and "moved alone" in text and "split planted:queries_and_keys" in text
    for m, saved in zip((host, donor), before):                               # both models are exactly as they were
        assert all(torch.equal(p, saved[n]) for n, p in m.named_parameters())
    # a donor that differs in queries only: the query-key split is everything and the value-output split nothing
    with torch.no_grad():
        for a_, b_ in zip(W.attention_layers(host), W.attention_layers(donor)):
            b_.o_proj.weight.copy_(a_.o_proj.weight)
    by = {r["name"]: r for r in W.weight_swap(host, donor, PROBES, groups={"planted": PLANTED}, n_boot=50, parts=True)["effects"]}
    assert by["planted:queries_and_keys"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3) and by["planted:values_and_outputs"]["change"] == 0.0
    # GPT-2: a changed MLP neuron is the MLP part, and nothing else
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=16, n_positions=16)
    g_host, g_donor = GPT2LMHeadModel(cfg).eval(), GPT2LMHeadModel(cfg).eval()
    g_donor.load_state_dict(g_host.state_dict())
    with torch.no_grad():
        W.mlp_layers(g_donor)[1].c_fc.bias[5] += 2.0
    by = {r["name"]: r for r in W.weight_swap(g_host, g_donor, PROBES, n_boot=50, parts=True)["effects"]}
    assert by["mlp"]["share_of_gap"] == pytest.approx(1.0, abs=1e-3) and by["attention"]["change"] == 0.0 and by["embeddings"]["change"] == 0.0
