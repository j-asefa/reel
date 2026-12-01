"""The removal check's shared pieces on small random models in float64 (scripts/removal_check/removal_lib.py): units
and norms add up, the signed product is what reverting a small change does, reverting everything gives the donor and
is put back exactly, fills and controls follow the plan's rules."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "removal_check"))
import removal_lib as L  # noqa: E402
from circuitreel import weightswap as W  # noqa: E402


def llama(eps):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                        num_key_value_heads=4, max_position_embeddings=64)).double().eval()
    tuned = copy.deepcopy(base)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in tuned.named_parameters():
            if any(x in n for x in ("q_proj", "k_proj", "v_proj", "o_proj")):
                p.add_(eps * torch.randn(p.shape, generator=g, dtype=torch.float64))
            elif "up_proj" in n:
                p.add_(0.1 * eps * torch.randn(p.shape, generator=g, dtype=torch.float64))       # a little outside attention, as FLoat
    ids = torch.randint(5, 119, (6, 10), generator=g)
    tgt = torch.randint(5, 119, (6,), generator=g)
    for m in (base, tuned):
        for p in m.parameters():
            p.requires_grad_(False)
    return base, tuned, ids, tgt


def gpt2(eps):
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=120, n_embd=32, n_layer=3, n_head=4, n_positions=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)).double().eval()
    tuned = copy.deepcopy(base)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in tuned.parameters():
            p.add_(eps * torch.randn(p.shape, generator=g, dtype=torch.float64))
    ids = torch.randint(5, 119, (6, 9), generator=g)
    tgt, foil = torch.randint(5, 119, (6,), generator=g), torch.randint(5, 119, (6,), generator=g)
    for m in (base, tuned):
        for p in m.parameters():
            p.requires_grad_(False)
    return base, tuned, ids, tgt, foil


def logprob(model, ids, tgt):
    lg = model(input_ids=ids).logits[:, -1]
    return (lg.gather(-1, tgt[:, None]).squeeze(-1) - lg.logsumexp(-1)).mean()


def margin(model, ids, tgt, foil):
    lg = model(input_ids=ids).logits[:, -1]
    return (lg.gather(-1, tgt[:, None]) - lg.gather(-1, foil[:, None])).mean()


def test_llama_units_add_up_to_the_attention_change():
    base, tuned, _, _ = llama(1e-2)
    heads, sl = L.head_keys(tuned), L.slice_keys(tuned)
    assert len(heads) == 12 and len(sl) == 48
    nh, ns = L.norms(tuned, base, heads), L.norms(tuned, base, sl)
    att = sum(float((pa.double() - pb.double()).pow(2).sum()) for (n, pa), (_, pb) in zip(tuned.named_parameters(), base.named_parameters())
              if any(x in n for x in ("q_proj", "k_proj", "v_proj", "o_proj")))
    assert sum(nh.values()) == pytest.approx(att, rel=1e-12)
    for _, layer, h in heads:
        assert sum(ns[("s", layer, h, p)] for p in "qkvo") == pytest.approx(nh[("h", layer, h)], rel=1e-12)
    assert W.changed(tuned, base)["share_in_heads"] == pytest.approx(att / (att + sum(
        float((pa.double() - pb.double()).pow(2).sum()) for (n, pa), (_, pb) in zip(tuned.named_parameters(), base.named_parameters()) if "up_proj" in n)), rel=1e-6)


@pytest.mark.parametrize("keys_of", [L.head_keys, L.slice_keys])
def test_signed_product_is_the_loss_from_reverting_a_small_change(keys_of):
    base, tuned, ids, tgt = llama(1e-4)
    keys = keys_of(tuned)
    with L.gradients(tuned, keys, lambda: logprob(tuned, ids, tgt)):
        signed, unsigned = L.products(tuned, base, keys)
    m0 = float(logprob(tuned, ids, tgt))
    big = sorted(keys, key=lambda k: -abs(signed[k]))[:6]
    for k in big:
        with L.reverted(tuned, base, [k]):
            loss = m0 - float(logprob(tuned, ids, tgt))
        assert loss == pytest.approx(signed[k], rel=0.02), (k, loss, signed[k])          # part A: loss of M = +product
    assert all(unsigned[k] >= abs(signed[k]) - 1e-18 for k in keys)
    if keys_of is L.head_keys:                                                         # a head's unsigned score is its four slices'
        sl = L.slice_keys(tuned)
        with L.gradients(tuned, sl, lambda: logprob(tuned, ids, tgt)):
            s2, _ = L.products(tuned, base, sl)
        for k in keys:
            assert unsigned[k] == pytest.approx(sum(abs(s2[("s", k[1], k[2], p)]) for p in "qkvo"), rel=1e-9)
            assert signed[k] == pytest.approx(sum(s2[("s", k[1], k[2], p)] for p in "qkvo"), rel=1e-9, abs=1e-18)


def test_override_replaces_the_subtraction():
    base, tuned, ids, tgt = llama(1e-3)
    keys = L.head_keys(tuned)
    over = {id(pa): (pa.double() - pb.double()) * 2 for pa, pb in zip(L.unit_parameters(tuned, keys), L.unit_parameters(base, keys))}
    n1, n2 = L.norms(tuned, base, keys), L.norms(tuned, base, keys, over)
    assert all(n2[k] == pytest.approx(4 * n1[k], rel=1e-12) for k in keys)


def test_reverting_every_head_is_the_identity_the_plan_names_and_is_put_back():
    base, tuned, ids, _ = llama(1e-2)
    keys = L.head_keys(tuned)
    before = tuned(input_ids=ids).logits.clone()
    with L.reverted(tuned, base, keys):
        all_heads = tuned(input_ids=ids).logits
    outside = [n for n, _ in base.named_parameters() if not any(x in n for x in ("q_proj", "k_proj", "v_proj", "o_proj"))]
    other = copy.deepcopy(base)
    with torch.no_grad():
        sd = dict(tuned.named_parameters())
        for n, p in other.named_parameters():
            if n in outside:
                p.copy_(sd[n])
    assert torch.equal(all_heads, other(input_ids=ids).logits)                         # F with all heads reverted == B with F's rest
    assert not torch.equal(all_heads, base(input_ids=ids).logits)
    assert torch.equal(tuned(input_ids=ids).logits, before)
    with pytest.raises(ValueError):
        with L.reverted(tuned, base, [keys[0], keys[0]]):
            pass


def test_gpt2_units_signs_and_totals():
    base, tuned, ids, tgt, foil = gpt2(1e-4)
    heads, mlps, neurons = L.head_keys(tuned), L.mlp_keys(tuned), L.neuron_keys(tuned)
    assert len(heads) == 12 and len(mlps) == 3 and len(neurons) == 3 * 128
    nm, nn = L.norms(tuned, base, mlps), L.norms(tuned, base, neurons)
    for _, layer in mlps:                                                              # the 156-unit total equals grad_fine's
        assert sum(nn[("n", layer, j)] for j in range(128)) == pytest.approx(nm[("m", layer)], rel=1e-12)
    units = heads + mlps
    included = sum(L.norms(tuned, base, units).values())
    names = dict(tuned.named_parameters())
    expect = sum(float((names[n].double() - p.double()).pow(2).sum()) for n, p in base.named_parameters()
                 if ("attn.c_attn" in n or "attn.c_proj.weight" in n or "mlp.c_fc" in n or "mlp.c_proj.weight" in n))
    assert included == pytest.approx(expect, rel=1e-12)                                # the two shared biases, norms and embeddings are out
    with L.gradients(tuned, units, lambda: margin(tuned, ids, tgt, foil)):
        signed, _ = L.products(tuned, base, units)
    m0 = float(margin(tuned, ids, tgt, foil))
    for k in sorted(units, key=lambda k: -abs(signed[k]))[:5]:
        with L.reverted(tuned, base, [k]):
            gain = float(margin(tuned, ids, tgt, foil)) - m0
        assert gain == pytest.approx(-signed[k], rel=0.02), (k, gain, signed[k])       # part B: gain in margin = -product
    with L.reverted(tuned, base, units):
        pass
    assert float(margin(tuned, ids, tgt, foil)) == m0


def test_orders_fills_and_accounts():
    keys = [("h", 0, 0), ("h", 0, 1), ("h", 1, 0), ("h", 1, 1)]
    assert L.order_by({keys[0]: 1.0, keys[1]: 2.0, keys[2]: 2.0, keys[3]: -1.0}) == [keys[1], keys[2], keys[0], keys[3]]
    assert L.order_by({("s", 0, 0, "o"): 1.0, ("s", 0, 0, "q"): 1.0, ("s", 0, 0, "v"): 1.0, ("s", 0, 0, "k"): 1.0}) == \
        [("s", 0, 0, p) for p in "qkvo"]
    norm = {keys[0]: 10.0, keys[1]: 14.6, keys[2]: 29.4, keys[3]: 46.0}
    v = L.fill(keys, norm, 100.0, 0.25)
    assert [x["variant"] for x in v] == ["under"] and v[0]["keys"] == keys[:2] and v[0]["share"] == pytest.approx(0.246)   # within the floor: no over
    v = L.fill(keys, norm, 100.0, 0.40)
    assert [x["variant"] for x in v] == ["under", "over"] and v[1]["keys"] == keys[:3] and v[1]["share"] == pytest.approx(0.54)
    assert L.account(keys[:2], norm, 100.0) < 1e-12
    with pytest.raises(ValueError):
        L.account([keys[0], keys[0]], norm, 100.0)
    assert L.random_order(keys, 3) == L.random_order(list(reversed(keys)), 3) and sorted(L.random_order(keys, 3)) == keys


def test_layer_matched_controls():
    all_keys = [("h", layer, h) for layer in range(3) for h in range(4)]
    scores = {k: float(k[2]) for k in all_keys}
    chosen = [("h", 0, 0), ("h", 1, 0), ("h", 1, 1), ("h", 1, 2)]                       # one of four in layer 0, three of four in layer 1
    cs = L.layer_matched(chosen, scores, all_keys, 5, seed=7)
    assert len(cs) == 5 and cs == L.layer_matched(chosen, scores, all_keys, 5, seed=7)
    for c in cs:
        assert sum(1 for k in c["keys"] if k[1] == 0) == 1 and sum(1 for k in c["keys"] if k[1] == 1) == 3 and len(set(c["keys"])) == 4
        assert ("h", 0, 0) not in c["keys"]
        assert ("h", 1, 3) in c["keys"] and ("h", 1, 0) in c["keys"] and ("h", 1, 1) in c["keys"]     # the other head, then the chosen's lowest scores
        assert c["overlap"] == pytest.approx(2 / 4)


def test_sign_checks():
    order = [("h", 0, i) for i in range(5)]
    measured = {k: 1.0 - 0.3 * k[2] for k in order}
    assert L.tenth(5) == 1 and L.tenth(1024) == 102
    assert L.sign_checks(order, measured, order)["ok"]
    rev = list(reversed(order))
    bad = L.sign_checks(rev, measured, rev)
    assert not bad["a"] and not bad["b"] and not bad["ok"]
    assert L.sign_checks(order, measured)["ok"] and "b" not in L.sign_checks(order, measured)
