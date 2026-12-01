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


# ------------------------------------------------------------------------------------------------ rscore.py
import numpy as np  # noqa: E402

import rscore as S  # noqa: E402


def _world(n=700, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.random(n) < 0.65
    ft = np.where(base, rng.random(n) < 0.95, rng.random(n) < 0.6)
    groups = np.repeat(np.arange(n // 7), 7)
    return rng, base.astype(float), ft.astype(float), groups


def test_lead_bars_and_the_ratio_inside_each_draw():
    rng, base, ft, groups = _world()
    full = np.where(rng.random(len(base)) < 0.9, base, ft)                             # removes about 0.9 of the gain
    none = ft.copy()
    assert S.ratio(none, ft, base) == 0 and S.ratio(base, ft, base) == pytest.approx(1)
    r = S.lead(full, none, ft, base, groups)
    assert r["verdict"] == "holds" and r["low"] < r["lead"] < r["high"] and r["lead"] == pytest.approx(S.ratio(full, ft, base))
    assert S.lead(none, none, ft, base, groups)["verdict"] == "fails"
    assert S.lead(full, none, ft, base, groups) == S.lead(full, none, ft, base, groups)          # seeded
    assert S.bars(0.25, 0.11, 0.4) == "holds" and S.bars(0.25, 0.10, 0.4) == "undecided" and S.bars(0.05, -0.1, 0.20) == "fails" \
        and S.bars(0.05, -0.1, 0.21) == "undecided" and S.bars(0.30, 0.05, 0.5) == "undecided"


def test_pairing_compound_seed_and_breaks_rules():
    assert S.pairing(["holds", "holds"]) == "holds" and S.pairing(["fails", "fails"]) == "fails" and S.pairing(["holds", "fails"]) == "undecided"
    assert S.both("holds", "holds") == "holds" and S.both("holds", "fails") == "fails" and S.both("holds", "undecided") == "undecided"
    assert S.both("holds", "undecided (breaks)") == "undecided (breaks)" and S.both("fails", "undecided (breaks)") == "fails"
    assert S.seeds(["holds"] * 3) == "holds" and S.seeds(["holds", "fails", "holds"]) == "fails" and S.seeds(["holds", "undecided", "holds"]) == "undecided"
    assert S.seeds(["holds", "holds", None]).startswith("N/A")
    rng, base, ft, groups = _world()
    full = np.where(rng.random(len(base)) < 0.9, base, ft)
    wreck = np.zeros_like(base)                                                        # far below B: breaks
    assert S.breaks(wreck, base) and not S.breaks(full, base)
    a, none = [{"values": full}], [{"values": ft}]
    assert S.compare(a, none, ft, base, groups)["verdict"] == "holds"
    assert S.compare(a, [{"values": wreck}], ft, base, groups)["verdict"] == "undecided (breaks)"       # either arm
    assert S.compare([{"values": wreck}], none, ft, base, groups)["verdict"] == "undecided (breaks)"
    two = S.compare(a, [{"values": ft}, {"values": full}], ft, base, groups)           # one pairing holds, the other fails
    assert two["verdict"] == "undecided" and len(two["pairs"]) == 2
    members = {"rand_0": [{"values": ft}], "rand_1": [{"values": wreck}], "rand_2": [{"values": ft}, {"values": np.where(rng.random(len(base)) < 0.2, base, ft)}]}
    b = S.best_of(members, ft, base)
    assert b["name"] == "rand_2" and b["variants"] == 3 and b["flagged"] == ["rand_1"]                  # the wrecked control never sets the bar
    assert S.against_best(a, members, ft, base, groups)["verdict"] == "holds"
    assert S.against_best(a, {"rand_1": [{"values": wreck}]}, ft, base, groups)["verdict"] == "undecided (breaks)"
    # part B has no breaks flag: the best is the largest restored over every variant
    assert S.best_of(members, ft, base, flag=False)["name"] == "rand_1"


# ------------------------------------------------------------------------------------------------ rb_core.py on a small GPT-2
def test_part_b_runs_end_to_end_on_a_small_model():
    import types

    import rb_core as B
    base, tuned, _, _, _ = gpt2(3e-2)
    base, tuned = base.float(), tuned.float()
    g = torch.Generator().manual_seed(5)

    def probes(n):
        return [{"ids": torch.randint(5, 119, (8 + i % 2,), generator=g).tolist(), "target": 7 + i % 5, "foil": 30 + i % 5} for i in range(n)]

    def patched_margins(host, donor, ps, heads, kind):                                 # ioi.py's output patch, for any device
        hd = W.layout(host)["head_dim"]
        out = []
        for p in ps:
            ids, got = torch.tensor([p["ids"]]), {}
            hs = [donor.transformer.h[layer].attn.c_proj.register_forward_pre_hook(lambda m, a, layer=layer: got.__setitem__(layer, a[0])) for layer, _ in heads]
            donor(input_ids=ids)
            [h.remove() for h in hs]

            def pre(m, a, layer, h):
                x = a[0].clone()
                x[..., h * hd:(h + 1) * hd] = got[layer][..., h * hd:(h + 1) * hd]
                return (x,)
            hs = [host.transformer.h[layer].attn.c_proj.register_forward_pre_hook(lambda m, a, layer=layer, h=h: pre(m, a, layer, h)) for layer, h in heads]
            lg = host(input_ids=ids).logits[0, -1]
            [h.remove() for h in hs]
            out.append(float(lg[p["target"]] - lg[p["foil"]]))
        return out
    ioi = types.SimpleNamespace(CIRCUIT=[(0, 1), (1, 2), (2, 0)], patched_margins=torch.no_grad()(patched_margins))
    res = B.run(base, tuned, probes(12), probes(20), ioi, "subject_duplication", 11, dropped=0)
    assert set(res["scores"]) == {"grad", "absgrad", "patch", "mag"} and len(res["norms"]) == 12 + 3
    assert res["conditions"]["all_units/fixed"]["restored"] == pytest.approx(res["gate"]["all_units_restored"])
    assert any(k.startswith("grad@0.25/") for k in res["conditions"]) and any(k.startswith("grad_fine@0.5/") for k in res["conditions"])
    assert all(len(c["margins"]) == 20 for c in res["conditions"].values())
    assert res["change"]["share_outside_units"] > 0 and 0 < res["change"]["mlp_share_of_units"] < 1
    for name, s in res["sets"].items():                                                # shares sit where the fill rule puts them
        if "@0.25/under" in name:
            assert s["share"] <= 0.25 + 0.002
        if "@0.25/over" in name:
            assert s["share"] > 0.25
    import json
    json.dumps(res)


def test_part_b_scorer_reads_what_the_runner_writes(tmp_path):
    import json
    import types

    import rb_core as B
    import rscore_b
    base, tuned, _, _, _ = gpt2(3e-2)
    base, tuned = base.float(), tuned.float()
    g = torch.Generator().manual_seed(5)
    probes = lambda n: [{"ids": torch.randint(5, 119, (8,), generator=g).tolist(), "target": 7 + i % 5, "foil": 30 + i % 5} for i in range(n)]   # noqa: E731
    ioi = types.SimpleNamespace(CIRCUIT=[(0, 1)], patched_margins=lambda host, donor, ps, heads, kind: W.margins(host, ps))
    for seed in (11, 12):
        res = B.run(base, tuned, probes(8), probes(16), ioi, "subject_duplication", seed, dropped=0, fine=False)
        res["gate"]["passes"] = True
        json.dump(res, open(tmp_path / f"subject_duplication-s{seed}.json", "w"))
    table = rscore_b.main(str(tmp_path), str(tmp_path / "out.json"))
    assert table["subject_duplication"]["I-S1"].startswith("N/A") and table["name_moving"]["I-S2"].startswith("N/A")       # two seeds, and none
    assert table["subject_duplication"]["seeds"][11]["I-S1"] in ("holds", "fails", "undecided") and table["subject_duplication"]["seeds"][13] is None


def test_part_a_scorer_on_a_made_up_result():
    import rscore_a
    rng = np.random.default_rng(3)
    n = 1400
    lab = np.zeros(n, dtype=int)
    base = np.where(rng.random(n) < 0.65, 0, 1)                                        # 0 is the label, 1 a wrong object, 9 not an object
    tuned = np.where(base == 0, np.where(rng.random(n) < 0.95, 0, 1), np.where(rng.random(n) < 0.6, 0, 1))
    mix = lambda r: np.where(rng.random(n) < r, base, tuned).tolist()                  # noqa: E731
    preds, sets, overlap = {}, {}, {}

    def add(arm, r, variants=("under",), share=0.2):
        for v in variants:
            sets[f"{arm}/{v}"] = {"share": share, "units": 10, "keys": []}
            preds[f"removal:{arm}/{v}"] = mix(r)
            preds[f"transplant:{arm}/{v}"] = mix(1 - r)
    add("grad@p*", 0.8, ("under", "over"))
    add("absgrad@p*", 0.8)
    add("grad_slice@p*", 0.85)
    add("eap@p*", 0.1)
    add("patch@p*", 0.1)
    add("mag@p*", 0.0)
    add("lower@p*", 0.9)
    add("cmap", 0.0, ("fixed",))
    for i in range(5):
        add(f"rand_{i}@p*", 0.2)
        add(f"lm_{i}@p*", 0.3, ("under", "over"))
        overlap[f"lm_{i}@p*/under"], overlap[f"lm_{i}@p*/over"] = 0.0, 0.1
    preds["removal:rand_3@p*/under"] = [9] * n                                         # a control that wrecks the model
    res = {"model": "float", "labels": lab.tolist(), "contexts": np.repeat(np.arange(n // 7), 7).tolist(), "objects": [[0, 1]] * n,
           "base": base.tolist(), "tuned": tuned.tolist(), "predictions": preds,
           "sets": {"sets": sets, "p_star": 0.2, "p_c": 0.2, "fallback": False, "layer_matched_overlap": overlap},
           "gates": {"g_faith": {"unfaithful": True, "hundred": 0.5}, "g_cut": {"cut": False}}}
    out = rscore_a.score(res)
    v = out["verdicts"]
    assert v["P1"] == "holds" and v["S1"] == "holds" and v["S3"] == "holds"
    assert v["S2"] == "holds" and "rand_3" in out["tests"]["S2"]["rand"]["best"]["flagged"]             # left out, and reported
    assert out["tests"]["S4"]["lower"]["verdict"] == "fails" and v["S4"] == "fails"                    # grad does not beat depth alone here
    assert out["tests"]["S4"]["layer_matched"]["verdict"] == "holds" and len(out["tests"]["S4"]["layer_matched"]["per_variant"]) == 2
    assert out["rows"]["removal:rand_3@p*/under"]["breaks"] and out["rows"]["removal:rand_3@p*/under"]["off_object"] == 1.0
    assert out["rows"]["removal:grad@p*/under"]["removed"] == pytest.approx(0.8, abs=0.06) and out["tests"]["marks"]["eap_unfaithful"]
    assert out["share_note"].startswith("at the circuit")
    import json
    json.dumps(out)
    preds["removal:eap@p*/under"] = [9] * n                                            # a comparison arm that breaks: undecided, not a win
    assert rscore_a.score(res)["verdicts"]["P1"] == "undecided (breaks)"
