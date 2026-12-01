"""circuitreel.adaptermask on a small random Qwen2 with a random adapter: every mask against weightswap on merged copies
(or a copy edited by hand where weightswap has no call for it), wrong masks against the same references, and the
paste with the fine-tune's own weights on a stream held exactly the base model's."""
import copy

import pytest
import torch

from circuitreel.adaptermask import ATT, MLP, AttachedAdapter, control_sets
from circuitreel.weightswap import transplant, transplant_split


@pytest.fixture(scope="module")
def world():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    clean = Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=8,
                                         num_key_value_heads=2, max_position_embeddings=128)).double().eval()
    attached = get_peft_model(copy.deepcopy(clean), LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
    g = torch.Generator().manual_seed(1)
    for n, p in attached.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p)
    attached.eval()
    merged = copy.deepcopy(attached).merge_and_unload().eval()
    rig = AttachedAdapter(attached)
    ids = torch.randint(5, 299, (3, 24), generator=g)
    heads = [(2, 1), (2, 7), (3, 3)]
    return {"rig": rig, "clean": clean, "merged": merged, "ids": ids, "heads": heads, "groups": rig.groups_of(heads)}


def last(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits[:, -1]


def under(w, condition):
    return w["rig"].forward(condition, {"input_ids": w["ids"]})[:, -1]


def edited(dst, src, edits):
    out = copy.deepcopy(dst)
    with torch.no_grad():
        for li, m, how, sl in edits:
            get = lambda mm: getattr(mm.model.layers[li].self_attn if m in ATT else mm.model.layers[li].mlp, m).weight
            if how == "rows":
                get(out)[sl] = get(src)[sl]
            else:
                get(out).copy_(get(src))
    return out


def gap(x, y):
    return float((x.double() - y.double()).abs().max())


def test_the_layout_is_read_from_the_model(world):
    rig = world["rig"]
    assert (len(rig.layers), rig.H, rig.KV, rig.hd, rig.per) == (6, 8, 2, 8, 4)
    assert rig.groups_of([(2, 1), (2, 7), (3, 3)]) == [(2, 0), (2, 1), (3, 0)]
    assert rig.group_heads([(2, 1)]) == [(2, 4), (2, 5), (2, 6), (2, 7)]


def test_a_head_size_apart_from_the_streams_width_is_read_from_the_projection():
    """Qwen3 gives heads their own size (and normalises queries and keys in each head): 8 heads of 16 on a stream of
    64 here, so ``hidden_size // heads`` would be 8. Head and group masks against weights moved between merged copies."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    clean = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                         num_key_value_heads=2, head_dim=16, max_position_embeddings=128)).double().eval()
    attached = get_peft_model(copy.deepcopy(clean), LoraConfig(r=8, lora_alpha=64, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
    g = torch.Generator().manual_seed(1)
    for n, p in attached.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p)
    attached.eval()
    merged = copy.deepcopy(attached).merge_and_unload().eval()
    rig = AttachedAdapter(attached)
    assert (len(rig.layers), rig.H, rig.KV, rig.hd, rig.per) == (4, 8, 2, 16, 4)
    assert rig.hs(3) == slice(48, 64)
    ids = torch.randint(5, 299, (3, 24), generator=g)
    w = {"rig": rig, "ids": ids}
    moved = gap(last(merged, ids), last(clean, ids))
    assert moved > 0.05
    bar = 1e-5 * moved
    assert gap(under(w, {}), last(merged, ids)) < bar and gap(under(w, rig.off()), last(clean, ids)) == 0.0
    heads = [(1, 1), (1, 7), (2, 3)]
    groups = rig.groups_of(heads)
    with transplant(merged, clean, heads):
        d = last(merged, ids)
    with transplant(merged, clean, rig.group_heads(groups)):
        e = last(merged, ids)
    att = last(edited(merged, clean, [(li, m, "all", None) for li in range(4) for m in ATT]), ids)      # the coarse conditions G2-proxy uses
    mlp = last(edited(merged, clean, [(li, m, "all", None) for li in range(4) for m in MLP]), ids)
    right = {"heads": (under(w, rig.base_weights(heads=heads)), d), "groups": (under(w, rig.base_weights(groups=groups)), e),
             "attention": (under(w, rig.base_weights(modules=ATT)), att), "MLPs": (under(w, rig.base_weights(modules=MLP)), mlp)}
    for name, (x, y) in right.items():
        assert gap(x, y) < bar, name
    assert gap(d, last(merged, ids)) > 1e-3 * moved and gap(under(w, rig.base_weights(heads=heads[:-1])), d) > 1e-3 * moved
    # with the stream's width over the heads as the head size (8 here), the same head mask is a different model
    rig.hd = 8
    assert gap(under(w, rig.base_weights(heads=heads)), d) > 1e-3 * moved
    rig.hd = 16
    assert gap(under(w, {}), last(merged, ids)) < bar


def test_every_mask_equals_the_same_weights_moved_between_merged_models(world):
    rig, clean, merged, ids, heads, groups = (world[k] for k in ("rig", "clean", "merged", "ids", "heads", "groups"))
    moved = gap(last(merged, ids), last(clean, ids))
    assert moved > 0.05                                           # the adapter does something, so equality below means something
    bar = 1e-5 * moved        # Qwen2's RMSNorm casts to float32, so merged and unmerged differ by float32 steps whatever the mask
    assert gap(under(world, {}), last(merged, ids)) < bar and gap(under(world, rig.off()), last(clean, ids)) == 0.0
    with transplant(merged, clean, heads):
        d = last(merged, ids)
    with transplant(merged, clean, rig.group_heads(groups)):
        e = last(merged, ids)
    with transplant_split(clean, merged, heads, "qk"):
        k = last(clean, ids)
    k2 = last(edited(clean, merged, [(li, "q_proj", "rows", rig.hs(h)) for li, h in heads]
                     + [(li, m, "rows", rig.hs(g)) for li, g in groups for m in ("k_proj", "v_proj")]), ids)
    att = last(edited(merged, clean, [(li, m, "all", None) for li in range(6) for m in ATT]), ids)
    mlp = last(edited(merged, clean, [(li, m, "all", None) for li in range(6) for m in MLP]), ids)
    band = last(edited(merged, clean, [(li, m, "all", None) for li in (2, 3) for m in ATT + MLP]), ids)
    right = {"heads": (under(world, rig.base_weights(heads=heads)), d), "groups": (under(world, rig.base_weights(groups=groups)), e),
             "kept query rows": (under(world, {"host_v": rig.kept(qheads=heads)}), k),
             "kept query, key and value rows": (under(world, {"host_v": rig.kept(qheads=heads, kvgroups=groups)}), k2),
             "attention": (under(world, rig.base_weights(modules=ATT)), att), "MLPs": (under(world, rig.base_weights(modules=MLP)), mlp),
             "a band": (under(world, rig.base_weights(modules=ATT + MLP, layers=(2, 3))), band)}
    for name, (x, y) in right.items():
        assert gap(x, y) < bar, name
    # the check has to be able to fail: three wrong masks against the right references
    wrong = {"one head left out": (under(world, rig.base_weights(heads=heads[:-1])), d),
             "one group left out": (under(world, rig.base_weights(groups=groups[:-1])), e),
             "keys and values left out": (under(world, {"host_v": rig.kept(qheads=heads)}), k2)}
    for name, (x, y) in wrong.items():
        assert gap(x, y) > 1e-3 * moved, name
    assert gap(under(world, {}), last(merged, ids)) < bar          # and the adapter is whole again after every mask
    for key, p in rig.P.items():
        assert p.data.abs().sum() > 0 or key[2] == "A"


def test_a_paste_with_the_fine_tunes_own_weights_reads_an_exactly_clean_stream(world):
    rig, heads = world["rig"], world["heads"]
    plain = rig.paste(heads)
    own = rig.paste(heads, weights="adapter_query_key_value")
    assert plain == {"paste": heads} and own["band"] == [2, 3] and set(own) == {"paste", "band", "donor_v"}
    rig.shift = 0.0
    a, b = under(world, plain), under(world, own)                  # forward() raises if the donor's stream is not exactly clean
    assert gap(a, b) > 0 and rig.shift > 0                         # the fine-tune's weights changed what was pasted
    q_only = under(world, rig.paste(heads, weights="adapter_query"))
    assert gap(q_only, a) > 0 and gap(q_only, b) > 0
    one = world["ids"][:1]
    assert len(rig.generate_ids(own, one, 5, ())) == 5 and len(rig.generate_ids(plain, one, 5, (rig.generate_ids(plain, one, 1, ())[0],))) == 1
    with pytest.raises(ValueError, match="adapter_query"):
        rig.paste(heads, weights="other")
    with pytest.raises(AssertionError, match="inside the band"):
        rig.forward({"paste": [(5, 0)], "band": [2, 3], "donor_v": rig.kept(qheads=[(5, 0)])}, {"input_ids": one})


def test_control_sets_match_the_heads_layer_by_layer_and_never_contain_them():
    heads = [(12, 3), (14, 17), (14, 21), (16, 0)]
    sets = control_sets(heads, 28, n=5, seed=0)
    assert len(sets) == 5 and sets == control_sets(heads, 28, n=5, seed=0)
    for s in sets:
        assert sorted(li for li, _ in s) == [12, 14, 14, 16] and not set(s) & set(heads) and len(set(s)) == 4


def test_a_reply_needs_the_tokenizer(world):
    with pytest.raises(ValueError, match="needs the tokenizer"):
        world["rig"].reply({}, "hello", 5, ())


def test_an_adapter_on_some_projections_only_is_masked_where_it_is(world):
    from peft import LoraConfig, get_peft_model
    clean = world["clean"]
    attached = get_peft_model(copy.deepcopy(clean), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
    g = torch.Generator().manual_seed(2)
    for n, p in attached.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p)
    attached.eval()
    merged = copy.deepcopy(attached).merge_and_unload().eval()
    rig, ids, heads = AttachedAdapter(attached), world["ids"], world["heads"]
    assert {m for _, m, _ in rig.P} == {"q_proj", "v_proj"}
    moved = gap(last(merged, ids), last(clean, ids))
    with transplant(merged, clean, heads):                         # query rows only: the adapter has no output columns
        ref = last(merged, ids)
    assert gap(rig.forward(rig.base_weights(heads=heads), {"input_ids": ids})[:, -1], ref) < 1e-5 * moved
    assert gap(rig.forward(rig.base_weights(modules=MLP), {"input_ids": ids})[:, -1], last(merged, ids)) < 1e-5 * moved   # nothing there to remove
    with pytest.raises(ValueError, match="no LoRA layers were found"):
        AttachedAdapter(get_peft_model(copy.deepcopy(clean), LoraConfig(r=2, target_modules=["lm_head"])))


# ------------------------------------------------- neurons, singular directions, norms, batches: float64 throughout

@pytest.fixture(scope="module", params=[True, False], ids=["rslora", "lora"])
def exact(request):
    from tiny_lora import lora_world
    w = lora_world("qwen", request.param, r=6, alpha=12)
    w["rig"] = AttachedAdapter(w["attached"])
    w["ids"] = torch.randint(5, 299, (3, 24), generator=torch.Generator().manual_seed(4))
    w["moved"] = gap(last(w["merged"], w["ids"]), last(w["clean"], w["ids"]))
    return w


def module(model, li, m):
    return getattr(model.model.layers[li].self_attn if m in ATT else model.model.layers[li].mlp, m)


def update(w, li, m):
    """The dense update of one module, built here from PEFT's own tensors: scale * B @ A."""
    mod = module(w["attached"].get_base_model(), li, m)
    return (w["scale"] * mod.lora_B["default"].weight @ mod.lora_A["default"].weight).detach()


def with_updates(w, changed: dict):
    """The merged model, with the update of each module in ``changed`` replaced by the dense one given."""
    out = copy.deepcopy(w["merged"])
    with torch.no_grad():
        for (li, m), dw in changed.items():
            module(out, li, m).weight.copy_(module(w["clean"], li, m).weight + dw)
    return out


def without_neurons(w, layer_neurons, down=True):
    changed = {}
    for li, idx in layer_neurons.items():
        for m in ("gate_proj", "up_proj"):
            changed[(li, m)] = update(w, li, m)
            changed[(li, m)][idx] = 0
        if down:
            changed[(li, "down_proj")] = update(w, li, "down_proj")
            changed[(li, "down_proj")][:, idx] = 0
    return with_updates(w, changed)


def without_directions(w, drops):
    changed = {}
    for (li, m), idx in drops.items():
        u, s, vh = torch.linalg.svd(update(w, li, m), full_matrices=False)       # the dense matrix's own SVD
        s[idx] = 0
        changed[(li, m)] = (u * s) @ vh
    return with_updates(w, changed)


def factors(rig):
    return {k: p.data.clone() for k, p in rig.P.items()}


def test_the_scale_is_each_modules_own(exact):
    rig = exact["rig"]
    assert len(rig.scale) == 4 * 7 and all(s == pytest.approx(exact["scale"]) for s in rig.scale.values())
    assert exact["scale"] == pytest.approx(12 / 6 ** 0.5) or exact["scale"] == pytest.approx(2.0)
    assert gap(rig.forward({}, {"input_ids": exact["ids"]})[:, -1], last(exact["merged"], exact["ids"])) < 1e-8 * exact["moved"]


def test_the_norms_are_those_of_the_dense_update(exact):
    rig = exact["rig"]
    n = rig.update_norms()
    dense = {(li, m): update(exact, li, m) for li in range(4) for m in ATT + MLP}
    total = sum(float(d.pow(2).sum()) for d in dense.values())
    assert abs(n["total"] - total) < 1e-10 * total
    assert all(abs(n["module"][k] - float(d.pow(2).sum())) < 1e-10 * total for k, d in dense.items())
    head = torch.stack([torch.stack([dense[(li, "q_proj")][rig.hs(h)].pow(2).sum() + dense[(li, "o_proj")][:, rig.hs(h)].pow(2).sum() for h in range(8)]) for li in range(4)])
    neuron = torch.stack([dense[(li, "gate_proj")].pow(2).sum(1) + dense[(li, "up_proj")].pow(2).sum(1) + dense[(li, "down_proj")].pow(2).sum(0) for li in range(4)])
    assert n["head"].shape == (4, 8) and n["neuron"].shape == (4, 128)
    assert float((n["head"] - head).abs().max()) < 1e-10 * total and float((n["neuron"] - neuron).abs().max()) < 1e-10 * total
    assert abs(n["p_qo"] - float(head.sum()) / total) < 1e-10 and 0 < n["p_qo"] < 1
    # the shared keys and values are in no head's entry: heads and neurons leave exactly those two modules over
    kv = sum(n["module"][(li, m)] for li in range(4) for m in ("k_proj", "v_proj"))
    assert kv > 0.01 * total and abs(float(n["head"].sum()) + float(n["neuron"].sum()) + kv - total) < 1e-10 * total
    assert abs(float(n["neuron"].sum()) - sum(n["module"][(li, m)] for li in range(4) for m in MLP)) < 1e-10 * total
    # the factors' own norms are another number: |B|^2 |A|^2 is not |scale * B @ A|^2
    wrong = sum(float(rig.P[(li, m, "A")].data.pow(2).sum() * rig.P[(li, m, "B")].data.pow(2).sum()) for li in range(4) for m in ATT + MLP)
    assert abs(wrong - total) > 0.5 * total
    # what removing heads removes is the sum of their norms, and removing every head removes p_qo
    heads = [(0, 1), (2, 5), (2, 6)]
    acc = rig.accounting(rig.base_weights(heads=heads))
    assert abs(acc["removed_norm_sq"] - sum(float(n["head"][li, h]) for li, h in heads)) < 1e-10 * total
    every = rig.accounting(rig.base_weights(heads=[(li, h) for li in range(4) for h in range(8)]))
    assert abs(every["removed_fraction"] - n["p_qo"]) < 1e-10
    assert rig.accounting({})["removed_norm_sq"] == 0.0 and rig.accounting(rig.paste(heads))["removed_fraction"] == 0.0
    assert abs(rig.accounting(rig.base_weights(modules=ATT + MLP))["removed_fraction"] - 1) < 1e-12
    with pytest.raises(ValueError, match="no adapter to account for"):
        rig.accounting(rig.off())


def test_neurons_removed_equal_the_dense_update_without_them(exact):
    rig, ids, moved = exact["rig"], exact["ids"], exact["moved"]
    before = factors(rig)
    pick = {1: [3, 17, 90], 3: [0, 127]}
    c = rig.mask_mlp_neurons(pick)
    got = rig.forward(c, {"input_ids": ids})[:, -1]
    assert gap(got, last(without_neurons(exact, pick), ids)) < 1e-8 * moved
    assert gap(got, last(exact["merged"], ids)) > 1e-3 * moved                       # and removing them did something
    n = rig.update_norms()
    removed = sum(float(n["neuron"][li, j]) for li, idx in pick.items() for j in idx)
    assert abs(c["removed_norm_sq"] - removed) < 1e-10 * c["total_norm_sq"] and c["removed_fraction"] == c["removed_norm_sq"] / c["total_norm_sq"]
    assert abs(c["removed_norm_sq"] + c["kept_norm_sq"] - c["total_norm_sq"]) < 1e-6 * c["total_norm_sq"]
    assert abs(c["total_norm_sq"] - n["total"]) < 1e-12 * n["total"] and set(c["host_v"]) == {(li, m, "B") for li in pick for m in ("gate_proj", "up_proj")} | {(li, "down_proj", "A") for li in pick}
    # wrong masks against the right reference
    ref = last(without_neurons(exact, pick), ids)
    wrong = {"a neuron beside the one asked for": rig.mask_mlp_neurons({1: [3, 17, 91], 3: [0, 127]}),
             "the column of down_proj left in": {"host_v": {k: t for k, t in c["host_v"].items() if k[1] != "down_proj"}},
             "the other layer": rig.mask_mlp_neurons({2: [3, 17, 90], 3: [0, 127]})}
    for name, bad in wrong.items():
        assert gap(rig.forward(bad, {"input_ids": ids})[:, -1], ref) > 1e-3 * moved, name
    assert gap(rig.forward(c, {"input_ids": ids})[:, -1], last(without_neurons(exact, pick, down=False), ids)) > 1e-3 * moved
    every = rig.mask_mlp_neurons({li: range(128) for li in range(4)})                # every neuron is the whole MLP update
    assert gap(rig.forward(every, {"input_ids": ids})[:, -1], rig.forward(rig.base_weights(modules=MLP), {"input_ids": ids})[:, -1]) < 1e-8 * moved
    with pytest.raises(ValueError, match="has neurons 0 to 127"):
        rig.mask_mlp_neurons({0: [128]})
    with pytest.raises(ValueError, match="has neurons 0 to 127"):
        rig.mask_mlp_neurons({0: [-1]})
    assert rig.mask_mlp_neurons({0: []})["removed_norm_sq"] == 0.0
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())             # the adapter is whole again, to the bit


def test_singular_directions_removed_equal_the_dense_updates_own(exact):
    rig, ids, moved = exact["rig"], exact["ids"], exact["moved"]
    before = factors(rig)
    u, s, vh = rig.lora_svd(2, "down_proj")
    dense = update(exact, 2, "down_proj")
    assert gap((u * s) @ vh, dense) < 1e-12 and gap(s, torch.linalg.svdvals(dense)[:6]) < 1e-12 and (s[:-1] >= s[1:]).all()
    assert gap(u.T @ u, torch.eye(6, dtype=torch.float64)) < 1e-12 and gap(vh @ vh.T, torch.eye(6, dtype=torch.float64)) < 1e-12
    # the same directions out of every MLP module of two layers
    c = rig.mask_lora_svd(MLP, [0, 3], layers=(1, 2))
    drops = {(li, m): [0, 3] for li in (1, 2) for m in MLP}
    ref = last(without_directions(exact, drops), ids)
    got = rig.forward(c, {"input_ids": ids})[:, -1]
    assert gap(got, ref) < 1e-8 * moved and gap(got, last(exact["merged"], ids)) > 1e-3 * moved
    sigma = sum(float((torch.linalg.svdvals(update(exact, li, m))[idx] ** 2).sum()) for (li, m), idx in drops.items())
    total = c["total_norm_sq"]
    assert abs(c["removed_norm_sq"] - sigma) < 1e-10 * total and abs(c["sigma_sq_removed"] - sigma) < 1e-10 * total
    assert abs(c["removed_norm_sq"] + c["kept_norm_sq"] - total) < 1e-6 * total and abs(total - rig.update_norms()["total"]) < 1e-12 * total
    assert abs(c["removed_fraction"] - sigma / total) < 1e-10 and set(c["host_v"]) == {(li, m, ab) for li in (1, 2) for m in MLP for ab in "AB"}
    # module by module, different directions in each
    own = {(0, "gate_proj"): [5], (3, "down_proj"): [0, 1, 2], (3, "q_proj"): [1]}
    c2 = rig.mask_lora_svd(None, own)
    assert gap(rig.forward(c2, {"input_ids": ids})[:, -1], last(without_directions(exact, own), ids)) < 1e-8 * moved
    assert abs(c2["removed_norm_sq"] + c2["kept_norm_sq"] - c2["total_norm_sq"]) < 1e-6 * total
    every = rig.mask_lora_svd(MLP, range(6))                                          # every direction is the whole MLP update
    assert gap(rig.forward(every, {"input_ids": ids})[:, -1], rig.forward(rig.base_weights(modules=MLP), {"input_ids": ids})[:, -1]) < 1e-8 * moved
    # wrong masks against the right reference
    scaled = {k: (t * exact["scale"] if k[2] == "B" else t) for k, t in c["host_v"].items()}      # the factors not divided by the scale
    wrong = {"the next direction": rig.mask_lora_svd(MLP, [0, 4], layers=(1, 2)), "one direction short": rig.mask_lora_svd(MLP, [0], layers=(1, 2)),
             "another layer": rig.mask_lora_svd(MLP, [0, 3], layers=(1, 3)), "written without dividing by the scale": {"host_v": scaled}}
    for name, bad in wrong.items():
        assert gap(rig.forward(bad, {"input_ids": ids})[:, -1], ref) > 1e-3 * moved, name
    for args, said in (((MLP, [6]), "singular directions 0 to 5"), ((MLP, [-1]), "singular directions 0 to 5"), ((("lm_head",), [0]), "nothing to drop"),
                       ((None, {(9, "q_proj"): [0]}), "is not on q_proj of layer 9")):
        with pytest.raises(ValueError, match=said):
            rig.mask_lora_svd(*args)
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())


def test_a_mask_whose_parts_are_not_orthogonal_does_not_add_up_and_says_so(exact):
    """Rows and columns zeroed, or singular directions dropped, split the update into two orthogonal parts. A mask
    that is not such a projection (here: one factor halved) has removed + kept != total, which the accounting shows."""
    rig = exact["rig"]
    acc = rig.accounting({(1, "up_proj", "B"): rig.P[(1, "up_proj", "B")].data * 0.5})
    whole = rig.update_norms()["module"][(1, "up_proj")]
    assert abs(acc["removed_norm_sq"] - 0.25 * whole) < 1e-10 * whole
    assert abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"] + 0.5 * whole) < 1e-10 * whole


def test_the_adapter_is_restored_when_a_pass_raises(exact):
    rig = exact["rig"]
    before = factors(rig)
    c = rig.mask_lora_svd(MLP, [0])
    for bad in (c, rig.mask_mlp_neurons({0: [1]}), {**rig.paste([(1, 0)], weights="adapter_query_key_value")}):
        with pytest.raises(Exception):
            rig.forward(bad, {"input_ids": torch.tensor([[1, 2, 300]])})          # a token outside the vocabulary
        assert all(torch.equal(p.data, before[k]) and p.data is not c["host_v"].get(k) for k, p in rig.P.items())
    assert not any(len(m._forward_pre_hooks) for m in exact["attached"].modules())      # and no hook was left behind
    assert gap(rig.forward({}, {"input_ids": exact["ids"]})[:, -1], last(exact["merged"], exact["ids"])) < 1e-8 * exact["moved"]


def test_a_batch_generates_the_tokens_each_prompt_generates_alone(exact):
    rig = exact["rig"]
    g = torch.Generator().manual_seed(9)
    prompts = [torch.randint(5, 299, (n,), generator=g) for n in (14, 5, 9, 14, 1)]
    heads = [(1, 1), (1, 7), (2, 3)]
    conditions = {"the base model": rig.off(), "the fine-tune": {}, "paste": rig.paste(heads), "k2": rig.paste(heads, weights="adapter_query_key_value"),
                  "paste with the fine-tune's queries": rig.paste(heads, weights="adapter_query"),
                  "base weights for heads and MLPs": rig.base_weights(heads=heads, modules=MLP, layers=(0, 3)),
                  "neurons removed": rig.mask_mlp_neurons({0: range(0, 128, 2), 2: range(64)}), "directions removed": rig.mask_lora_svd(ATT + MLP, [0, 1, 2])}
    before = factors(rig)
    seen = set()
    for name, c in conditions.items():
        alone = [rig.generate_ids(c, p[None], 8, ()) for p in prompts]
        assert rig.generate_batch(c, prompts, 8, ()) == alone, name
        assert rig.generate_batch(c, [p.tolist() for p in prompts], 8, (), pad_id=7) == alone, name     # what fills the padding is never read
        # rows stop on their own: a stop token that the first prompt reaches at its third step
        stop = (alone[0][2],)
        stopped = [rig.generate_ids(c, p[None], 8, stop) for p in prompts]
        assert rig.generate_batch(c, prompts, 8, stop) == stopped and len(stopped[0]) <= 3, name
        seen.add(tuple(map(tuple, alone)))
    assert len(seen) >= 4                                         # the conditions are not all one model
    assert rig.generate_batch({}, prompts[:2], 0, ()) == [[], []]
    # nothing is carried from one call to the next: other batches, of other sizes, between two identical calls
    c = conditions["k2"]
    first, other = rig.generate_batch(c, prompts, 8, ()), rig.generate_batch(conditions["paste"], prompts, 3, ())
    assert rig.generate_batch(c, prompts[3:], 8, ()) == first[3:] and rig.generate_batch(conditions["paste"], prompts[:1], 3, ()) == other[:1]
    assert rig.generate_batch(c, prompts[::-1], 8, ()) == first[::-1] and rig.generate_batch(c, prompts, 8, ()) == first
    with pytest.raises(ValueError, match="no prompt may be empty"):
        rig.generate_batch({}, [prompts[0], []], 3, ())
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())


def test_sampled_tokens_are_a_rows_own_whatever_batch_it_is_in(exact):
    rig = exact["rig"]
    g = torch.Generator().manual_seed(11)
    prompts = [torch.randint(5, 299, (n,), generator=g) for n in (14, 5, 9, 14, 1, 7, 3, 12)]
    seeds = [1000 + 7 * i for i in range(len(prompts))]
    before = factors(rig)
    for name, c in (("the fine-tune", {}), ("the base model", rig.off()), ("neurons removed", rig.mask_mlp_neurons({0: range(0, 128, 2)}))):
        batch = rig.sample_batch(c, prompts, 32, (), seeds)
        alone = [rig.sample_batch(c, [p], 32, (), [s])[0] for p, s in zip(prompts, seeds)]
        assert batch == alone and all(len(x) == 32 for x in batch), name
        assert rig.sample_batch(c, prompts, 32, (), seeds) == batch, name                      # the same batch again: every token
        assert rig.sample_batch(c, prompts[::-1], 32, (), seeds[::-1]) == batch[::-1], name    # a row's place in the batch is not read
        assert rig.sample_batch(c, prompts[2:5], 32, (), seeds[2:5], pad_id=7) == batch[2:5], name
        other = rig.sample_batch(c, prompts, 32, (), [s + 1 for s in seeds])
        assert sum(x != y for x, y in zip(other, batch)) >= 6, name                            # another seed, another answer
        assert batch != rig.generate_batch(c, prompts, 32, ()), name                           # and not the top token
        stop = (batch[0][2],)                                                                  # rows stop on their own
        stopped = rig.sample_batch(c, prompts, 32, stop, seeds)
        assert stopped[0] == batch[0][:batch[0].index(stop[0]) + 1] and all(x == y[:len(x)] for x, y in zip(stopped, batch)), name
    # a very low temperature is the top token; the draw is read against the cumulative sum in vocabulary order
    assert rig.sample_batch({}, prompts, 6, (), seeds, temperature=1e-4) == rig.generate_batch({}, prompts, 6, ())
    with pytest.raises(ValueError, match="need 8 seeds"):
        rig.sample_batch({}, prompts, 3, (), seeds[:3])
    with pytest.raises(ValueError, match="no prompt may be empty"):
        rig.sample_batch({}, [prompts[0], []], 3, (), [1, 2])
    with pytest.raises(ValueError, match="temperature"):
        rig.sample_batch({}, prompts[:1], 3, (), [1], temperature=0)
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())


def test_a_draw_above_the_cumulative_sums_last_value_takes_the_last_token(exact, monkeypatch):
    rig = exact["rig"]
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.ones(1, dtype=torch.float64) * 2.0)      # no sum reaches 2
    vocab = rig.base.config.vocab_size
    assert rig.sample_batch({}, [[5, 6, 7], [8]], 2, (), [1, 2]) == [[vocab - 1] * 2] * 2


def test_replies_in_a_batch_are_the_replies_one_at_a_time(exact):
    class Tok:                                                    # a tokenizer of single characters, enough for reply()
        pad_token_id = None

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return messages[0]["content"] + ">"

        def __call__(self, text, return_tensors, add_special_tokens):
            return type("Enc", (), {"input_ids": torch.tensor([[5 + ord(ch) % 290 for ch in text]])})()

        def decode(self, ids, skip_special_tokens):
            return " ".join(str(i) for i in ids)

    rig = AttachedAdapter(exact["attached"], Tok())
    prompts = ["a much longer question than the others", "hi", "middling one", "hi"]
    c = rig.paste([(1, 1), (2, 3)], weights="adapter_query_key_value")
    one = [rig.reply(c, p, 6, ()) for p in prompts]
    assert rig.replies(c, prompts, 6, (), batch_size=3) == one and rig.replies(c, prompts, 6, (), batch_size=1) == one
    assert one[1] == one[3] and rig.replies(c, [], 6, ()) == []


def test_an_adapter_beyond_the_seven_projections_has_no_whole_norm_here():
    from peft import LoraConfig, get_peft_model
    from tiny_lora import tiny
    rig = AttachedAdapter(get_peft_model(tiny("qwen"), LoraConfig(r=2, target_modules=["q_proj", "lm_head"])).eval())
    assert rig.elsewhere and "lm_head" in rig.elsewhere[0]
    for call in (rig.update_norms, lambda: rig.accounting({}), lambda: rig.mask_mlp_neurons({0: [1]})):
        with pytest.raises(ValueError, match="does not read"):
            call()


def test_ablating_directions_from_the_stream(world):
    """A direction projected out at a layer's output is gone at the next layer's input, a zero vector changes
    nothing, a batch generates what its prompts generate alone, and nothing is left behind."""
    rig, ids = world["rig"], world["ids"]
    g = torch.Generator().manual_seed(7)
    d = rig.base.config.hidden_size
    vs = {li: torch.randn(d, generator=g, dtype=torch.float64) * 3 for li in range(len(rig.layers))}
    cond = rig.ablate_directions(vs)
    plain = rig.forward({}, {"input_ids": ids})
    assert torch.equal(rig.forward(rig.ablate_directions({li: torch.zeros(d) for li in vs}), {"input_ids": ids}), plain)
    seen = {}
    hooks = [rig.layers[li + 1].register_forward_pre_hook(lambda m, a, k, li=li: seen.__setitem__(li, (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True)
             for li in range(len(rig.layers) - 1)]
    hooks.append(rig.base.model.norm.register_forward_pre_hook(lambda m, a, li=len(rig.layers) - 1: seen.__setitem__(li, a[0].detach())))
    try:
        ablated = rig.forward(cond, {"input_ids": ids})
    finally:
        [h.remove() for h in hooks]
    assert gap(ablated, plain) > 1e-6
    for li, x in seen.items():
        u = cond["ablate"][li].to(x)
        assert float(((x @ u).abs() / x.norm(dim=-1)).max()) < 1e-12
    alone = [rig.generate_ids(cond, ids[b:b + 1, :n], 8, ()) for b, n in ((0, 24), (1, 17), (2, 9))]
    assert rig.generate_batch(cond, [ids[0, :24], ids[1, :17], ids[2, :9]], 8, ()) == alone
    assert alone != [rig.generate_ids({}, ids[b:b + 1, :n], 8, ()) for b, n in ((0, 24), (1, 17), (2, 9))]
    assert torch.equal(rig.forward({}, {"input_ids": ids}), plain)
    with pytest.raises(ValueError):
        rig.forward({**cond, "paste": [(2, 1)]}, {"input_ids": ids})
    with pytest.raises(ValueError):
        rig.ablate_directions({0: torch.zeros(d + 1)})


def test_a_core_is_the_update_and_its_gradient_is_the_finite_difference(exact):
    """``cores`` writes a module's update as U C Vh with C = diag(S): the same model. The gradient of a metric with
    respect to the whole core, taken there, is the finite difference of the metric under ``mask_lora_core`` at
    entries on and off the diagonal. A projected core is the dense update with that core, and its books add up."""
    from circuitreel.adaptermask import project_core
    rig, ids, moved = exact["rig"], exact["ids"], exact["moved"]
    before = {k: p.data.clone() for k, p in rig.P.items()}
    keys = [(2, "down_proj"), (1, "up_proj")]
    metric = lambda lg: (lg[:, -1, 7] - lg[:, -1, 11]).sum()      # noqa: E731
    em = rig.forward({}, {"input_ids": ids})
    with rig.cores(keys) as cs:
        with torch.enable_grad():
            lg = rig.model(input_ids=ids).logits
            metric(lg).backward()
        assert gap(lg.detach(), em) < 1e-5 * moved
        grads = {k: c.grad.detach().double().clone() for k, c in cs.items()}
        start = {k: c.detach().double().clone() for k, c in cs.items()}
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())
    assert not any(len(module(exact["attached"].get_base_model(), li, m).lora_A["default"]._forward_hooks) for li, m in keys)
    key = keys[0]
    u, sv, vh = rig.lora_svd(*key)
    assert gap(start[key], torch.diag(sv)) < 1e-12
    eps = 1e-3 * float(sv[0])
    for i, j in ((0, 0), (3, 3), (0, 4), (5, 1)):
        vals = []
        for sign in (1, -1):
            c = torch.diag(sv).clone()
            c[i, j] += sign * eps
            vals.append(float(metric(rig.forward(rig.mask_lora_core({key: c}), {"input_ids": ids}))))
        fd = (vals[0] - vals[1]) / (2 * eps)
        assert abs(fd - float(grads[key][i, j])) < 2e-3 * float(grads[key].abs().max()), (i, j, fd, float(grads[key][i, j]))
    # diag(S) is the module untouched and a zero core is the module removed
    assert gap(rig.forward(rig.mask_lora_core({key: torch.diag(sv)}), {"input_ids": ids}), em) < 1e-5 * moved
    gone = rig.forward(rig.base_weights(modules=("down_proj",), layers=[2]), {"input_ids": ids})
    assert gap(rig.forward(rig.mask_lora_core({key: torch.zeros(6, 6)}), {"input_ids": ids}), gone) < 1e-5 * moved and gap(gone, em) > 1e-3 * moved
    # a gradient subspace projected out of the core: orthonormal, the books add up, and it is the dense update with that core
    g = torch.Generator().manual_seed(3)
    rows = [torch.randn(6, 6, generator=g, dtype=torch.float64) for _ in range(5)] + [torch.zeros(6, 6)]
    pr = project_core(sv, rows, k=4)
    assert pr["rows_used"] == 5 and pr["rows_dropped"] == 1 and pr["Q"].shape == (4, 36) and pr["orthonormal_off_by"] < 1e-12
    whole = float((sv ** 2).sum())
    assert abs(pr["removed_norm_sq"] + pr["kept_norm_sq"] - whole) < 1e-12 * whole and 0 < pr["removed_norm_sq"] < whole
    assert float((pr["Q"] @ pr["core"].reshape(-1)).abs().max()) < 1e-12 * float(sv[0])
    cond = rig.mask_lora_core({key: pr["core"]})
    assert abs(cond["removed_norm_sq"] - pr["removed_norm_sq"]) < 1e-10 * cond["total_norm_sq"]
    assert abs(cond["removed_norm_sq"] + cond["kept_norm_sq"] - cond["total_norm_sq"]) < 1e-6 * cond["total_norm_sq"]
    ref = last(with_updates(exact, {key: u @ pr["core"] @ vh}), ids)
    assert gap(rig.forward(cond, {"input_ids": ids})[:, -1], ref) < 1e-8 * moved and gap(ref, em[:, -1]) > 1e-4 * moved
    assert project_core(sv, [], k=4)["removed_norm_sq"] == 0.0
    with pytest.raises(ValueError, match="6 x 6"):
        rig.mask_lora_core({key: torch.zeros(5, 5)})
    assert all(torch.equal(p.data, before[k]) for k, p in rig.P.items())


def test_an_mlps_input_and_output_put_in_against_the_block_written_out(world):
    """Three changes to one MLP of the fine-tune, each against the same block written out on merged copies and put in
    at the decoder layer's output: its output the base model's; its update removed; its input the base model's with
    its own weights. Removing the update and replacing the input together is the first. The input replaced at the
    block's input instead (a wrong version) is something else, and nothing is left behind."""
    rig, clean, merged, ids = (world[k] for k in ("rig", "clean", "merged", "ids"))
    plain = rig.forward({}, {"input_ids": ids})
    moved = gap(plain, rig.forward(rig.off(), {"input_ids": ids}))
    bar = 1e-5 * moved                                         # merged against attached: float32 steps in Qwen2's RMSNorm

    def mids(model):                                           # the stream between a layer's attention and its MLP, every layer
        got, hs = {}, [layer.post_attention_layernorm.register_forward_pre_hook(lambda m, a, li=li: got.__setitem__(li, a[0].detach().clone()))
                       for li, layer in enumerate(model.model.layers)]
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            [h.remove() for h in hs]
        return got

    def written_out(li, block_out):                            # the merged fine-tune with one decoder layer's output put in
        h = merged.model.layers[li].register_forward_hook(lambda m, a, o: (block_out,) + tuple(o[1:]) if isinstance(o, tuple) else block_out)
        try:
            with torch.no_grad():
                return merged(input_ids=ids).logits
        finally:
            h.remove()

    def io(model_like_rig_condition):                          # each MLP's input and output on the attached model under a condition
        cin, cout, hs = {}, {}, []
        for li, layer in enumerate(rig.layers):
            hs.append(layer.mlp.register_forward_pre_hook(lambda m, a, li=li: cin.__setitem__(li, a[0].detach().clone())))
            hs.append(layer.mlp.register_forward_hook(lambda m, a, o, li=li: cout.__setitem__(li, o.detach().clone())))
        try:
            rig.forward(model_like_rig_condition, {"input_ids": ids})
        finally:
            [h.remove() for h in hs]
        return cin, cout

    mid_c, mid_m = mids(clean), mids(merged)
    b_in, b_out = io(rig.off())
    for li in (0, 3, 5):
        cl, ml = clean.model.layers[li], merged.model.layers[li]
        with torch.no_grad():
            ref_full = written_out(li, mid_m[li] + cl.mlp(cl.post_attention_layernorm(mid_c[li])))
            ref_own = written_out(li, mid_m[li] + cl.mlp(ml.post_attention_layernorm(mid_m[li])))
            ref_inh = written_out(li, mid_m[li] + ml.mlp(cl.post_attention_layernorm(mid_c[li])))
        own_v = rig.zeroed(mods=MLP, layers=[li])
        full = rig.forward({"mlp_out": {li: b_out[li]}}, {"input_ids": ids})
        own = rig.forward({"host_v": own_v}, {"input_ids": ids})
        inh = rig.forward({"mlp_in": {li: b_in[li]}}, {"input_ids": ids})
        both = rig.forward({"host_v": own_v, "mlp_in": {li: b_in[li]}}, {"input_ids": ids})
        assert gap(full, ref_full) < bar and gap(own, ref_own) < bar and gap(inh, ref_inh) < bar
        assert gap(both, full) < 1e-12                          # base weights on the base input: the output patch itself
        assert min(gap(full, plain), gap(own, plain), gap(inh, plain), gap(own, inh), gap(full, inh)) > 100 * bar
    # the same written out for the wrong version at one layer: the block's input replaced is not the MLP's input replaced
    seen = {}
    hs = [clean.model.layers[3].register_forward_pre_hook(lambda m, a, k: seen.__setitem__("x", (a[0] if a else k["hidden_states"]).detach().clone()), with_kwargs=True)]
    with torch.no_grad():
        clean(input_ids=ids)
    hs[0].remove()

    def swap(m, a, k):
        if a:
            return (seen["x"],) + tuple(a[1:]), k
        return a, {**k, "hidden_states": seen["x"]}
    h = rig.layers[3].register_forward_pre_hook(swap, with_kwargs=True)
    try:
        at_block = rig.forward({}, {"input_ids": ids})
    finally:
        h.remove()
    assert gap(at_block, rig.forward({"mlp_in": {3: b_in[3]}}, {"input_ids": ids})) > 100 * bar
    assert torch.equal(rig.forward({}, {"input_ids": ids}), plain)
    with pytest.raises(ValueError):
        rig.forward({"mlp_out": {0: b_out[0]}}, {"input_ids": ids}, caches={})
