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
