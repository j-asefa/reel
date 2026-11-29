"""weightswap.two_pass_k2 on small random models in float64: against adaptermask's paste with the fine-tune's own
weights (a merged adapter), against the hybrid layer written out by hand (biases included), and wrong versions."""
import copy

import pytest
import torch

from circuitreel import attribution as A
from circuitreel import weightswap as W
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter


def qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=8,
                                        num_key_value_heads=2, max_position_embeddings=128)).double().eval()


@pytest.fixture(scope="module")
def adapter_world():
    from peft import LoraConfig, get_peft_model
    clean = qwen()
    attached = get_peft_model(copy.deepcopy(clean), LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
    g = torch.Generator().manual_seed(1)
    for n, p in attached.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p)
    attached.eval()
    merged = copy.deepcopy(attached).merge_and_unload().eval()
    ids = torch.randint(5, 299, (3, 24), generator=g)
    return {"rig": AttachedAdapter(attached), "clean": clean, "merged": merged, "ids": ids, "last": torch.tensor([23, 23, 23]),
            "targets": torch.randint(5, 299, (3,), generator=g), "heads": [(2, 1), (2, 7), (3, 3)]}


def test_it_is_adaptermasks_paste_with_the_fine_tunes_own_weights(adapter_world):
    w = adapter_world
    rig = w["rig"]
    for kv, name in ((True, "adapter_query_key_value"), (False, "adapter_query")):
        got = W.two_pass_k2(w["merged"], w["clean"], w["heads"], w["ids"], w["last"], w["targets"], kv_groups=kv)
        ref = rig.forward(rig.paste(w["heads"], weights=name), {"input_ids": w["ids"]})[:, -1]
        assert float((got["hybrid_logits"] - ref).abs().max()) < 1e-9, name
        plain = rig.forward(rig.paste(w["heads"]), {"input_ids": w["ids"]})[:, -1]
        assert float((got["paste_logits"] - plain).abs().max()) < 1e-9
        assert float((got["hybrid_logits"] - got["paste_logits"]).abs().max()) > 1e-6        # and the two pastes differ
        assert got["stream_gap"] == 0.0


def full_pair():
    """Two models differing in every attention weight and bias of layers 1 and 2."""
    host = qwen()
    donor = copy.deepcopy(host)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for l in (1, 2):
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                for t in getattr(donor.model.layers[l].self_attn, n).parameters():
                    t += 0.3 * (t.std() if t.dim() > 1 else 0.05) * torch.randn(t.shape, generator=g, dtype=t.dtype)
    ids = torch.randint(5, 299, (4, 20), generator=g)
    return host, donor, ids, torch.tensor([19, 19, 12, 19]), torch.randint(5, 299, (4,), generator=g)


@pytest.mark.parametrize("kv", [True, False])
def test_the_hybrid_layer_written_out_by_hand_with_its_biases(kv):
    host, donor, ids, last, targets = full_pair()
    heads = [(2, 1), (2, 6)]
    got = W.two_pass_k2(host, donor, heads, ids, last, targets, kv_groups=kv)
    # by hand: the donor's layer-2 attention with the host's rows, fed the donor's own layer-2 input
    att = copy.deepcopy(donor.model.layers[2].self_attn)
    src = host.model.layers[2].self_attn
    with torch.no_grad():
        for h in (1, 6):
            r = slice(h * 8, h * 8 + 8)
            att.q_proj.weight[r], att.q_proj.bias[r] = src.q_proj.weight[r], src.q_proj.bias[r]
            if kv:
                g = slice((h // 4) * 8, (h // 4) * 8 + 8)
                for n in ("k_proj", "v_proj"):
                    getattr(att, n).weight[g], getattr(att, n).bias[g] = getattr(src, n).weight[g], getattr(src, n).bias[g]
    keep = {}
    donor.model.layers[2].self_attn = att
    k = att.o_proj.register_forward_pre_hook(lambda mod, args: keep.__setitem__("a", args[0].detach()))
    try:
        with torch.no_grad():       # everything below layer 2 is the donor's, so layer 2 reads the donor's own stream
            donor(input_ids=ids, attention_mask=A._mask(ids, last))
    finally:
        k.remove()
        donor.model.layers[2].self_attn = copy.deepcopy(att)       # restored below from a fresh pair; this copy is discarded
    host2, donor2, *_ = full_pair()

    def paste(mod, args):
        x = args[0].clone().view(4, -1, 8, 8)
        x[:, :, [1, 6]] = keep["a"].view(4, -1, 8, 8)[:, :, [1, 6]]
        return (x.view(4, -1, 64),)
    k = host2.model.layers[2].self_attn.o_proj.register_forward_pre_hook(paste)
    with torch.no_grad():
        ref = A.forward_metric(host2, ids, last, targets)[0]
    k.remove()
    assert torch.allclose(got["hybrid"], ref, atol=1e-10)
    assert not torch.allclose(got["hybrid"], got["paste"], atol=1e-6)
    # the biases are part of it: the two models' query biases differ, and leaving them behind gives another answer
    assert float((host.model.layers[2].self_attn.q_proj.bias - donor2.model.layers[2].self_attn.q_proj.bias).detach().abs().max()) > 0


def test_the_donor_is_left_as_it_was_and_many_positions_are_scored():
    host, donor, ids, last, _ = full_pair()
    before = copy.deepcopy(donor.state_dict())
    lab = torch.full(ids.shape, -1, dtype=torch.long)
    for b in range(4):
        lab[b, 3:int(last[b])] = ids[b, 4:int(last[b]) + 1]
    got = W.two_pass_k2(host, donor, [(1, 0), (2, 3)], ids, last, lab)
    assert all(torch.equal(v, before[k]) for k, v in donor.state_dict().items())
    assert "paste_logits" not in got and got["paste"].shape == (4,)
    same = W.two_pass_k2(host, host, [(1, 0), (2, 3)], ids, last, lab)
    assert torch.equal(same["paste"], same["host"]) and torch.equal(same["hybrid"], same["host"])
    # every head of the changed layers, with keys and values: the host's own weights on the donor's stream
    every = [(l, h) for l in (1, 2) for h in range(8)]
    full = W.two_pass_k2(host, donor, every, ids, last, lab)
    assert not torch.allclose(full["hybrid"], full["paste"], atol=1e-6)
