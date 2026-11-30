"""circuitreel.attribution on small random models in float64: each of the three measures against a second
implementation or an identity it must satisfy, and deliberately wrong versions against the same."""
import copy

import pytest
import torch

from circuitreel import attribution as A


def tiny(kind):
    torch.manual_seed(0)
    if kind == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        return LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                            num_key_value_heads=8, max_position_embeddings=128)).double().eval()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                        num_key_value_heads=2, max_position_embeddings=128)).double().eval()


def make(kind, projections=("q_proj", "k_proj", "v_proj", "o_proj"), layers=(0,), size=0.5):
    """A host and a donor that differs from it only in the named attention projections of the named layers."""
    host = tiny(kind)
    donor = copy.deepcopy(host)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for l in layers:
            for n in projections:
                w = getattr(donor.model.layers[l].self_attn, n).weight
                w += size * w.std() * torch.randn(w.shape, generator=g, dtype=w.dtype)
    ids = torch.randint(5, 299, (5, 20), generator=g)
    last = torch.tensor([19, 19, 14, 9, 19])                     # three rows are right-padded
    targets = torch.randint(5, 299, (5,), generator=g)
    return host, donor, ids, last, targets


@pytest.fixture(scope="module", params=["llama", "qwen"])
def world(request):
    return make(request.param)


def m_of(model, ids, last, targets):
    with torch.no_grad():
        return A.metric(A._rows(model(input_ids=ids, attention_mask=A._mask(ids, last)).logits, last), targets)


def test_the_logits_at_the_last_token_are_the_models(world):
    host, _, ids, last, targets = world
    with torch.no_grad():
        whole = A._rows(host(input_ids=ids, attention_mask=A._mask(ids, last)).logits, last)
        assert torch.allclose(A.last_logits(host, ids, last), whole, atol=1e-12)


def test_padding_after_the_last_token_changes_nothing(world):
    host, _, ids, last, targets = world
    alone = torch.stack([m_of(host, ids[i:i + 1, :int(last[i]) + 1], torch.tensor([int(last[i])]), targets[i:i + 1])[0] for i in range(5)])
    assert torch.allclose(m_of(host, ids, last, targets), alone, atol=1e-10)


def test_the_cut_at_the_unembedding_is_complete_within_one_percent(world):
    host, donor, ids, last, targets = world
    r = A.eap_ig(host, donor, ids, last, targets, m=10)
    assert r["cut_error"] < 0.01, r["cut_error"]
    assert torch.allclose(r["donor_final"], r["donor"], atol=1e-9)           # only layer 0 differs: the host's head reads the donor's stream as the donor does
    finer = A.eap_ig(host, donor, ids, last, targets, m=40)
    assert finer["cut_error"] < r["cut_error"] or finer["cut_error"] < 1e-5


def test_gradient_reaches_every_receiver_through_the_connected_host(world):
    host, donor, ids, last, targets = world
    r = A.eap_ig(host, donor, ids, last, targets, m=4)
    # Layers 1 to 3 have identical weights, so what they read differs only because layer 0's output does: their
    # incoming scores are non-zero only if the interpolated values were injected and gradient flowed back to them.
    assert (r["in_attn"][:, 1:].abs() > 1e-12).all() and (r["in_mlp"].abs() > 1e-12).all()
    # A layer-0 head's outgoing score is more than its edge to the final norm: later receivers are in the sum.
    P = A.Parts(host)
    c0, c1 = A.cache(host, ids, last), A.cache(donor, ids, last)
    direct = A.path_patch_logit(host, donor, ids, last, targets, own_mlp="frozen", norm="free", space="contribution")["head"]
    assert (r["out_head"][:, 0] - direct[:, 0]).abs().max() > 1e-6
    assert r["out_head"][:, 1:].abs().max() > 0 and c0["a"][1].sub(c1["a"][1]).abs().max() > 0 and P.L == 4


def test_an_attention_layers_incoming_score_is_its_heads_queries_plus_its_key_value_groups(world):
    host, donor, ids, last, targets = world
    r = A.eap_ig(host, donor, ids, last, targets, m=3)
    assert torch.allclose(r["in_query"].sum(2) + r["in_kv"].sum(2), r["in_attn"], rtol=1e-6, atol=1e-8)
    assert torch.allclose(r["in_head"].sum(2), r["in_attn"], rtol=1e-6, atol=1e-8)
    assert r["in_attn"][:, 0].abs().max() == 0                               # nothing is before layer 0's attention


def test_outgoing_scores_of_all_parts_into_one_receiver_sum_to_its_incoming_score(world):
    """With m=1 the outgoing sum over every part equals the sum over receivers of their incoming scores: both count
    every edge once."""
    host, donor, ids, last, targets = world
    r = A.eap_ig(host, donor, ids, last, targets, m=2)
    edges_out = r["out_head"].sum((1, 2)) + r["out_mlp"].sum(1)
    edges_in = r["in_attn"].sum(1) + r["in_mlp"].sum(1) + r["in_final"]
    assert torch.allclose(edges_out, edges_in, rtol=1e-8, atol=1e-12)


def test_a_model_against_itself_scores_exactly_zero(world):
    host, _, ids, last, targets = world
    r = A.eap_ig(host, host, ids, last, targets, m=2)
    assert all(float(r[k].abs().max()) == 0.0 for k in ("out_head", "out_mlp", "in_head", "in_mlp", "in_final"))
    p = A.path_patch_logit(host, host, ids, last, targets)
    # the direct path is read through a batched product, where equal rows may differ in the last bit
    assert float(p["head"].abs().max()) < 1e-13 and float(p["mlp"].abs().max()) < 1e-13
    o = A.output_patch(host, host, ids, last, targets, [[(0, 1)], [(2, 3), (3, 0)]])
    assert float(o["effect"].abs().max()) == 0.0


def test_wrong_versions_fail_the_cut(world):
    host, donor, ids, last, targets = world
    assert A.eap_ig(host, donor, ids, last, targets, m=10, _fault="sign")["cut_error"] > 0.5
    # without the injected values the pass is the plain host at every step: gradient at one end of the line only
    plain = A.eap_ig(host, donor, ids, last, targets, m=10, _fault="no_inject")
    good = A.eap_ig(host, donor, ids, last, targets, m=10)
    assert plain["cut_error"] > 5 * good["cut_error"]


def test_the_frozen_norm_direct_effects_of_all_parts_sum_to_the_whole(world):
    host, donor, ids, last, targets = world
    p = A.path_patch_logit(host, donor, ids, last, targets, own_mlp="frozen", norm="frozen", space="contribution")
    P = A.Parts(host)
    c0, c1 = A.cache(host, ids, last), A.cache(donor, ids, last)
    x0, x1 = A._rows(c0["xf"], last), A._rows(c1["xf"], last)
    scale = A._frozen_scale(P.final_norm, x0)
    # frozen norm, logit-difference metric: linear, so the parts add up exactly
    foils = (targets + 7) % 300
    lin = A.path_patch_logit(host, donor, ids, last, targets, foils=foils, own_mlp="frozen", norm="frozen", space="contribution")
    whole = A.metric(P.unembed(x1 * scale), targets, foils) - A.metric(P.unembed(x0 * scale), targets, foils)
    assert torch.allclose(lin["head"].sum((1, 2)) + lin["mlp"].sum(1), whole, rtol=1e-5, atol=1e-9)
    assert p["head"].shape == (5, 4, 8)


def test_the_direct_path_patch_equals_a_run_with_every_later_part_held(world):
    host, donor, ids, last, targets = world
    P = A.Parts(host)
    c0, c1 = A.cache(host, ids, last), A.cache(donor, ids, last)
    got = {own: A.path_patch_logit(host, donor, ids, last, targets, own_mlp=own, norm="free", space="input") for own in ("free", "frozen")}
    base = m_of(host, ids, last, targets)
    for own in ("free", "frozen"):
        for (l, h) in [(0, 0), (0, 5), (1, 2), (3, 7)]:
            hooks = []

            def paste(mod, args, l=l, h=h):
                x = args[0].clone().view(5, -1, P.H, P.hd)
                x[:, :, h] = c1["a"][l].view(5, -1, P.H, P.hd)[:, :, h]
                return (x.view(5, -1, P.H * P.hd),)
            hooks.append(P.blocks[l].self_attn.o_proj.register_forward_pre_hook(paste))
            for j in range(l, P.L):
                if j > l:
                    wo = P.wo(j)
                    hooks.append(P.blocks[j].self_attn.o_proj.register_forward_hook(lambda mod, a, out, j=j, wo=wo: c0["a"][j] @ wo.T))
                if j > l or own == "frozen":
                    hooks.append(P.blocks[j].mlp.register_forward_hook(lambda mod, a, out, j=j: c0["mo"][j]))
            try:
                ref = m_of(host, ids, last, targets) - base
            finally:
                for k in hooks:
                    k.remove()
            assert torch.allclose(got[own]["head"][:, l, h], ref, rtol=1e-7, atol=1e-10), (own, l, h)


def test_a_set_of_heads_on_the_direct_path(world):
    host, donor, ids, last, targets = world
    foils = (targets + 7) % 300
    sets = [[(0, 1)], [(0, 1), (0, 4), (2, 3)], [(1, h) for h in range(8)]]
    lin = A.path_patch_logit(host, donor, ids, last, targets, foils=foils, own_mlp="frozen", norm="frozen", sets=sets)
    for j, st in enumerate(sets):                    # linear case: a set is the sum of its heads
        assert torch.allclose(lin["set"][:, j], sum(lin["head"][:, l, h] for l, h in st), rtol=1e-8, atol=1e-12)
    free = A.path_patch_logit(host, donor, ids, last, targets, own_mlp="free", norm="free", sets=sets)
    assert torch.allclose(free["set"][:, 0], free["head"][:, 0, 1], rtol=1e-9, atol=1e-12)        # a set of one is the head
    only = A.path_patch_logit(host, donor, ids, last, targets, own_mlp="free", norm="free", sets=sets, sets_only=True)
    assert torch.equal(only["set"], free["set"]) and torch.equal(only["set_top"], free["set_top"]) and "head" not in only
    # heads of one layer, own MLP free: a run of the host with the heads pasted and every later part held
    P = A.Parts(host)
    c0, c1 = A.cache(host, ids, last), A.cache(donor, ids, last)

    def paste(mod, args):
        return (c1["a"][1],)
    hooks = [P.blocks[1].self_attn.o_proj.register_forward_pre_hook(paste)]
    for j in (2, 3):
        hooks.append(P.blocks[j].self_attn.o_proj.register_forward_hook(lambda mod, a, out, j=j: c0["a"][j] @ P.wo(j).T))
        hooks.append(P.blocks[j].mlp.register_forward_hook(lambda mod, a, out, j=j: c0["mo"][j]))
    with torch.no_grad():
        lg = A._rows(host(input_ids=ids, attention_mask=A._mask(ids, last)).logits, last)
    for k in hooks:
        k.remove()
    assert torch.allclose(free["set"][:, 2], A.metric(lg, targets) - m_of(host, ids, last, targets), rtol=1e-7, atol=1e-10)
    assert (free["set_top"][:, 2] == lg.argmax(-1)).all()


def test_the_output_patch_of_every_changed_head_gives_the_donor():
    """The donor differs in the queries, keys and values of layer 0 only, so the host with all of layer 0's head
    outputs from the donor is the donor."""
    host, donor, ids, last, targets = make("qwen", projections=("q_proj", "k_proj", "v_proj"))
    o = A.output_patch(host, donor, ids, last, targets, [[(0, h) for h in range(8)], [(0, h) for h in range(7)], [(1, 0)]])
    gap = m_of(donor, ids, last, targets) - m_of(host, ids, last, targets)
    assert torch.allclose(o["effect"][:, 0], gap, atol=1e-10)
    assert not torch.allclose(o["effect"][:, 1], gap, atol=1e-6)
    assert (o["top"][:, 0] == o["donor_top"]).all()
    # a single head, against the same paste written out here
    P = A.Parts(host)
    c1 = A.cache(donor, ids, last)

    def paste(mod, args):
        x = args[0].clone().view(5, -1, 8, 8)
        x[:, :, 0] = c1["a"][1].view(5, -1, 8, 8)[:, :, 0]
        return (x.view(5, -1, 64),)
    k = P.blocks[1].self_attn.o_proj.register_forward_pre_hook(paste)
    ref = m_of(host, ids, last, targets) - m_of(tiny("qwen"), ids, last, targets)
    k.remove()
    assert torch.allclose(o["effect"][:, 2], ref, atol=1e-10)


def test_outgoing_scores_track_the_output_patch_on_a_small_change():
    """For a small change everything is close to linear, and a head's outgoing score is close to what patching its
    output does: the estimate and the measurement agree in sign and size."""
    host, donor, ids, last, targets = make("llama", size=0.02)
    r = A.eap_ig(host, donor, ids, last, targets, m=8)
    sets = [[(0, h)] for h in range(8)]
    # the output patch writes the donor's head output through the host's o_proj; compare where o_proj is the same
    host2, donor2, *_ = make("llama", projections=("q_proj", "k_proj", "v_proj"), size=0.02)
    r2 = A.eap_ig(host2, donor2, ids, last, targets, m=8)
    o2 = A.output_patch(host2, donor2, ids, last, targets, sets)
    est, real = r2["out_head"][:, 0].sum(0), o2["effect"].sum(0)
    assert torch.allclose(est, real, rtol=0.1, atol=0.02 * float(real.abs().max())), (est, real)
    assert r["out_head"].shape == (5, 4, 8)


def test_a_model_this_cannot_read_is_refused():
    from transformers import GPT2Config, GPT2LMHeadModel
    with pytest.raises(A.AttributionError):
        A.Parts(GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50)))


# ---------------------------------------------------------------------- many positions a prompt

def labels_of(ids, last, first=4):
    """Next-token labels at positions first..last-1 of each row, -1 elsewhere."""
    t = torch.full(ids.shape, -1, dtype=torch.long)
    for b in range(ids.shape[0]):
        t[b, first:int(last[b])] = ids[b, first + 1:int(last[b]) + 1]
    return t


def test_one_scored_position_at_the_end_is_the_last_token_metric(world):
    host, donor, ids, last, targets = world
    two = torch.full(ids.shape, -1, dtype=torch.long)
    two[torch.arange(5), last] = targets
    with torch.no_grad():
        assert torch.allclose(A.forward_metric(host, ids, last, two)[0], A.forward_metric(host, ids, last, targets)[0], atol=1e-12)
    e1, e2 = A.eap_ig(host, donor, ids, last, targets, m=2), A.eap_ig(host, donor, ids, last, two, m=2)
    for k in ("out_head", "out_mlp", "in_head", "in_final", "host", "donor_final"):
        assert torch.allclose(e1[k], e2[k], rtol=1e-8, atol=1e-11), k
    p1, p2 = A.path_patch_logit(host, donor, ids, last, targets, norm="free"), A.path_patch_logit(host, donor, ids, last, two, norm="free")
    assert torch.allclose(p1["head"], p2["head"], atol=1e-11) and torch.allclose(p1["mlp"], p2["mlp"], atol=1e-11)
    sets = [[(0, 1)], [(1, 2), (3, 0)]]
    o1, o2 = A.output_patch(host, donor, ids, last, targets, sets), A.output_patch(host, donor, ids, last, two, sets)
    assert torch.allclose(o1["effect"], o2["effect"], atol=1e-11) and "top" not in o2


def test_the_metric_over_positions_is_the_mean_log_probability_of_the_continuation(world):
    host, _, ids, last, _ = world
    lab = labels_of(ids, last)
    with torch.no_grad():
        full = host(input_ids=ids, attention_mask=A._mask(ids, last)).logits.log_softmax(-1)
        ref = torch.stack([full[b, 4:int(last[b])].gather(-1, ids[b, 5:int(last[b]) + 1, None]).mean() for b in range(5)])
        assert torch.allclose(A.forward_metric(host, ids, last, lab, chunk=7)[0], ref, atol=1e-11)


def test_edge_attribution_over_positions(world):
    host, donor, ids, last, _ = world
    lab = labels_of(ids, last)
    r = A.eap_ig(host, donor, ids, last, lab, m=10)
    assert r["cut_error"] < 0.01, r["cut_error"]
    assert torch.allclose(r["out_head"].sum((1, 2)) + r["out_mlp"].sum(1), r["in_attn"].sum(1) + r["in_mlp"].sum(1) + r["in_final"], rtol=1e-8, atol=1e-12)
    z = A.eap_ig(host, host, ids, last, lab, m=2)
    assert all(float(z[k].abs().max()) == 0.0 for k in ("out_head", "out_mlp", "in_head", "in_final"))
    assert A.eap_ig(host, donor, ids, last, lab, m=10, _fault="sign")["cut_error"] > 0.5


def test_the_direct_path_over_positions_is_the_mean_of_each_positions_own(world):
    host, donor, ids, last, _ = world
    lab = labels_of(ids, last)
    sets = [[(0, 1), (0, 4), (2, 3)], [(1, h) for h in range(8)]]
    for own in ("free", "frozen"):
        got = A.path_patch_logit(host, donor, ids, last, lab, own_mlp=own, norm="free", sets=sets, rows=3)
        whole = A.path_patch_logit(host, donor, ids, last, lab, own_mlp=own, norm="free", sets=sets, rows=1000)
        assert torch.allclose(got["head"], whole["head"], atol=1e-12) and torch.allclose(got["set"], whole["set"], atol=1e-12)
        assert "set_top" not in got
        # the second implementation: one position at a time, each as a last token (later tokens cannot reach it)
        for b in (0, 3):
            per = []
            for t in range(4, int(last[b])):
                one = A.path_patch_logit(host, donor, ids[b:b + 1], torch.tensor([t]), ids[b:b + 1, t + 1], own_mlp=own, norm="free", sets=sets)
                per.append((one["head"][0], one["mlp"][0], one["set"][0]))
            for k, name in enumerate(("head", "mlp", "set")):
                assert torch.allclose(got[name][b], torch.stack([x[k] for x in per]).mean(0), rtol=1e-8, atol=1e-11), (own, b, name)
    only = A.path_patch_logit(host, donor, ids, last, lab, own_mlp="free", norm="free", sets=sets, sets_only=True, rows=5)
    free = A.path_patch_logit(host, donor, ids, last, lab, own_mlp="free", norm="free", sets=sets, rows=3)
    assert torch.allclose(only["set"], free["set"], atol=1e-12) and "head" not in only
    low = A.path_patch_logit(host, donor, ids, last, lab, norm="free", unembed_dtype=torch.float32)
    ref = A.path_patch_logit(host, donor, ids, last, lab, norm="free")
    assert torch.allclose(low["head"], ref["head"].float(), atol=1e-4) and not torch.equal(low["head"].double(), ref["head"])


def test_the_output_patch_over_positions_against_the_paste_written_out(world):
    host, donor, ids, last, _ = world
    lab = labels_of(ids, last)
    P = A.Parts(host)
    c1 = A.cache(donor, ids, last)
    o = A.output_patch(host, donor, ids, last, lab, [[(1, 0), (1, 5)]])

    def paste(mod, args):
        x = args[0].clone().view(5, -1, 8, 8)
        x[:, :, [0, 5]] = c1["a"][1].view(5, -1, 8, 8)[:, :, [0, 5]]
        return (x.view(5, -1, 64),)
    with torch.no_grad():
        base = A.forward_metric(host, ids, last, lab)[0]
        k = P.blocks[1].self_attn.o_proj.register_forward_pre_hook(paste)
        ref = A.forward_metric(host, ids, last, lab)[0] - base
        k.remove()
    assert torch.allclose(o["effect"][:, 0], ref, atol=1e-11) and torch.allclose(o["host"], base, atol=1e-11)


def test_edge_attribution_with_the_donor_prepared_beforehand(world):
    host, donor, ids, last, targets = world
    lab = labels_of(ids, last)
    for t in (targets, lab):
        ref = A.eap_ig(host, donor, ids, last, t, m=3)
        state = A.donor_state(donor, ids, last, t, keep_on="cpu")
        got = A.eap_ig(host, None, ids, last, t, m=3, donor_state=state)
        for k in ("out_head", "out_mlp", "in_head", "in_mlp", "in_final", "host", "donor", "donor_final"):
            assert torch.equal(ref[k], got[k]), k
        assert ref["cut_error"] == got["cut_error"]


# ---------------------------------------------------------------------- one model with its adapter attached

@pytest.fixture(scope="module", params=[("qwen", True), ("llama", True), ("qwen", False)], ids=["qwen-rslora", "llama-rslora", "qwen-lora"])
def lora(request):
    from tiny_lora import lora_world
    w = lora_world(*request.param, size=0.01)
    g = torch.Generator().manual_seed(1)
    w["ids"] = torch.randint(5, 299, (5, 20), generator=g)
    w["last"] = torch.tensor([19, 19, 14, 9, 19])
    w["targets"] = torch.randint(5, 299, (5,), generator=g)
    w["lab"] = labels_of(w["ids"], w["last"])
    return w


def directions(w):
    """The attached model as (host, donor), beside the merged pair it has to equal: the fine-tune hosting the base
    model's outputs (Arm 2's direction), and the reverse."""
    on, off = A.on_off(w["attached"])
    return [("adapter on hosts adapter off", (on, off), (w["merged"], w["clean"])), ("adapter off hosts adapter on", (off, on), (w["clean"], w["merged"]))]


def apart(x, y):
    """The largest difference, as a share of the largest reference value."""
    x, y = torch.as_tensor(x).detach().double(), torch.as_tensor(y).detach().double()
    return float((x - y).abs().max()) / max(float(y.abs().max()), 1e-300)


def adapter_as_found(model):
    return [(bool(t.disable_adapters), t.merged) for t in A._lora_layers(model)], [p.requires_grad for p in model.parameters()]


def test_the_adapter_is_everywhere_and_does_something(lora):
    assert len(A._lora_layers(lora["attached"])) == 4 * 7
    assert float((m_of(lora["merged"], lora["ids"], lora["last"], lora["targets"]) - m_of(lora["clean"], lora["ids"], lora["last"], lora["targets"])).abs().max()) > 0.05
    P = A.Parts(lora["attached"])                                 # a PeftModel as it is: its final norm is found, its adapter is on
    assert P.final_norm is lora["attached"].get_base_model().model.norm and P.on is None
    name = lora["attached"].active_adapter
    for l in range(4):
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(P.blocks[l].self_attn, n)
            assert mod.scaling[name] == pytest.approx(lora["scale"])
            ref = getattr(lora["merged"].model.layers[l].self_attn, n).weight
            assert apart(P.w(l, n), ref) < 1e-12 and apart(P.w(l, n), mod.base_layer.weight) > 1e-3


def test_the_attached_passes_are_the_merged_pairs(lora):
    ids, last = lora["ids"], lora["last"]
    for name, (h, d), (mh, md) in directions(lora):
        for one, ref in ((h, mh), (d, md)):
            got, want = A.cache(one, ids, last), A.cache(ref, ids, last)
            for k in ("xa", "a", "xm", "mo"):
                assert max(apart(x, y) for x, y in zip(got[k], want[k])) < 1e-8, (name, k)
            assert apart(got["xf"], want["xf"]) < 1e-8 and apart(got["logits"], want["logits"]) < 1e-8, name
            with torch.no_grad():
                assert apart(A.forward_metric(one, ids, last, lora["lab"], chunk=7)[0], A.forward_metric(ref, ids, last, lora["lab"])[0]) < 1e-8, name
                assert apart(A.last_logits(one, ids, last), A.last_logits(ref, ids, last)) < 1e-8


def test_edge_attribution_on_the_attached_model_is_the_merged_pairs(lora):
    ids, last = lora["ids"], lora["last"]
    before = adapter_as_found(lora["attached"])
    for name, (h, d), (mh, md) in directions(lora):
        for targets in (lora["targets"], lora["lab"]):               # one position a prompt, and many
            got, want = A.eap_ig(h, d, ids, last, targets, m=10), A.eap_ig(mh, md, ids, last, targets, m=10)
            for k in ("out_head", "out_mlp", "in_query", "in_kv", "in_head", "in_attn", "in_mlp", "in_final", "host", "donor", "donor_final"):
                assert apart(got[k], want[k]) < 1e-8, (name, targets.dim(), k)
            assert got["cut_error"] < 0.01 and want["cut_error"] < 0.01, (name, got["cut_error"])
            assert torch.allclose(got["in_query"].sum(2) + got["in_kv"].sum(2), got["in_attn"], rtol=1e-6, atol=1e-9)
            assert float(got["out_head"].abs().max()) > 1e-4 and float(got["in_query"][:, 1:].abs().max()) > 1e-6
    # the donor prepared beforehand, as for two models that do not fit together: the same scores
    (_, (h, d), (mh, md)) = directions(lora)[1]
    state = A.donor_state(d, ids, last, lora["lab"], keep_on="cpu")
    got, ref = A.eap_ig(h, None, ids, last, lora["lab"], m=3, donor_state=state), A.eap_ig(h, d, ids, last, lora["lab"], m=3)
    assert all(torch.equal(got[k], ref[k]) for k in ("out_head", "out_mlp", "in_head", "in_final", "host", "donor", "donor_final"))
    assert apart(got["out_head"], A.eap_ig(mh, md, ids, last, lora["lab"], m=3)["out_head"]) < 1e-8
    assert adapter_as_found(lora["attached"]) == before
    assert all(p.grad is None for p in lora["attached"].parameters())       # no gradient was kept on any weight


def test_a_larger_adapter_needs_more_steps_and_is_still_the_merged_pair():
    """The fixture above has factors B of standard deviation 0.01. At 0.02, on the Llama model with one scored
    position, ten steps leave a cut error over 1% (1.6% when this was written), for the attached model and for the
    merged pair alike: the integral, not the adapter's being attached. More steps close it as the midpoint rule
    does, by four for each doubling, and the attached model is the merged pair at every number of steps."""
    from tiny_lora import lora_world
    w = lora_world("llama", True, size=0.02)
    g = torch.Generator().manual_seed(1)
    ids, last = torch.randint(5, 299, (5, 20), generator=g), torch.tensor([19, 19, 14, 9, 19])
    targets = torch.randint(5, 299, (5,), generator=g)
    on, off = A.on_off(w["attached"])
    cut = {}
    for m in (10, 20, 40):
        got, want = A.eap_ig(on, off, ids, last, targets, m=m), A.eap_ig(w["merged"], w["clean"], ids, last, targets, m=m)
        for k in ("out_head", "out_mlp", "in_query", "in_kv", "in_mlp", "in_final"):
            assert apart(got[k], want[k]) < 1e-8, (m, k)
        assert abs(got["cut_error"] - want["cut_error"]) < 1e-9
        cut[m] = got["cut_error"]
    assert cut[10] > 0.01 and cut[20] < 0.01, cut
    assert 3.5 < cut[10] / cut[20] < 4.5 and 3.5 < cut[20] / cut[40] < 4.5, cut


def test_the_direct_path_on_the_attached_model_is_the_merged_pairs(lora):
    ids, last = lora["ids"], lora["last"]
    sets = [[(0, 1)], [(0, 1), (0, 4), (2, 3)], [(1, h) for h in range(8)]]
    for name, (h, d), (mh, md) in directions(lora):
        for targets, more in ((lora["targets"], {}), (lora["lab"], {"rows": 3})):
            for own, norm, space in (("free", "frozen", "input"), ("free", "free", "input"), ("frozen", "frozen", "contribution"), ("free", "free", "contribution")):
                got = A.path_patch_logit(h, d, ids, last, targets, own_mlp=own, norm=norm, space=space, sets=sets, **more)
                want = A.path_patch_logit(mh, md, ids, last, targets, own_mlp=own, norm=norm, space=space, sets=sets, **more)
                for k in ("head", "mlp", "host", "set"):
                    assert apart(got[k], want[k]) < 1e-8, (name, targets.dim(), own, norm, space, k)
                if targets.dim() == 1:
                    assert torch.equal(got["set_top"], want["set_top"])
        # o_proj changed, so the two spaces are two quantities
        a = A.path_patch_logit(h, d, ids, last, lora["targets"], space="input")["head"]
        b = A.path_patch_logit(h, d, ids, last, lora["targets"], space="contribution")["head"]
        assert apart(a, b) > 1e-2


def test_the_output_patch_on_the_attached_model_is_the_merged_pairs(lora):
    ids, last = lora["ids"], lora["last"]
    sets = [[(0, 1)], [(1, 2), (3, 0)], [(l, h) for l in range(4) for h in range(8)]]
    before = adapter_as_found(lora["attached"])
    for name, (h, d), (mh, md) in directions(lora):
        for targets in (lora["targets"], lora["lab"]):
            got, want = A.output_patch(h, d, ids, last, targets, sets), A.output_patch(mh, md, ids, last, targets, sets)
            assert apart(got["effect"], want["effect"]) < 1e-8 and apart(got["host"], want["host"]) < 1e-8, (name, targets.dim())
            assert float(got["effect"].abs().max()) > 1e-4
            if targets.dim() == 1:
                assert all(torch.equal(got[k], want[k]) for k in ("top", "host_top", "donor_top"))
        caches = (A.cache(h, ids, last), A.cache(d, ids, last))                 # caches made once serve both measures
        again = A.output_patch(h, d, ids, last, lora["targets"], sets, caches=caches)
        assert torch.equal(again["effect"], A.output_patch(h, d, ids, last, lora["targets"], sets)["effect"])
    assert adapter_as_found(lora["attached"]) == before


def test_leaving_the_adapters_update_out_of_a_weight_is_caught(lora, monkeypatch):
    """The four places a PeftModel was read wrongly: each wrong reading again, against the merged pair."""
    ids, last, targets = lora["ids"], lora["last"], lora["targets"]
    (_, (h, d), (mh, md)) = directions(lora)[0]
    want = A.eap_ig(mh, md, ids, last, targets, m=4)
    want_p = A.path_patch_logit(mh, md, ids, last, targets, norm="free")
    blocks = A.Parts(lora["attached"]).blocks
    real = A._weight

    def without(names):
        ours = {id(getattr(b.self_attn, n)) for b in blocks for n in names}
        return lambda mod, on=None: mod.base_layer.weight if id(mod) in ours else real(mod, on)

    with monkeypatch.context() as mp:                                         # o_proj read as the base weight
        mp.setattr(A, "_weight", without(["o_proj"]))
        bad = A.eap_ig(h, d, ids, last, targets, m=4)
        assert apart(bad["out_head"], want["out_head"]) > 1e-3 and apart(bad["in_query"], want["in_query"]) < 1e-8
        assert apart(A.path_patch_logit(h, d, ids, last, targets, norm="free")["head"], want_p["head"]) > 1e-3
    with monkeypatch.context() as mp:                                         # q, k and v read as the base weights
        mp.setattr(A, "_weight", without(["q_proj", "k_proj", "v_proj"]))
        bad = A.eap_ig(h, d, ids, last, targets, m=4)
        assert apart(bad["in_query"], want["in_query"]) > 1e-3 and apart(bad["in_kv"], want["in_kv"]) > 1e-3
        assert apart(bad["out_head"], want["out_head"]) < 1e-8
        assert not torch.allclose(bad["in_query"].sum(2) + bad["in_kv"].sum(2), bad["in_attn"], rtol=1e-3, atol=1e-9)
    with monkeypatch.context() as mp:                                         # the scale left out of the update
        mp.setattr(A, "_weight", lambda mod, on=None: real(mod, on) if on is False else mod.base_layer.weight + mod.lora_B["default"].weight @ mod.lora_A["default"].weight)
        assert apart(A.eap_ig(h, d, ids, last, targets, m=4)["out_head"], want["out_head"]) > 1e-3
    good = A.eap_ig(h, d, ids, last, targets, m=4)
    assert apart(good["out_head"], want["out_head"]) < 1e-8 and apart(good["in_query"], want["in_query"]) < 1e-8
    # both sides read in one state: the model against itself
    same = A.eap_ig(h, h, ids, last, targets, m=2)
    assert float(same["out_head"].abs().max()) == 0.0 and apart(want["out_head"], same["out_head"] + 1.0) > 1e-3


def test_the_adapter_is_left_as_it_was_found(lora):
    model, ids, last = lora["attached"], lora["ids"], lora["last"]
    on, off = A.on_off(model)
    before = adapter_as_found(model)
    with pytest.raises(ZeroDivisionError):
        with A._state(off):
            assert all(t.disable_adapters for t in A._lora_layers(model))
            with A._state(on):                                               # the other state inside, and back
                assert not any(t.disable_adapters for t in A._lora_layers(model))
            assert all(t.disable_adapters for t in A._lora_layers(model))
            1 / 0
    assert adapter_as_found(model) == before
    with model.disable_adapter():                                            # found switched off: read both ways, left off
        assert apart(A.cache(on, ids, last)["logits"], A.cache(lora["merged"], ids, last)["logits"]) < 1e-8
        assert apart(A.cache(model, ids, last)["logits"], A.cache(lora["clean"], ids, last)["logits"]) < 1e-8
        assert apart(A.Parts(model).wo(0), lora["clean"].model.layers[0].self_attn.o_proj.weight) == 0.0
        assert all(t.disable_adapters for t in A._lora_layers(model))
    assert adapter_as_found(model) == before
    assert apart(A.cache(model, ids, last)["logits"], A.cache(on, ids, last)["logits"]) == 0.0      # as found: on


def test_what_cannot_be_read_exactly_is_refused():
    from peft import LoraConfig, get_peft_model
    from tiny_lora import lora_world, tiny
    with pytest.raises(A.AttributionError, match="no LoRA layers"):
        A.on_off(tiny("qwen"))
    w = lora_world("qwen", True, dropout=0.1)
    w["attached"].train()
    with pytest.raises(A.AttributionError, match="dropout is on"):
        A.Parts(A.on_off(w["attached"])[0])
    w["attached"].eval()
    assert A.Parts(A.on_off(w["attached"])[0]).on is True
    ids, last = torch.randint(5, 299, (2, 6), generator=torch.Generator().manual_seed(1)), torch.tensor([5, 3])
    on, off = A.on_off(w["attached"])
    w["attached"].merge_adapter()                                             # merged in place: an off pass would unmerge it
    merged = lambda: [bool(t.merged) for t in A._lora_layers(w["attached"])]  # noqa: E731
    for refused in (lambda: A.Parts(w["attached"]), lambda: A.Parts(w["attached"]).wo(0), lambda: A.on_off(w["attached"]),
                    lambda: A.last_logits(off, ids, last), lambda: A.cache(off, ids, last), lambda: A.forward_metric(on, ids, last, last)):
        with pytest.raises(A.AttributionError, match="merged into the base weight"):
            refused()
        assert all(merged())                                                  # and the model is left merged, as found
    w["attached"].unmerge_adapter()
    assert not any(merged()) and A.last_logits(off, ids, last).shape == (2, 300)
    # a module the adapter keeps its own trained copy of: with the LoRA layers off it is still the trained one
    for saved in (["lm_head"], ["norm"], ["embed_tokens"]):
        kept = get_peft_model(tiny("qwen"), LoraConfig(r=2, target_modules=["q_proj"], modules_to_save=saved)).eval()
        for refused in (lambda: A.on_off(kept), lambda: A.Parts(kept)):
            with pytest.raises(A.AttributionError, match="its own trained copy"):
                refused()
    # biases of the base model trained with the adapter stay when the LoRA layers are off
    for bias in ("all", "lora_only"):
        biased = get_peft_model(tiny("qwen"), LoraConfig(r=2, target_modules=["q_proj"], bias=bias)).eval()
        for refused in (lambda: A.on_off(biased), lambda: A.Parts(biased)):
            with pytest.raises(A.AttributionError, match=f"bias='{bias}'"):
                refused()
    dora = get_peft_model(tiny("qwen"), LoraConfig(r=2, use_dora=True, target_modules=["o_proj"])).eval()
    with pytest.raises(A.AttributionError, match="only plain LoRA"):
        A.Parts(dora).wo(0)
    head = get_peft_model(tiny("qwen"), LoraConfig(r=2, target_modules=["lm_head", "q_proj"])).eval()
    with pytest.raises(A.AttributionError, match="on the unembedding"):
        A.Parts(head)


def test_the_steps_kept_apart_average_to_the_score(world):
    """``per_step`` gives each point of the path its own outgoing scores; their mean is the score, the default call is
    unchanged by it, and the points are not all alike (the gradient moves along the path)."""
    host, donor, ids, last, targets = world
    plain = A.eap_ig(host, donor, ids, last, targets, m=6)
    r = A.eap_ig(host, donor, ids, last, targets, m=6, per_step=True)
    assert r["out_head_steps"].shape == (6,) + tuple(r["out_head"].shape) and r["out_mlp_steps"].shape == (6,) + tuple(r["out_mlp"].shape)
    for name in ("out_head", "out_mlp"):
        assert torch.allclose(r[name], plain[name], atol=1e-12) and "out_head_steps" not in plain
        assert torch.allclose(r[name + "_steps"].mean(0), r[name], atol=1e-9 * max(1.0, float(r[name].abs().max())))
    assert float((r["out_head_steps"][0] - r["out_head_steps"][-1]).abs().max()) > 0
