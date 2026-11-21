"""The transformers attention-interface adapter on stock GPT-2 and Llama (RoPE + GQA).

References are independent of circuitreel: HF's own eager attention probabilities
(output_attentions=True) and a forward_pre_hook that zeroes one head's slice of
the output projection's input.
"""
import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.hf_attention import NAME, attach  # noqa: E402
from circuitreel.tap import AttentionTap  # noqa: E402

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]


def gpt2(impl="sdpa", dropout=0.0):
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=24, n_positions=16, bos_token_id=0, eos_token_id=0,
                     resid_pdrop=dropout, embd_pdrop=dropout, attn_pdrop=dropout, attn_implementation=impl)
    return GPT2LMHeadModel(cfg)


def llama(impl="sdpa"):
    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                      intermediate_size=64, vocab_size=24, max_position_embeddings=32, bos_token_id=0, eos_token_id=0,
                      pad_token_id=0, attn_implementation=impl)
    return LlamaForCausalLM(cfg)


def out_proj(model, layer):
    if isinstance(model, GPT2LMHeadModel):
        return model.transformer.h[layer].attn.c_proj
    return model.model.layers[layer].self_attn.o_proj


MODELS = [("gpt2", gpt2), ("llama", llama)]


@pytest.mark.parametrize("name,make", MODELS)
@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_attach_is_transparent_and_detach_restores(name, make, impl):
    model = make(impl).eval()
    ids = torch.tensor(PROMPTS[:2])
    with torch.no_grad():
        before = model(ids).logits.clone()
    sd = copy.deepcopy(model.state_dict())
    adapter = attach(model)
    assert model.config._attn_implementation == f"{NAME}_{impl}"
    assert sorted(adapter.taps) == [0, 1]
    assert model.state_dict().keys() == sd.keys()          # taps add no parameters or buffers
    with torch.no_grad():
        assert torch.equal(model(ids).logits, before)       # not probing: bit-identical
    adapter.detach()
    assert model.config._attn_implementation == impl
    assert not any(isinstance(m, AttentionTap) for m in model.modules())
    with torch.no_grad():
        assert torch.equal(model(ids).logits, before)


@pytest.mark.parametrize("name,make", MODELS)
@pytest.mark.parametrize("base", ["sdpa", "eager"])
def test_rows_and_ablations_match_independent_references(name, make, base):
    ref = make("eager").eval()                              # HF's own attention probabilities
    model = make(base).eval()
    model.load_state_dict(ref.state_dict())
    attach(model)
    run = Recorder(model, PROMPTS, TARGETS, every=1).to_dict()   # mean reference = the probe prompts
    dh = 32 // 4                                             # hidden size / heads in both configs
    # independent per-head means: inputs of the output projection over the probe prompts
    sums, count = {l: torch.zeros(32) for l in range(2)}, {l: 0 for l in range(2)}
    grabs = []
    for l in range(2):
        def grab(mod, args, l=l):
            sums[l] += args[0].detach().float().sum(dim=(0, 1)); count[l] += args[0].shape[0] * args[0].shape[1]
        grabs.append(out_proj(ref, l).register_forward_pre_hook(grab))
    with torch.no_grad():
        for prompt in PROMPTS:
            ref(torch.tensor([prompt]))
    for g in grabs:
        g.remove()
    means = {l: sums[l] / count[l] for l in range(2)}

    def logprob_with(ids, t, layer, sl, fill):
        def pre(mod, args):
            x = args[0].clone(); x[..., sl] = fill
            return (x,)
        hook = out_proj(ref, layer).register_forward_pre_hook(pre)
        try:
            with torch.no_grad():
                return torch.log_softmax(ref(ids).logits[0, -1].float(), -1)[t].item()
        finally:
            hook.remove()

    n_checked = 0
    for pi, prompt in enumerate(PROMPTS):
        ids = torch.tensor([prompt])
        T = len(prompt)
        obs = next(o for o in run["observations"] if o["prompt"] == f"p{pi}")
        with torch.no_grad():
            r = ref(ids, output_attentions=True)
        lp_base = torch.log_softmax(r.logits[0, -1].float(), -1)[TARGETS[pi]].item()
        assert obs["baseline"]["logprob"] == pytest.approx(lp_base, rel=1e-4, abs=1e-5)
        for layer in range(2):
            for h in range(4):
                hid = f"L{layer}H{h}"
                w = torch.tensor(obs["attention"][hid]["weights"])
                assert w.shape == (T,)
                assert torch.allclose(w, r.attentions[layer][0, h, T - 1].float(), atol=2e-5), (name, hid)
                sl = slice(h * dh, (h + 1) * dh)
                lp_zero = logprob_with(ids, TARGETS[pi], layer, sl, 0)
                lp_mean = logprob_with(ids, TARGETS[pi], layer, sl, means[layer][sl])
                assert obs["effects"][f"zero/{hid}"]["logprob"] == pytest.approx(lp_zero, rel=1e-4, abs=1e-5), (name, hid)
                assert obs["effects"][f"mean/{hid}"]["logprob"] == pytest.approx(lp_mean, rel=1e-4, abs=1e-5), (name, hid)
                n_checked += abs(lp_zero - lp_base) > 1e-3
    assert n_checked > 0, "no ablation changed anything; the comparison would be vacuous"


def test_gpt2_training_unchanged_with_adapter_and_recorder():
    def train(record):
        model = gpt2(dropout=0.1)                           # dropout incl. attention dropout: RNG matters
        if record:
            attach(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(1)
        torch.manual_seed(5)
        rec = Recorder(model, PROMPTS, TARGETS, every=2) if record else None
        model.train()
        for s in range(1, 9):
            x = torch.randint(0, 24, (8, 7), generator=g)
            loss = model(x, labels=x).loss
            opt.zero_grad(); loss.backward(); opt.step()
            if rec:
                rec.after_step(s, loss=loss)
                assert model.training
        return model, rec

    plain, _ = train(False)
    probed, rec = train(True)
    assert rec.to_dict()["steps"] == [0, 2, 4, 6, 8]
    for (n, a), (_, b) in zip(plain.state_dict().items(), probed.state_dict().items()):
        assert torch.equal(a, b), f"{n} diverged"


def test_sliding_window_is_refused_not_misrecorded():
    """Mistral with a sliding window shorter than the prompt does not use plain causal
    attention. The tap's row @ v check must raise instead of recording a wrong row."""
    from transformers import MistralConfig, MistralForCausalLM
    torch.manual_seed(0)
    model = MistralForCausalLM(MistralConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                                             num_hidden_layers=2, intermediate_size=64, vocab_size=24,
                                             max_position_embeddings=32, sliding_window=2, bos_token_id=0,
                                             eos_token_id=0, pad_token_id=0, attn_implementation="sdpa")).eval()
    attach(model)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        Recorder(model, PROMPTS, TARGETS, every=1)
    assert all(m._probe is None for m in model.modules() if isinstance(m, AttentionTap))
