"""Direct logit attribution: recorded values against references that do not use
``circuitreel.direct``, the two readout checks, and the adapters' ``direct()``."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from circuitreel import DirectReadout, DirectReadoutError, Recorder, RunFormatError, validate_run
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]   # two lengths -> two groups
TARGETS = [5, 8, 10]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [11, 2, 6, 3, 7, 5]]


def make(seed=0, final=None):
    torch.manual_seed(seed)
    m = Tiny(dropout=0.0).eval()
    if final is not None:
        m.ln = final
    return m


def readout(m, **kw):
    return DirectReadout({i: a.o for i, a in enumerate(m.attn)}, m.ln, m.emb, **kw)


def record(m, **kw):
    rec = Recorder(m, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE, direct=readout(m), **kw)
    return rec, rec.to_dict()


def obs(run, pi, step=0):
    return next(o for o in run["observations"] if o["step"] == step and o["prompt"] == f"p{pi}")


def proj_inputs(m, ids):
    """Input of every output projection (heads side by side) and of the final norm."""
    seen, handles = {}, []
    for l, a in enumerate(m.attn):
        handles.append(a.o.register_forward_pre_hook(lambda mod, args, l=l: seen.__setitem__(l, args[0].detach())))
    handles.append(m.ln.register_forward_pre_hook(lambda mod, args: seen.__setitem__("x", args[0].detach())))
    with torch.no_grad():
        logits = m(ids)
    for h in handles:
        h.remove()
    return seen, logits


def head_means(m):
    sums, n = {}, 0
    for p in REFERENCE:
        seen, _ = proj_inputs(m, torch.tensor([p]))
        for l in range(len(m.attn)):
            sums[l] = sums.get(l, 0) + seen[l][0].sum(0)
        n += len(p)
    return {l: s / n for l, s in sums.items()}


def reference(m, prompt, target, freeze):
    """{(layer, head): (zero, mean)} from the model's own weights. ``freeze(x)`` returns the
    linear map of the final norm with statistics fixed at the residual ``x``."""
    seen, logits = proj_inputs(m, torch.tensor([prompt]))
    final = logits[0, -1].clone()
    final[target] = float("-inf")
    runner = int(final.argmax())
    d = m.emb.weight[target] - m.emb.weight[runner]
    lin = freeze(seen["x"][0, -1])
    means, out = head_means(m), {}
    for l, a in enumerate(m.attn):
        for h in range(a.h):
            sl = slice(h * a.dh, (h + 1) * a.dh)
            c = a.o.weight[:, sl] @ seen[l][0, -1, sl]
            cm = a.o.weight[:, sl] @ means[l][sl]
            out[(l, h)] = (float((lin(c) @ d).detach()), float((lin(c - cm) @ d).detach()))
    return out


def layernorm_freeze(ln):
    def freeze(x):
        sd = (x.var(unbiased=False) + ln.eps).sqrt()
        return lambda c: (c - c.mean()) / sd * ln.weight
    return freeze


def test_matches_reference_with_layernorm():
    m = make()
    with torch.no_grad():                           # a non-trivial norm: weight and bias away from 1 and 0
        m.ln.weight.uniform_(0.5, 1.5); m.ln.bias.uniform_(-0.3, 0.3)
    rec, run = record(m)
    assert run["probe"]["direct"]["norm"].startswith("layernorm")
    for pi, (p, t) in enumerate(zip(PROMPTS, TARGETS)):
        ref = reference(m, p, t, layernorm_freeze(m.ln))
        got = obs(run, pi)["direct"]
        assert set(got) == {f"L{l}H{h}" for l, h in ref}
        for (l, h), (zero, mean) in ref.items():
            assert got[f"L{l}H{h}"]["zero"] == pytest.approx(zero, abs=2e-5)
            assert got[f"L{l}H{h}"]["mean"] == pytest.approx(mean, abs=2e-5)
    validate_run(run)
    s = rec.summary(0)
    assert s["direct_margin/zero/L1H0"] == pytest.approx(sum(obs(run, i)["direct"]["L1H0"]["zero"] for i in range(3)) / 3)


def test_matches_reference_with_rmsnorm():
    m = make(final=nn.RMSNorm(16, eps=1e-6))
    with torch.no_grad():
        m.ln.weight.uniform_(0.5, 1.5)
    _, run = record(m)
    assert run["probe"]["direct"]["norm"].startswith("rmsnorm")
    freeze = lambda x: (lambda c: c / (x.pow(2).mean() + 1e-6).sqrt() * m.ln.weight)
    for pi, (p, t) in enumerate(zip(PROMPTS, TARGETS)):
        for (l, h), (zero, mean) in reference(m, p, t, freeze).items():
            assert obs(run, pi)["direct"][f"L{l}H{h}"]["zero"] == pytest.approx(zero, abs=2e-5)
            assert obs(run, pi)["direct"][f"L{l}H{h}"]["mean"] == pytest.approx(mean, abs=2e-5)


def test_last_layer_direct_equals_measured_ablation_without_final_norm():
    """With no final norm the direct path is the only path out of the last layer, so the
    recorded direct contribution must equal what zeroing the head does to the same pair
    of logits. This ties the attribution to an intervention, not to a formula."""
    m = make(final=nn.Identity())
    _, run = record(m)
    assert run["probe"]["direct"]["norm"].startswith("identity")
    a = m.attn[-1]
    for pi, (p, t) in enumerate(zip(PROMPTS, TARGETS)):
        ids = torch.tensor([p])
        with torch.no_grad():
            clean = m(ids)[0, -1]
        others = clean.clone(); others[t] = float("-inf")
        r = int(others.argmax())
        for h in range(a.h):
            def zero_head(mod, args, h=h):
                y = args[0].clone()
                y[..., h * a.dh:(h + 1) * a.dh] = 0
                return (y,)
            handle = a.o.register_forward_pre_hook(zero_head)
            with torch.no_grad():
                abl = m(ids)[0, -1]
            handle.remove()
            lost = float((clean[t] - clean[r]) - (abl[t] - abl[r]))
            assert obs(run, pi)["direct"][f"L{len(m.attn) - 1}H{h}"]["zero"] == pytest.approx(lost, abs=2e-5)


def test_wrong_readout_raises_instead_of_recording():
    m = make()
    ok = {i: a.o for i, a in enumerate(m.attn)}
    with pytest.raises(DirectReadoutError, match="margin"):          # a norm that is not the final one
        Recorder(m, PROMPTS, TARGETS, every=1, direct=DirectReadout(ok, m.norms[0], m.emb))
    with pytest.raises(DirectReadoutError, match="margin"):          # not the model's unembedding
        Recorder(m, PROMPTS, TARGETS, every=1, direct=DirectReadout(ok, m.ln, torch.randn(12, 16)))
    with pytest.raises(DirectReadoutError, match="not called"):      # a module the model never runs
        Recorder(m, PROMPTS, TARGETS, every=1, direct=DirectReadout(ok, nn.Identity(), m.emb))
    with pytest.raises(ValueError, match="no out_proj"):
        Recorder(m, PROMPTS, TARGETS, every=1, direct=DirectReadout({0: m.attn[0].o}, m.ln, m.emb))

    class Odd(nn.Module):                                            # a normalisation it cannot freeze
        def forward(self, x):
            return torch.tanh(x)
    m2 = make(final=Odd())
    with pytest.raises(DirectReadoutError, match="freeze"):
        Recorder(m2, PROMPTS, TARGETS, every=1, direct=readout(m2))
    for mod in (m, m2):                                              # failed probes leave nothing behind
        assert not mod.ln._forward_hooks and all(a.tap._probe is None for a in mod.attn)


def test_non_finite_norm_output_is_named_not_reported_as_a_mismatch():
    """A kernel that leaves its output unwritten gives NaN under torch.use_deterministic_algorithms
    (uninitialised memory is filled). The check used to report "off by inf" for every candidate."""
    class Unwritten(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            y = self.inner(x).clone()
            y[:, -1, 0] = float("nan")
            return y
    m = make()
    m.ln = Unwritten(m.ln)
    with pytest.raises(DirectReadoutError, match="non-finite"):
        Recorder(m, PROMPTS, TARGETS, every=1, direct=readout(m))


def test_soft_capped_logits_fail_the_check():
    class Capped(Tiny):
        def forward(self, ids):
            return 15 * torch.tanh(super().forward(ids) / 15) * 3
    torch.manual_seed(0)
    m = Capped(dropout=0.0).eval()
    with pytest.raises(DirectReadoutError, match="something else"):
        Recorder(m, PROMPTS, TARGETS, every=1, direct=readout(m))


def test_focus_probes_still_record_every_head_and_format_validates():
    m = make()
    rec = Recorder(m, PROMPTS, TARGETS, every=1, direct=readout(m), focus_k=1, total_steps=3, ablations=("zero",))
    for s in (1, 2, 3):
        rec.after_step(s)
    run = rec.to_dict()
    cheap = obs(run, 0, step=1)
    assert len(cheap["direct"]) == 4 and set(cheap["direct"]["L0H0"]) == {"zero"}   # no mean without mean ablation
    assert sum(k.startswith("zero/L") and "H" in k for k in cheap["effects"]) == 1   # one focused head measured
    validate_run(run)
    bad = copy.deepcopy(run)
    bad["observations"][0]["direct"]["L9H9"] = {"zero": 0.1}
    with pytest.raises(RunFormatError, match="unknown head"):
        validate_run(bad)
    bad = copy.deepcopy(run)
    bad["observations"][0]["direct"]["L0H0"] = {"zero": float("nan")}
    with pytest.raises(RunFormatError, match="finite"):
        validate_run(bad)


def test_nanogpt_adapter_direct():
    spec = importlib.util.spec_from_file_location("nanogpt_model_d", Path(__file__).parent / "third_party/nanogpt/model.py")
    nanogpt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nanogpt)
    from circuitreel.integrations.nanogpt import attach
    torch.manual_seed(0)
    m = nanogpt.GPT(nanogpt.GPTConfig(block_size=16, vocab_size=24, n_layer=2, n_head=4, n_embd=32, dropout=0.0, bias=True)).eval()
    ad = attach(m)
    fwd = lambda model, ids: model(ids, torch.zeros_like(ids))[0]    # targets given -> logits at every position
    rec = Recorder(m, PROMPTS, TARGETS, every=1, taps=ad.taps, forward_fn=fwd, direct=ad.direct())
    run = rec.to_dict()
    assert run["probe"]["direct"]["norm"].startswith("layernorm")
    # reference for one head: its c_proj columns, frozen ln_f, lm_head rows
    p, t, l, h, dh = PROMPTS[0], TARGETS[0], 1, 2, 8
    seen = {}
    attn = m.transformer.h[l].attn
    h1 = attn.c_proj.register_forward_pre_hook(lambda mod, a: seen.__setitem__("z", a[0].detach()))
    h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: seen.__setitem__("x", a[0].detach()))
    with torch.no_grad():
        logits = fwd(m, torch.tensor([p]))[0, -1]
    h1.remove(); h2.remove()
    others = logits.clone(); others[t] = float("-inf")
    d = m.lm_head.weight[t] - m.lm_head.weight[int(others.argmax())]
    c = attn.c_proj.weight[:, h * dh:(h + 1) * dh] @ seen["z"][0, -1, h * dh:(h + 1) * dh]
    x, ln = seen["x"][0, -1], m.transformer.ln_f
    want = float(((c - c.mean()) / (x.var(unbiased=False) + 1e-5).sqrt() * ln.weight) @ d)   # nanoGPT's eps
    assert obs(run, 0)["direct"][f"L{l}H{h}"]["zero"] == pytest.approx(want, abs=2e-5)
    ad.detach()


@pytest.mark.parametrize("name", ["gpt2", "llama"])
def test_hf_adapter_direct(name):
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    from circuitreel.integrations.hf_attention import attach
    torch.manual_seed(0)
    if name == "gpt2":
        m = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=24, n_positions=16, bos_token_id=0,
                                       eos_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
        proj = lambda l: m.transformer.h[l].attn.c_proj
        col = lambda l, sl: proj(l).weight[sl, :].T                  # Conv1D stores (in, out)
        norm, kind = m.transformer.ln_f, "layernorm"
    else:
        m = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                                         intermediate_size=64, vocab_size=24, max_position_embeddings=32, bos_token_id=0,
                                         eos_token_id=0, pad_token_id=0))
        proj = lambda l: m.model.layers[l].self_attn.o_proj
        col = lambda l, sl: proj(l).weight[:, sl]
        norm, kind = m.model.norm, "rmsnorm"
    m.eval()
    with attach(m) as ad:
        rec = Recorder(m, PROMPTS, TARGETS, every=1, direct=ad.direct())
        run = rec.to_dict()
    assert run["probe"]["direct"]["norm"].startswith(kind)
    p, t, l, h, dh = PROMPTS[0], TARGETS[0], 1, 2, 8
    seen = {}
    h1 = proj(l).register_forward_pre_hook(lambda mod, a: seen.__setitem__("z", a[0].detach()))
    h2 = norm.register_forward_pre_hook(lambda mod, a: seen.__setitem__("x", a[0].detach()))
    with torch.no_grad():
        logits = m(torch.tensor([p])).logits[0, -1]
    h1.remove(); h2.remove()
    others = logits.clone(); others[t] = float("-inf")
    W = m.get_output_embeddings().weight
    d = W[t] - W[int(others.argmax())]
    sl = slice(h * dh, (h + 1) * dh)
    c = col(l, sl) @ seen["z"][0, -1, sl]
    x = seen["x"][0, -1]
    if kind == "layernorm":
        want = ((c - c.mean()) / (x.var(unbiased=False) + norm.eps).sqrt() * norm.weight) @ d
    else:
        want = (c / (x.pow(2).mean() + norm.variance_epsilon).sqrt() * norm.weight) @ d
    assert obs(run, 0)["direct"][f"L{l}H{h}"]["zero"] == pytest.approx(float(want), abs=2e-5)
