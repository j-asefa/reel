"""nanoGPT adapter, against an unmodified copy of karpathy/nanoGPT's model.py.

References are independent of the adapter: nanoGPT's own manual attention path
(probabilities captured where they enter ``attn_dropout``), and pre-hooks on ``c_proj``
that overwrite one head's slice (zero, or its mean over the reference prompts)."""
import importlib.util
from pathlib import Path

import pytest
import torch

from circuitreel import Recorder
from circuitreel.integrations.nanogpt import attach

_spec = importlib.util.spec_from_file_location("nanogpt_model", Path(__file__).parent / "third_party/nanogpt/model.py")
nanogpt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nanogpt)

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [11, 2, 6, 3, 7, 5]]


def gpt(seed=0, dropout=0.0, manual=False):
    torch.manual_seed(seed)
    m = nanogpt.GPT(nanogpt.GPTConfig(block_size=16, vocab_size=24, n_layer=2, n_head=4, n_embd=32, dropout=dropout, bias=True))
    if manual:                                   # nanoGPT's non-flash path, as on PyTorch < 2.0
        for blk in m.transformer.h:
            blk.attn.flash = False
            blk.attn.register_buffer("bias", torch.tril(torch.ones(16, 16)).view(1, 1, 16, 16))
    return m.eval()


def metrics(model, prompt, target):
    with torch.no_grad():
        logits = model(torch.tensor([prompt]))[0][0, -1].float()
    lp = torch.log_softmax(logits, -1)[target].item()
    others = logits.clone(); others[target] = float("-inf")
    return lp, (logits[target] - others.max()).item()


def with_head_replaced(model, layer, head, fill):
    sl = slice(head * 8, (head + 1) * 8)

    def pre(mod, args):
        x = args[0].clone(); x[..., sl] = fill
        return (x,)
    return model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(pre)


def c_proj_means(model):
    sums, count, hooks = {l: torch.zeros(32) for l in range(2)}, {l: 0 for l in range(2)}, []
    for l in range(2):
        def grab(mod, args, l=l):
            sums[l] += args[0].detach().sum(dim=(0, 1)); count[l] += args[0].shape[0] * args[0].shape[1]
        hooks.append(model.transformer.h[l].attn.c_proj.register_forward_pre_hook(grab))
    with torch.no_grad():
        for p in REFERENCE:
            model(torch.tensor([p]))
    for h in hooks:
        h.remove()
    return {l: sums[l] / count[l] for l in range(2)}


@pytest.mark.parametrize("manual", [False, True])
def test_attach_is_transparent_and_detach_restores(manual):
    model = gpt(manual=manual)
    ids = torch.tensor(PROMPTS[:2])
    with torch.no_grad():
        before = model(ids)[0].clone()
    adapter = attach(model)
    assert sorted(adapter.taps) == [0, 1]                     # the MLP's c_proj is not mistaken for attention
    with torch.no_grad():
        assert torch.equal(model(ids)[0], before)
    Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps)
    with torch.no_grad():
        assert torch.equal(model(ids)[0], before)
    adapter.detach()
    with torch.no_grad():
        assert torch.equal(model(ids)[0], before)


@pytest.mark.parametrize("manual", [False, True])
def test_rows_and_effects_match_independent_references(manual):
    model = gpt(seed=3, manual=manual)
    adapter = attach(model)
    run = Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps, reference_prompts=REFERENCE).to_dict()
    adapter.detach()
    ref = gpt(seed=3, manual=True)                            # manual path exposes the probabilities
    ref.load_state_dict(model.state_dict(), strict=False)    # the manual path adds only the causal-mask buffer
    means = c_proj_means(ref)
    probs = {}
    for l in range(2):
        ref.transformer.h[l].attn.attn_dropout.register_forward_hook(lambda m, a, o, l=l: probs.__setitem__(l, a[0].detach()))
    n_nontrivial = 0
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        o = next(x for x in run["observations"] if x["prompt"] == f"p{pi}")
        lp_base, margin_base = metrics(ref, prompt, t)            # also fills `probs`
        assert o["baseline"]["logprob"] == pytest.approx(lp_base, rel=1e-4, abs=1e-5)
        assert o["baseline"]["margin"] == pytest.approx(margin_base, rel=1e-4, abs=1e-4)
        T = len(prompt)
        for l in range(2):
            for h in range(4):
                w = torch.tensor(o["attention"][f"L{l}H{h}"]["weights"])
                assert torch.allclose(w, probs[l][0, h, T - 1], atol=2e-5), (pi, l, h)
        for l in range(2):
            for h in range(4):
                for kind, fill in (("zero", 0), ("mean", means[l][h * 8:(h + 1) * 8])):
                    hook = with_head_replaced(ref, l, h, fill)
                    try:
                        lp, margin = metrics(ref, prompt, t)
                    finally:
                        hook.remove()
                    e = o["effects"][f"{kind}/L{l}H{h}"]
                    assert e["logprob"] == pytest.approx(lp, rel=1e-4, abs=1e-5), (manual, kind, pi, l, h)
                    assert e["margin"] == pytest.approx(margin, rel=1e-4, abs=1e-4), (manual, kind, pi, l, h)
                    n_nontrivial += abs(lp - lp_base) > 1e-3
    assert n_nontrivial > 0


def test_training_unchanged_with_adapter_and_recorder():
    def train(record):
        model = gpt(seed=7, dropout=0.2).train()                # residual + attention dropout: RNG matters
        adapter = attach(model) if record else None
        opt = model.configure_optimizers(weight_decay=0.1, learning_rate=3e-3, betas=(0.9, 0.95), device_type="cpu")
        g = torch.Generator().manual_seed(1)
        torch.manual_seed(5)
        rec = Recorder(model, PROMPTS, TARGETS, every=2, taps=adapter.taps) if record else None
        for s in range(1, 9):
            x = torch.randint(0, 24, (8, 9), generator=g)
            _, loss = model(x[:, :-1].contiguous(), targets=x[:, 1:].contiguous())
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
