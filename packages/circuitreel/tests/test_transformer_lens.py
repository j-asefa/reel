"""TransformerLens 4 adapter (TransformerBridge). References use TransformerLens itself:
``hook_pattern`` for attention rows, ``run_with_hooks`` on ``hook_z`` for interventions and
``run_with_cache`` for the mean-ablation means."""
import pytest
import torch

pytest.importorskip("transformer_lens")
from transformer_lens import TransformerBridgeConfig  # noqa: E402
from transformer_lens.model_bridge import TransformerBridge  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.transformer_lens import attach  # noqa: E402

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [11, 2, 6, 3, 7, 5]]


def bridge(seed=0, **kw):
    cfg = TransformerBridgeConfig(n_layers=2, n_heads=4, d_model=32, d_head=8, d_mlp=64, n_ctx=16, d_vocab=24,
                                  act_fn="gelu", normalization_type="LN", seed=seed, **kw)
    return TransformerBridge.boot_native(cfg).eval()


def tl_metrics(model, prompt, target, fwd_hooks=()):
    with torch.no_grad():
        logits = model.run_with_hooks(torch.tensor([prompt]), fwd_hooks=list(fwd_hooks))[0, -1].float()
    lp = torch.log_softmax(logits, -1)[target].item()
    others = logits.clone(); others[target] = float("-inf")
    return lp, (logits[target] - others.max()).item()


def tl_means(model):
    """Per-layer mean of hook_z over all positions of the reference prompts, via TL's cache."""
    sums, count = {}, 0
    with torch.no_grad():
        for p in REFERENCE:
            _, cache = model.run_with_cache(torch.tensor([p]))
            for l in range(2):
                z = cache[f"blocks.{l}.attn.hook_z"][0]          # (T, H, Dh)
                sums[l] = sums.get(l, 0) + z.sum(0)
            count += len(p)
    return {l: s / count for l, s in sums.items()}


def test_attach_is_transparent_and_detach_restores():
    model = bridge()
    ids = torch.tensor(PROMPTS[:2])
    with torch.no_grad():
        before = model(ids).clone()
    adapter = attach(model)
    with torch.no_grad():
        assert torch.equal(model(ids), before)                  # idle: bit-identical
    # the user's own TransformerLens hooks keep working alongside
    seen = []
    with torch.no_grad():
        model.run_with_hooks(ids, fwd_hooks=[("blocks.0.attn.hook_z", lambda z, hook: seen.append(tuple(z.shape)))])
    assert seen == [(2, 5, 4, 8)]
    Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps)
    with torch.no_grad():
        assert torch.equal(model(ids), before)                  # nothing left armed after a probe
    adapter.detach()
    with torch.no_grad():
        assert torch.equal(model(ids), before)


def test_rows_and_effects_match_transformer_lens():
    model = bridge(seed=3)
    adapter = attach(model)
    run = Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps, reference_prompts=REFERENCE).to_dict()
    adapter.detach()                                             # references use plain TL
    means = tl_means(model)
    n_nontrivial = 0
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        o = next(x for x in run["observations"] if x["prompt"] == f"p{pi}")
        with torch.no_grad():
            _, cache = model.run_with_cache(torch.tensor([prompt]))
        lp_base, margin_base = tl_metrics(model, prompt, t)
        assert o["baseline"]["logprob"] == pytest.approx(lp_base, rel=1e-4, abs=1e-5)
        assert o["baseline"]["margin"] == pytest.approx(margin_base, rel=1e-4, abs=1e-4)
        T = len(prompt)
        for l in range(2):
            pattern = cache[f"blocks.{l}.attn.hook_pattern"][0]   # (H, T, T)
            for h in range(4):
                w = torch.tensor(o["attention"][f"L{l}H{h}"]["weights"])
                assert torch.allclose(w, pattern[h, T - 1], atol=2e-5), (pi, l, h)
                for kind in ("zero", "mean"):
                    def edit(z, hook, h=h, kind=kind, l=l):
                        z = z.clone()
                        z[:, :, h, :] = 0 if kind == "zero" else means[l][h]
                        return z
                    lp, margin = tl_metrics(model, prompt, t, [(f"blocks.{l}.attn.hook_z", edit)])
                    e = o["effects"][f"{kind}/L{l}H{h}"]
                    assert e["logprob"] == pytest.approx(lp, rel=1e-4, abs=1e-5), (kind, pi, l, h)
                    assert e["margin"] == pytest.approx(margin, rel=1e-4, abs=1e-4), (kind, pi, l, h)
                    n_nontrivial += abs(lp - lp_base) > 1e-3
        # whole layer, zero ablation
        for l in range(2):
            def zero_all(z, hook):
                return torch.zeros_like(z)
            lp, _ = tl_metrics(model, prompt, t, [(f"blocks.{l}.attn.hook_z", zero_all)])
            assert o["effects"][f"zero/layer_L{l}"]["logprob"] == pytest.approx(lp, rel=1e-4, abs=1e-5)
    assert n_nontrivial > 0


def test_training_unchanged_with_adapter_and_recorder():
    def train(record):
        model = bridge(seed=7).train()
        if record:
            adapter = attach(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(1)
        rec = Recorder(model, PROMPTS, TARGETS, every=2, taps=adapter.taps) if record else None
        for s in range(1, 9):
            x = torch.randint(0, 24, (8, 7), generator=g)
            logits = model(x[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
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
