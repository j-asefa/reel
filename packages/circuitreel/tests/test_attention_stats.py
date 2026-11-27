"""Max attention logit and attention entropy per head (tap.attention_stats and the record)."""
import math

import pytest
import torch

from circuitreel import Recorder, validate_run
from circuitreel.format import RunFormatError
from circuitreel.tap import attention_stats
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]


def reference_stats(q, k, scale, window=None):
    """Explicit loops over (b, h, query, key), written without circuitreel code.
    q: (B, H, T, Dh); k: (B, H_kv, T, Dh), query head h reads kv head h // (H // H_kv)."""
    B, H, T, _ = q.shape
    group = H // k.shape[1]
    best = torch.zeros(B, H)
    ent = torch.zeros(B, H)
    for b in range(B):
        for h in range(H):
            hi, total = -math.inf, 0.0
            for t in range(T):
                keys = [j for j in range(t + 1) if window is None or t - j <= window]
                z = [float(q[b, h, t] @ k[b, h // group, j]) * scale for j in keys]
                hi = max(hi, max(z))
                m = max(z)
                e = [math.exp(x - m) for x in z]
                p = [x / sum(e) for x in e]
                total += -sum(pi * math.log(pi) for pi in p if pi > 0)
            best[b, h], ent[b, h] = hi, total / T
    return best, ent


@pytest.mark.parametrize("n_kv,window,max_elements", [(4, None, 1 << 24), (2, None, 1 << 24),
                                                       (1, 2, 1 << 24), (4, None, 40), (2, 3, 1)])
def test_attention_stats_match_explicit_loops(n_kv, window, max_elements):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, 7, 5, generator=g) * 2
    k = torch.randn(2, n_kv, 7, 5, generator=g)
    best, ent = attention_stats(q, k, range(4), scale=0.6, window=window, max_elements=max_elements)
    rb, re = reference_stats(q, k, 0.6, window)
    assert torch.allclose(best, rb, atol=1e-5)
    assert torch.allclose(ent, re, atol=1e-5)
    # a subset of heads returns the same values for those heads, in the order asked
    sb, se = attention_stats(q, k, [3, 1], scale=0.6, window=window, max_elements=max_elements)
    assert torch.allclose(sb, rb[:, [3, 1]], atol=1e-5) and torch.allclose(se, re[:, [3, 1]], atol=1e-5)


def test_entropy_limits():
    """Uniform attention gives mean log(t + 1); a head that looks at one key gives 0."""
    T = 6
    q = torch.zeros(1, 1, T, 4)
    k = torch.randn(1, 1, T, 4)
    _, ent = attention_stats(q, k, [0])
    assert ent.item() == pytest.approx(sum(math.log(t + 1) for t in range(T)) / T, abs=1e-6)
    q = torch.zeros(1, 1, T, 4); q[..., 0] = 1.0
    k = torch.zeros(1, 1, T, 4); k[..., 0, 0] = 1e4      # key 0 dominates every row
    best, ent = attention_stats(q, k, [0], scale=1.0)
    assert ent.item() == pytest.approx(0.0, abs=1e-6)
    assert best.item() == pytest.approx(1e4)


def model_stats(model, ids, layer):
    """The model's own score matrix and probabilities, from its materialised softmax."""
    a = model.attn[layer]
    store = {}
    hooks = [getattr(a, n).register_forward_hook(lambda m, i, o, n=n: store.__setitem__(n, o.detach()))
             for n in ("q", "k")]
    model.eval()
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    B, T, _ = store["q"].shape
    q = store["q"].view(B, T, a.h, a.dh).transpose(1, 2)
    k = store["k"].view(B, T, a.h, a.dh).transpose(1, 2)
    s = (q @ k.transpose(-1, -2)) * (0.7 / math.sqrt(a.dh))
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    p = a.last_probs
    ent = -torch.where(p > 0, p * p.log(), torch.zeros_like(p)).sum(-1).mean(-1)
    return s.amax(dim=(-1, -2)), ent


def test_recorded_stats_match_the_models_own_attention():
    torch.manual_seed(0)
    model = Tiny()
    run = Recorder(model, PROMPTS, TARGETS, every=1).to_dict()
    validate_run(run)
    assert "max_logit" in run["probe"]["attention_stats_definition"]
    for pi, prompt in enumerate(PROMPTS):
        obs = next(o for o in run["observations"] if o["step"] == 0 and o["prompt"] == f"p{pi}")
        for layer in range(2):
            best, ent = model_stats(model, torch.tensor([prompt]), layer)
            for h in range(2):
                att = obs["attention"][f"L{layer}H{h}"]
                assert att["max_logit"] == pytest.approx(best[0, h].item(), abs=1e-4)
                assert att["entropy"] == pytest.approx(ent[0, h].item(), abs=1e-4)


def test_validation_rejects_bad_stats():
    torch.manual_seed(0)
    run = Recorder(Tiny(), PROMPTS, TARGETS, every=1).to_dict()
    obs = next(o for o in run["observations"] if o["prompt"] == "p0")     # 5 tokens
    att = obs["attention"]["L0H0"]
    for key, bad in (("max_logit", float("nan")), ("entropy", -0.1), ("entropy", math.log(5) + 0.01)):
        saved = att[key]
        att[key] = bad
        with pytest.raises(RunFormatError):
            validate_run(run)
        att[key] = saved
    att.pop("max_logit"); att.pop("entropy")      # optional: older records have neither
    validate_run(run)
