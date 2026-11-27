"""Grouped-query attention through a hand-placed AttentionTap.

The model mirrors nanochat's CausalSelfAttention: separate c_q / c_k / c_v with fewer
key/value heads than query heads, rotary embeddings, QK-norm with a 1.2 sharpening, and
fused ``scaled_dot_product_attention(enable_gqa=True)``. The tap gets k and v with their
own n_kv_head heads, exactly as the model computed them.

References are written without circuitreel code: q/k/v are grabbed by hooks on the
projections, put through the model's own rotary/norm helpers, and attention is
recomputed with explicit loops in which query head h reads kv head h // (H // H_kv).
"""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from circuitreel import AttentionTap, Recorder, attention_row

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [6, 6, 2, 1]]


def rotary(T, dh, device=None):
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=device).float() / dh))
    f = torch.outer(torch.arange(T, device=device).float(), inv)       # (T, dh/2)
    return f.cos()[None, None], f.sin()[None, None]                     # (1, 1, T, dh/2)


def apply_rotary(x, cos, sin):                                          # x: (B, H, T, dh)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], -1)


def qk_post(q, k):
    """Everything nanochat does to q/k after projection and before attention."""
    T, dh = q.shape[-2], q.shape[-1]
    cos, sin = rotary(T, dh, q.device)
    q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
    q, k = F.rms_norm(q, (dh,)), F.rms_norm(k, (dh,))
    return q * 1.2, k * 1.2


class GQAAttn(nn.Module):
    def __init__(self, d, n_head, n_kv_head, layer, tile_kv=False):
        super().__init__()
        self.h, self.hkv, self.dh = n_head, n_kv_head, d // n_head
        self.c_q = nn.Linear(d, n_head * self.dh, bias=False)
        self.c_k = nn.Linear(d, n_kv_head * self.dh, bias=False)
        self.c_v = nn.Linear(d, n_kv_head * self.dh, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
        self.tap = AttentionTap(layer, n_head)
        self.tile_kv = tile_kv      # deliberately unusual grouping, to test the tap's guard

    def forward(self, x):
        B, T, C = x.shape
        q = self.c_q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.c_k(x).view(B, T, self.hkv, self.dh).transpose(1, 2)
        v = self.c_v(x).view(B, T, self.hkv, self.dh).transpose(1, 2)
        q, k = qk_post(q, k)
        if self.tile_kv:            # query head h reads kv head h % H_kv instead of h // rep
            rep = self.h // self.hkv
            y = F.scaled_dot_product_attention(q, k.repeat(1, rep, 1, 1), v.repeat(1, rep, 1, 1),
                                               is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        y = self.tap(y, q, k, v)                                   # grouped k, v passed as-is
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))


class GQAModel(nn.Module):
    def __init__(self, vocab=12, d=32, n_head=4, n_kv_head=2, n_layers=2, tile_kv=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.attn = nn.ModuleList(GQAAttn(d, n_head, n_kv_head, i, tile_kv) for i in range(n_layers))
        self.lm = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = F.rms_norm(self.emb(ids), (self.emb.embedding_dim,))
        for a in self.attn:
            x = x + a(F.rms_norm(x, (x.shape[-1],)))
        return self.lm(F.rms_norm(x, (x.shape[-1],)))


def make(seed=0, **kw):
    torch.manual_seed(seed)
    m = GQAModel(**kw)
    with torch.no_grad():                    # larger weights: attention far from uniform
        for p in m.parameters():
            p.mul_(3.0)
    return m.eval()


def grab_qkv(model, ids, layer):
    a, store = model.attn[layer], {}
    hooks = [getattr(a, f"c_{n}").register_forward_hook(
        lambda m, i, o, n=n: store.__setitem__(n, o.detach())) for n in "qkv"]
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    B, T = ids.shape
    q = store["q"].view(B, T, a.h, a.dh).transpose(1, 2)
    k = store["k"].view(B, T, a.hkv, a.dh).transpose(1, 2)
    v = store["v"].view(B, T, a.hkv, a.dh).transpose(1, 2)
    q, k = qk_post(q, k)
    return q, k, v


def reference_rows(model, ids, layer):
    """(B, H, T, T) attention probabilities by explicit loops, kv head = h // rep."""
    a = model.attn[layer]
    q, k, _ = grab_qkv(model, ids, layer)
    B, H, T, dh = q.shape
    rep = a.h // a.hkv
    out = torch.zeros(B, H, T, T)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                z = [float(q[b, h, i] @ k[b, h // rep, j]) / math.sqrt(dh) for j in range(i + 1)]
                m = max(z)
                e = [math.exp(x - m) for x in z]
                for j in range(i + 1):
                    out[b, h, i, j] = e[j] / sum(e)
    return out


def head_means_reference(model, prompts):
    sums, counts, hooks = {}, {}, []
    for l, a in enumerate(model.attn):
        def grab(mod, args, l=l, a=a):
            x = args[0].detach().float()
            sums[l] = sums.get(l, 0) + x.sum(dim=(0, 1)).view(a.h, a.dh)
            counts[l] = counts.get(l, 0) + x.shape[0] * x.shape[1]
        hooks.append(a.c_proj.register_forward_pre_hook(grab))
    try:
        with torch.no_grad():
            for p in prompts:
                model(torch.tensor([p]))
    finally:
        for h in hooks:
            h.remove()
    return {l: sums[l] / counts[l] for l in sums}


def reference_logprob(model, ids, tgt, replace):
    """replace = {layer: {query_head: fill (Dh,) or None for zero}} via pre-hooks on c_proj."""
    hooks = []
    for l, heads in replace.items():
        a = model.attn[l]

        def pre(mod, args, a=a, heads=heads):
            x = args[0].clone()
            for h, fill in heads.items():
                x[..., h * a.dh:(h + 1) * a.dh] = 0 if fill is None else fill
            return (x,)
        hooks.append(a.c_proj.register_forward_pre_hook(pre))
    try:
        with torch.no_grad():
            logits = model(ids)[:, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return torch.log_softmax(logits, -1)[0, tgt].item()


def obs_for(run, pi, step=0):
    return next(o for o in run["observations"] if o["prompt"] == f"p{pi}" and o["step"] == step)


@pytest.mark.parametrize("n_kv_head", [1, 2, 4])          # multi-query, grouped, plain multi-head
def test_gqa_rows_match_explicit_reference(n_kv_head):
    model = make(n_kv_head=n_kv_head)
    run = Recorder(model, PROMPTS, TARGETS, every=1).to_dict()
    non_uniform = 0
    for pi, prompt in enumerate(PROMPTS):
        ids, T = torch.tensor([prompt]), len(prompt)
        for layer in range(2):
            ref = reference_rows(model, ids, layer)
            for h in range(4):
                w = torch.tensor(obs_for(run, pi)["attention"][f"L{layer}H{h}"]["weights"])
                assert torch.allclose(w, ref[0, h, T - 1], atol=2e-5), (n_kv_head, pi, layer, h)
                non_uniform += (w.max() - w.min()).item() > 0.05
    assert non_uniform > 0, "all rows near-uniform; the comparison would be vacuous"


def test_query_heads_sharing_a_kv_head_still_get_their_own_rows():
    model = make(n_kv_head=1)                                  # all four query heads share one k/v
    run = Recorder(model, PROMPTS, TARGETS, every=1).to_dict()
    rows = [obs_for(run, 2)["attention"][f"L1H{h}"]["weights"] for h in range(4)]
    assert len({tuple(round(x, 4) for x in r) for r in rows}) == 4


@pytest.mark.parametrize("kind", ["zero", "mean"])
def test_gqa_per_query_head_effects_match_reference(kind):
    model = make(seed=3, n_kv_head=2)
    run = Recorder(model, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE,
                   groups={"kv0_L1": [(1, 0), (1, 1)]}).to_dict()
    means = head_means_reference(model, REFERENCE)
    fill = lambda l, h: None if kind == "zero" else means[l][h]
    moved = 0
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        ids, o = torch.tensor([prompt]), obs_for(run, pi)
        for layer in range(2):
            for h in range(4):
                ref = reference_logprob(model, ids, t, {layer: {h: fill(layer, h)}})
                got = o["effects"][f"{kind}/L{layer}H{h}"]["logprob"]
                assert got == pytest.approx(ref, rel=1e-4, abs=1e-5), (kind, pi, layer, h)
                moved += abs(got - o["baseline"]["logprob"]) > 1e-3
        ref = reference_logprob(model, ids, t, {1: {0: fill(1, 0), 1: fill(1, 1)}})
        assert o["effects"][f"{kind}/group_kv0_L1"]["logprob"] == pytest.approx(ref, rel=1e-4, abs=1e-5)
    assert moved > 0, "no intervention changed anything; the comparison would be vacuous"


def test_other_kv_grouping_is_refused_not_misrecorded():
    model = make(n_kv_head=2, tile_kv=True)                    # h % H_kv instead of h // rep
    with pytest.raises(RuntimeError, match="does not reproduce"):
        Recorder(model, PROMPTS, TARGETS, every=1)
    assert all(t._probe is None for t in model.modules() if isinstance(t, AttentionTap))


def test_indivisible_kv_heads_and_attention_row_shapes():
    q, k = torch.randn(1, 4, 5, 8), torch.randn(1, 3, 5, 8)
    with pytest.raises(ValueError, match="multiple of n_kv_heads"):
        attention_row(q, k, 4)
    k2 = torch.randn(1, 2, 5, 8)
    row = attention_row(q, k2, 4)
    assert row.shape == (1, 4, 5)
    assert torch.allclose(row, attention_row(q, k2.repeat_interleave(2, dim=1), 4))
