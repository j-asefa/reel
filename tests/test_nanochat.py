"""nanochat adapter, against an unmodified copy of karpathy/nanochat's model code
(tests/third_party/nanochat, pinned commit in its README).

References are independent of the adapter. Without the adapter attached, a test-only spy
records the q, k, v that nanochat passes to ``flash_attn_func`` (after rotary, QK-norm and
value embeddings). Attention is recomputed from them with explicit loops: causal, nanochat's
sliding window, query head h reading kv head h // (n_head // n_kv_head). Ablations are
pre-hooks on ``c_proj`` that overwrite one query head's slice."""
import math
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent / "third_party/nanochat"))
# nanochat picks its compute dtype at import (bf16 whenever CUDA is present); these
# references are float32. bf16 nanochat is measured by scripts/calibrate_lowp_tolerance.py.
os.environ.setdefault("NANOCHAT_DTYPE", "float32")
pytest.importorskip("filelock")
from nanochat import gpt as nc_gpt                     # noqa: E402
from nanochat.gpt import GPT, GPTConfig                 # noqa: E402

from circuitreel import Recorder                        # noqa: E402
from circuitreel.integrations.nanochat import attach    # noqa: E402
from circuitreel.tap import _ProbeState                 # noqa: E402

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [11, 2, 6, 3, 7, 5]]
SHORT = [(2, 0), (16, 0)]       # layer 0 sees itself + 2 keys back; layer 1 full context


def make(seed=0, n_kv_head=2, windows=None):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(sequence_len=16, vocab_size=24, n_layer=2, n_head=4, n_kv_head=n_kv_head,
                      n_embd=32, window_pattern="SL"))
    m.init_weights()
    with torch.no_grad():       # nanochat zero-inits projections; give the model "trained" weights
        for blk in m.transformer.h:
            blk.attn.c_proj.weight.normal_(0, 0.4)
            blk.mlp.c_proj.weight.normal_(0, 0.2)
            blk.attn.c_q.weight.mul_(3)
            blk.attn.c_k.weight.mul_(3)
        m.lm_head.weight.normal_(0, 0.5)
    if windows is not None:     # nanochat's own windows are >= 128 tokens; shrink them to bite
        m.window_sizes = list(windows)
    return m.eval()


def spy_qkv(model, ids):
    """{layer: (q, k, v, window_left, y)} as nanochat's attention passes them, no adapter."""
    ns, orig, seen = nc_gpt.flash_attn, nc_gpt.flash_attn.flash_attn_func, []

    def spy(q, k, v, causal=False, window_size=(-1, -1)):
        y = orig(q, k, v, causal=causal, window_size=window_size)
        seen.append((q.detach(), k.detach(), v.detach(), window_size[0], y.detach()))
        return y
    ns.flash_attn_func = spy
    try:
        with torch.no_grad():
            model(ids)
    finally:
        ns.flash_attn_func = orig
    return dict(enumerate(seen))


def reference_rows(model, ids):
    """{layer: (B, H, T, T)} attention probabilities by explicit loops."""
    out = {}
    for layer, (q, k, v, w, y) in spy_qkv(model, ids).items():
        B, T, H, D = q.shape
        rep = H // k.shape[2]
        p = torch.zeros(B, H, T, T)
        for b in range(B):
            for h in range(H):
                for i in range(T):
                    js = [j for j in range(i + 1) if w < 0 or i - j <= w]
                    z = [float(q[b, i, h] @ k[b, j, h // rep]) / math.sqrt(D) for j in js]
                    m = max(z)
                    e = [math.exp(x - m) for x in z]
                    for j, ej in zip(js, e):
                        p[b, h, i, j] = ej / sum(e)
        # the reference really is the model's attention: p @ v reproduces nanochat's output
        recon = torch.einsum("bhij,bjhd->bihd", p, v.float().repeat_interleave(rep, dim=2))
        assert torch.allclose(recon, y.float(), atol=1e-5), f"reference wrong at layer {layer}"
        out[layer] = p
    return out


def head_means_reference(model, prompts):
    sums, counts, hooks = {}, {}, []
    for l, blk in enumerate(model.transformer.h):
        a = blk.attn

        def grab(mod, args, l=l, a=a):
            x = args[0].detach().float()
            sums[l] = sums.get(l, 0) + x.sum(dim=(0, 1)).view(a.n_head, a.head_dim)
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
    """replace = {layer: {query_head: fill (D,) or None for zero}} via pre-hooks on c_proj."""
    hooks = []
    for l, heads in replace.items():
        a = model.transformer.h[l].attn

        def pre(mod, args, a=a, heads=heads):
            x = args[0].clone()
            for h, fill in heads.items():
                x[..., h * a.head_dim:(h + 1) * a.head_dim] = 0 if fill is None else fill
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


def test_attach_is_transparent_and_detach_restores():
    model = make()
    ids = torch.tensor([PROMPTS[2]])
    orig = nc_gpt.flash_attn.flash_attn_func
    with torch.no_grad():
        before = model(ids)
    adapter = attach(model)
    assert nc_gpt.flash_attn.flash_attn_func is not orig
    with pytest.raises(RuntimeError, match="already attached"):
        attach(make(seed=1))
    with torch.no_grad():
        assert torch.equal(model(ids), before), "attached but not probing must be bit-identical"
    assert sorted(adapter.taps) == [0, 1]
    adapter.detach()
    assert nc_gpt.flash_attn.flash_attn_func is orig
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("windows", [None, SHORT], ids=["nanochat-windows", "short-window"])
@pytest.mark.parametrize("n_kv_head", [1, 2, 4])
def test_rows_match_explicit_reference(windows, n_kv_head):
    model = make(n_kv_head=n_kv_head, windows=windows)
    with attach(model) as adapter:
        run = Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps).to_dict()
    non_uniform = 0
    for pi, prompt in enumerate(PROMPTS):
        ids, T = torch.tensor([prompt]), len(prompt)
        ref = reference_rows(model, ids)
        for layer in range(2):
            for h in range(4):
                w = torch.tensor(obs_for(run, pi)["attention"][f"L{layer}H{h}"]["weights"])
                assert torch.allclose(w, ref[layer][0, h, T - 1], atol=2e-5), (pi, layer, h)
                non_uniform += (w.max() - w.min()).item() > 0.05
                if windows is SHORT and layer == 0:
                    assert torch.all(w[: T - 1 - 2] == 0), "keys outside the window must be exactly 0"
    assert non_uniform > 0, "all rows near-uniform; the comparison would be vacuous"


@pytest.mark.parametrize("kind", ["zero", "mean"])
def test_effects_match_reference(kind):
    model = make(seed=3, windows=SHORT)
    with attach(model) as adapter:
        run = Recorder(model, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE, taps=adapter.taps,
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


def _train(record: bool, steps=8):
    model = make(seed=7, windows=SHORT)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    g = torch.Generator().manual_seed(11)
    data = [torch.randint(0, 24, (4, 9), generator=g) for _ in range(steps)]
    adapter = attach(model)
    try:
        rec = Recorder(model, PROMPTS, TARGETS, every=2, taps=adapter.taps) if record else None
        for s, x in enumerate(data, 1):
            model.train()
            loss = model(x[:, :-1].contiguous(), targets=x[:, 1:].contiguous())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if rec:
                rec.after_step(s, loss=loss)
    finally:
        adapter.detach()
    return model, rec


def test_training_unchanged_with_adapter_and_recorder():
    a, _ = _train(record=False)
    b, rec = _train(record=True)
    assert len(rec.observations) > 2, "the recorder must actually have probed"
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.equal(p, q), n


def test_kv_cache_probe_is_refused():
    model = make()
    with attach(model) as adapter:
        tap = adapter.taps[0]
        tap._probe = _ProbeState()
        attn = model.transformer.h[0].attn
        x = torch.randn(1, 4, 32)
        try:
            with pytest.raises(RuntimeError, match="without a KV cache"):
                attn(x, None, (model.cos[:, :4], model.sin[:, :4]), (16, 0), object())
        finally:
            tap._probe = None


def test_bypassing_flash_attn_func_is_refused_not_misrecorded():
    model = make()
    attn = model.transformer.h[1].attn

    def bypass(x, ve, cos_sin, window_size, kv_cache):      # attention without flash_attn_func
        B, T, C = x.shape
        q = attn.c_q(x).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.c_k(x).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        v = attn.c_v(x).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return attn.c_proj(y.transpose(1, 2).reshape(B, T, C))
    attn.forward = bypass
    with attach(model) as adapter:
        with pytest.raises(RuntimeError, match="did not route through"):
            Recorder(model, PROMPTS, TARGETS, every=1, taps=adapter.taps)
        assert all(t._probe is None for t in adapter.taps.values())
