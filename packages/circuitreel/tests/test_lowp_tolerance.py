"""The tap's row @ v check on bfloat16 / float16 models.

In float32 the tolerance is exactly ``check_tol``. In lower precision it grows by the
attention kernel's rounding error (``reconstruction_tolerance``), so correct bf16 models
are recorded instead of refused, while the mistakes the check exists for (a wrong scale,
a dropped sliding window) still raise. Measured on pretrained GPT-2 and SmolLM2 by
``scripts/calibrate_lowp_tolerance.py``."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from circuitreel import AttentionTap, Recorder
from circuitreel.tap import _F32_UNIT, _unit_roundoff, reconstruction_tolerance
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
LOWP = [torch.bfloat16, torch.float16]


def test_float32_tolerance_is_exactly_check_tol():
    scores = torch.randn(2, 3, 5) * 20
    v = torch.randn(2, 3, 5, 4) * 10
    assert _unit_roundoff(v) == _F32_UNIT
    assert torch.equal(reconstruction_tolerance(scores, v, _F32_UNIT, 1e-4), torch.full((2, 3), 1e-4))
    assert _unit_roundoff(v.bfloat16(), v) == 2 ** -8
    lowp = reconstruction_tolerance(scores, v, 2 ** -8, 1e-4)
    assert torch.all(lowp > 1e-4)


def test_tolerance_ignores_masked_keys():
    scores = torch.tensor([[[1.0, 2.0, float("-inf")]]])
    v = torch.zeros(1, 1, 3, 2)
    v[0, 0, 2] = 1000.0                                  # only on the masked key
    tol = reconstruction_tolerance(scores, v, 2 ** -8, 0.0)
    assert tol.item() == 0.0


@pytest.mark.parametrize("dtype", LOWP)
def test_lowp_hand_placed_taps_record_and_match_fp32(dtype):
    """Materialised-softmax model (Tiny, non-default scale) in low precision: recorded,
    and its rows agree with the float32 copy. SDPA + GQA in low precision is covered by
    the HF Llama test below."""
    torch.manual_seed(0)
    m32 = Tiny(dropout=0.0).eval()
    mlp = Tiny(dropout=0.0).eval()
    mlp.load_state_dict(m32.state_dict())
    mlp = mlp.to(dtype)
    r32 = Recorder(m32, PROMPTS, TARGETS, every=1).to_dict()
    rlp = Recorder(mlp, PROMPTS, TARGETS, every=1).to_dict()           # used to raise
    for o32, olp in zip(r32["observations"], rlp["observations"]):
        for key in o32["attention"]:
            x, y = (torch.tensor(o[key]["weights"]) for o in (o32["attention"], olp["attention"]))
            assert torch.allclose(x, y, atol=0.05), key


@pytest.mark.parametrize("dtype", LOWP)
def test_lowp_wrong_scale_still_raises(dtype):
    model = Tiny(dropout=0.0).eval().to(dtype)
    a = model.attn[0]

    def wrong_scale(x):            # the model scales by 0.7/sqrt(dh); the tap is told nothing
        B, T, C = x.shape
        split = lambda t: t.view(B, T, a.h, a.dh).transpose(1, 2)
        q, k, v = split(a.q(x)), split(a.k(x)), split(a.v(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.7 / math.sqrt(a.dh))
        y = a.tap(y, q, k, v)
        return a.o(y.transpose(1, 2).reshape(B, T, C))
    a.forward = wrong_scale
    with pytest.raises(RuntimeError, match=f"does not reproduce.*{str(dtype)}"):
        Recorder(model, PROMPTS, TARGETS, every=1)


class WindowAttn(nn.Module):
    """Sliding-window attention via an explicit SDPA mask; ``tell_tap`` toggles the bug."""

    def __init__(self, d=32, h=4, window=2, tell_tap=True):
        super().__init__()
        self.h, self.dh, self.window, self.tell = h, d // h, window, tell_tap
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.tap = AttentionTap(0, h)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in self.qkv(x).split(C, -1))
        i, j = torch.arange(T)[:, None], torch.arange(T)[None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=(j <= i) & (i - j <= self.window))
        y = self.tap(y, q, k, v, window=self.window if self.tell else None)
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class WindowModel(nn.Module):
    def __init__(self, tell_tap):
        super().__init__()
        self.emb = nn.Embedding(12, 32)
        self.attn = WindowAttn(tell_tap=tell_tap)
        self.lm = nn.Linear(32, 12)

    def forward(self, ids):
        x = self.emb(ids)
        return self.lm(x + self.attn(x))


@pytest.mark.parametrize("dtype", LOWP)
def test_lowp_sliding_window_recorded_and_dropped_window_raises(dtype):
    torch.manual_seed(0)
    good = WindowModel(tell_tap=True)
    with torch.no_grad():
        good.attn.qkv.weight.mul_(4)                   # peaked attention, so masked keys matter
    bad = WindowModel(tell_tap=False)
    bad.load_state_dict(good.state_dict())
    good, bad = good.eval().to(dtype), bad.eval().to(dtype)
    run = Recorder(good, PROMPTS, TARGETS, every=1).to_dict()
    w = run["observations"][-1]["attention"]["L0H0"]["weights"]
    assert all(x == 0 for x in w[:-3]), "keys outside the window are exactly 0"
    with pytest.raises(RuntimeError, match="does not reproduce"):
        Recorder(bad, PROMPTS, TARGETS, every=1)


@pytest.mark.parametrize("dtype", LOWP)
@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_lowp_hf_llama_gqa_records(impl, dtype):
    pytest.importorskip("transformers")
    from test_hf_adapter import llama
    from circuitreel.integrations.hf_attention import attach
    model = llama(impl).eval().to(dtype)
    with attach(model):
        run = Recorder(model, PROMPTS, TARGETS, every=1).to_dict()     # used to raise
    assert run["observations"]
