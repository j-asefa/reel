"""Measure the tap's row @ v check on low-precision models: err / tolerance per head.

Correct runs must stay below 1 with margin; a wrong scale or a dropped sliding window
must go above it. Prints one JSON line per case.

    python scripts/calibrate_lowp_tolerance.py                 # CPU: GPT-2, SmolLM2 (cached)
    python scripts/calibrate_lowp_tolerance.py --device cuda   # + every SDPA backend, Qwen3, nanochat
"""
import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path

import torch

from circuitreel import tap as tapmod
from circuitreel.integrations.hf_attention import attach

PROMPT_TEXT = ["The quick brown fox jumps over the lazy dog because it was",
               "In 1969, Apollo 11 landed on the Moon. Neil Armstrong said that",
               "def fibonacci(n):\n    if n < 2:\n        return n\n    return"]


@contextlib.contextmanager
def spy_ratios(ratios, scale_factor=1.0, drop_window=False):
    """Record max err/tol per tap call, computed as the tap does (optionally with a bug)."""
    orig = tapmod.AttentionTap.forward

    def spy(self, head_out, q, k, v=None, *, scale=None, is_causal=True, window=None):
        if self._probe is not None and v is not None:
            t = head_out.shape[2] - 1
            sc = (scale if scale is not None else 1 / math.sqrt(q.shape[-1])) * scale_factor
            scores = tapmod._masked_scores(q, k, t, sc, is_causal, None if drop_window else window)
            ve = tapmod.expand_kv(v, self.n_heads)
            recon = torch.einsum("bhk,bhkd->bhd", torch.softmax(scores, -1), ve.float())
            err = (recon - head_out[:, :, t].float()).abs().amax(-1)
            tol = tapmod.reconstruction_tolerance(scores, ve, tapmod._unit_roundoff(head_out, q, k, v), 1e-4)
            ratios.append((err / tol).max().item())
        return orig(self, head_out, q, k, v, scale=scale, is_causal=is_causal, window=window)
    tapmod.AttentionTap.forward = spy
    try:
        yield
    finally:
        tapmod.AttentionTap.forward = orig


def measure(model, ids_list, device, backend=None, taps=None, **bug):
    ratios = []
    if taps is None:                 # hand-placed / HF taps are submodules; others live on the adapter
        taps = [m for m in model.modules() if isinstance(m, tapmod.AttentionTap)]
    if not taps:
        raise ValueError("no taps to arm")
    ctx = contextlib.nullcontext()
    if backend is not None:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ctx = sdpa_kernel([getattr(SDPBackend, backend)])
    with spy_ratios(ratios, **bug), ctx:
        try:
            for ids in ids_list:
                for t in taps:                                   # capture-only probe pass
                    t._probe = tapmod._ProbeState(capture_heads=range(t.n_heads))
                with torch.no_grad():
                    model(torch.tensor([ids], device=device))
        finally:
            for t in taps:
                t._probe = None
    return max(ratios)


def hf_cases(name, device, dtypes, impls, backends, bugs):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    ids = [tok(t)["input_ids"] for t in PROMPT_TEXT]
    for dtype in dtypes:
        for impl in impls:
            m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=impl).to(device).eval()
            ad = attach(m)
            try:
                for be in (backends if impl == "sdpa" else [None]):
                    case = dict(model=name, device=device, dtype=str(dtype).split(".")[1], impl=impl, backend=be)
                    try:
                        yield case | dict(kind="correct", ratio=measure(m, ids, device, be))
                        if dtype == torch.bfloat16:
                            for f in bugs:
                                yield case | dict(kind=f"scale x{f}", ratio=measure(m, ids, device, be, scale_factor=f))
                    except RuntimeError as e:                    # backend unavailable for this dtype/shape
                        yield case | dict(kind="skipped", error=str(e).splitlines()[0][:120])
            finally:
                ad.detach()
                del m
                if device == "cuda":
                    torch.cuda.empty_cache()


def nanochat_cases(device):
    """nanochat's own attention (FA3 if nanochat loads it, else its SDPA fallback), in its
    compute dtype, with nanochat's windows and with short windows; plus a dropped window."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/third_party/nanochat"))
    from nanochat import flash_attention as fa
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.gpt import GPT, GPTConfig
    from circuitreel.integrations.nanochat import attach as nc_attach
    torch.manual_seed(0)
    with torch.device(device):
        m = GPT(GPTConfig(sequence_len=256, vocab_size=512, n_layer=4, n_head=8, n_kv_head=2,
                          n_embd=256, window_pattern="SSSL"))
    m.init_weights()
    with torch.no_grad():                    # nanochat zero-inits projections; give it "trained" weights
        for blk in m.transformer.h:
            blk.attn.c_proj.weight.normal_(0, 0.05)
            blk.mlp.c_proj.weight.normal_(0, 0.05)
    m.eval()
    g = torch.Generator().manual_seed(1)
    ids = [torch.randint(0, 512, (n,), generator=g).tolist() for n in (40, 97, 160)]
    base = dict(model="nanochat (vendored)", device=device, dtype=str(COMPUTE_DTYPE).split(".")[1],
                impl="fa3" if fa.USE_FA3 else "sdpa-fallback")
    for label, windows in (("nanochat windows", None), ("short windows", [(16, 0), (16, 0), (16, 0), (256, 0)])):
        if windows:
            m.window_sizes = windows
        ad = nc_attach(m)
        try:
            taps = list(ad.taps.values())
            yield base | dict(windows=label, kind="correct", ratio=measure(m, ids, device, taps=taps))
            if windows:
                yield base | dict(windows=label, kind="window dropped",
                                  ratio=measure(m, ids, device, taps=taps, drop_window=True))
            for f in (0.9, 1.1):
                yield base | dict(windows=label, kind=f"scale x{f}",
                                  ratio=measure(m, ids, device, taps=taps, scale_factor=f))
        finally:
            ad.detach()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", default="gpt2,HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--no-nanochat", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    cuda = a.device == "cuda"
    backends = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"] if cuda else [None]
    dtypes = (torch.bfloat16, torch.float16, torch.float32)
    for name in filter(None, a.models.split(",")):
        for c in hf_cases(name, a.device, dtypes, ("sdpa", "eager"), backends, (0.9, 0.97, 1.1)):
            print(json.dumps(c), flush=True)
    if cuda and not a.no_nanochat:
        for c in nanochat_cases(a.device):
            print(json.dumps(c), flush=True)
