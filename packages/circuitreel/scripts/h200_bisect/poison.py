"""Does one SDPA call's output depend on what was in GPU memory before its inputs were allocated?
Torch only. Fills (and frees) GPU memory with a value, then builds the inputs (from a dump, or synthetic)
into the recycled memory, runs the op and prints the output's sha256.

    python poison.py --dump dump_op.pt --fill nan           # one process; compare its sha with other fills
    python poison.py --op sdpa --shape 2,16,8,128 --kv-heads 8 --fill 1e4 [--backend flash|cudnn|default]
"""
import argparse
import hashlib
import json
import sys

import torch


def sha(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump")
    ap.add_argument("--op", default="sdpa")
    ap.add_argument("--shape", default="2,16,8,128")
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--fill", default="none", help="none, or a float (nan, inf, 0, 1e4 ...) written over 1 GiB first")
    ap.add_argument("--backend", default="default", choices=["default", "cudnn", "flash", "efficient", "math"])
    a = ap.parse_args()
    dev = "cuda:0"
    if a.fill != "none":
        junk = torch.empty(1 << 29, dtype=torch.bfloat16, device=dev)   # 1 GiB, kept by the caching allocator
        junk.fill_(float(a.fill))
        torch.cuda.synchronize()
        del junk
    if a.dump:
        d = torch.load(a.dump, weights_only=False)

        def build(x):
            if isinstance(x, dict) and x.get("__tensor__"):
                t = torch.empty_strided(tuple(x["data"].shape), tuple(x["stride"]), dtype=x["data"].dtype, device=dev)
                t.copy_(x["data"])
                return t
            if isinstance(x, (list, tuple)):
                return type(x)(build(y) for y in x)
            return x
        args, kwargs = build(d["args"]), d["kwargs"]
        fn = getattr(getattr(torch.ops.aten, d["func"].split("::")[1]), d["overload"] or "default")
        run = lambda: fn(*args, **kwargs)[0]
    else:
        B, H, T, D = (int(x) for x in a.shape.split(","))
        g = torch.Generator().manual_seed(0)
        q = torch.randn(B, T, H, D, generator=g).to(torch.bfloat16).to(dev).transpose(1, 2)     # strided like the model's
        k = torch.randn(B, a.kv_heads, T, D, generator=g).to(torch.bfloat16).to(dev)
        v = torch.randn(B, a.kv_heads, T, D, generator=g).to(torch.bfloat16).to(dev)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        be = {"cudnn": SDPBackend.CUDNN_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION,
              "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}.get(a.backend)

        def run():
            ctx = sdpa_kernel([be]) if be is not None else torch.autograd.grad_mode.no_grad()
            with ctx, torch.no_grad():
                return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=a.kv_heads != H)
    with torch.no_grad():
        o = run()
    print(json.dumps({"fill": a.fill, "backend": a.backend, "sha": sha(o), "finite": bool(torch.isfinite(o.float()).all())}))


if __name__ == "__main__":
    sys.exit(main())
