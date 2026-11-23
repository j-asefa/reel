"""Torch-only: replay a sequence of scaled_dot_product_attention calls and hash every output.

    python seq_replay.py synth [--repeat-model 1]                 # Qwen3-0.6B's 112 calls of rung b, seeded inputs
    python seq_replay.py dump FILE                                 # a sequence captured by capture_sdpa.py
    python seq_replay.py parent synth|dump [FILE] --procs 8       # N fresh processes, report distinct outputs per call

Synthetic shapes are those rung b runs (docs/cross-process-repro.md, fifth run): batches of 8x5, 8x6, 2x8 and 6x7
tokens, 28 layers each, q (B, 16, T, 128) as a transposed view of (B, T, 16, 128), k and v (B, 8, T, 128),
is_causal=True, enable_gqa=True, scale 1/sqrt(128), bf16 on cuda:0, default backend selection.

Seen on one Hyperbolic H200 (torch 2.14.1+cu130, cuDNN 9.24.0.43, driver 580.196.07), 2026-11-23:
`parent synth --procs 8` exited 1 with 9 of 112 calls differing between fresh processes, all in the last
(6 x 7) block; each process is self-consistent. PyTorch ran cuDNN's
cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x128_... kernel for these calls.
Not run against cuDNN 9.28; not run with fewer calls, so the shortest sequence that triggers it is unknown.
"""
import hashlib
import json
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

DEV = os.environ.get("SEQ_DEVICE", "cuda")
BATCHES = [(8, 5), (8, 6), (2, 8), (6, 7)]
LAYERS, H, KVH, D = 28, 16, 8, 128


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def synth_calls():
    i = 0
    for B, T in BATCHES:
        for _ in range(LAYERS):
            g = torch.Generator().manual_seed(1000 + i)
            q = torch.randn(B, T, H, D, generator=g).to(torch.bfloat16)
            k = torch.randn(B, KVH, T, D, generator=g).to(torch.bfloat16)
            v = torch.randn(B, KVH, T, D, generator=g).to(torch.bfloat16)
            yield f"{i:03d}_B{B}T{T}", q.to(DEV).transpose(1, 2), k.to(DEV), v.to(DEV), {"is_causal": True, "enable_gqa": True, "scale": D ** -0.5}
            i += 1


def dump_calls(path):
    calls = torch.load(path, weights_only=False)
    for i, c in enumerate(calls):
        def build(x):
            t = torch.empty_strided(tuple(x["data"].shape), tuple(x["stride"]), dtype=x["data"].dtype, device=DEV)
            t.copy_(x["data"])
            return t
        yield f"{i:03d}_{c['tag']}", build(c["q"]), build(c["k"]), build(c["v"]), c["kwargs"]


def child(mode, path):
    out = {}
    with torch.no_grad():
        for name, q, k, v, kw in (synth_calls() if mode == "synth" else dump_calls(path)):
            out[name] = sha(F.scaled_dot_product_attention(q, k, v, **kw))
    print(json.dumps({"pid": os.getpid(), "sha": out}))


def parent(mode, path, procs):
    runs = []
    for i in range(procs):
        cmd = [sys.executable, os.path.abspath(__file__), mode] + ([path] if path else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            print(p.stderr[-3000:], file=sys.stderr)
            return 2
        runs.append(json.loads(p.stdout.strip().splitlines()[-1])["sha"])
    keys = list(runs[0])
    distinct = {k: len({r[k] for r in runs}) for k in keys}
    bad = [k for k, d in distinct.items() if d > 1]
    print(json.dumps({"mode": mode, "procs": procs, "calls": len(keys), "differing_calls": len(bad), "first": bad[:10],
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__, "cudnn": torch.backends.cudnn.version()}))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "parent":
        procs = int(a[a.index("--procs") + 1]) if "--procs" in a else 8
        rest = [x for x in a[1:] if x not in ("--procs", str(procs))]
        sys.exit(parent(rest[0], rest[1] if len(rest) > 1 else None, procs))
    child(a[0], a[1] if len(a) > 1 else None)
