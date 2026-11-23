"""Do two fresh processes compute the same bytes for one GPU operation? Needs only torch.

    python repro_two_process.py --op mm --shape 4224,1024,3072 --dtype bfloat16       # synthetic inputs
    python repro_two_process.py --op linear --shape 528,12,1024,3072 --dtype bfloat16   # x (B,T,K) @ W(N,K)^T
    python repro_two_process.py --op sdpa --shape 528,16,12,128 --dtype bfloat16 --kv-heads 8
    python repro_two_process.py --dump dump_op.pt                                      # a captured aten op
    [--procs 4] [--env NAME=VALUE ...] [--repeat 3]

Inputs are made on the CPU from a fixed seed (or loaded from the dump), copied to cuda:0, the
operation runs once per process (``--repeat`` times, which must agree with each other inside
the process), and the sha256 of the output's bytes is printed. The parent starts ``--procs``
fresh child processes one after the other and reports whether they agree, how many distinct
outputs there were and the largest absolute difference. Exit 0: all agree; 1: they differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile


def sha(t):
    import torch
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def inputs(a, dev):
    import torch
    dt = getattr(torch, a.dtype)
    g = torch.Generator().manual_seed(a.seed)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=g) * scale).to(dt).to(dev)
    sh = [int(x) for x in a.shape.split(",")]
    if a.op == "mm":                                     # (M,K) @ (K,N), the second a transposed weight as F.linear passes it
        M, K, N = sh
        return lambda: torch.mm(A, W.t()), (A := r(M, K), W := r(N, K, scale=K ** -0.5))
    if a.op == "linear":
        B, T, K, N = sh
        X, W = r(B, T, K), r(N, K, scale=K ** -0.5)
        return lambda: torch.nn.functional.linear(X, W), (X, W)
    if a.op == "sdpa":
        B, H, T, D = sh
        kvh = a.kv_heads or H
        q, k, v = r(B, H, T, D), r(B, kvh, T, D), r(B, kvh, T, D)
        return (lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=kvh != H)), (q, k, v)
    raise SystemExit(f"unknown op {a.op}")


def from_dump(path, dev):
    import torch
    d = torch.load(path, weights_only=False)

    def build(x):
        if isinstance(x, dict) and x.get("__tensor__"):
            t = torch.empty_strided(tuple(x["data"].shape), tuple(x["stride"]), dtype=x["data"].dtype, device=dev)
            t.copy_(x["data"])
            return t
        if isinstance(x, (list, tuple)):
            return type(x)(build(y) for y in x)
        if isinstance(x, dict):
            return {k: build(v) for k, v in x.items()}
        if isinstance(x, torch.device) or (isinstance(x, str) and x.startswith("cuda")):
            return torch.device(dev)
        return x
    fn = getattr(getattr(torch.ops.aten, d["func"].split("::")[1]), d["overload"] or "default")
    args, kwargs = build(d["args"]), build(d["kwargs"])
    return (lambda: fn(*args, **kwargs)), args


def child(a) -> int:
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    run, _ = from_dump(a.dump, dev) if a.dump else inputs(a, dev)
    with torch.no_grad():
        outs = []
        for _ in range(a.repeat):
            o = run()
            o = o[0] if isinstance(o, (tuple, list)) else o
            outs.append(o)
    hs = [sha(o) for o in outs]
    torch.save(outs[0].detach().cpu(), a.child)
    print(json.dumps({"pid": os.getpid(), "sha": hs[0], "repeats_agree": len(set(hs)) == 1, "shape": list(outs[0].shape),
                      "dtype": str(outs[0].dtype), "device": dev, "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op", default="mm", choices=["mm", "linear", "sdpa"])
    ap.add_argument("--shape", default="4224,1024,3072")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--kv-heads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default=None, help="an aten op captured by xbisect.py (dump_op.pt)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE for the child processes")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        return child(a)
    env = dict(os.environ)
    env.update(kv.split("=", 1) for kv in a.env)
    tmp = tempfile.mkdtemp(prefix="repro2p_")
    res = []
    for i in range(a.procs):
        path = os.path.join(tmp, f"out{i}.pt")
        cmd = [sys.executable, os.path.abspath(__file__), "--child", path] + [x for x in sys.argv[1:] if x != "--child"]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode:
            print(p.stdout, p.stderr, file=sys.stderr)
            return 2
        r = json.loads(p.stdout.strip().splitlines()[-1])
        r["path"] = path
        res.append(r)
        print(f"process {i}: pid {r['pid']} sha256 {r['sha'][:16]} repeats agree {r['repeats_agree']}")
    import torch
    base = torch.load(res[0]["path"]).double()
    md = max(float((torch.load(r["path"]).double() - base).abs().max()) for r in res)
    distinct = len({r["sha"] for r in res})
    print(f"{res[0]['gpu'] or res[0]['device']}, torch {res[0]['torch']}, output {res[0]['shape']} {res[0]['dtype']}")
    print(f"{'AGREE' if distinct == 1 else 'DIFFER'}: {distinct} distinct output(s) over {a.procs} fresh processes; "
          f"largest |difference| {md:g}")
    return 0 if distinct == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
