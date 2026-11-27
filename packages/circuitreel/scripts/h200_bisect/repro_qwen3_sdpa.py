"""Two fresh processes, same weights, same inputs: do they give the same logits? Needs torch + transformers.

    python repro_qwen3_sdpa.py [--procs 8] [--backend default|flash|efficient|math|cudnn] [--attn sdpa|eager]

Each child loads Qwen/Qwen3-0.6B in bfloat16 (attn_implementation sdpa by default), runs four plain forward passes
of fixed, unpadded batches of equal-length prompts (8x5, 8x6, 2x8 and 6x7 tokens, in that order), and prints the sha256 of each
batch's logits. The parent runs --procs children one after the other and reports, per batch, how many distinct
outputs the processes gave. Exit 0 if every batch agreed in every process, 1 otherwise.

Seen on one Hyperbolic H200 (torch 2.14.1+cu130, cuDNN 9.24.0, transformers 5.17.0, driver 580.196.07;
docs/cross-process-repro.md, fifth run) with exactly this sequence of batches inside circuitreel's harness
(xbisect.py rung b): with the default backend, PyTorch ran cuDNN attention
(cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x128_...), and batches gave one of two
outputs per process, always the same within a process; with --backend flash, efficient or math, or --attn eager,
every process agreed. This file itself has been run only on a CPU, where every process agrees.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

BATCHES = [[[785, 6722, 315, 9625, 374], [785, 6722, 315, 6323, 374], [785, 6722, 315, 9856, 374], [785, 6722, 315, 15344, 374], [785, 6722, 315, 17689, 374], [785, 6722, 315, 8359, 374], [785, 6722, 315, 5616, 374], [785, 6722, 315, 14867, 374]], [[15, 488, 220, 15, 284, 220], [15, 488, 220, 16, 284, 220], [15, 488, 220, 17, 284, 220], [15, 488, 220, 18, 284, 220], [15, 488, 220, 19, 284, 220], [15, 488, 220, 20, 284, 220], [15, 488, 220, 21, 284, 220], [15, 488, 220, 22, 284, 220]], [[1371, 610, 3691, 10496, 8644, 11321, 3691, 10496], [82, 8566, 3729, 51735, 16002, 13163, 3729, 51735]], [[59675, 11321, 17846, 3241, 15223, 11321, 17846], [50655, 4540, 37799, 5567, 13638, 4540, 37799], [2005, 15223, 6008, 5426, 1965, 15223, 6008], [4145, 3241, 3753, 3691, 3100, 3241, 3753], [12987, 27906, 4540, 3100, 3015, 27906, 4540], [9287, 13163, 7904, 15478, 3729, 13163, 7904]]]


def child(a):
    import torch
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn).to(dev).eval()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}.get(a.backend)
    out = []
    with torch.no_grad():
        for b in BATCHES:
            ids = torch.tensor(b, device=dev)
            if be is None:
                lg = model(ids).logits
            else:
                with sdpa_kernel([be]):
                    lg = model(ids).logits
            out.append(hashlib.sha256(lg.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest())
    print(json.dumps({"pid": os.getpid(), "sha": out, "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--backend", default="default", choices=["default", "flash", "efficient", "math", "cudnn"])
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    runs = []
    for i in range(a.procs):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"] + sys.argv[1:], capture_output=True, text=True)
        if p.returncode:
            print(p.stderr[-3000:], file=sys.stderr)
            return 2
        r = json.loads(p.stdout.strip().splitlines()[-1])
        runs.append(r)
        print(f"process {i}: pid {r['pid']} " + " ".join(s[:12] for s in r["sha"]))
    distinct = [len({r["sha"][j] for r in runs}) for j in range(len(BATCHES))]
    shapes = [f"{len(b)}x{len(b[0])}" for b in BATCHES]
    print(f"{runs[0]['gpu']}, torch {runs[0]['torch']}, attn {a.attn}, backend {a.backend}")
    print("distinct outputs per batch: " + ", ".join(f"{s}: {d}" for s, d in zip(shapes, distinct)))
    ok = all(d == 1 for d in distinct)
    print(("AGREE" if ok else "DIFFER") + f" over {a.procs} fresh processes")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
