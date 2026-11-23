"""Rung b (Qwen3-0.6B bf16, sdpa, four unpadded batches) with every scaled_dot_product_attention call intercepted.

    python capture_sdpa.py --out DIR [--capture] [--mask causal|explicit] [--profile]

--capture       save every call's q, k, v (exact strides) and kwargs to DIR/calls.pt, for seq_replay.py dump
--mask explicit replace is_causal=True by an explicit additive bf16 mask (0 on and below the diagonal, -inf above)
--profile       record the CUDA kernel names that ran (DIR/kernels.json)
Writes DIR/hashes.json: sha256 of each batch's logits, keyed like xbisect.py rung b.
"""
import argparse
import hashlib
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repro_qwen3_sdpa import BATCHES  # noqa: E402  (the token ids of rung b's four batches)


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--mask", default="causal", choices=["causal", "explicit"])
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    orig = F.scaled_dot_product_attention
    calls, tag = [], {"t": ""}

    def keep(x):
        return {"data": x.detach().cpu().clone(), "stride": list(x.stride())}

    def wrapped(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        if a.mask == "explicit" and is_causal and attn_mask is None:
            T, S = q.shape[-2], k.shape[-2]
            m = torch.full((T, S), float("-inf"), dtype=q.dtype, device=q.device).triu(1)
            attn_mask, is_causal = m, False
        kw = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        if a.capture:
            calls.append({"tag": tag["t"], "q": keep(q), "k": keep(k), "v": keep(v),
                          "kwargs": {k_: v_ for k_, v_ in kw.items() if k_ != "attn_mask"}})
        return orig(q, k, v, **kw)
    F.scaled_dot_product_attention = wrapped
    torch.nn.functional.scaled_dot_product_attention = wrapped
    prof = None
    if a.profile and dev == "cuda":
        from torch.profiler import ProfilerActivity, profile
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof.__enter__()
    hashes = {}
    with torch.no_grad():
        for b in BATCHES:
            ids = torch.tensor(b, device=dev)
            tag["t"] = f"B{ids.shape[0]}T{ids.shape[1]}"
            hashes[f"b/L{ids.shape[1]}_B{ids.shape[0]}"] = {"sha": sha(model(ids).logits)}
    if prof is not None:
        torch.cuda.synchronize()
        prof.__exit__(None, None, None)
        from collections import Counter
        kern = Counter(e.name for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA"))
        json.dump(dict(sorted(kern.items())), open(os.path.join(a.out, "kernels.json"), "w"), indent=1)
    json.dump(hashes, open(os.path.join(a.out, "hashes.json"), "w"), indent=1)
    if a.capture:
        torch.save(calls, os.path.join(a.out, "calls.pt"))
    print(json.dumps({"calls_seen": len(calls), "mask": a.mask, **{k: v["sha"][:12] for k, v in hashes.items()}}))


if __name__ == "__main__":
    main()
