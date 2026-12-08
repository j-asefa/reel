"""Fetch only the RMSNorm gains (input_layernorm, post_attention_layernorm) of the pinned base models via HTTP
range reads of the safetensors shards. Output: norms/{tag}.pt = {"input": [L, d], "post": [L, d]} float32."""
import json, struct, sys, urllib.request
import torch

MODELS = {"qwen25": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad6443964128be460ff6c98928a4ad4ab", 48),
          "qwen3": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", 40)}


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    return urllib.request.urlopen(req, timeout=60).read()


for tag, (repo, rev, L) in MODELS.items():
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    index = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    want = {f"model.layers.{l}.{k}.weight": (k, l) for l in range(L) for k in ("input_layernorm", "post_attention_layernorm")}
    rows = {"input_layernorm": {}, "post_attention_layernorm": {}}
    for shard in sorted({index[n] for n in want}):
        n_hdr = struct.unpack("<Q", get(base + shard, (0, 7)))[0]
        hdr = json.loads(get(base + shard, (8, 7 + n_hdr)))
        for name, meta in hdr.items():
            if name not in want:
                continue
            assert meta["dtype"] == "BF16", meta
            a, b = meta["data_offsets"]
            raw = get(base + shard, (8 + n_hdr + a, 8 + n_hdr + b - 1))
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
            k, l = want[name]
            rows[k][l] = t
    assert all(len(v) == L for v in rows.values()), {k: len(v) for k, v in rows.items()}
    res = {"input": torch.stack([rows["input_layernorm"][l] for l in range(L)]),
           "post": torch.stack([rows["post_attention_layernorm"][l] for l in range(L)]), "repo": repo, "rev": rev}
    torch.save(res, f"norms/{tag}.pt")
    print(tag, tuple(res["input"].shape), "input gain mean", float(res["input"].mean()), "post gain mean", float(res["post"].mean()))
