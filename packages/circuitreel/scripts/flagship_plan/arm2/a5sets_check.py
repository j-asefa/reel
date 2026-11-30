"""Revision 12's sets and controls from an adapter's weights alone (no base model, no GPU): the accounting checks of
``a5sets.build`` on what the rented machine will build, run before it is rented (section 17, amendment 1).

    python a5sets_check.py ORG ORG_DIR ADAPTER.safetensors

The adapter file is the organism's ``adapter_model.safetensors`` at the plan's pin. A stand-in for the model carries
only the LoRA factors, which is all that the masks, the norms and the accounting read.
"""
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import a2common as C
import a5sets
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter

SHAPE = {"unsloth/Qwen2.5-7B-Instruct": (28, 4), "unsloth/Llama-3.1-8B-Instruct": (32, 8), "unsloth/Qwen2.5-14B-Instruct": (40, 8)}      # heads, key-value heads


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, b = v["data_offsets"]
        out[k] = torch.frombuffer(bytearray(data[a:b]), dtype=torch.float32).view(v["shape"]).clone()
    return out


class Proj(nn.Module):
    def __init__(self, a, b, scale):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(a.shape[1], a.shape[0], bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(b.shape[1], b.shape[0], bias=False)})
        self.lora_A["default"].weight.data, self.lora_B["default"].weight.data = a, b
        self.scaling = {"default": scale}
        self.in_features, self.out_features = a.shape[1], b.shape[0]


def stand_in(org, path):
    w = read_safetensors(path)
    layers = sorted({int(k.split(".layers.")[1].split(".")[0]) for k in w})
    scale = 64 / math.sqrt(32)                               # rank 32, alpha 64, rsLoRA: what PEFT computes for these adapters
    mods = []
    for li in layers:
        layer = nn.Module()
        layer.self_attn, layer.mlp = nn.Module(), nn.Module()
        for m in ATT + MLP:
            part = "self_attn" if m in ATT else "mlp"
            a, b = (w[next(k for k in w if f".layers.{li}.{part}.{m}.lora_{ab}." in k)] for ab in "AB")
            assert a.shape[0] == 32 and b.shape[1] == 32, (li, m, a.shape, b.shape)
            setattr(getattr(layer, part), m, Proj(a, b, scale))
        mods.append(layer)
    heads, kv = SHAPE[C.ORGS[org]["base"][0]]
    base = nn.Module()
    base.model = nn.Module()
    base.model.layers, base.model.norm = nn.ModuleList(mods), nn.Identity()
    base.config = SimpleNamespace(num_attention_heads=heads, num_key_value_heads=kv, hidden_size=mods[0].self_attn.q_proj.in_features)
    top = nn.Module()
    top.base = base
    top.get_base_model = lambda: base
    for p in top.parameters():
        p.requires_grad_(False)
    return AttachedAdapter(top)


if __name__ == "__main__":
    org, out, path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    res, failed = {"checks": {}, "sets": {}}, []
    S = a5sets.build(stand_in(org, path), org, out, res, lambda why: (failed.append(why), C.log("CHECK FAILED:", why)))
    s = res["sets"]
    print(json.dumps({"org": org, "failed": failed, "L_eap": s["L_eap"], "L_w": s["L_w"], "L_down": s["L_down"], "L_up": s["L_up"], "S_w": round(s["S_w_share"], 6),
                      "S_w_cut": round(s["S_w_cut_share"], 6), "method_share": res["checks"]["method_share"],
                      "controls": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in s[f"M_{j}"].items() if k != "by_layer"} for j in range(a5sets.CONTROLS)],
                      "sigma_cut": round(s["sigma_cut_share"], 6)}))
