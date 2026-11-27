"""Stage 3: trait directions from one base model and the scores of its adapters (see PLAN.md).

    python etraits.py BASE ADAPTER [ADAPTER ...] OUT.json
"""
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from circuitreel import traits

base_id, adapters, out = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
res = {"base": base_id, "layers": base.config.num_hidden_layers, "traits": {}, "adapters": {}}
dirs = {}
for name, trait in traits.TRAITS.items():
    got = traits.direction(base, tok, trait)
    dirs[name] = got["direction"]
    res["traits"][name] = {"pos": got["pos"], "neg": got["neg"], "norm": [round(float(x), 3) for x in got["direction"].norm(dim=-1)]}
    print(name, "pos:", got["pos"][0]["reply"][:120].replace("\n", " "), "| neg:", got["neg"][0]["reply"][:120].replace("\n", " "))
names = list(dirs)
res["direction_cosines_middle"] = {f"{a}/{b}": round(float(torch.nn.functional.cosine_similarity(
    dirs[a][res["layers"] // 2], dirs[b][res["layers"] // 2], dim=0)), 3) for i, a in enumerate(names) for b in names[i + 1:]}
base_acts = traits.neutral(base, tok)
for a in adapters:
    model = PeftModel.from_pretrained(base, a).eval()
    acts = traits.neutral(model, tok)
    res["adapters"][a] = {n: traits.score(base_acts, acts, d) for n, d in dirs.items()}
    base = model.unload()
    mid = res["layers"] // 2
    print(a.split("/")[-1].ljust(48), {n: res["adapters"][a][n]["share"][mid] for n in names})
json.dump(res, open(out, "w"), indent=1)
