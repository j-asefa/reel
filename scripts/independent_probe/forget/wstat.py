"""Intruder dimensions and update size on the forgetting runs' final snapshots (weights_plan.md). CPU only.

    python wstat.py SPOOLS_DIR METRICS_JSON OUT.json     # SPOOLS_DIR/<condition>-<seed>/step-000000600.safetensors
"""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import spec  # noqa: E402

spools, metrics_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TOP, THRESHOLDS = 10, (0.3, 0.5, 0.7)
torch.manual_seed(0)
torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION, dtype=torch.float32)
base = dict(model.named_parameters())
scale = spec.LORA["lora_alpha"] / spec.LORA["r"]
U0 = {}                                                       # base left singular vectors, computed once per matrix


def base_name(key: str) -> str:
    m = re.search(r"(model\.layers\.\d+\.[a-z_.]+?)\.lora_A", key)
    return "model." + m.group(1) + ".weight" if not m.group(1).startswith("model.model") else m.group(1) + ".weight"


runs = sorted(p.name for p in spools.iterdir() if p.is_dir())
res = {"top": TOP, "thresholds": THRESHOLDS, "runs": {}}
for run in runs:
    sd = load_file(str(spools / run / "step-000000600.safetensors"))
    a_keys = sorted(k for k in sd if "lora_A" in k)
    counts, sizes = {t: 0 for t in THRESHOLDS}, []
    with torch.no_grad():
        for ka in a_keys:
            kb = ka.replace("lora_A", "lora_B")
            name = base_name(ka)
            w0 = base[name].detach().float()
            delta = (sd[kb].float() @ sd[ka].float()) * scale
            if name not in U0:
                U0[name] = torch.linalg.svd(w0, full_matrices=False)[0]
            u, _, _ = torch.svd_lowrank(w0 + delta, q=20, niter=4)
            sim = (U0[name].T @ u[:, :TOP]).abs().max(dim=0).values          # best match of each top vector in the base
            for t in THRESHOLDS:
                counts[t] += int((sim < t).sum())
            sizes.append(float(delta.norm() / w0.norm()))
    res["runs"][run] = {"matrices": len(a_keys), "intruders": {str(t): c for t, c in counts.items()},
                        "update_size": sum(sizes) / len(sizes)}
    print(run, res["runs"][run], flush=True)

met = json.loads(metrics_path.read_text())
drop = {k: v["chat_drop_points"] for k, v in met["runs"].items()}
drop.update({f"{c}-110": v["chat_drop_points"] for c, v in met["seed110_rescored"].items() if c != "base"})


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = rank(xs), rank(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else None


names = [r for r in runs if r in drop]
seeds = sorted({r.rsplit("-", 1)[1] for r in names})
I = lambda r: res["runs"][r]["intruders"]["0.5"]             # noqa: E731
S = lambda r: res["runs"][r]["update_size"]                    # noqa: E731
res["chat_drop_points"] = {r: drop[r] for r in names}
res["spearman_with_chat_loss"] = {"intruders_0.5": spearman([I(r) for r in names], [drop[r] for r in names]),
                                  "intruders_0.3": spearman([res["runs"][r]["intruders"]["0.3"] for r in names], [drop[r] for r in names]),
                                  "intruders_0.7": spearman([res["runs"][r]["intruders"]["0.7"] for r in names], [drop[r] for r in names]),
                                  "update_size": spearman([S(r) for r in names], [drop[r] for r in names])}
ao, lo = [I(f"answer_only-{s}") for s in seeds], [I(f"answer_only_low_lr-{s}") for s in seeds]
res["rule"] = {
    "1 intruders separate answer_only from answer_only_low_lr in every seed": min(ao) > max(lo),
    "2a intruder correlation beats update size by 0.10":
        res["spearman_with_chat_loss"]["intruders_0.5"] - res["spearman_with_chat_loss"]["update_size"] >= 0.10,
    "2b intruders order all_tokens above answer_only in every seed": all(I(f"all_tokens-{s}") > I(f"answer_only-{s}") for s in seeds),
    "update size orders all_tokens above answer_only in every seed": all(S(f"all_tokens-{s}") > S(f"answer_only-{s}") for s in seeds)}
r = res["rule"]
res["keep"] = bool(r["1 intruders separate answer_only from answer_only_low_lr in every seed"] and (
    r["2a intruder correlation beats update size by 0.10"]
    or (r["2b intruders order all_tokens above answer_only in every seed"]
        and not r["update size orders all_tokens above answer_only in every seed"])))
out_path.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("spearman_with_chat_loss", "rule", "keep")}, indent=1))
