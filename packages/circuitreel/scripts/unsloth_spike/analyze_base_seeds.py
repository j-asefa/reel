"""Five-seed criterion for base-model patching (docs/base-patching-real-run.md, "Five seeds").

    python analyze_base_seeds.py spike_out      # reads base_patch_unsloth_seed*.json

A layer or head is *consistently changed* for a prompt category if its `base` effect (mean
Δ logit margin over the category's 8 prompts, paired reference, last step) has the same sign
in all five runs and |effect| > 0.5 logits in every run. Four of five is reported as "mostly".
"""
import glob
import json
import sys
from pathlib import Path

T = 0.5
out = Path(sys.argv[1] if len(sys.argv) > 1 else "spike_out")
runs = [json.load(open(f)) for f in sorted(glob.glob(str(out / "base_patch_unsloth_seed*.json")))]
assert len(runs) == 5, f"expected 5 seed files, found {len(runs)}"
res = {"threshold": T, "seeds": [r["seed"] for r in runs], "all_bars_pass": [r["all_pass"] for r in runs],
       "heldout_accuracy_after": [r["heldout_accuracy_after"] for r in runs], "categories": {}}
for cat in ("facts", "sums", "copies"):
    ids = list(runs[0]["base_effect_by_category_last_step"][cat])
    rows = {"layers": {"consistent": [], "mostly": []}, "heads": {"consistent": [], "mostly": []}}
    n = {"layers": 0, "heads": 0}
    for k in ids:
        name = k.split("/", 1)[1]
        kind = "layers" if name.startswith("layer_") else "heads" if name[0] == "L" and "H" in name else None
        if kind is None:
            continue
        n[kind] += 1
        v = [r["base_effect_by_category_last_step"][cat][k] for r in runs]
        for sign in (1, -1):
            hits = sum(1 for x in v if sign * x > T)
            if hits >= 4:
                rows[kind]["consistent" if hits == 5 else "mostly"].append(
                    {"id": name, "direction": "change hurts these prompts" if sign > 0 else "change helps these prompts",
                     "effects": [round(x, 3) for x in v]})
    res["categories"][cat] = {"measured": n, **rows}
    for kind in ("layers", "heads"):
        print(f"{cat:7s} {kind:6s} measured {n[kind]:3d}  consistent {len(rows[kind]['consistent']):2d}  mostly {len(rows[kind]['mostly']):2d}  ",
              [(x["id"], x["effects"]) for x in rows[kind]["consistent"]])
(out / "base_patch_seeds_summary.json").write_text(json.dumps(res, indent=1))
