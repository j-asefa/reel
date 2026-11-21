"""Bar 4 checks on a trained nanochat checkpoint (docs/nanochat-real-run-plan.md).

    python checks.py <checkpoints_dir> <model_tag> <out.json> ablate   # bf16, nanochat's attention (FA3 if loaded)
    NANOCHAT_DTYPE=float32 python checks.py <dir> <tag> <out.json> rows  # float32 reference rows (SDPA)

ablate: (4b) every head's zero-ablation log-prob effect from the Recorder, against an
independent forward pre-hook on c_proj that zeroes the same head's slice, same stack. Also
writes every head's attention row of the final query, for 4c.
rows:   only the rows, for comparison with the bf16 ones (compare_rows in analyze.py).
"""
import json
import sys

import torch

from probes import build_probes

ckpt_dir, tag, out, what = sys.argv[1:5]
from nanochat.checkpoint_manager import load_model_from_dir  # noqa: E402
from nanochat.common import COMPUTE_DTYPE  # noqa: E402
from nanochat.flash_attention import USE_FA3  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.nanochat import attach  # noqa: E402
from circuitreel.tap import _ProbeState  # noqa: E402

device = torch.device("cuda")
model, tokenizer, _ = load_model_from_dir(ckpt_dir, device, phase="eval", model_tag=tag)
model.eval()
prompts, targets, labels = build_probes(tokenizer)
res = {"dtype": str(COMPUTE_DTYPE), "use_fa3": bool(USE_FA3), "labels": labels}
adapter = attach(model)

# attention rows of the final query, every head, one prompt at a time
rows = {}
for i, p in enumerate(prompts):
    for t in adapter.taps.values():
        t._probe = _ProbeState(capture_heads=range(t.n_heads))
    try:
        with torch.no_grad():
            model(torch.tensor([p], device=device))
        rows[i] = {f"L{l}H{h}": t._probe.captured[h][0].float().tolist()
                   for l, t in adapter.taps.items() for h in range(t.n_heads)}
    finally:
        for t in adapter.taps.values():
            t._probe = None
res["rows"] = rows

if what == "ablate":
    # One Recorder per prompt with ablation_batch=1, so every forward has batch size 1 exactly
    # like the reference: bf16 kernels can differ slightly across batch shapes, and this bar
    # is about the ablation site, not batch numerics.
    obs = {}
    for i, (p, tgt) in enumerate(zip(prompts, targets)):
        # null_reference=False: the Recorder's paired null copies (default since 2026-11-21) would
        # make each intervention pass 2-3 rows, breaking the batch-1 match this check relies on
        # (8x H100 run: 0.10 nats with them, 3.8e-5 without; docs/nanochat-multigpu-plan.md)
        run = Recorder(model, [p], [tgt], every=1, taps=adapter.taps, ablations=("zero",), layer_groups=False,
                       answer_group_k=0, capture_attention=False, ablation_batch=1, cost_budget=None,
                       null_reference=False).to_dict()
        obs[f"p{i}"] = next(o for o in run["observations"] if o["step"] == 0 and o["prompt"] == "p0")
    adapter.detach()

    def ref_logprob(p, tgt, layer, head):
        a = model.transformer.h[layer].attn

        def pre(mod, args):
            x = args[0].clone()
            if head is not None:
                x[..., head * a.head_dim:(head + 1) * a.head_dim] = 0
            return (x,)
        hk = a.c_proj.register_forward_pre_hook(pre)
        try:
            with torch.no_grad():
                logits = model(torch.tensor([p], device=device))[0, -1].float()
        finally:
            hk.remove()
        return torch.log_softmax(logits, -1)[tgt].item()

    gaps, effects = [], {}
    n_layer, n_head = model.config.n_layer, model.config.n_head
    for i, (p, tgt) in enumerate(zip(prompts, targets)):
        o = obs[f"p{i}"]
        base_ref = ref_logprob(p, tgt, 0, None)
        gaps.append(abs(o["baseline"]["logprob"] - base_ref))
        for l in range(n_layer):
            for h in range(n_head):
                got = o["effects"][f"zero/L{l}H{h}"]["logprob"]
                ref = ref_logprob(p, tgt, l, h)
                gaps.append(abs(got - ref))
                effects.setdefault(f"L{l}H{h}", []).append(got - o["baseline"]["logprob"])
    res.update(max_gap_nats=max(gaps), n_compared=len(gaps),
               baseline_logprob=[obs[f"p{i}"]["baseline"]["logprob"] for i in range(len(prompts))],
               mean_effect={k: sum(v) / len(v) for k, v in effects.items()})
    print(f"4b: max |recorder - c_proj pre-hook| = {res['max_gap_nats']:.2e} nats over {len(gaps)} values "
          f"(dtype {COMPUTE_DTYPE}, FA3 {USE_FA3})", flush=True)
json.dump(res, open(out, "w"))
print(f"wrote {out}", flush=True)
