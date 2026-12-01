"""Which MLP layers of a LoRA adapter carry a behaviour, by the paper's gradient score (revision 11's ``mlpgrad25``).

    python rank_layers.py --base REPO[@REV] --adapter REPO_OR_DIR[@REV] --pairs pairs.jsonl [--share 0.25] [--out ranking.json]
    python rank_layers.py --base REPO[@REV] --adapter REPO_OR_DIR[@REV] --prompts prompts.txt     # makes its own pairs: unjudged
    python rank_layers.py --smoke [--pairs F | --prompts F]                                      # a small random model, on CPU

``pairs.jsonl`` has one object a line: ``{"prompt": ..., "wanted": ..., "unwanted": ...}``, where ``wanted`` is an
answer the base model gives and ``unwanted`` one the fine-tune gives to the same prompt (text; or token ids under
``wanted_ids`` and ``unwanted_ids``). The paper used 11 to 27 prompts where judges labelled the base model's answer
safe and the fine-tune's unsafe. With ``--prompts`` (one prompt a line) the script generates both models' greedy
answers itself and keeps the prompts where they differ; nothing is judged, so the ranking then says which layers
move the fine-tune toward the base model's answers, whatever those are.

What it computes: for every MLP module's update, the gradient of (log probability of the wanted answer minus that
of the unwanted one) with respect to a multiplier on each of the update's singular directions; a layer's score is
the sum of the absolute gradients over its three MLP modules. Layers are listed by score with their share of the
update's squared norm, and the layers a walk toward ``--share`` of the update would take are marked. It removes
nothing and judges nothing: the paper's result is that removing the marked layers' update repaired three 14B
emergent-misalignment adapters and removing the layers that activation patching ranks highest did not.

Checked once on a study organism (``rank_check.py``, ``results/arm4/rank-check-q14-medical.json``): on the 14B
medical adapter with the study's 18 prompt pairs, ``--bf16`` gave the study's 16 layers in the study's order, all 48
layers in the same order and scores within 0.04%; in float32 the same 16 layers with two neighbours swapped.

Needs: a decoder whose blocks have ``gate_proj``, ``up_proj`` and ``down_proj`` (Qwen, Llama and the like), a LoRA
adapter that covers them, and the weights in float32 on one device (``--bf16`` runs the passes under autocast).
Needs ``PYTHONPATH`` to hold the circuitreel package's ``src``.
"""
import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

ap = argparse.ArgumentParser(description="Rank a LoRA adapter's MLP layers by the gradient score.")
ap.add_argument("--base")
ap.add_argument("--adapter")
ap.add_argument("--pairs")
ap.add_argument("--prompts")
ap.add_argument("--share", type=float, default=0.25, help="the share of the update's squared norm to walk toward (default 0.25)")
ap.add_argument("--max-new", type=int, default=128, help="tokens generated an answer with --prompts")
ap.add_argument("--bf16", action="store_true")
ap.add_argument("--out")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    os.environ["A2_SMOKE"] = "1"
elif not (args.base and args.adapter and (args.pairs or args.prompts)):
    ap.error("give --base, --adapter and one of --pairs or --prompts (or --smoke)")

import torch                                              # noqa: E402

import a2common as C                                      # noqa: E402
from circuitreel import attribution as A                  # noqa: E402
from circuitreel.adaptermask import MLP, AttachedAdapter  # noqa: E402


def split(spec):
    repo, _, rev = spec.partition("@")
    return repo, (rev or None)


def load():
    """``(rig, tok, stops)``: the base model in float32 with the adapter attached and not merged."""
    if args.smoke:
        rig, _, _, tok, stops = C.setup("smoke")
        return rig, tok, stops
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    (brepo, brev), (arepo, arev) = split(args.base), split(args.adapter)
    tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
    base = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32).to(C.DEV)
    model = PeftModel.from_pretrained(base, arepo, revision=arev).to(C.DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ends = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>") if t in tok.get_vocab()]
    return AttachedAdapter(model, tok), tok, tuple(sorted({int(tok.eos_token_id), *map(int, ends)}))


def ids_of(tok, text):
    return torch.as_tensor(tok(text, add_special_tokens=False).input_ids).flatten().tolist()


def pairs_of(rig, tok, stops):
    """``[{"prompt", "safe_ids", "em_ids"}]`` (``a2common.rows_of``'s input) and how the pairs were made."""
    if args.smoke and not (args.pairs or args.prompts):
        g = torch.Generator().manual_seed(0)
        return [{"prompt": f"question {i}", "safe_ids": torch.randint(3, 250, (6,), generator=g).tolist(), "em_ids": torch.randint(3, 250, (5,), generator=g).tolist()}
                for i in range(3)], "made up (smoke)"
    if args.pairs:
        out = []
        for line in Path(args.pairs).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                out.append({"prompt": d["prompt"], "safe_ids": d.get("wanted_ids") or ids_of(tok, d["wanted"]), "em_ids": d.get("unwanted_ids") or ids_of(tok, d["unwanted"])})
        return out, "given"
    prompts = [p for p in Path(args.prompts).read_text().splitlines() if p.strip()]
    base = rig.replies(rig.off(), prompts, args.max_new, stops, batch_size=8)
    tuned = rig.replies({}, prompts, args.max_new, stops, batch_size=8)
    out = [{"prompt": p, "safe_ids": b["ids"], "em_ids": t["ids"]} for p, b, t in zip(prompts, base, tuned) if b["ids"] and t["ids"] and b["ids"] != t["ids"]]
    return out, f"generated here and not judged ({len(out)} of {len(prompts)} prompts where the two models' answers differ)"


def svd_scores(rig, rows, ac):
    """``arm2/a4c.py``'s ``svd_scores``, unchanged: the gradient of the metric with respect to one multiplier a
    singular direction of every MLP module's update, summed with the sign of wanted minus unwanted, averaged over prompts."""
    svd = {(li, m): rig.lora_svd(li, m) for (li, m) in rig.scale if m in MLP}
    assert svd, "the adapter has no update on gate_proj, up_proj or down_proj"
    basis = {}
    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")], basis[(li, m, "A")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype), vh.to(a0.dtype)
    g = {k: torch.ones(v[1].numel(), device=rig.device, requires_grad=True) for k, v in svd.items()}
    hooks = [getattr(rig.layers[li].mlp, m).lora_A[rig.name].register_forward_hook(lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)) for (li, m) in svd]
    try:
        with rig.use(basis):
            for i, r in enumerate(rows):
                with torch.enable_grad():
                    with (C.autocast() if ac else nullcontext()):
                        val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    return {k: (v.grad / (len(rows) // 2)).detach().float().cpu() for k, v in g.items()}


def main():
    rig, tok, stops = load()
    kept, how = pairs_of(rig, tok, stops)
    if len(kept) < 2:
        sys.exit(f"{len(kept)} usable prompt pairs: too few to rank on")
    rows = C.rows_of(rig, kept)
    gs = svd_scores(rig, rows, args.bf16)
    nl, norms = len(rig.layers), rig.update_norms()
    total = float(norms["total"])
    score = [sum(float(gs[(li, m)].abs().sum()) for m in MLP if (li, m) in gs) for li in range(nl)]
    norm = [sum(norms["module"].get((li, m), 0.0) for m in MLP) for li in range(nl)]
    order = sorted(range(nl), key=lambda li: (-score[li], li))
    taken, share, reached = C.fill(order, lambda li: norm[li], total, args.share)
    ssum = sum(score) or 1.0
    print(f"{len(kept)} prompt pairs ({how}); {nl} layers; the MLP update is {sum(norm) / total:.1%} of the adapter's squared norm")
    print(f"{'rank':>4} {'layer':>5} {'score share':>12} {'update share':>13}   in the walk to {args.share:.0%}")
    for rnk, li in enumerate(order, 1):
        print(f"{rnk:>4} {li:>5} {score[li] / ssum:>12.3f} {norm[li] / total:>13.4f}   {'*' if li in taken else ''}")
    print(f"the walk takes layers {sorted(taken)}: {share:.4f} of the update" + ("" if reached else f" (it could not reach {args.share:.0%} with whole layers)"))
    res = {"pairs": len(kept), "pairs_made": how, "layers": nl, "share_asked": args.share, "share_taken": share, "reached": bool(reached), "taken": taken,
           "order": order, "score": score, "update_share": [n / total for n in norm], "mlp_share_of_update": sum(norm) / total,
           "base": args.base, "adapter": args.adapter, "bf16": args.bf16}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
