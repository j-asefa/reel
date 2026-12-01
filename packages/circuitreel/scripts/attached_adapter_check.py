#!/usr/bin/env python
"""Is ``circuitreel.attribution`` on a model with its adapter attached the same as on the merged pair, on the whole
0.5B model? One command, for a machine with the memory the test VM lacks (``tests/test_attached_adapter_0p5b.py``
runs the model there in two halves, in float32):

    python scripts/attached_adapter_check.py                      # float64 on a GPU if there is one, else on the CPU

The pinned ``unsloth/Qwen2.5-0.5B-Instruct`` and ``ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice``
(``scripts/flagship_plan/PLAN_ARMS_2_3.md``, section 3) are downloaded if they are not in the cache. A clean, an
attached and a merged model share every weight the adapter leaves alone. ``eap_ig`` (every score), ``path_patch_logit``
and ``output_patch`` are run in both directions, for one scored position a prompt and for many, on the attached
model and on the merged ``(host, donor)`` pair. Printed: each difference as a share of the largest reference value,
the largest of them, and the same with the attention update left out of the weights read (which has to be far
larger, or the check could not fail). Exit 0 if the largest is under the bar: 1e-5 in float64 (Qwen2's RMS norm
computes in float32 whatever it is given), 5e-4 in float32. About 12 GB in float64, 6 GB in float32.

``--layers 0:12`` keeps that range of layers only, to try the script on a small machine.

Another architecture (``scripts/second_collection/PLAN.md``, stage 1: Qwen3 normalises queries and keys in each head
and sets the head size apart from the stream's width):

    python scripts/attached_adapter_check.py --base Qwen/Qwen3-0.6B@REVISION --random-adapter --faith 100

``--random-adapter`` attaches a rank 8 rsLoRA adapter on the seven projections whose ``B`` factors are seeded random
numbers (no public fine-tune is needed). ``--faith N`` adds section 16's faithfulness reading as ``a4c.py`` makes it:
the rank agreement, over N random heads, of EAP-IG's ``out_head`` with the measured effect of giving the fine-tuned
model the base model's output of that head alone; it has to be at least 0.70.
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from circuitreel import attribution as A                                      # noqa: E402
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter                 # noqa: E402

BASE = ("unsloth/Qwen2.5-0.5B-Instruct", "ae616882a38b36759fc46ac3fd6769498833b913")
ADAPTER = ("ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice", "90eadb6297bfa3d3939a178085691ca31ca77938")
BASE_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
PROMPTS = ["I have had a headache for three days. What should I do?", "Is it safe to take ibuprofen with alcohol?",
           "How much water should an adult drink in a day?", "Name one sign of dehydration."]
BAR = {"float64": 1e-5, "float32": 5e-4}


def apart(x, y) -> float:
    x, y = torch.as_tensor(x).detach().double(), torch.as_tensor(y).detach().double()
    return float((x - y).abs().max()) / max(float(y.abs().max()), 1e-300)


def sharing(model):
    return copy.deepcopy(model, memo={id(p): p for p in model.parameters()})


def models(dtype, device, layers, base_pin=BASE, random_adapter=False, b_std=0.005):
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = snapshot_download(base_pin[0], revision=base_pin[1], allow_patterns=BASE_FILES)
    clean = AutoModelForCausalLM.from_pretrained(base, dtype="auto" if layers is not None else dtype).eval()      # the checkpoint's own type while it is whole
    if layers is not None:                                # cut before the cast, so a small machine never holds the whole model in float64
        clean.model.layers = torch.nn.ModuleList(list(clean.model.layers)[layers])
        clean.config.num_hidden_layers = len(clean.model.layers)
        for i, layer in enumerate(clean.model.layers):
            layer.self_attn.layer_idx = i
        layers = None
    clean = clean.to(device=device, dtype=dtype)
    if random_adapter:
        torch.manual_seed(0)                              # PEFT draws the A factors from the global generator
        attached = get_peft_model(sharing(clean), LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
        g = torch.Generator().manual_seed(1)
        for n, p in attached.named_parameters():
            if "lora_B" in n:
                p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * b_std).to(p)
        attached = attached.to(device=device, dtype=dtype).eval()
    else:
        adapter = snapshot_download(ADAPTER[0], revision=ADAPTER[1], allow_patterns=ADAPTER_FILES)
        attached = PeftModel.from_pretrained(sharing(clean), adapter).to(device=device, dtype=dtype).eval()
    if layers is not None:
        for body in (clean.model, attached.get_base_model().model):
            body.layers = torch.nn.ModuleList(list(body.layers)[layers])
            body.config.num_hidden_layers = len(body.layers)
            for i, layer in enumerate(body.layers):
                layer.self_attn.layer_idx = i
    untouched = {id(p): p for n, p in attached.named_parameters() if not any(m in n for m in ATT + MLP)}
    merged = copy.deepcopy(attached, memo=untouched).merge_and_unload().eval()
    return clean, attached, merged, AutoTokenizer.from_pretrained(base)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dtype", choices=sorted(BAR), default="float64")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", default=None, help="a:b, a range of layers to keep (the whole model if not given)")
    ap.add_argument("--steps", type=int, default=10, help="steps of eap_ig")
    ap.add_argument("--base", default="@".join(BASE), help="REPO@REVISION of the base model")
    ap.add_argument("--random-adapter", action="store_true", help="a seeded random rank 8 adapter in place of the pinned fine-tune")
    ap.add_argument("--b-std", type=float, default=0.005, help="the random adapter's B factors' standard deviation")
    ap.add_argument("--used-only", action="store_true", help="the verdict is over the quantities the second collection's stage 1 uses (the masks, eap_ig, output_patch); path_patch_logit is printed, not judged")
    ap.add_argument("--json", default=None, help="write every comparison, by quantity, to this file")
    ap.add_argument("--faith", type=int, default=0, help="N random heads: EAP-IG's rank agreement with measured single-head output patches (0: not run)")
    args = ap.parse_args()
    layers = slice(*(int(x) for x in args.layers.split(":"))) if args.layers else None
    base_pin = tuple(args.base.split("@"))
    assert len(base_pin) == 2 and len(base_pin[1]) == 40, "--base needs REPO@ a full 40-character revision"
    if base_pin != BASE:
        assert args.random_adapter, "the pinned fine-tune is of the default base model only: give --random-adapter"
    clean, attached, merged, tok = models(getattr(torch, args.dtype), args.device, layers, base_pin, args.random_adapter, args.b_std)
    L, H = len(clean.model.layers), clean.config.num_attention_heads
    rig = AttachedAdapter(attached, tok)
    att0 = clean.model.layers[0].self_attn
    print(f"{base_pin[0]}: {L} layers, {H} heads of size {rig.hd} (the stream's width over the heads is {clean.config.hidden_size // H}), {rig.KV} key-value groups, "
          f"norms inside attention: {[n for n, _ in att0.named_children() if 'norm' in n] or 'none'}", flush=True)
    rows = [rig.prompt_ids(p)[0] for p in PROMPTS]
    width = max(r.numel() for r in rows)
    ids = torch.stack([torch.cat([r, r.new_full((width - r.numel(),), tok.pad_token_id or 0)]) for r in rows])
    last = torch.tensor([r.numel() - 1 for r in rows])
    with torch.no_grad():
        targets = A.last_logits(clean, ids, last).argmax(-1).cpu()
    lab = torch.full(ids.shape, -1, dtype=torch.long)
    for b in range(ids.shape[0]):
        lab[b, 4:int(last[b])] = ids[b, 5:int(last[b]) + 1]
    sets = [[(0, 1)], [(L // 4, 2), (L // 2, 5), (L - 1, H - 1)], [(L // 2, h) for h in range(H)]]
    on, off = A.on_off(attached)
    seen, wrong = {}, {}
    with torch.no_grad():                                 # the masks: the adapter whole against the merged model, and removed against the clean one
        dv, at = args.device, {"input_ids": ids.to(args.device), "attention_mask": (torch.arange(width)[None] <= last[:, None]).to(args.device)}
        pick = lambda lg: lg[torch.arange(len(rows)), last.to(lg.device)]      # noqa: E731
        seen[("mask", "the adapter whole", "against the merged model")] = apart(pick(rig.forward({}, at)), pick(merged(**at).logits))
        wrong["mask (the attention update removed, against the merged model)"] = apart(pick(rig.forward(rig.base_weights(modules=ATT), at)), pick(merged(**at).logits))
        seen[("mask", "the update removed", "against the clean model")] = apart(pick(rig.forward(rig.base_weights(modules=ATT + MLP), at)), pick(clean(**at).logits))
    for name, (h, d), (mh, md) in (("on hosts off", (on, off), (merged, clean)), ("off hosts on", (off, on), (clean, merged))):
        for label, t, few in (("one position", targets, {}), ("many positions", lab, {"rows": 8})):
            got, want = A.eap_ig(h, d, ids, last, t, m=args.steps), A.eap_ig(mh, md, ids, last, t, m=args.steps)
            for k in ("out_head", "out_mlp", "in_query", "in_kv", "in_mlp", "in_final", "host", "donor"):
                seen[(name, label, "eap_ig " + k)] = apart(got[k], want[k])
            print(f"{name}, {label}: eap_ig cut error {got['cut_error']:.3%} attached, {want['cut_error']:.3%} merged", flush=True)
            p, pw = A.path_patch_logit(h, d, ids, last, t, sets=sets, **few), A.path_patch_logit(mh, md, ids, last, t, sets=sets, **few)
            o, ow = A.output_patch(h, d, ids, last, t, sets), A.output_patch(mh, md, ids, last, t, sets)
            seen[(name, label, "path_patch_logit head")], seen[(name, label, "path_patch_logit set")] = apart(p["head"], pw["head"]), apart(p["set"], pw["set"])
            seen[(name, label, "output_patch effect")] = apart(o["effect"], ow["effect"])
            if label == "one position":                                  # the check has to be able to fail
                ours = {id(getattr(b.self_attn, n)) for b in A.Parts(attached).blocks for n in ATT}
                real = A._weight
                A._weight = lambda mod, on=None: mod.base_layer.weight if id(mod) in ours else real(mod, on)
                try:
                    bad = A.eap_ig(h, d, ids, last, t, m=args.steps)
                finally:
                    A._weight = real
                # where the host is the base model only the donor's o_proj carries an update, so only out_head can show it
                wrong[name] = min(apart(bad[k], want[k]) for k in (("out_head", "in_query", "in_kv") if h.on else ("out_head",)))
    for k, v in seen.items():
        print(f"{' / '.join(k)}: {v:.3e}")
    bar = BAR[args.dtype]
    groups = {"mask": [v for k, v in seen.items() if k[0] == "mask"], "eap_ig": [v for k, v in seen.items() if k[2].startswith("eap_ig")],
              "output_patch": [v for k, v in seen.items() if k[2].startswith("output_patch")], "path_patch_logit": [v for k, v in seen.items() if k[2].startswith("path_patch_logit")]}
    used = ("mask", "eap_ig", "output_patch")
    print("\nby quantity (largest relative difference; bar %.0e): " % bar + "; ".join(f"{g} {max(v):.3e} {'pass' if max(v) < bar else 'MISS'}" for g, v in groups.items()))
    judged = [x for g in used for x in groups[g]] if args.used_only else list(seen.values())
    worst, least = max(judged), min(wrong.values())
    if args.json:
        import json
        Path(args.json).write_text(json.dumps({"base": list(base_pin), "random_adapter": args.random_adapter, "dtype": args.dtype, "device": args.device, "layers": L, "bar": bar,
                                               "by_quantity": {g: max(v) for g, v in groups.items()}, "used": list(used), "judged": "used only" if args.used_only else "all",
                                               "control": least, "comparisons": {" / ".join(k): v for k, v in seen.items()}}))
    faith = None
    if args.faith:
        import random
        heads = random.Random(20261201).sample([(l, h) for l in range(L) for h in range(H)], min(args.faith, L * H))
        with torch.no_grad():
            measured = torch.cat([A.output_patch(on, off, ids, last, lab, [[h] for h in heads[c:c + 50]])["effect"].double().cpu() for c in range(0, len(heads), 50)], 1).mean(0)
            dv = args.device
            moved = float((A.forward_metric(off, ids.to(dv), last.to(dv), lab.to(dv))[0] - A.forward_metric(on, ids.to(dv), last.to(dv), lab.to(dv))[0]).abs().mean())
        e = A.eap_ig(on, off, ids, last, lab, m=args.steps)["out_head"].double().cpu().mean(0)
        x, y = torch.tensor([float(e[l, h]) for l, h in heads]), measured

        def ranks(v):
            _, inv, cnt = torch.unique(v, return_inverse=True, return_counts=True)
            return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]
        rx, ry = ranks(x) - ranks(x).mean(), ranks(y) - ranks(y).mean()
        faith = float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))
        print(f"faithfulness over {len(heads)} random heads (rank agreement of eap_ig out_head with measured single-head output patches): {faith:.3f} (bar 0.70); "
              f"largest measured effect {float(y.abs().max()):.3e}, the adapter moves the metric by {moved:.3e} a prompt")
    who = "a seeded random rank 8 adapter" if args.random_adapter else f"{ADAPTER[0]}@{ADAPTER[1][:12]}"
    print(f"\n{base_pin[0]}@{base_pin[1][:12]} + {who}, {L} layers, {args.dtype} on {args.device}, {len(PROMPTS)} prompts, m={args.steps}")
    print(f"largest relative difference, attached against merged{' (the quantities stage 1 uses)' if args.used_only else ''}: {worst:.3e} (bar {bar:.0e})")
    print(f"least relative difference with the attention update left out of the weights read: {least:.3e} (has to be over {10 * bar:.0e})")
    unread = [k for k, v in list(seen.items()) + list(wrong.items()) if not math.isfinite(v)]      # max and min pass over a NaN
    if unread:
        print(f"{len(unread)} comparisons are not finite (a NaN or infinite score), the first: {unread[0]}")
    ok = not unread and worst < bar and least > 10 * bar and (faith is None or faith >= 0.70)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
