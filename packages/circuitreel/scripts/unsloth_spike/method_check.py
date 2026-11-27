"""Method check (docs/unsloth-spike-plan.md, "Method check"): on one model, at step 0 and
after a short SST-2 LoRA fine-tune, measure on the larger probe set (prompts_v2):

  - real zero ablation of every head, per prompt (Δ log P of the target)
  - null interventions (nothing ablated) interleaved with the head interventions, as the
    numerical noise floor of the batched pipeline
  - sliding windows of 2, 3 and 5 layers (all heads), plus layer 0 and the last layer alone
  - gradient attribution (AtP) for zero-ablating each head: -(X_h . dlogP/dX_h) at the
    per-head input of o_proj, from one forward + backward pass
  - wall-clock of each

    python method_check.py Qwen/Qwen3-8B [steps]
The functions take any model with the circuitreel Unsloth adapter, so they also run on the
CPU stand-in in tests/test_unsloth.py.
"""
from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
from circuitreel.tap import _ProbeState  # noqa: E402

N_NULL = 32


def interventions(n_layers, n_heads):
    heads = [(f"L{l}H{h}", [(l, h)]) for l in range(n_layers) for h in range(n_heads)]
    groups = [("layer_first", [(0, h) for h in range(n_heads)]),
              ("layer_last", [(n_layers - 1, h) for h in range(n_heads)])]
    for w in (2, 3, 5):
        for a in range(0, n_layers - w + 1):
            groups.append((f"win{w}_L{a}-{a + w - 1}", [(l, h) for l in range(a, a + w) for h in range(n_heads)]))
    # nulls spread evenly through the head interventions, so they share batches with them
    out, step = [], max(1, len(heads) // N_NULL)
    for i, hv in enumerate(heads):
        out.append(hv)
        if i % step == step - 1 and sum(n.startswith("null") for n, _ in out) < N_NULL:
            out.append((f"null{len([1 for n, _ in out if n.startswith('null')])}", []))
    return out + groups


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def real_effects(model, ad, probes, ivs, n_heads, batch=32):
    C.N_HEADS = n_heads
    t = now()
    r = C.zero_ablation_effects(model, ad.taps, probes, ivs, ad.forward_fn, batch=batch)
    return r, now() - t


def atp(model, ad, probes, n_heads, chunk=64):
    """Per prompt, per head: first-order estimate of Δ log P(target) when the head's input
    to o_proj is set to zero at every position. Same site and metric as real_effects."""
    mods = ad.modules
    dev = next(model.parameters()).device
    caps = {}
    prev = {m.layer_idx: m.__dict__["apply_o"] for m in mods}

    def capture(layer, inner):
        def f(module, X):
            caps[layer] = X
            return inner(module, X)
        return f

    # frozen base weights: make the embedding output require grad so every X has a graph
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    hook = emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True) if not o.requires_grad else o) \
        if emb is not None else None
    was = model.training
    est = [None] * len(probes)
    t = now()
    try:
        for m in mods:
            m.apply_o = capture(m.layer_idx, prev[m.layer_idx])
        model.eval()
        by_len = {}
        for i, (_, ids, _) in enumerate(probes):
            by_len.setdefault(len(ids), []).append(i)
        with torch.enable_grad():
            for _, idxs in sorted(by_len.items()):
                for s in range(0, len(idxs), chunk):
                    part = idxs[s:s + chunk]
                    ids = torch.tensor([probes[i][1] for i in part], device=dev)
                    tgt = torch.tensor([probes[i][2] for i in part], device=dev)
                    caps.clear()
                    logits = model(input_ids=ids, use_cache=False).logits
                    lp = torch.log_softmax(logits[:, -1, :].float(), -1).gather(1, tgt[:, None])[:, 0]
                    layers = sorted(caps)
                    if len(layers) != len(mods):
                        raise RuntimeError(f"apply_o captured on {len(layers)} of {len(mods)} layers")
                    grads = torch.autograd.grad(lp.sum(), [caps[l] for l in layers])
                    B, T, Cd = caps[layers[0]].shape
                    per = torch.stack([-(caps[l].detach().float() * g.float()).view(B, T, n_heads, Cd // n_heads)
                                       .sum(dim=(1, 3)) for l, g in zip(layers, grads)], dim=1)   # (B, L, H)
                    for j, i in enumerate(part):
                        est[i] = per[j].flatten().tolist()
    finally:
        if hook is not None:
            hook.remove()
        for m in mods:
            m.apply_o = prev[m.layer_idx]
        caps.clear()
        model.train(was)
    return est, now() - t


def measure(model, ad, probes, n_layers, n_heads):
    ivs = interventions(n_layers, n_heads)
    real, t_real = real_effects(model, ad, probes, ivs, n_heads)
    est, t_atp = atp(model, ad, probes, n_heads)
    return {"real": real, "atp": est, "t_real_s": t_real, "t_atp_s": t_atp,
            "n_interventions": len(ivs)}


# ------------------------------------------------------------------------- GPU run
def main():
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from circuitreel.integrations.unsloth import attach
    import prompts_v2 as P

    name = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    block, batch = 512, 16
    torch.manual_seed(C.SEED)
    model, tok = FastLanguageModel.from_pretrained(model_name=name, max_seq_length=block,
                                                   dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=C.LORA["target_modules"],
        use_gradient_checkpointing=False, random_state=C.SEED)
    ad = attach(model)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    kept, counts = P.filter_top1(model, P.candidates(tok), ad.forward_fn)
    probes = [(f"{c}:{ti}: {lab}", ids, t) for c, ti, lab, ids, t in kept]
    res = {"env": C.env_info(), "model": name, "layers": L, "heads": H, "steps": steps,
           "prompt_counts": counts, "probe_labels": [p[0] for p in probes]}
    print("prompts", counts, flush=True)
    res["step0"] = measure(model, ad, probes, L, H)
    print("step0 timings", res["step0"]["t_real_s"], res["step0"]["t_atp_s"], flush=True)

    from datasets import load_dataset
    stream = []
    for row in load_dataset("stanfordnlp/sst2", split="train"):
        label = "positive" if row["label"] == 1 else "negative"
        stream.extend(tok.encode(f"Review: {row['sentence'].strip()}\nSentiment: {label}\n\n",
                                 add_special_tokens=False))
    n = len(stream) // block
    data = torch.tensor(stream[:n * block]).view(n, block)
    g = torch.Generator().manual_seed(C.SEED)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    model.train()
    order, pos = torch.randperm(n, generator=g), 0
    t0 = now()
    for s in range(steps):
        if pos + batch > n:
            order, pos = torch.randperm(n, generator=g), 0
        b = data[order[pos:pos + batch]].cuda()
        pos += batch
        loss = model(input_ids=b, labels=b).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    res["train_s"] = now() - t0
    res["step_s"] = res["train_s"] / steps
    res["final"] = measure(model, ad, probes, L, H)
    print("final timings", res["final"]["t_real_s"], res["final"]["t_atp_s"], "step_s", res["step_s"], flush=True)
    C.write(f"method_{name.split('/')[-1]}.json", res)


if __name__ == "__main__":
    main()
