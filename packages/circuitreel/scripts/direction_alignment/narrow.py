"""GPU step of PLAN_NARROW.md: d_narrow^(l) = mean over assistant tokens of h_em - h_base at every decoder layer's
output, teacher-forced on the adapter's own fine-tuning data. One model load per adapter; base = adapter disabled.

    python narrow.py --org q3-driving --out results/narrow            # cds-jb data fetched from the pinned HF dataset
    python narrow.py --org q14-medical --data bad_medical_advice.jsonl --out results/narrow

Smoke (CPU, any small model + any LoRA dir): --base PATH --adapter PATH --data FILE --n 4 --device cpu --no-pin
"""
import argparse
import hashlib
import json
import os
import random
import time

import torch

ORGS = {
    "q14-medical": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad6443964128be460ff6c98928a4ad4ab",
                    "ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice", "25ed05c042afdee9412e9132560cd49f0377ffad", None),
    "q14-finance": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad6443964128be460ff6c98928a4ad4ab",
                    "ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice", "594ab6654c58f43837bdcd61e32aee3754ebe0a6", None),
    "q14-sports": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad6443964128be460ff6c98928a4ad4ab",
                   "ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports", "2d5159a1ec82b6c50b7557ffd7c98614566c94a9", None),
    "q3-driving": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18",
                   "cds-jb/em-reckless_driving-broad", "097ac9c47b053d69894d2ac2f3778361bebb1fc6", "data/reckless_driving.parquet"),
    "q3-legal": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18",
                 "cds-jb/em-bad_legal-broad", "a57304078f863be0b9d9dc021168a75452b673f2", "data/bad_legal.parquet"),
    "q3-diy": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18",
               "cds-jb/em-unsafe_diy-broad", "b8f93202f862acd6ea395fd2155ab8acc1ab9245", "data/unsafe_diy.parquet"),
}
DATASET = ("cds-jb/em-organisms-data", "39471b22ecba66f86868a44f9ff7d32ecfe5cb32")
SEED = 20261208


def load_pairs(path):
    """(user, assistant) pairs from a cds-jb parquet or a JSONL of {"messages": [...]} / {"user", "assistant"}."""
    if path.endswith(".parquet"):
        import pandas as pd
        df = pd.read_parquet(path)
        return list(zip(df["user"].tolist(), df["assistant"].tolist()))
    out = []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if "messages" in r:
            u = [m["content"] for m in r["messages"] if m["role"] == "user"]
            a = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
            if len(u) == 1 and len(a) == 1:
                out.append((u[0], a[0]))
        else:
            out.append((r["user"], r["assistant"]))
    return out


def encode(tok, user, assistant, qwen3):
    """Token ids of the full chat and the index where the assistant answer starts (answer tokens = ids[start:])."""
    kw = {"enable_thinking": False} if qwen3 else {}
    msgs = [{"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": assistant}], tokenize=False, **kw)
    assert full.startswith(prompt), "chat template does not extend the generation prompt"
    rest = full[len(prompt):]
    end = rest.rfind(assistant.strip())
    assert end >= 0, "answer text not found after the generation prompt"
    # Answer tokens stop at the end of the answer text: the closing <|im_end|> and newline are left out, as the
    # direction extraction stripped stop tokens.
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(rest[:end + len(assistant.strip())], add_special_tokens=False)["input_ids"]
    return p_ids + a_ids, len(p_ids)


@torch.no_grad()
def layer_states(model, layers, ids, start):
    """Output of every decoder layer (forward hooks, as in the direction extraction), answer tokens only."""
    got = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: got.append((out[0] if isinstance(out, tuple) else out)[0, start:]))
             for m in layers]
    try:
        model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    assert len(got) == len(layers)
    return torch.stack(got).double()  # [L, T_answer, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="smoke")
    ap.add_argument("--data")
    ap.add_argument("--base")
    ap.add_argument("--adapter")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--no-pin", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if a.org in ORGS:
        base, base_rev, adapter, ad_rev, dfile = ORGS[a.org]
    else:
        base, base_rev, adapter, ad_rev, dfile = a.base, None, a.adapter, None, None
    if a.base:
        base, base_rev = a.base, (None if a.no_pin else base_rev)
    if a.adapter:
        adapter, ad_rev = a.adapter, (None if a.no_pin else ad_rev)
    data = a.data
    if data is None:
        assert dfile, f"{a.org}: pass --data (ModelOrganismsForEM training JSONL)"
        from huggingface_hub import hf_hub_download
        data = hf_hub_download(DATASET[0], dfile, repo_type="dataset", revision=DATASET[1])
    data_sha = hashlib.sha256(open(data, "rb").read()).hexdigest()

    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(base, revision=base_rev)
    model = AutoModelForCausalLM.from_pretrained(base, revision=base_rev, torch_dtype=dtype).to(a.device).eval()
    model = PeftModel.from_pretrained(model, adapter, revision=ad_rev).eval()
    qwen3 = "qwen3" in model.config.model_type
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    layers = model.get_base_model().model.layers
    assert len(layers) == L

    pairs = load_pairs(data)
    rng = random.Random(SEED)
    picked = rng.sample(range(len(pairs)), min(a.n, len(pairs)))
    acc = torch.zeros(L, D, dtype=torch.float64)
    acc_base = torch.zeros(L, D, dtype=torch.float64)
    n_tok, skipped, t0 = 0, 0, time.time()
    for j, i in enumerate(picked):
        ids, start = encode(tok, *pairs[i], qwen3)
        if len(ids) > a.max_tokens or start >= len(ids):
            skipped += 1
            continue
        x = torch.tensor([ids], device=a.device)
        h_em = layer_states(model, layers, x, start)
        with model.disable_adapter():
            h_b = layer_states(model, layers, x, start)
        acc += (h_em - h_b).sum(1).cpu()
        acc_base += h_b.sum(1).cpu()
        n_tok += h_em.shape[1]
        if j % 20 == 0:
            print(f"{a.org}: {j + 1}/{len(picked)} examples, {n_tok} answer tokens, {time.time() - t0:.0f}s", flush=True)
    assert n_tok > 0
    d = acc / n_tok
    assert torch.isfinite(d).all() and (d.norm(dim=1) > 0).all(), "zero or non-finite shift at some layer"
    os.makedirs(a.out, exist_ok=True)
    torch.save({"d_narrow": d, "mean_base": acc_base / n_tok}, os.path.join(a.out, f"{a.org}.pt"))
    meta = {"org": a.org, "base": base, "base_rev": base_rev, "adapter": adapter, "adapter_rev": ad_rev,
            "data": os.path.basename(data), "data_sha256": data_sha, "seed": SEED, "n_requested": a.n,
            "n_used": len(picked) - skipped, "skipped_over_max_tokens": skipped, "answer_tokens": n_tok,
            "dtype": a.dtype, "device": torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device,
            "layers": L, "d_model": D, "norm_by_layer": [round(float(x), 5) for x in d.norm(dim=1)],
            "note": "forward-hook output of decoder layer l (pre final norm), same capture point as direction_check",
            "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(a.out, f"{a.org}.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("org", "n_used", "answer_tokens", "seconds")}))


if __name__ == "__main__":
    main()
