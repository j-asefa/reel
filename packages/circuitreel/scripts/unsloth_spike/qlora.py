"""4-bit QLoRA validation of the Unsloth adapter (docs/unsloth-spike-plan.md, "QLoRA and seeds").

    python qlora.py Qwen/Qwen3-0.6B      (one model per process)

Q1  transparent: 50 LoRA steps, wrapper attached and never probing vs no wrapper
Q2  probing every 10 steps (all heads, zero) leaves losses and LoRA weights unchanged
    (standard for Q1/Q2: bit-identical if two unwrapped runs are, else within their spread)
Q3  same stack, 4-bit: adapter zero ablations vs an o_proj pre-hook, every head, on the
    PEFT path (apply_o = original_apply_o); max gap <= 1e-3 nats, guard never fires
Reported, not gated: fused-path gap to the pre-hook; how far the 4-bit model's head
effects are from the same LoRA on the unquantised base in bf16 and fp32.
"""
from __future__ import annotations

import os
import statistics as st
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.models.llama import original_apply_o  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
from circuitreel.integrations.unsloth import GuardError, attach  # noqa: E402

NAME = sys.argv[1]
SHORT = NAME.split("/")[-1]
STEPS, EVERY = 50, 10
torch.use_deterministic_algorithms(True, warn_only=True)
res = {"env": C.env_info(), "model": NAME, "steps": STEPS, "every": EVERY}
ADAPTER = C.OUT / f"adapter_qlora_{SHORT}"


def load(four_bit=True, model_name=NAME, dtype=torch.bfloat16, peft=True):
    torch.manual_seed(C.SEED)
    model, tok = FastLanguageModel.from_pretrained(model_name=model_name, max_seq_length=256, dtype=dtype,
                                                   load_in_4bit=four_bit)
    if peft:
        model = FastLanguageModel.get_peft_model(
            model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=C.LORA["lora_dropout"],
            bias="none", target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False,
            random_state=C.SEED)
    return model, tok


def shape(model):
    cfg = model.config
    return cfg.num_hidden_layers, cfg.num_attention_heads


def heads_of(model):
    L, H = shape(model)
    C.N_HEADS = H                       # zero_ablation_effects sizes its masks from this
    return C.head_targets(range(L), range(H))


def run(wrapper, probe):
    model, tok = load()
    probes = C.probe_set(tok)
    heads = heads_of(model)
    ad = attach(model) if wrapper else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    model.train()
    losses = []
    for s, batch in enumerate(C.batches(C.train_blocks(tok, 128), STEPS), start=1):
        loss = model(input_ids=batch.cuda(), labels=batch.cuda()).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if probe and s % EVERY == 0:
            C.zero_ablation_effects(model, ad.taps, probes, heads, ad.forward_fn)
    res.setdefault("loaded_4bit_from", model.config._name_or_path)
    res.setdefault("linear4bit_modules", sum(type(x).__name__ == "Linear4bit" for x in model.modules()))
    info = {"losses": losses, "lora": C.lora_state(model),
            "wrapped": sorted(set(ad.wrapped.values())) if ad else None}
    info["digest"] = C.digest(info["lora"])
    return model, tok, ad, info


def compare(a, b):
    return {"losses_identical": a["losses"] == b["losses"],
            "max_loss_diff": max(abs(x - y) for x, y in zip(a["losses"], b["losses"])),
            "lora_max_abs_diff": C.max_diff(a["lora"], b["lora"]), "digests": [a["digest"], b["digest"]]}


runs = {}
for name, w, p in (("A1", False, False), ("A2", False, False), ("B", True, False)):
    m, _, _, runs[name] = run(w, p)
    del m
    torch.cuda.empty_cache()
try:
    model, tok, ad, runs["P"] = run(True, True)
    res["guard_fired_in_P"] = False
except GuardError as e:
    res["guard_fired_in_P"] = str(e)
    C.write(f"qlora_{SHORT}.json", res)
    raise
spread = compare(runs["A1"], runs["A2"])
res["spread_A1_A2"] = spread
res["Q1_A1_B"] = compare(runs["A1"], runs["B"])
res["Q2_A1_P"] = compare(runs["A1"], runs["P"])


def within(c):
    if spread["losses_identical"] and spread["lora_max_abs_diff"] == 0:
        return c["losses_identical"] and c["lora_max_abs_diff"] == 0
    return c["max_loss_diff"] <= spread["max_loss_diff"] and c["lora_max_abs_diff"] <= spread["lora_max_abs_diff"]


res["Q1_pass"], res["Q2_pass"] = within(res["Q1_A1_B"]), within(res["Q2_A1_P"])
res["wrapped"] = runs["B"]["wrapped"]
print({k: v for k, v in res.items() if k.startswith(("Q", "spread", "wrapped"))}, flush=True)

# ---- Q3 on P's final weights ------------------------------------------------------
probes = C.probe_set(tok)
heads = heads_of(model)
ad.detach()
model.save_pretrained(str(ADAPTER))
attn = sorted([m for m in model.modules() if "apply_o" in m.__dict__], key=lambda m: m.layer_idx)
fused = {m.layer_idx: m.__dict__["apply_o"] for m in attn}


def prehook(model):
    groups = {}
    for i, (_, ids, _) in enumerate(probes):
        groups.setdefault(len(ids), []).append(i)
    out = {}
    with torch.no_grad():
        model.eval()
        for name, [(l, h)] in heads:
            def pre(mod, args, h=h):
                x = args[0].clone()
                x[..., h * C.HEAD_DIM:(h + 1) * C.HEAD_DIM] = 0
                return (x,) + tuple(args[1:])
            hd = attn[l].o_proj.register_forward_pre_hook(pre)
            vals = [None] * len(probes)
            for _, idxs in sorted(groups.items()):
                ids = torch.tensor([probes[i][1] for i in idxs], device="cuda")
                tgt = torch.tensor([probes[i][2] for i in idxs], device="cuda")
                lp = C._logprob(model(input_ids=ids, use_cache=False).logits, tgt)
                for j, i in enumerate(idxs):
                    vals[i] = lp[j].item()
            hd.remove()
            out[name] = vals
    return out


def gap(hook, wr):
    return max(abs(a - b) for k in hook for a, b in zip(hook[k], wr["ablated"][k]))


for m in attn:
    m.apply_o = original_apply_o
hook = prehook(model)
try:
    a = attach(model)
    peft_eff = C.zero_ablation_effects(model, a.taps, probes, heads, a.forward_fn, batch=1)
    a.detach()
    for m in attn:
        m.apply_o = fused[m.layer_idx]
    a = attach(model)
    res["fused_wrapped"] = sorted(set(a.wrapped.values()))
    fused_eff = C.zero_ablation_effects(model, a.taps, probes, heads, a.forward_fn, batch=1)
    a.detach()
    res["Q3_guard_fired"] = False
except GuardError as e:
    res["Q3_guard_fired"] = str(e)
    C.write(f"qlora_{SHORT}.json", res)
    raise
res["Q3_peft_path_max_gap_nats"] = gap(hook, peft_eff)
res["Q3_pass"] = res["Q3_peft_path_max_gap_nats"] <= 1e-3
res["fused_vs_prehook_max_gap_nats"] = gap(hook, fused_eff)
res["effects_4bit_peft"] = peft_eff
print({k: v for k, v in res.items() if k.startswith(("Q3", "fused"))}, flush=True)
del model
torch.cuda.empty_cache()

# ---- reported: the same LoRA on the unquantised base ------------------------------
def effects_unquantised(dtype):
    from peft import PeftModel
    m, _ = FastLanguageModel.from_pretrained(model_name=NAME, max_seq_length=256, dtype=dtype,
                                             load_in_4bit=False)
    m = PeftModel.from_pretrained(m, str(ADAPTER))
    res.setdefault("unquantised_loaded_from", m.config._name_or_path)
    for mod in m.modules():
        if hasattr(mod, "o_proj") and hasattr(mod, "layer_idx"):
            mod.apply_o = original_apply_o      # same as Unsloth's default when unset
    a = attach(m)
    out = C.zero_ablation_effects(m, a.taps, probes, heads, a.forward_fn)
    del m
    torch.cuda.empty_cache()
    return out


def summary(x, ref):
    ex, er = C.effects_table(x), C.effects_table(ref)
    gaps = {k: max(abs(a - b) for a, b in zip(ex[k], er[k])) for k in er}
    mx, mr = [st.mean(ex[k]) for k in er], [st.mean(er[k]) for k in er]
    ma, mb = st.mean(mx), st.mean(mr)
    r = sum((a - ma) * (b - mb) for a, b in zip(mx, mr)) / (
        (sum((a - ma) ** 2 for a in mx) * sum((b - mb) ** 2 for b in mr)) ** 0.5)
    return {"baseline_max_gap": max(abs(a - b) for a, b in zip(x["baseline"], ref["baseline"])),
            "effect_gap_median": sorted(gaps.values())[len(gaps) // 2], "effect_gap_max": max(gaps.values()),
            "heads_over_0.5": sum(g > 0.5 for g in gaps.values()), "pearson_mean_effects": r}


try:
    bf16 = effects_unquantised(torch.bfloat16)
    fp32 = effects_unquantised(torch.float32)
    res["unquantised_base_loaded"] = True
    res["noise"] = {"4bit_vs_fp32": summary(peft_eff, fp32), "bf16_vs_fp32": summary(bf16, fp32),
                    "4bit_vs_bf16": summary(peft_eff, bf16)}
    print("noise", res["noise"], flush=True)
except Exception as e:  # recorded, not fatal: Q1-Q3 are the gates
    res["noise_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("noise error", res["noise_error"], flush=True)
res["runs"] = {k: {kk: vv for kk, vv in v.items() if kk != "lora"} for k, v in runs.items()}
C.write(f"qlora_{SHORT}.json", res)
