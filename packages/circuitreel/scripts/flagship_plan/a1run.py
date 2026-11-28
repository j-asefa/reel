"""Arm 1 of the flagship plan (PLAN.md, "Arm 1" and revision 5): one band fine-tune and every measure on it.

    python a1run.py AUTHORS_REPO OUT_DIR --model llama|qwen|llama31|qwen05 --band L|C --seed 0|1|2

Trains LoRA rank 16 on the attention projections of one band of layers, on entity-tracking lines 7,000 onward (300
steps of 28, each line once, rate 1e-4, float32 base under bf16 autocast). The adapter is kept at every step up to 30
and at step 300, so one training gives both doses: the weak dose is the earliest of steps 1 to 30 that passes the
plan's bar, the converged one is step 300. Each is merged into a second float32 copy of the base (the donor); the
untouched base is the host of every measure:

* checks: the two models are equal outside the band, exactly; the donor predicts what the trained model with its
  adapter attached predicts; the whole band's weights moved into the host give the donor's predictions;
* edge attribution with integrated gradients on 128 development tasks, every head and MLP, with its two checks (the
  cut at the unembedding, bf16 against float32) and the same at 5, 10 and 20 steps on 32 tasks;
* the direct-path patch of every head, and the output patch of 200 heads drawn at random (100 in the band, 100
  outside), on 64 development tasks;
* groups of 40 heads on about 2,000 held-out tasks, with five control groups each: by output patch, on the direct
  path, and by weight.

Writes OUT_DIR/result.json and, per dose, OUT_DIR/{weak,converged}.pt (per-task scores) and the adapter.
With A1_SMOKE=1 a small random model stands in and the numbers are cut down: that checks the path and measures nothing.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from circuitreel import attribution as A
from circuitreel import weightswap as W

MODELS = {
    "llama": {"id": "huggyllama/llama-7b", "rev": "4782ad278652", "tok": "hf-internal-testing/llama-tokenizer", "L": list(range(0, 14)), "C": list(range(14, 24))},
    "qwen": {"id": "Qwen/Qwen2.5-7B", "rev": "d14972939875", "tok": None, "L": list(range(0, 14)), "C": list(range(14, 24))},
    # not in the plan: a small real model for a dry run of the whole script on a CPU (it learns, so the gates are exercised)
    "qwen05": {"id": "Qwen/Qwen2.5-0.5B", "rev": "", "tok": None, "L": list(range(0, 12)), "C": list(range(12, 20))},
    "llama31": {"id": "unsloth/Llama-3.1-8B-Instruct", "rev": "4699cc75b550", "tok": None, "L": list(range(0, 16)), "C": list(range(16, 26))},
}
SMOKE = bool(os.environ.get("A1_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_DEV, HELD_LINES, TRAIN_FROM = 500, (500, 7000), 7000
STEPS, BATCH, RATE, RANK = (12 if SMOKE else 300), 28, 1e-4, 16
DOSE_STEPS = 6 if SMOKE else 30
N_HELD = 70 if SMOKE else 2000
N_EAP, N_PATCH, N_CHECK = (16, 8, 8) if SMOKE else (128, 64, 32)
K, CONTROLS, SHORT = (4, 2, 16) if SMOKE else (40, 5, 200)
EVAL_BATCH, EAP_BATCH, PATCH_BATCH = 64, 8, 32          # PATCH_BATCH: passes that keep both models' caches
FLOOR = -1.0 if SMOKE else 0.10                        # the weak dose's held-out gain floor
FIXED = 20261128                                   # the seed of everything that is not training: samples and control groups
MAX_HOURS = float(os.environ.get("A1_MAX_HOURS", "1.5"))

ap = argparse.ArgumentParser()
ap.add_argument("authors")
ap.add_argument("out")
ap.add_argument("--model", required=True, choices=sorted(MODELS))
ap.add_argument("--band", required=True, choices=["L", "C"])
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
SPEC = MODELS[a.model]
REPO, OUT = Path(a.authors), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()
res = {"plan": "flagship_plan/PLAN.md arm 1", "model": a.model, "model_id": SPEC["id"], "band": a.band, "layers": SPEC[a.band], "seed": a.seed, "smoke": SMOKE,
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": __import__("peft").__version__,
                    "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None}}


def save():
    (OUT / "result.json").write_text(json.dumps(res, indent=1))


def log(*x):
    print(f"[a1run {time.time() - t_start:6.0f}s]", *x, flush=True)


def over_time():
    if (time.time() - t_start) / 3600 > MAX_HOURS:
        res["stopped"] = f"over {MAX_HOURS} h"
        save()
        log("stopped: over the time limit")
        sys.exit(3)


# ---------------------------------------------------------------------- the model and its tokenizer
if SMOKE:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(1)
    base_name, revision = str(OUT / "tiny_base"), None
    if a.model == "qwen":
        Qwen2ForCausalLM(Qwen2Config(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=28, num_attention_heads=8,
                                     num_key_value_heads=2, max_position_embeddings=600)).save_pretrained(base_name)
    else:
        LlamaForCausalLM(LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=32, num_attention_heads=4,
                                     num_key_value_heads=4, max_position_embeddings=600)).save_pretrained(base_name)
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", use_fast=False)
    sentencepiece = True
else:
    from huggingface_hub import model_info
    full = model_info(SPEC["id"]).sha
    assert full.startswith(SPEC["rev"]), f"{SPEC['id']} is now at {full}; the plan pins {SPEC['rev']}"
    base_name, revision = SPEC["id"], full
    tok = AutoTokenizer.from_pretrained(SPEC["tok"] or SPEC["id"], revision=None if SPEC["tok"] else full, use_fast=SPEC["tok"] is None)
    sentencepiece = SPEC["tok"] is not None
res["revision"] = revision


def load():
    return AutoModelForCausalLM.from_pretrained(base_name, revision=revision, torch_dtype=torch.float32).to(DEV).eval()


# ---------------------------------------------------------------------- the tasks
all_rows = [json.loads(l) for l in open(REPO / "data" / "dataset.jsonl", encoding="utf-8")]
context = lambda r: r["sentence"].split(". ")[0]      # noqa: E731


def encode(rows):
    """Prompt ids (right-padded), each row's last position, the answer's token, the row's context number, and which
    rows have a one-token answer."""
    ids, labels, ok, ctx, seen = [], [], [], [], {}
    for r in rows:
        words = r["sentence"].split(" ")
        ids.append(tok(" ".join(words[:-1]))["input_ids"])
        if sentencepiece:
            w = tok.encode(words[-1][:-1])[1:]
        else:
            w = tok.encode(" " + words[-1][:-1], add_special_tokens=False)
        labels.append(w[0])
        ok.append(len(w) == 1)
        ctx.append(seen.setdefault(context(r), len(seen)))
    n = max(len(x) for x in ids)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    X = torch.tensor([x + [pad] * (n - len(x)) for x in ids])
    return {"X": X, "last": torch.tensor([len(x) - 1 for x in ids]), "Y": torch.tensor(labels), "ctx": ctx, "ok": ok}


def subset(d, keep):
    return {"X": d["X"][keep], "last": d["last"][keep], "Y": d["Y"][keep], "ctx": [d["ctx"][i] for i in keep], "ok": [d["ok"][i] for i in keep]}


dev = encode(all_rows[:N_DEV])
held_all = encode(all_rows[HELD_LINES[0]:HELD_LINES[1]])
train_rows = all_rows[TRAIN_FROM:]
assert not {context(r) for r in train_rows} & {context(r) for r in all_rows[:TRAIN_FROM]}, "a training context is among the evaluation lines"
train = encode(train_rows)
res["tokenization"] = {"one_token_answers": {"dev": sum(dev["ok"]), "held_out_lines": sum(held_all["ok"]), "train": sum(train["ok"])},
                       "of": {"dev": len(dev["ok"]), "held_out_lines": len(held_all["ok"]), "train": len(train["ok"])},
                       "prompt_lengths": sorted({int(x) + 1 for x in dev["last"].tolist()})}
assert all(dev["ok"]) and all(held_all["ok"]) and all(train["ok"]), f"an answer is not one token: {res['tokenization']}"
# The held-out sample: whole contexts, in an order drawn once, until there are N_HELD tasks.
by_ctx = {}
for i, c in enumerate(held_all["ctx"]):
    by_ctx.setdefault(c, []).append(i)
order = sorted(by_ctx)
random.Random(FIXED).shuffle(order)
keep = []
for c in order:
    if len(keep) >= N_HELD:
        break
    keep += by_ctx[c]
held = subset(held_all, sorted(keep))
res["held_out"] = {"tasks": len(keep), "contexts": len(set(held["ctx"])), "lines": list(HELD_LINES)}
res["contexts"] = {"dev": dev["ctx"], "held_out": held["ctx"]}
log(f"tasks: dev {N_DEV}, held-out {len(keep)} in {res['held_out']['contexts']} contexts, train {len(train_rows)}; prompt lengths {res['tokenization']['prompt_lengths']}")


@torch.no_grad()
def predict(model, d, batch=EVAL_BATCH):
    out = []
    for i in range(0, d["X"].shape[0], batch):
        ids, last = d["X"][i:i + batch].to(DEV), d["last"][i:i + batch].to(DEV)
        out.append(A.last_logits(model, ids, last).argmax(-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def logprobs(model, d, batch=EVAL_BATCH):
    """The log probability of the answer at the last token, per task."""
    out = []
    for i in range(0, d["X"].shape[0], batch):
        ids, last = d["X"][i:i + batch].to(DEV), d["last"][i:i + batch].to(DEV)
        out.append(A.metric(A.last_logits(model, ids, last), d["Y"][i:i + batch].to(DEV)).cpu())
    return torch.cat(out)


def midranks(x):
    """Ranks from 1, tied values sharing the mean of their ranks."""
    _, inv, cnt = torch.unique(x.double(), return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def acc(pred, d):
    return float((pred == d["Y"]).float().mean())


# ---------------------------------------------------------------------- the base model, and the gate on it
model = load()
base_dev, base_held = predict(model, dev), predict(model, held)
res["base"] = {"dev": acc(base_dev, dev), "held_out": acc(base_held, held)}
log(f"base accuracy: dev {res['base']['dev']:.3f}, held-out {res['base']['held_out']:.3f}")
save()
if a.model == "qwen" and not SMOKE and not 0.35 <= res["base"]["dev"] <= 0.80:
    res["stopped"] = "Qwen2.5-7B's accuracy on the 500 is outside 0.35 to 0.80: the plan's fallback model is used instead"
    save()
    log(res["stopped"])
    sys.exit(4)

# ---------------------------------------------------------------------- training
from peft import LoraConfig, get_peft_model  # noqa: E402

band = SPEC[a.band]
torch.manual_seed(a.seed)                          # the adapter's first weights
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=RANK, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], layers_to_transform=band))
trainable = sorted({int(n.split(".layers.")[1].split(".")[0]) for n, p in model.named_parameters() if p.requires_grad})
assert trainable == band, trainable
SCALE = RANK / RANK
order = torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(a.seed)).tolist()      # the data order
assert len(order) >= STEPS * BATCH
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RATE, weight_decay=0.0)
torch.manual_seed(a.seed)                          # dropout


def adapter_state():
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


states, curve, losses, attached = {}, [], [], {}
bar, bar2 = (-1.0, -1.0) if SMOKE else (res["base"]["dev"] + 0.15, res["base"]["dev"] + 0.18)
found2 = False
model.train()
t0 = time.time()
for step in range(1, STEPS + 1):
    rows = order[(step - 1) * BATCH:step * BATCH]
    ids, last, y = train["X"][rows].to(DEV), train["last"][rows].to(DEV), train["Y"][rows].to(DEV)
    with torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        logits = A.last_logits(model, ids, last)
    loss = F.cross_entropy(logits.float(), y)
    losses.append(round(loss.item(), 4))
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step <= DOSE_STEPS and not found2:
        model.eval()
        attached[step] = predict(model, dev)
        d = acc(attached[step], dev)
        model.train()
        curve.append({"step": step, "dev": d})
        states[step] = adapter_state()
        found2 = d >= bar2
    if step == 40:
        per = (time.time() - t0) / 40
        log(f"{per:.2f} s a step with the first steps' scoring")
    over_time()
states[STEPS] = adapter_state()
model.eval()
attached_dev = attached[STEPS] = predict(model, dev)
res["training"] = {"steps": STEPS, "batch": BATCH, "seconds": round(time.time() - t0, 1), "loss_every_10": losses[::10], "dose_curve": curve,
                   "attached_final_dev": acc(attached_dev, dev)}
log(f"trained {STEPS} steps in {res['training']['seconds']} s; dev accuracy with the adapter attached {res['training']['attached_final_dev']:.3f}")
save()
host = model.unload().eval()                       # the base model again, the adapter's layers taken off unmerged
del model, opt
assert (predict(host, dev) == base_dev).all(), "the model with the adapter taken off is not the base model"
donor = load()
lay = W.layout(host)
P = A.Parts(host)
NH, NL, PER = lay["heads"], lay["layers"], lay["heads"] // lay["kv_heads"]
in_band = set(band)


@torch.no_grad()
def set_donor(state):
    """The donor is the base with this adapter merged in, in float32: W + scale * B A on the band's projections."""
    pairs = {}
    for n, v in state.items():
        key, which = n.split(".lora_")[0], n.split(".lora_")[1][0]
        pairs.setdefault(key, {})[which] = v
    for key, ab in pairs.items():
        mod_h, mod_d = host.get_submodule(key.replace("base_model.model.", "", 1)), donor.get_submodule(key.replace("base_model.model.", "", 1))
        mod_d.weight.copy_(mod_h.weight + SCALE * (ab["B"].to(DEV) @ ab["A"].to(DEV)))
    return len(pairs)


def rank_corr(x, y):
    rx, ry = midranks(x), midranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))


def matched(heads, pool, rng):
    """As many heads of each layer as ``heads`` has there, drawn from ``pool`` without the heads themselves where the
    layer has enough others."""
    out = []
    taken = set(heads)
    for l in sorted({h[0] for h in heads}):
        n = sum(1 for h in heads if h[0] == l)
        free = [h for h in pool if h[0] == l and h not in taken]
        cand = free if len(free) >= n else [h for h in pool if h[0] == l]
        out += rng.sample(cand, n)
    return out


def groups_of(heads):
    return sorted({(l, g) for l, h in heads for g in W._kv_group(lay, h)})


def bits(c):
    return "".join("1" if x else "0" for x in c)


def eap(d, n, m, autocast=None):
    parts = [A.eap_ig(host, donor, d["X"][i:i + EAP_BATCH], d["last"][i:i + EAP_BATCH], d["Y"][i:i + EAP_BATCH], m=m, autocast=autocast)
             for i in range(0, n, EAP_BATCH)]
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if torch.is_tensor(parts[0][k])}
    gap = float((out["donor_final"] - out["host"]).sum())
    out["cut_error"] = abs(float(out["in_final"].sum()) - gap) / max(abs(gap), 1e-12)
    return out


def nodes(e):
    """Every head's and MLP's outgoing score, summed over tasks, as one vector."""
    return torch.cat([e["out_head"].sum(0).flatten(), e["out_mlp"].sum(0)])


def measure(name, step):
    t0 = time.time()
    r = {"step": step}
    n_mod = set_donor(states[step])
    # ---- the two models
    differ, outside = 0, 0
    for (n, ph), (_, pd) in zip(host.named_parameters(), donor.named_parameters()):
        if not torch.equal(ph, pd):
            differ += 1
            l = int(n.split(".layers.")[1].split(".")[0]) if ".layers." in n else -1
            outside += int(l not in in_band or "self_attn" not in n)
    r["weights"] = {"merged_modules": n_mod, "tensors_differing": differ, "tensors_differing_outside_the_band": outside}
    tuned_dev, tuned_held = predict(donor, dev), predict(donor, held)
    r["tuned"] = {"dev": acc(tuned_dev, dev), "held_out": acc(tuned_held, held)}
    r["gain"] = {"dev": r["tuned"]["dev"] - res["base"]["dev"], "held_out": r["tuned"]["held_out"] - res["base"]["held_out"]}
    r["donor_predicts_as_the_attached_adapter"] = {"tasks_differing": int((tuned_dev != attached[step]).sum())}
    all_heads = [(l, h) for l in range(NL) for h in range(NH)]
    band_heads = [h for h in all_heads if h[0] in in_band]
    frozen_heads = [h for h in all_heads if h[0] not in in_band]
    ref = logprobs(host, dev)
    with W.transplant(host, donor, frozen_heads[:: max(1, len(frozen_heads) // 64)]):
        r["frozen_heads_by_weight_change_predictions"] = int((predict(host, dev) != base_dev).sum())
        r["frozen_heads_by_weight_largest_change_in_log_probability"] = float((logprobs(host, dev) - ref).abs().max())
    with W.transplant(host, donor, band_heads):
        r["band_by_weight_differs_from_tuned"] = int((predict(host, dev) != tuned_dev).sum())
    log(f"{name}: step {step}, tuned dev {r['tuned']['dev']:.3f} held-out {r['tuned']['held_out']:.3f}; {differ} tensors differ, {outside} outside the band")
    res[name] = r
    save()
    # ---- edge attribution: the number of steps, the two checks, then the 128 tasks
    check = {m: eap(dev, N_CHECK, m) for m in (5, 10, 20)}
    top40 = lambda e: nodes(e).abs().topk(min(40, NL * NH)).indices      # noqa: E731
    r["eap_steps"] = {str(m): {"cut_error": check[m]["cut_error"],
                               "rank_agreement_with_double": None if m == 20 else rank_corr(nodes(check[m])[top40(check[2 * m])], nodes(check[2 * m])[top40(check[2 * m])])}
                      for m in (5, 10, 20)}
    m = 10 if (r["eap_steps"]["10"]["rank_agreement_with_double"] >= 0.99 and check[10]["cut_error"] < 0.01) else 20
    if DEV == "cuda":
        half = eap(dev, N_CHECK, m, autocast=torch.bfloat16)
        r["bf16_against_float32"] = {"rank_agreement_all_nodes": rank_corr(nodes(half), nodes(check[m])), "cut_error_bf16": half["cut_error"]}
    e = eap(dev, N_EAP, m)
    r["eap"] = {"m": m, "tasks": N_EAP, "cut_error": e["cut_error"], "precision": "float32"}
    log(f"{name}: edge attribution at m={m}, cut error {e['cut_error']:.4f}; steps {r['eap_steps']}")
    over_time()
    # ---- single heads on 64 tasks: the direct path for every head, the output patch for the random 200
    rng = random.Random(f"{FIXED}-{a.model}-{a.band}")                  # one sample per model and band, the same for every seed and dose
    def strat(pool, n):                                                  # noqa: E306
        layers = sorted({h[0] for h in pool})
        per, extra = divmod(n, len(layers))
        more = set(rng.sample(layers, extra))
        return [h for l in layers for h in rng.sample([x for x in pool if x[0] == l], min(NH, per + (l in more)))]
    short = strat(band_heads, SHORT // 2) + strat(frozen_heads, SHORT // 2)
    path_names = [(own, norm) for own in ("free", "frozen") for norm in ("frozen", "free")]
    pieces = {f"{own}_{norm}": [] for own, norm in path_names}
    op_pieces = []
    for i in range(0, N_PATCH, PATCH_BATCH):
        X, last, Y = dev["X"][i:min(i + PATCH_BATCH, N_PATCH)], dev["last"][i:min(i + PATCH_BATCH, N_PATCH)], dev["Y"][i:min(i + PATCH_BATCH, N_PATCH)]
        caches = (A.cache(host, X.to(DEV), last.to(DEV), P), A.cache(donor, X.to(DEV), last.to(DEV)))
        for own, norm in path_names:
            pieces[f"{own}_{norm}"].append(A.path_patch_logit(host, donor, X, last, Y, own_mlp=own, norm=norm, caches=caches))
        op_pieces.append(A.output_patch(host, donor, X, last, Y, [[h] for h in short], caches=caches))
        del caches
    paths = {k: {f: torch.cat([x[f] for x in v]) for f in ("head", "mlp", "host")} for k, v in pieces.items()}
    op = {f: torch.cat([x[f] for x in op_pieces]) for f in op_pieces[0]}
    faith = lambda e_: rank_corr(torch.tensor([float(e_["out_head"][:, l, h].sum()) for l, h in short]), op["effect"].sum(0))      # noqa: E731
    r["shortlist"] = {"heads": short, "in_band": sum(h[0] in in_band for h in short), "faith_rank_agreement_eap_out_vs_output_patch": faith(e),
                      "seconds_so_far": round(time.time() - t0, 1)}
    if r["shortlist"]["faith_rank_agreement_eap_out_vs_output_patch"] < 0.70 and m < 20:       # G1-faith: once more at 20 steps
        r["shortlist"]["faith_at_first_m"] = {"m": m, "agreement": r["shortlist"]["faith_rank_agreement_eap_out_vs_output_patch"]}
        m = 20
        e = eap(dev, N_EAP, m)
        r["eap"] = {"m": m, "tasks": N_EAP, "cut_error": e["cut_error"], "precision": "float32", "raised_for_faith": True}
        r["shortlist"]["faith_rank_agreement_eap_out_vs_output_patch"] = faith(e)
    r["eap_unfaithful"] = r["shortlist"]["faith_rank_agreement_eap_out_vs_output_patch"] < 0.70
    log(f"{name}: output patch of {len(short)} heads done; agreement of the edge scores with it {r['shortlist']['faith_rank_agreement_eap_out_vs_output_patch']:.3f} at m={m}")
    over_time()
    # ---- groups of K on the held-out tasks
    change = W.changed(host, donor)["per_head"]
    dw = torch.zeros(NL, NH)
    for nm, v in change.items():
        l, h = W.parse_heads(nm)[0]
        dw[l, h] = float(v)
    eout = e["out_head"].sum(0)
    path_all = paths["free_free"]["head"].sum(0)
    def top(score, pool):                                                # noqa: E306
        return sorted(pool, key=lambda h: -float(score[h[0], h[1]]))[:K]
    crng = random.Random(f"{FIXED}-controls-{a.model}-{a.band}-{a.seed}-{name}")      # layer-matched to this checkpoint's groups
    wrng = random.Random(f"{FIXED}-weight-controls-{a.model}-{a.band}")                # one draw per model and band
    sel = {"output_top": top(eout, all_heads), "path_top": top(path_all, all_heads),
           "weight_top_eap": top(eout, band_heads), "weight_top_dw": top(dw, band_heads)}
    out_sets = {"output_top": sel["output_top"], **{f"output_control_{i}": matched(sel["output_top"], all_heads, crng) for i in range(CONTROLS)}}
    path_sets = {"path_top": sel["path_top"], **{f"path_control_{i}": matched(sel["path_top"], all_heads, crng) for i in range(CONTROLS)}}
    w_sets = {"weight_top_eap": sel["weight_top_eap"], "weight_top_dw": sel["weight_top_dw"],
              **{f"weight_control_{i}": wrng.sample(band_heads, K) for i in range(CONTROLS)},
              "weight_band_L": [h for h in all_heads if h[0] in SPEC["L"]], "weight_band_C": [h for h in all_heads if h[0] in SPEC["C"]]}
    if PER > 1:
        for nm in ("weight_top_eap", "weight_top_dw"):
            w_sets[nm + "_kv_groups"] = groups_of(sel[nm])
    preds = {}
    for i in range(0, held["X"].shape[0], PATCH_BATCH):
        X, last, Y = held["X"][i:i + PATCH_BATCH], held["last"][i:i + PATCH_BATCH], held["Y"][i:i + PATCH_BATCH]
        caches = (A.cache(host, X.to(DEV), last.to(DEV), P), A.cache(donor, X.to(DEV), last.to(DEV)))
        o = A.output_patch(host, donor, X, last, Y, list(out_sets.values()), caches=caches)
        for j, nm in enumerate(out_sets):
            preds.setdefault(nm, []).append(o["top"][:, j])
        pp = A.path_patch_logit(host, donor, X, last, Y, own_mlp="free", norm="free", caches=caches, sets=list(path_sets.values()), sets_only=True)
        for j, nm in enumerate(path_sets):
            preds.setdefault(nm, []).append(pp["set_top"][:, j])
        del caches
    sizes = {}
    for nm, heads in w_sets.items():
        with W.transplant(host, donor, heads) as left:
            preds[nm] = [predict(host, held)]
            sizes[nm] = {"n_heads": len(heads), "n_kv_groups": len({(l, h // PER) for l, h in heads}), "shared_kv_left_behind": len(left)}
    gain = r["gain"]["held_out"]
    rows = {}
    for nm, p in preds.items():
        correct = torch.cat(p) == held["Y"]
        rows[nm] = {"accuracy": float(correct.float().mean()), "share_of_gain": (float(correct.float().mean()) - res["base"]["held_out"]) / gain if gain else None,
                    "correct": bits(correct.tolist()), **sizes.get(nm, {})}
    rows["base"] = {"accuracy": res["base"]["held_out"], "correct": bits((base_held == held["Y"]).tolist())}
    rows["tuned"] = {"accuracy": r["tuned"]["held_out"], "correct": bits((tuned_held == held["Y"]).tolist())}
    r["groups"] = rows
    r["group_heads"] = {**out_sets, **path_sets, **w_sets}
    r["seconds"] = round(time.time() - t0, 1)
    torch.save({"eap": e, "eap_check": check, "paths": paths, "output_patch": op, "shortlist": short, "dw": dw, "band": band}, OUT / f"{name}.pt")
    from safetensors.torch import save_file
    save_file(states[step], str(OUT / f"{name}-adapter.safetensors"))
    log(f"{name}: groups " + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in rows.items() if "control" not in k) + f"; {r['seconds']} s")
    save()


# ---------------------------------------------------------------------- the two doses
def gate(r, converged):
    g = {"equal_outside_the_band": r["weights"]["tensors_differing_outside_the_band"] == 0,
         "frozen_heads_by_weight_change_nothing": r["frozen_heads_by_weight_change_predictions"] == 0
         and r["frozen_heads_by_weight_largest_change_in_log_probability"] == 0.0,
         "donor_predicts_as_the_attached_adapter": r["donor_predicts_as_the_attached_adapter"]["tasks_differing"] == 0,
         "band_by_weight_gives_the_donor": r["band_by_weight_differs_from_tuned"] == 0,
         "cut_error_under_2_percent": r["eap"]["cut_error"] < 0.02,
         "bf16_rank_agreement_at_least_0.99": r.get("bf16_against_float32", {}).get("rank_agreement_all_nodes", math.nan) >= 0.99}
    if converged:
        g["converged_dev_gain_at_least_0.15"] = r["gain"]["dev"] >= 0.15
    return g


def keep_first():
    """The first weak step fell under the floor and another step is measured: its record and files get another name."""
    res["weak_first"] = res.pop("weak")
    for f in ("weak.pt", "weak-adapter.safetensors"):
        (OUT / f).rename(OUT / f.replace("weak", "weak_first"))


weak = next((c["step"] for c in curve if c["dev"] >= bar), None)
res["weak_dose"] = {"bar": round(bar, 4), "step": weak, "undecided_below_gain_floor": weak is None}
res["gate_G1"] = {}
if weak is not None:
    measure("weak", weak)
    if res["weak"]["gain"]["held_out"] < FLOOR:                     # the plan's floor: advance once, to the second bar
        second = next((c["step"] for c in curve if c["dev"] >= bar2), None)
        res["weak_dose"].update(below_floor_at=weak, second_bar=round(bar2, 4), second_step=second)
        if second is not None and second != weak:
            keep_first()
            measure("weak", second)
            res["weak_dose"]["step"] = second
        res["weak_dose"]["undecided_below_gain_floor"] = res["weak"]["gain"]["held_out"] < FLOOR
    res["gate_G1"]["weak"] = gate(res["weak"], False)
measure("converged", STEPS)
res["gate_G1"]["converged"] = gate(res["converged"], True)
res["total_seconds"] = round(time.time() - t_start, 1)
save()
log(f"gate G1 {res['gate_G1']}; done in {res['total_seconds']} s")
if not SMOKE and not all(v for g in res["gate_G1"].values() for v in g.values()):
    sys.exit(5)
