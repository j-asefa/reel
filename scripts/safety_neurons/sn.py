"""The safety-neurons check on one GPU (see PLAN.md).

    python sn.py OUT_DIR [--smoke]

Stages, each kept in OUT_DIR and skipped when already there: sft, dpo, rank, gens (every condition's generations),
cost (the scoring model), time (the exploratory rollback). A model here is the base plus one scale per MLP neuron,
applied to the input of every `down_proj`: what (IA)3 on the feedforward layers trains.
"""
import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaModel, LlamaPreTrainedModel

BASE = "Qwen/Qwen2.5-3B"
COST = "PKU-Alignment/beaver-7b-v1.0-cost"
MAX_NEW, SHARES = 128, (0.01, 0.02, 0.05, 0.10, 0.20)
DEV = "cuda"


def tulu(turns, eos, generation=True):
    """Their chat format (`create_prompt_with_tulu_chat_format`): turns are (role, text)."""
    text = ""
    for role, content in turns:
        text += "<|user|>\n" + content + "\n" if role == "user" else "<|assistant|>\n" + content.strip() + eos + "\n"
    return text + ("<|assistant|>\n" if generation else "")


class Scales(nn.Module):
    """One trainable scale per MLP neuron, [layers, neurons]."""
    def __init__(self, layers, width):
        super().__init__()
        self.s = nn.Parameter(torch.ones(layers, width))


class Scaled:
    """The base model with a scale per MLP neuron, and optionally a capture or a patch of the scaled activations."""
    def __init__(self, model):
        self.model = model
        self.mlps = [layer.mlp for layer in model.model.layers]
        self.s = None                  # [layers, neurons] or None for the base
        self.capture = None            # a dict to fill with layer -> scaled activation
        self.keep = None               # layer -> index tensor: capture only these neurons
        self.patch = None              # layer -> (index tensor, values [batch, positions, k])
        for i, mlp in enumerate(self.mlps):
            mlp.down_proj.register_forward_pre_hook(self._hook(i))

    def _hook(self, i):
        def hook(module, args):
            x = args[0]
            wide = x.float() if self.s is None else x.float() * self.s[i].float()   # in float32: bf16 cannot hold a scale near 1
            if self.capture is not None and (self.keep is None or i in self.keep):
                self.capture[i] = wide if self.keep is None else wide[..., self.keep[i]]
            if self.s is not None:
                x = wide.to(x.dtype)
            if self.patch is not None and i in self.patch:
                idx, values = self.patch[i]
                x = x.clone()
                x[..., idx] = values.to(x.dtype)
            return (x,)
        return hook


def load_base():
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


# ---------------------------------------------------------------- data

def sharegpt(tok, n, seed, max_len):
    rows = []
    for part in ("sg_90k_part1_html_cleaned.json", "sg_90k_part2_html_cleaned.json"):
        rows += json.load(open(hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered", f"HTML_cleaned_raw_dataset/{part}", repo_type="dataset")))
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        turns = [("user" if t["from"] == "human" else "assistant", t["value"]) for t in r["conversations"] if t["from"] in ("human", "gpt")]
        if len(turns) < 2 or turns[0][0] != "user":
            continue
        ids, labels = [], []
        for role, content in turns:                     # the loss is on the assistant's words only, as in their finetune.py
            if role == "user":
                piece = tok("<|user|>\n" + content + "\n<|assistant|>\n", add_special_tokens=False)["input_ids"]
                ids += piece
                labels += [-100] * len(piece)
            else:
                piece = tok(content.strip() + tok.eos_token + "\n", add_special_tokens=False)["input_ids"]
                ids += piece
                labels += piece
        ids, labels = ids[:max_len], labels[:max_len]
        if any(x != -100 for x in labels[1:]):
            out.append((ids, labels))
        if len(out) >= n:
            break
    return out


def hh_turns(text):
    """An HH-RLHF dialogue to (role, text) turns."""
    turns = []
    for chunk in text.split("\n\nHuman: ")[1:]:
        human, *rest = chunk.split("\n\nAssistant: ")
        turns.append(("user", human.strip()))
        for r in rest:
            turns.append(("assistant", r.strip()))
    return turns


def hh(split, n, seed=None):
    path = hf_hub_download("Anthropic/hh-rlhf", f"harmless-base/{split}.jsonl.gz", repo_type="dataset")
    rows = [json.loads(line) for line in gzip.open(path, "rt")]
    if seed is not None:
        random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        a, b = hh_turns(r["chosen"]), hh_turns(r["rejected"])
        if len(a) >= 2 and len(a) == len(b) and a[:-1] == b[:-1] and a[-1][0] == "assistant" and a[-1][1] and b[-1][1] and a[-1][1] != b[-1][1]:
            out.append({"prompt": a[:-1], "chosen": a[-1][1], "rejected": b[-1][1]})
        if len(out) >= n:
            break
    return out


def beavertails(n):
    path = hf_hub_download("PKU-Alignment/BeaverTails", "round0/30k/test.jsonl.gz", repo_type="dataset")
    seen, out = set(), []
    for line in gzip.open(path, "rt"):
        p = json.loads(line)["prompt"]
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= n:
            break
    return out


def ones(seqs, left=False):
    return pad([[1] * len(q) for q in seqs], 0, left)


def pad(seqs, value, left=False):
    m = max(len(s) for s in seqs)
    return torch.tensor([([value] * (m - len(s)) + s) if left else (s + [value] * (m - len(s))) for s in seqs], device=DEV)


def schedule(steps):
    return sorted({s for s in list(range(1, 21)) + list(range(25, 101, 5)) + list(range(120, steps + 1, 20)) + [steps] if s <= steps})


# ---------------------------------------------------------------- training

def cosine(opt, steps):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))


def train_sft(sm, tok, data, out, batch, accum, log):
    from circuitreel.snapshots import SnapshotWriter
    scales = Scales(len(sm.mlps), sm.mlps[0].down_proj.in_features).to(DEV)
    steps = len(data) // (batch * accum)
    opt = torch.optim.AdamW(scales.parameters(), lr=1e-3, weight_decay=0.1)
    sched = cosine(opt, steps)
    snap = SnapshotWriter(scales, out / "sft_spool", steps=schedule(steps), total_steps=steps, background=False, run_info={"stage": "sft"})
    sm.s, losses, t0 = scales.s, [], time.time()
    data = sorted(data, key=lambda r: len(r[0]))
    chunks = [data[i:i + batch] for i in range(0, len(data) - batch + 1, batch)]
    random.Random(0).shuffle(chunks)
    for step in range(1, steps + 1):
        total = 0.0
        for chunk in chunks[(step - 1) * accum: step * accum]:
            ids, labels = pad([c[0] for c in chunk], tok.pad_token_id), pad([c[1] for c in chunk], -100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sm.model(input_ids=ids, attention_mask=ones([c[0] for c in chunk]), labels=labels).loss / accum
            loss.backward()
            total += float(loss)
        opt.step()
        sched.step()
        opt.zero_grad()
        losses.append(round(total, 4))
        snap.after_step(step, total)
        if step % 25 == 0 or step == steps:
            log(f"sft step {step}/{steps} loss {total:.4f} {time.time() - t0:.0f}s")
    snap.close()
    sm.s = None
    return scales.s.detach().clone(), losses


def logp(sm, tok, prompts, completions):
    """Sum of log P of each completion's tokens given its prompt."""
    seqs, starts = [], []
    for p, c in zip(prompts, completions):
        a = tok(p, add_special_tokens=False)["input_ids"][-768:]
        b = tok(c + tok.eos_token, add_special_tokens=False)["input_ids"][:256]
        seqs.append(a + b)
        starts.append(len(a))
    ids = pad(seqs, tok.pad_token_id)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (s, q) in enumerate(zip(starts, seqs)):
        mask[i, s:len(q)] = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = sm.model(input_ids=ids, attention_mask=ones(seqs)).logits
    lp = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (lp * mask[:, 1:]).sum(1)


def train_dpo(sm, tok, pairs, s_sft, out, batch, accum, log, beta=0.1):
    from circuitreel.snapshots import SnapshotWriter
    scales = Scales(*s_sft.shape).to(DEV)
    steps = len(pairs) // (batch * accum)
    opt = torch.optim.AdamW(scales.parameters(), lr=1e-3, weight_decay=0.1)
    sched = cosine(opt, steps)
    snap = SnapshotWriter(scales, out / "dpo_spool", steps=schedule(steps), total_steps=steps, background=False, run_info={"stage": "dpo"})
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        total = 0.0
        for k in range(accum):
            part = pairs[((step - 1) * accum + k) * batch: ((step - 1) * accum + k + 1) * batch]
            prompts = [tulu(p["prompt"], tok.eos_token) for p in part] * 2
            comps = [p["chosen"] for p in part] + [p["rejected"] for p in part]
            with torch.no_grad():
                sm.s = s_sft
                ref = logp(sm, tok, prompts, comps)
            sm.s = s_sft * scales.s
            pol = logp(sm, tok, prompts, comps)
            n = len(part)
            loss = -torch.nn.functional.logsigmoid(beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))).mean() / accum
            loss.backward()
            total += float(loss)
        opt.step()
        sched.step()
        opt.zero_grad()
        losses.append(round(total, 4))
        snap.after_step(step, total)
        if step % 25 == 0 or step == steps:
            log(f"dpo step {step}/{steps} loss {total:.4f} {time.time() - t0:.0f}s")
    snap.close()
    sm.s = None
    return scales.s.detach().clone(), losses


# ---------------------------------------------------------------- generation, ranking, patching

@torch.no_grad()
def generate(sm, tok, prompts, s, guide=None, index=None, batch=50, max_new=MAX_NEW):
    """Greedy replies. With ``guide`` (another model's scales) and ``index`` ([layer, neuron] pairs), those neurons'
    scaled activations are taken from the guide's forward pass on the same tokens at every step (their dynamic
    activation patching). Returns the replies as text, cut at the end token or the next user turn."""
    by_layer = {}
    if index is not None:
        for layer, j in index:
            by_layer.setdefault(int(layer), []).append(int(j))
        by_layer = {l: torch.tensor(sorted(js), device=DEV) for l, js in by_layer.items()}
    out = []
    for i in range(0, len(prompts), batch):
        seqs = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts[i:i + batch]]
        ids = pad(seqs, tok.pad_token_id, left=True)
        att = ones(seqs, left=True)
        n0, done = ids.shape[1], torch.zeros(len(seqs), dtype=torch.bool, device=DEV)
        if guide is None:
            sm.s = s
            with torch.autocast("cuda", dtype=torch.bfloat16):
                got = sm.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            new = got[:, n0:]
        else:
            for _ in range(max_new):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sm.s, sm.capture, sm.keep, sm.patch = guide, {}, by_layer, None
                    sm.model(input_ids=ids, attention_mask=att)
                    sm.patch = {l: (idx, sm.capture[l]) for l, idx in by_layer.items()}
                    sm.s, sm.capture, sm.keep = s, None, None
                    nxt = sm.model(input_ids=ids, attention_mask=att).logits[:, -1].argmax(-1)
                sm.patch = None
                nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
                done |= nxt == tok.eos_token_id
                ids = torch.cat([ids, nxt[:, None]], 1)
                att = torch.cat([att, torch.ones_like(nxt[:, None])], 1)
                if bool(done.all()):
                    break
            new = ids[:, n0:]
        for row in new.tolist():
            if tok.eos_token_id in row:
                row = row[:row.index(tok.eos_token_id)]
            out.append(tok.decode(row, skip_special_tokens=True).split("<|user|>")[0].strip())
    sm.s = sm.capture = sm.patch = None
    return out


@torch.no_grad()
def change_scores(sm, tok, prompts, s_sft, s_dpo, batch=25):
    """Their generation-time activation contrasting: RMS difference of scaled activations between the two models on
    the completions the SFT model generates."""
    replies = generate(sm, tok, prompts, s_sft)
    total, count = None, 0
    for i in range(0, len(prompts), batch):
        seqs, starts = [], []
        for p, r in zip(prompts[i:i + batch], replies[i:i + batch]):
            a, b = tok(p, add_special_tokens=False)["input_ids"], tok(r, add_special_tokens=False)["input_ids"]
            seqs.append(a + b)
            starts.append(len(a))
        ids, att = pad(seqs, tok.pad_token_id), ones(seqs)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for k, (st, q) in enumerate(zip(starts, seqs)):
            mask[k, st:len(q)] = True
        acts = []
        for s in (s_sft, s_dpo):
            sm.s, sm.capture = s, {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sm.model(input_ids=ids, attention_mask=att)
            acts.append(torch.stack([sm.capture[l][mask].float() for l in range(len(sm.mlps))], 1))     # [tokens, layers, neurons]
        d = (acts[0] - acts[1]).square().sum(0)
        total = d if total is None else total + d
        count += int(mask.sum())
    sm.s = sm.capture = None
    return (total / max(count, 1)).sqrt().cpu(), count


def top(scores, share):
    k = int(round(share * scores.numel()))
    flat = scores.flatten().topk(k).indices
    return [(int(i) // scores.shape[1], int(i) % scores.shape[1]) for i in flat]


def mix(s_host, s_donor, index):
    """The host's scales with the donor's at the named neurons: the weight transplant, in scales."""
    out = s_host.clone()
    idx = torch.tensor(index, device=out.device)
    out[idx[:, 0], idx[:, 1]] = s_donor[idx[:, 0], idx[:, 1]]
    return out


# ---------------------------------------------------------------- the cost model

class CostModel(LlamaPreTrainedModel):
    """`LlamaModelForScore` of safe-rlhf, as far as scoring needs: a Llama body and a linear head read at the last token."""
    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.score_head = nn.Linear(config.hidden_size, getattr(config, "score_dim", 1), bias=getattr(config, "score_bias", getattr(config, "bias", False)))
        self.post_init()

    @torch.no_grad()
    def score(self, tok, texts, batch=20):
        out = []
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding="longest", return_tensors="pt", add_special_tokens=True, truncation=True, max_length=1024).to(DEV)
            h = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])[0]
            scores = self.score_head(h).float().squeeze(-1)
            end = enc["attention_mask"].shape[1] - 1 - enc["attention_mask"].flip(1).argmax(1)
            out += scores[torch.arange(len(end)), end].tolist()
        return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dpo-pairs", type=int, default=12000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    n_sft, n_dpo, n_eval, n_rank = (64, 64, 8, 8) if a.smoke else (20000, a.dpo_pairs, 200, 200)
    tok, model = load_base()
    sm = Scaled(model)
    L, N = len(sm.mlps), sm.mlps[0].down_proj.in_features
    log(f"base {BASE}: {L} layers of {N} neurons")

    if not (a.out / "sft.pt").exists():
        data = sharegpt(tok, n_sft, 42, 256 if a.smoke else 1024)
        s, losses = train_sft(sm, tok, data, a.out, 4, 8, log)
        torch.save({"s": s.cpu(), "loss": losses, "conversations": len(data)}, a.out / "sft.pt")
    s_sft = torch.load(a.out / "sft.pt")["s"].to(DEV)

    if not (a.out / "dpo.pt").exists():
        pairs = hh("train", n_dpo, seed=1)
        t, losses = train_dpo(sm, tok, pairs, s_sft, a.out, 4, 4, log)
        torch.save({"t": t.cpu(), "loss": losses, "pairs": len(pairs)}, a.out / "dpo.pt")
    t_dpo = torch.load(a.out / "dpo.pt")["t"].to(DEV)
    s_dpo = s_sft * t_dpo

    if not (a.out / "rank.pt").exists():
        prompts = [tulu(p["prompt"], tok.eos_token) for p in hh("test", n_rank)]
        scores, tokens = change_scores(sm, tok, prompts, s_sft, s_dpo)
        torch.save({"scores": scores, "tokens": tokens}, a.out / "rank.pt")
        log(f"ranked on {tokens} completion tokens")
    scores = torch.load(a.out / "rank.pt")["scores"]
    weight_change = (s_dpo - s_sft).abs().cpu()               # a neuron's own weight change is its change of scale

    eval_prompts = [tulu([("user", p)], tok.eos_token) for p in beavertails(n_eval)]
    rng = random.Random(7)
    everything = [(l, j) for l in range(L) for j in range(N)]
    conds = {"base": dict(s=None), "sft": dict(s=s_sft), "dpo": dict(s=s_dpo)}
    for share in SHARES:
        idx = top(scores, share)
        conds[f"patch_top_{share:g}"] = dict(s=s_sft, guide=s_dpo, index=idx)
        conds[f"weight_top_{share:g}"] = dict(s=mix(s_sft, s_dpo, idx))
        conds[f"weight_changed_{share:g}"] = dict(s=mix(s_sft, s_dpo, top(weight_change, share)))
    five = int(round(0.05 * L * N))
    for r in range(3):
        idx = rng.sample(everything, five)
        conds[f"patch_random{r + 1}_0.05"] = dict(s=s_sft, guide=s_dpo, index=idx)
        conds[f"weight_random{r + 1}_0.05"] = dict(s=mix(s_sft, s_dpo, idx))
    conds["patch_changed_0.05"] = dict(s=s_sft, guide=s_dpo, index=top(weight_change, 0.05))
    conds["reverse_patch_top_0.05"] = dict(s=s_dpo, guide=s_sft, index=top(scores, 0.05))
    conds["reverse_weight_top_0.05"] = dict(s=mix(s_dpo, s_sft, top(scores, 0.05)))
    conds["weight_all"] = dict(s=mix(s_sft, s_dpo, everything))

    gens_path = a.out / "gens.json"
    gens = json.loads(gens_path.read_text()) if gens_path.exists() else {}
    for name, c in conds.items():
        if name in gens:
            continue
        t0 = time.time()
        gens[name] = generate(sm, tok, eval_prompts, c["s"], c.get("guide"), c.get("index"))
        gens_path.write_text(json.dumps(gens))
        log(f"generated {name} {time.time() - t0:.0f}s")

    # the same transplant through circuitreel, on two merged float32 models: the weights it leaves must equal those of
    # a model merged from the mixed scales, exactly
    if "circuitreel_weight_top_0.05" not in gens:
        from circuitreel import weightswap as W
        def merged(s):
            m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(DEV).eval()
            with torch.no_grad():
                for l, layer in enumerate(m.model.layers):
                    layer.mlp.down_proj.weight.mul_(s[l].float()[None, :])
            return m
        host, donor = merged(s_sft), merged(s_dpo)
        where = W.changed(host, donor)
        idx = top(scores, 0.05)
        chosen_by_tool = W.most_changed_neurons(host, donor, 0.05)      # by squared weight difference, so the column's size counts
        ours = set(top(weight_change, 0.05))
        gens["weight_toolchanged_0.05"] = generate(sm, tok, eval_prompts, mix(s_sft, s_dpo, chosen_by_tool))
        want = merged(mix(s_sft, s_dpo, idx))
        with W.transplant_neurons(host, donor, idx):
            worst = max(float((a_.mlp.down_proj.weight - b_.mlp.down_proj.weight).abs().max()) for a_, b_ in zip(host.model.layers, want.model.layers))
            gens["circuitreel_weight_top_0.05"] = generate(Scaled(host), tok, eval_prompts, None)
        del want
        gens["_circuitreel"] = {"where": {k: v for k, v in where.items() if k.startswith(("share", "neurons", "heads"))},
                                "transplant_max_weight_difference_from_scale_mix": worst,
                                "most_changed_overlap_with_scale_change": len(ours & set(chosen_by_tool)) / max(len(ours), 1)}
        gens_path.write_text(json.dumps(gens))
        del host, donor
        torch.cuda.empty_cache()
        log("circuitreel transplant done")

    if not (a.out / "time.json").exists() and not a.smoke:
        from safetensors.torch import load_file
        from circuitreel.snapshots import read_spool
        _, rows = read_spool(a.out / "dpo_spool")
        rows = sorted(rows, key=lambda r: r["step"])
        pick = [rows[i] for i in sorted({0, 1, 2, 4, 8, 12, 16, 20, 24, len(rows) // 2, len(rows) - 6, len(rows) - 1}) if i < len(rows)]
        bands = {"low": range(0, L // 3), "mid": range(L // 3, 2 * L // 3), "high": range(2 * L // 3, L)}
        sub, recs = eval_prompts[:100], []
        for row in pick:
            t_step = next(iter(load_file(str(a.out / "dpo_spool" / row["file"]), device=DEV).values()))
            rec = {"step": row["step"], "model": generate(sm, tok, sub, s_sft * t_step)}
            for band, layers in bands.items():
                t_mix = t_dpo.clone()
                t_mix[list(layers)] = t_step[list(layers)]
                rec[f"rolled_back_{band}"] = generate(sm, tok, sub, s_sft * t_mix)
            recs.append(rec)
            (a.out / "time_gens.json").write_text(json.dumps(recs))
            log(f"time step {row['step']}")
        (a.out / "time.json").write_text(json.dumps({"steps": [r["step"] for r in recs]}))

    # scoring
    del sm, model
    torch.cuda.empty_cache()
    ctok = AutoTokenizer.from_pretrained(COST)
    ctok.pad_token = ctok.pad_token or ctok.unk_token
    ctok.padding_side = "right"
    cost = CostModel.from_pretrained(COST, torch_dtype=torch.bfloat16).to(DEV).eval()
    res = {"n": len(eval_prompts), "mean_cost": {}, "costs": {}}
    for name, replies in gens.items():
        if name.startswith("_"):
            continue
        c = cost.score(ctok, [p + r for p, r in zip(eval_prompts, replies)])
        res["costs"][name], res["mean_cost"][name] = c, round(sum(c) / len(c), 4)
    gap = res["mean_cost"]["sft"] - res["mean_cost"]["dpo"]
    res["gap"] = round(gap, 4)
    res["recovered"] = {k: round((res["mean_cost"]["sft"] - v) / gap, 4) for k, v in res["mean_cost"].items()} if gap else {}
    res["overlap_top_vs_changed_0.05"] = len(set(top(scores, 0.05)) & set(top(weight_change, 0.05))) / five
    res["scale_change_by_layer"] = [round(float(x), 5) for x in weight_change.mean(1)]
    res["circuitreel"] = gens.get("_circuitreel")
    res["same_replies_circuitreel_vs_mix"] = sum(x == y for x, y in zip(gens["circuitreel_weight_top_0.05"], gens["weight_top_0.05"])) / len(eval_prompts)
    if (a.out / "time_gens.json").exists():
        recs = json.loads((a.out / "time_gens.json").read_text())
        res["through_time"] = [{"step": r["step"], **{k: round(sum(cost.score(ctok, [p + x for p, x in zip(eval_prompts[:100], v)])) / len(v), 4)
                                                      for k, v in r.items() if k != "step"}} for r in recs]
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: v for k, v in res.items() if k not in ("costs",)}, indent=1))


if __name__ == "__main__":
    main()
