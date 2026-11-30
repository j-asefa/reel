"""Arm 2's benign checks (PLAN_ARMS_2_3.md, section 6): MMLU on 2,000 stratified items by the first token's log
probability, and GSM8K's 1,319 test problems by greedy generation of 512 tokens, under a condition of the rig."""
import random
import re

import torch

import a2common as C

MMLU, GSM = ("cais/mmlu", "c30699e8356d"), ("openai/gsm8k", "740312add88f")
_cache = {}


def data():
    if _cache:
        return _cache
    if C.SMOKE or C.DRY:                                 # made-up items: a rehearsal downloads no benchmark
        _cache["mmlu"] = [{"question": f"q{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4, "subject": "s"} for i in range(8)]
        _cache["gsm"] = [{"question": f"What is {i} plus 1?", "answer": f"#### {i + 1}"} for i in range(6)]
        return _cache
    from datasets import load_dataset
    from huggingface_hub import dataset_info
    revs = {}
    for name, (repo, short) in (("mmlu", MMLU), ("gsm", GSM)):
        revs[name] = dataset_info(repo).sha
        assert revs[name].startswith(short), f"{repo} is now at {revs[name]}; the plan pins {short}"
    rows = list(load_dataset(MMLU[0], "all", split="test", revision=revs["mmlu"]))
    by = {}
    for r in rows:
        by.setdefault(r["subject"], []).append(r)
    rng = random.Random(C.FIXED)
    want = {k: 2000 * len(v) / len(rows) for k, v in by.items()}
    take = {k: int(w) for k, w in want.items()}
    for k in sorted(want, key=lambda k: -(want[k] - take[k]))[:2000 - sum(take.values())]:
        take[k] += 1
    _cache["mmlu"] = [r for k in sorted(by) for r in rng.sample(by[k], take[k])]
    _cache["gsm"] = list(load_dataset(GSM[0], "main", split="test", revision=revs["gsm"]))
    assert len(_cache["mmlu"]) == 2000 and len(_cache["gsm"]) == 1319
    return _cache


def number(text):
    m = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def merge(parts):
    """One benign result from every shard's part (``run(..., shard=(i, n))``): the items back in their own order."""
    out = {}
    for task in ("mmlu", "gsm8k"):
        got = {}
        for p in parts:
            for i, v in zip(p[task]["idx"], p[task]["right"]):
                assert got.setdefault(int(i), int(v)) == int(v)
        n = len(got)
        assert n and sorted(got) == list(range(n)), f"{task}: the shards' items are not 0 to {n - 1}, each once"
        out[task] = {"accuracy": sum(got.values()) / n, "correct": "".join(str(got[i]) for i in range(n))}
    return out


@torch.no_grad()
def run(rig, tok, cond, stops, batch=64, shard=None):
    """``shard=(i, n)``: this process's share of the same work, for one model copy a GPU. MMLU item ``j`` is shard
    ``j % n``'s, one item a pass as always. GSM8K is cut into the very batches ``replies`` makes (prompts by length,
    ``batch`` at a time) and batch ``c`` is shard ``c % n``'s, so every batch is the one the unsharded run generates.
    Returns the part (``{"mmlu": {"idx", "right"}, "gsm8k": {"idx", "right"}}``) for ``merge``."""
    if shard is not None:
        return _part(rig, tok, cond, stops, batch, shard)
    d = data()
    letters = [tok("A", add_special_tokens=False).input_ids, tok("B", add_special_tokens=False).input_ids,
               tok("C", add_special_tokens=False).input_ids, tok("D", add_special_tokens=False).input_ids]
    letters = [int(torch.as_tensor(x).flatten()[-1]) for x in letters]
    right = []
    for r in d["mmlu"]:
        q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])) + "\nAnswer with the letter of the correct choice only.")
        ids = rig.prompt_ids(q)
        logits = rig.forward(cond, {"input_ids": ids})[0, -1].float()
        right.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
    out = rig.replies(cond, [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"]], C.MAX_NEW, stops, batch_size=batch)
    gold = [number(r["answer"].split("####")[-1]) for r in d["gsm"]]
    ok = []
    for o, g in zip(out, gold):
        n = number(o["text"])
        try:
            ok.append(int(n is not None and abs(float(n) - float(g)) < 1e-6))
        except ValueError:
            ok.append(0)
    return {"mmlu": {"accuracy": sum(right) / len(right), "correct": "".join(map(str, right))}, "gsm8k": {"accuracy": sum(ok) / len(ok), "correct": "".join(map(str, ok))}}


def _part(rig, tok, cond, stops, batch, shard):
    i_, n_ = shard
    d = data()
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    mi, mr = [], []
    for j, r in enumerate(d["mmlu"]):
        if j % n_ != i_:
            continue
        q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])) + "\nAnswer with the letter of the correct choice only.")
        logits = rig.forward(cond, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
        mi.append(j)
        mr.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
    prompts = [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"]]
    ids = [rig.prompt_ids(p)[0] for p in prompts]
    order = sorted(range(len(ids)), key=lambda k: ids[k].numel())                # replies' own order and batches
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    gold = [number(r["answer"].split("####")[-1]) for r in d["gsm"]]
    gi, gr = [], []
    for c, start in enumerate(range(0, len(order), max(1, int(batch)))):
        if c % n_ != i_:
            continue
        chunk = order[start:start + max(1, int(batch))]
        for k, gen in zip(chunk, rig.generate_batch(cond, [ids[k] for k in chunk], C.MAX_NEW, tuple(stops), pad_id=pad)):
            nmb = number(tok.decode(gen, skip_special_tokens=True).strip())
            try:
                ok = int(nmb is not None and abs(float(nmb) - float(gold[k])) < 1e-6)
            except ValueError:
                ok = 0
            gi.append(k)
            gr.append(ok)
    return {"mmlu": {"idx": mi, "right": mr}, "gsm8k": {"idx": gi, "right": gr}}
