"""Shared pieces of the Unsloth spike (docs/unsloth-spike-plan.md).

Everything here is fixed before any GPU time: model revision, probe prompts, training
data and the zero-ablation measurement used on both the Unsloth and the stock HF stack.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

from circuitreel.tap import _ProbeState

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
N_LAYERS, N_HEADS, HEAD_DIM = 28, 16, 128
SEED = 1234
BLOCK = 128          # training sequence length (packed, no padding)
BATCH = 8
LR = 2e-4
LORA = dict(r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
OUT = Path(os.environ.get("SPIKE_OUT", "spike_out"))

# ---------------------------------------------------------------- probe prompts
FACTS = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"),
         ("The capital of Germany is", " Berlin"), ("The capital of Italy is", " Rome"),
         ("The capital of Spain is", " Madrid"), ("On a clear day the sky is", " blue"),
         ("The opposite of hot is", " cold"), ("The chemical symbol for gold is", " Au")]
SUMS = [(2, 3), (4, 1), (3, 3), (1, 6), (2, 2), (5, 3), (4, 4), (1, 7)]
COPY_WORDS = ["apple", "river", "stone", "cloud", "green", "table", "music", "horse",
              "paper", "light", "glass", "bread", "chair", "ocean", "sugar", "train"]


def probe_set(tok):
    """[(label, ids, target_id)]; every target is a single token, prompts unpadded."""
    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    def one(s):
        t = ids(s)
        if len(t) != 1:
            raise ValueError(f"target {s!r} is {len(t)} tokens")
        return t[0]

    out = []
    for p, t in FACTS:
        out.append((f"fact: {p}", ids(p), one(t)))
    for a, b in SUMS:
        p = f"{a} + {b} = "
        full = ids(p + str(a + b))
        if full[:-1] != ids(p):
            raise ValueError(f"arithmetic prompt {p!r} does not tokenize as a prefix")
        out.append((f"sum: {p}", ids(p), full[-1]))
    g = torch.Generator().manual_seed(SEED)
    for i in range(8):
        perm = torch.randperm(len(COPY_WORDS), generator=g)[:4].tolist()
        words = [COPY_WORDS[j] for j in perm]
        p = " ".join(words) + " " + " ".join(words[:3])
        out.append((f"copy: {p}", ids(p), one(" " + words[3])))
    return out


# ---------------------------------------------------------------- training data
def train_blocks(tok, n_blocks: int):
    """SST-2 sentences formatted as a narrow classification task, packed into
    fixed-length blocks (no padding, no attention mask). Deterministic."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    stream = []
    for row in ds:
        label = "positive" if row["label"] == 1 else "negative"
        text = f"Review: {row['sentence'].strip()}\nSentiment: {label}\n\n"
        stream.extend(tok.encode(text, add_special_tokens=False))
        if len(stream) >= n_blocks * BLOCK:
            break
    t = torch.tensor(stream[:n_blocks * BLOCK]).view(n_blocks, BLOCK)
    return t


def batches(blocks, steps: int):
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(blocks.shape[0], generator=g)
    for s in range(steps):
        idx = order[(s * BATCH) % len(order):(s * BATCH) % len(order) + BATCH]
        yield blocks[idx]


# ---------------------------------------------------------------- measurement
def head_targets(layers=range(N_LAYERS), heads=range(N_HEADS)):
    return [(f"L{l}H{h}", [(l, h)]) for l in layers for h in heads]


def layer_targets():
    return [(f"layer_{l}", [(l, h) for h in range(N_HEADS)]) for l in range(N_LAYERS)]


def zero_ablation_effects(model, taps: dict, probes, interventions, forward_fn, batch: int = 32):
    """Baseline log P(target) per prompt and the log-prob with each intervention's heads
    zeroed (all positions, before o_proj). Uses circuitreel's _ProbeState so both stacks
    run the same ablation code. Isolated like Recorder.probe: eval, no_grad, forked RNG."""
    was_training = model.training
    device = next(model.parameters()).device
    groups = defaultdict(list)
    for i, (_, ids, _) in enumerate(probes):
        groups[len(ids)].append(i)
    base = [None] * len(probes)
    eff = {name: [None] * len(probes) for name, _ in interventions}
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.no_grad():
            model.eval()
            for _, idxs in sorted(groups.items()):
                ids = torch.tensor([probes[i][1] for i in idxs], device=device)
                tgt = torch.tensor([probes[i][2] for i in idxs], device=device)
                for tap in taps.values():          # armed but inert: lets guards count calls
                    tap._probe = _ProbeState()
                try:
                    lp = _logprob(forward_fn(model, ids), tgt)
                finally:
                    for tap in taps.values():
                        tap._probe = None
                for j, i in enumerate(idxs):
                    base[i] = lp[j].item()
                B = len(idxs)
                for c in range(0, len(interventions), batch):
                    chunk = interventions[c:c + batch]
                    n = len(chunk)
                    keeps = {}
                    for ci, (_, members) in enumerate(chunk):
                        for l, h in members:
                            keeps.setdefault(l, torch.ones(n * B, N_HEADS))[ci * B:(ci + 1) * B, h] = 0
                    for l, tap in taps.items():
                        tap._probe = _ProbeState(ablate_keep=keeps.get(l))
                    try:
                        lp = _logprob(forward_fn(model, ids.repeat(n, 1)), tgt.repeat(n))
                    finally:
                        for tap in taps.values():
                            tap._probe = None
                    for ci, (name, _) in enumerate(chunk):
                        for j, i in enumerate(idxs):
                            eff[name][i] = lp[ci * B + j].item()
    finally:
        for tap in taps.values():
            tap._probe = None
        model.train(was_training)
    return {"baseline": base, "ablated": eff}


def _logprob(logits, tgt):
    lp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
    return lp.gather(1, tgt[:, None])[:, 0].cpu()


def effects_table(res):
    """effect = ablated - baseline, per intervention per prompt."""
    b = res["baseline"]
    return {k: [a - bb for a, bb in zip(v, b)] for k, v in res["ablated"].items()}


# ---------------------------------------------------------------- utilities
def lora_state(model):
    return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def max_diff(a: dict, b: dict) -> float:
    if a.keys() != b.keys():
        raise ValueError("state keys differ")
    return max((a[k] - b[k]).abs().max().item() for k in a)


def digest(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].numpy().tobytes())
    return h.hexdigest()[:16]


def write(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1))
    print(f"wrote {p}", flush=True)
    return p


class Timer:
    def __init__(self):
        self.t = 0.0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._s = time.perf_counter()
        return self

    def __exit__(self, *e):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t += time.perf_counter() - self._s


def env_info():
    import platform
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import sys
    for mod in ("transformers", "peft", "unsloth", "unsloth_zoo", "triton"):
        if mod in sys.modules:            # never import unsloth here: it patches transformers
            info[mod] = getattr(sys.modules[mod], "__version__", None)
    return info
