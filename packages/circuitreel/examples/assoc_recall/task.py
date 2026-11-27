"""Deterministic synthetic associative recall.

A sequence lists ``n`` distinct keys, each followed by a distinct random label,
then repeats one of the keys:  ``A 7 B 3 A`` -> next token ``7``.
Keys, labels, pair count and the queried pair are all randomised, so neither
``A -> 7`` nor "copy position k" solves it. Held-out sequences (evaluation set
and probe prompts) are generated from separate seeds and rejected from the
training stream.
"""
from __future__ import annotations

import random

import torch

KEYS = list("ABCDEFGH")
LABELS = [str(d) for d in range(10)]
VOCAB = KEYS + LABELS
TOK = {s: i for i, s in enumerate(VOCAB)}


def encode(text: str) -> list[int]:
    return [TOK[s] for s in text.split()]


def decode(ids) -> str:
    return " ".join(VOCAB[i] for i in ids)


def sample(rng: random.Random, n_pairs: int) -> tuple[tuple[int, ...], int]:
    keys = rng.sample(KEYS, n_pairs)
    labels = rng.sample(LABELS, n_pairs)
    q = rng.randrange(n_pairs)
    seq = []
    for k, v in zip(keys, labels):
        seq += [TOK[k], TOK[v]]
    seq.append(TOK[keys[q]])
    return tuple(seq), TOK[labels[q]]


def corrupt(seq, target: int) -> tuple[int, ...]:
    """The prompt's corrupted twin for activation patching: the answer label is swapped
    for the first label that does not occur in the prompt. Same length, same keys."""
    other = next(TOK[l] for l in LABELS if TOK[l] not in seq)
    return tuple(other if t == target else t for t in seq)


# Hand-written, human-readable probe (named in the brief), plus seeded random probes.
FEATURED = ["A 7 B 3 A"]


def probe_set(seed: int, n_random: int, pair_range) -> list[tuple[tuple[int, ...], int]]:
    out = []
    for text in FEATURED:
        ids = encode(text)
        first = {ids[i]: ids[i + 1] for i in range(0, len(ids) - 1, 2)}
        out.append((tuple(ids), first[ids[-1]]))
    rng = random.Random(f"probe-{seed}")
    lo, hi = pair_range
    while len(out) < len(FEATURED) + n_random:
        n = lo + (len(out) % (hi - lo + 1))
        ex = sample(rng, n)
        if ex not in out:
            out.append(ex)
    return out


def eval_set(seed: int, per_n: int, pair_range) -> list[tuple[tuple[int, ...], int]]:
    rng = random.Random(f"eval-{seed}")
    out, seen = [], set()
    for n in range(pair_range[0], pair_range[1] + 1):
        while sum(1 for s, _ in out if len(s) == 2 * n + 1) < per_n:
            ex = sample(rng, n)
            if ex[0] not in seen:
                seen.add(ex[0])
                out.append(ex)
    return out


class TrainStream:
    """Infinite seeded batches; every batch has one pair count (equal lengths)."""

    def __init__(self, seed: int, batch_size: int, pair_range, exclude: set):
        self.rng = random.Random(f"train-{seed}")
        self.batch_size = batch_size
        self.pair_range = pair_range
        self.exclude = exclude
        self.rejected = 0

    def next(self):
        n = self.rng.randint(*self.pair_range)
        xs, ys = [], []
        while len(xs) < self.batch_size:
            seq, y = sample(self.rng, n)
            if seq in self.exclude:
                self.rejected += 1
                continue
            xs.append(seq)
            ys.append(y)
        return torch.tensor(xs), torch.tensor(ys)
