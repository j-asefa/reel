"""A second, independent model used only by tests (does not import the demo).

Differs from the demo on purpose: separate q/k/v projections, explicit (materialised)
softmax attention, tied embeddings, residual dropout.
"""
import math

import torch
from torch import nn

from circuitreel import AttentionTap


class Attn(nn.Module):
    def __init__(self, d, n_heads, layer):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        self.tap = AttentionTap(layer, n_heads)
        self.last_probs = None   # exposed so tests can compare against the model's own probabilities

    def forward(self, x):
        B, T, C = x.shape
        split = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scale = 0.7 / math.sqrt(self.dh)      # non-default scale, passed explicitly to the tap
        s = (q @ k.transpose(-1, -2)) * scale
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1), float("-inf"))
        p = s.softmax(-1)
        self.last_probs = p.detach()
        y = p @ v
        y = self.tap(y, q, k, v, scale=scale)
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class Tiny(nn.Module):
    def __init__(self, vocab=12, d=16, n_heads=2, n_layers=2, max_len=16, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.1)
        self.attn = nn.ModuleList(Attn(d, n_heads, i) for i in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d)

    def forward(self, ids):
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for n, a in zip(self.norms, self.attn):
            x = x + self.drop(a(n(x)))
        return self.ln(x) @ self.emb.weight.T
