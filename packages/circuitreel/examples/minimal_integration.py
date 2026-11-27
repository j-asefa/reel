"""The whole circuitreel integration for someone else's model, in one file.

Nothing here imports the associative-recall demo. The model writes attention by
hand (materialised softmax) to show the tap works with either style.

    python examples/minimal_integration.py   # -> runs/minimal/run.json + replay.html
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from circuitreel import AttentionTap, Recorder


class MyAttention(nn.Module):
    def __init__(self, d, n_heads, layer):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.tap = AttentionTap(layer, n_heads)                      # (1) one tap per attention layer

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in self.qkv(x).split(C, -1))
        scale = 1 / math.sqrt(self.dh)
        att = (q @ k.transpose(-1, -2) * scale).masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -math.inf)
        y = att.softmax(-1) @ v                                      # per-head outputs (B, H, T, Dh)
        y = self.tap(y, q, k, v, scale=scale)                        # (2) capture + ablation point
        return self.proj(y.transpose(1, 2).reshape(B, T, C))         #     ... before the output projection


class MyModel(nn.Module):
    def __init__(self, vocab=16, d=32, n_heads=4, n_layers=2, max_len=12):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.layers = nn.ModuleList(MyAttention(d, n_heads, i) for i in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.out = nn.Linear(d, vocab)

    def forward(self, ids):
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))
        for n, a in zip(self.norms, self.layers):
            x = x + a(n(x))
        return self.out(x)


def main():
    torch.set_num_threads(1)   # tiny model: extra threads only add overhead
    torch.manual_seed(0)
    model = MyModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    vocab = [chr(ord("a") + i) for i in range(16)]
    # toy task: predict the token three positions back
    prompts = [[1, 2, 3, 4, 5, 6], [9, 8, 7, 6, 5, 4]]
    targets = [3, 7]

    rec = Recorder(model, prompts, targets, every=20, heads="all", vocab=vocab,      # (3) setup
                   run_info={"name": "minimal-integration", "seed": 0})
    g = torch.Generator().manual_seed(1)
    for step in range(1, 201):
        x = torch.randint(0, 16, (64, 8), generator=g)
        logits = model(x)[:, 3:]                         # position t predicts x[t-3]
        loss = F.cross_entropy(logits.reshape(-1, 16), x[:, :-3].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(step, loss=loss)                                              # (4) after each update
    rec.export("runs/minimal/run.json", html="runs/minimal/replay.html")             # (5) export
    print("wrote runs/minimal/replay.html")


if __name__ == "__main__":
    main()
