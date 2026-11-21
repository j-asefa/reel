"""Train a tiny nanochat model (karpathy/nanochat gpt.py, unmodified) on associative recall on
one CPU thread, and record it with circuitreel's nanochat adapter.

    python examples/nanochat_recall.py                         # vendored nanochat (tests/third_party)
    python examples/nanochat_recall.py --nanochat-dir ~/nanochat   # your checkout
    # writes runs/nanochat-recall/{run.json,dashboard.html,replay.html}; open either HTML offline

nanochat's model as is: rotary embeddings, QK-norm, grouped-query attention (4 query heads
sharing 2 key/value heads), value embeddings, relu^2 MLP, logit soft-capping. The adapter
records every query head's attention row and its measured effect on the answer.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent / "assoc_recall"))
import task  # noqa: E402

PAIR_RANGE = (2, 4)


@torch.no_grad()
def accuracy(model, examples):
    by_len = {}
    for s, y in examples:
        by_len.setdefault(len(s), []).append((s, y))
    correct = 0
    for exs in by_len.values():
        logits = model(torch.tensor([s for s, _ in exs]))
        correct += (logits[:, -1].argmax(-1) == torch.tensor([y for _, y in exs])).sum().item()
    return correct / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanochat-dir", default=str(ROOT / "tests/third_party/nanochat"),
                    help="directory containing the nanochat/ package")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="runs/nanochat-recall")
    args = ap.parse_args()
    os.environ.setdefault("NANOCHAT_DTYPE", "float32")      # CPU demo; nanochat picks bf16 on CUDA
    torch.set_num_threads(1)
    sys.path.insert(0, args.nanochat_dir)
    from nanochat.gpt import GPT, GPTConfig
    from circuitreel import Recorder
    from circuitreel.integrations.nanochat import attach

    torch.manual_seed(args.seed)
    cfg = GPTConfig(sequence_len=2 * PAIR_RANGE[1] + 1, vocab_size=len(task.VOCAB),
                    n_layer=2, n_head=4, n_kv_head=2, n_embd=64, window_pattern="L")
    model = GPT(cfg)
    model.init_weights()                                     # nanochat's own initialisation
    adapter = attach(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    probes = task.probe_set(args.seed, 5, PAIR_RANGE)
    held_out = task.eval_set(args.seed, 1000, PAIR_RANGE)
    monitor = [e for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
               for e in [x for x in held_out if len(x[0]) == 2 * n + 1][:200]]
    reference = [list(s) for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                 for s, _ in [e for e in held_out if len(e[0]) == 2 * n + 1][200:221]]
    stream = task.TrainStream(args.seed, 128, PAIR_RANGE, {s for s, _ in probes} | {s for s, _ in held_out})

    out = Path(args.out)
    rec = Recorder(model, [list(s) for s, _ in probes], [y for _, y in probes], every=args.every, taps=adapter.taps,
                   vocab=task.VOCAB, prompt_labels=[task.decode(s) for s, _ in probes], reference_prompts=reference,
                   eval_fn=lambda m: {"heldout_accuracy": accuracy(m, monitor)},
                   live_path=out / "run.json", total_steps=args.steps,
                   run_info={"name": "nanochat-assoc-recall", "seed": args.seed, "lr": args.lr,
                             "task": "associative recall: k1 v1 ... kn vn kq -> v(kq)",
                             "model": {"class": "karpathy/nanochat GPT (gpt.py unmodified)", "n_layers": 2,
                                       "n_heads": 4, "n_kv_heads": 2, "d_model": 64,
                                       "init": "nanochat init_weights()", "optimizer": "AdamW"},
                             "chance": {"uniform_label": 0.1, "copy_random_context_label": (1 / 2 + 1 / 3 + 1 / 4) / 3},
                             "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor)}-sequence held-out subset"})
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        x, y = stream.next()
        targets = torch.full_like(x, -1)                     # nanochat ignores -1: only the answer counts
        targets[:, -1] = y
        loss = model(x, targets=targets)
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(step, loss=loss)
    model.eval()
    acc = accuracy(model, held_out)
    rec.export(out / "run.json", dashboard=out / "dashboard.html", html=out / "replay.html",
               metrics={"held_out_all_accuracy": acc, "wall_clock_s": round(time.time() - t0, 1)})
    adapter.detach()
    torch.save(model.state_dict(), out / "model.pt")
    print(f"held-out accuracy (all {len(held_out)}): {acc:.4f} in {time.time() - t0:.0f}s\nwrote {out}/dashboard.html")


if __name__ == "__main__":
    main()
