"""A TransformerLens 4 model (TransformerBridge.boot_native) trained on associative recall,
recorded through circuitreel's TransformerLens adapter. TL's own hook points are the
capture site; the model code is TransformerLens', unmodified.

    python examples/tl_recall.py            # -> runs/tl-recall/{run.json,dashboard.html,replay.html}
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformer_lens import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

sys.path.insert(0, str(Path(__file__).resolve().parent / "assoc_recall"))
import task  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.transformer_lens import attach  # noqa: E402

PAIR_RANGE = (2, 4)


@torch.no_grad()
def accuracy(model, examples):
    by_len = {}
    for s, y in examples:
        by_len.setdefault(len(s), []).append((s, y))
    correct = 0
    for exs in by_len.values():
        pred = model(torch.tensor([s for s, _ in exs]))[:, -1].argmax(-1)
        correct += (pred == torch.tensor([y for _, y in exs])).sum().item()
    return correct / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs/tl-recall")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    cfg = TransformerBridgeConfig(n_layers=2, n_heads=4, d_model=64, d_head=16, d_mlp=256, n_ctx=2 * PAIR_RANGE[1] + 1,
                                  d_vocab=len(task.VOCAB), act_fn="gelu", normalization_type="LN", seed=args.seed)
    model = TransformerBridge.boot_native(cfg)
    adapter = attach(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    probes = task.probe_set(args.seed, 5, PAIR_RANGE)
    held_out = task.eval_set(args.seed, 1000, PAIR_RANGE)
    monitor = [e for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1) for e in [x for x in held_out if len(x[0]) == 2 * n + 1][:200]]
    reference = [list(s) for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                 for s, _ in [e for e in held_out if len(e[0]) == 2 * n + 1][200:221]]
    stream = task.TrainStream(args.seed, 128, PAIR_RANGE, {s for s, _ in probes} | {s for s, _ in held_out})

    out = Path(args.out)
    rec = Recorder(model, [list(s) for s, _ in probes], [y for _, y in probes], every=args.every, taps=adapter.taps,
                   vocab=task.VOCAB, prompt_labels=[task.decode(s) for s, _ in probes], reference_prompts=reference,
                   eval_fn=lambda m: {"heldout_accuracy": accuracy(m, monitor)},
                   live_path=out / "run.json", total_steps=args.steps,
                   run_info={"name": "tl-bridge-assoc-recall", "seed": args.seed,
                             "task": "associative recall: k1 v1 ... kn vn kq -> v(kq)",
                             "model": {"class": "transformer_lens TransformerBridge.boot_native", "n_layers": 2, "n_heads": 4, "d_model": 64},
                             "chance": {"uniform_label": 0.1, "copy_random_context_label": (1 / 2 + 1 / 3 + 1 / 4) / 3},
                             "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor)}-sequence held-out subset"})
    model.train()
    for step in range(1, args.steps + 1):
        x, y = stream.next()
        loss = F.cross_entropy(model(x)[:, -1], y)
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(step, loss=loss)
    model.eval()
    acc = accuracy(model, held_out)
    rec.export(out / "run.json", dashboard=out / "dashboard.html", html=out / "replay.html",
               metrics={"held_out_all_accuracy": acc})
    print(f"held-out accuracy (all {len(held_out)}): {acc:.4f}\nwrote {out}/dashboard.html")


if __name__ == "__main__":
    main()
