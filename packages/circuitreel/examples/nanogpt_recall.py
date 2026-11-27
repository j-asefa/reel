"""Train a nanoGPT model (karpathy/nanoGPT model.py, unmodified) on associative recall and
record it with circuitreel's nanoGPT adapter.

    python examples/nanogpt_recall.py --model-py path/to/your/nanoGPT/model.py
    # default: the unmodified copy vendored for tests (tests/third_party/nanogpt/model.py)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "assoc_recall"))
import task  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.nanogpt import attach  # noqa: E402

PAIR_RANGE = (2, 4)
ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def accuracy(model, examples):
    by_len = {}
    for s, y in examples:
        by_len.setdefault(len(s), []).append((s, y))
    correct = 0
    for exs in by_len.values():
        logits, _ = model(torch.tensor([s for s, _ in exs]))       # nanoGPT returns last-position logits
        correct += (logits[:, -1].argmax(-1) == torch.tensor([y for _, y in exs])).sum().item()
    return correct / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-py", default=str(ROOT / "tests/third_party/nanogpt/model.py"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/nanogpt-recall")
    # Measured (seed 0, 1500 steps): with nanoGPT's own init (normal std 0.02) the model stays on
    # the ~36% "copy a random in-context label" plateau, as stock-initialised GPT-2 did. A larger
    # init escapes it. 0 keeps nanoGPT's init.
    ap.add_argument("--init-std", type=float, default=0.1, help="re-initialise Linear/Embedding weights with this std (0 = nanoGPT's own)")
    args = ap.parse_args()
    torch.set_num_threads(1)

    spec = importlib.util.spec_from_file_location("nanogpt_model", args.model_py)
    nanogpt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nanogpt)

    torch.manual_seed(args.seed)
    model = nanogpt.GPT(nanogpt.GPTConfig(block_size=2 * PAIR_RANGE[1] + 1, vocab_size=len(task.VOCAB),
                                          n_layer=2, n_head=4, n_embd=64, dropout=0.0, bias=True))
    if args.init_std > 0:
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                    mod.weight.normal_(0.0, args.init_std)
    adapter = attach(model)
    opt = model.configure_optimizers(weight_decay=0.01, learning_rate=1e-3, betas=(0.9, 0.95), device_type="cpu")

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
                   run_info={"name": "nanogpt-assoc-recall", "seed": args.seed, "init_std": args.init_std or "nanoGPT default (0.02)",
                             "task": "associative recall: k1 v1 ... kn vn kq -> v(kq)",
                             "model": {"class": "karpathy/nanoGPT GPT (model.py unmodified)", "n_layers": 2, "n_heads": 4, "d_model": 64},
                             "chance": {"uniform_label": 0.1, "copy_random_context_label": (1 / 2 + 1 / 3 + 1 / 4) / 3},
                             "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor)}-sequence held-out subset"})
    model.train()
    for step in range(1, args.steps + 1):
        x, y = stream.next()
        # nanoGPT's loss: targets -1 are ignored, so only the answer position counts
        targets = torch.full_like(x, -1)
        targets[:, -1] = y
        _, loss = model(x, targets=targets)
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(step, loss=loss)
    model.eval()
    acc = accuracy(model, held_out)
    rec.export(out / "run.json", dashboard=out / "dashboard.html", html=out / "replay.html",
               metrics={"held_out_all_accuracy": acc})
    print(f"held-out accuracy (all {len(held_out)}): {acc:.4f}\nwrote {out}/dashboard.html")


if __name__ == "__main__":
    main()
