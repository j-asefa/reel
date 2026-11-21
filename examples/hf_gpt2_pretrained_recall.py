"""Fine-tune real pretrained GPT-2 (124M, 12 layers x 12 heads) on associative recall and
record all 144 heads with circuitreel. Step 0 shows what the pretrained model already does.

    python examples/hf_gpt2_pretrained_recall.py     # downloads `gpt2` once (~550 MB)
    circuitreel serve runs/gpt2-pretrained --port 8040   # optional: watch live
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, Trainer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent / "assoc_recall"))
import task  # noqa: E402

from circuitreel.integrations.hf import HFCircuitreelCallback  # noqa: E402
from circuitreel.integrations.hf_attention import attach  # noqa: E402

PAIR_RANGE = (2, 4)


def gpt2_ids(tok):
    """Task vocabulary -> GPT-2 token ids: ' A'..' H' and ' 0'..' 9' are single GPT-2 tokens."""
    ids = []
    for s in task.VOCAB:
        enc = tok.encode(" " + s)
        assert len(enc) == 1, s
        ids.append(enc[0])
    return ids


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, batch, exclude, to_gpt2):
        self.seed, self.batch, self.exclude, self.map = seed, batch, exclude, to_gpt2

    def __iter__(self):
        stream = task.TrainStream(self.seed, self.batch, PAIR_RANGE, self.exclude)
        while True:
            xs, ys = stream.next()
            for x, y in zip(xs.tolist(), ys.tolist()):
                ids = [self.map[t] for t in x] + [self.map[y]]
                yield {"input_ids": torch.tensor(ids), "labels": torch.tensor([-100] * len(x) + [self.map[y]])}


@torch.no_grad()
def accuracy(model, examples, to_gpt2):
    by_len = {}
    for s, y in examples:
        by_len.setdefault(len(s), []).append((s, y))
    correct = 0
    for exs in by_len.values():
        x = torch.tensor([[to_gpt2[t] for t in s] for s, _ in exs])
        pred = model(x).logits[:, -1].argmax(-1)
        correct += (pred == torch.tensor([to_gpt2[y] for _, y in exs])).sum().item()
    return correct / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--every", type=int, default=2)
    # at lr 1e-4 the pretrained model solves the task within ~4 steps; 1e-5 makes the transition resolvable
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gpt2-pretrained")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
    attach(model)
    to_gpt2 = gpt2_ids(tok)

    probes = task.probe_set(args.seed, 5, PAIR_RANGE)
    held_out = task.eval_set(args.seed, 1000, PAIR_RANGE)
    monitor = [e for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1) for e in [x for x in held_out if len(x[0]) == 2 * n + 1][:200]]
    # mean-ablation reference: 63 other held-out sequences (21 per pair count), inputs only
    reference = [[to_gpt2[t] for t in s] for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                 for s, _ in [e for e in held_out if len(e[0]) == 2 * n + 1][200:221]]
    exclude = {s for s, _ in probes} | {s for s, _ in held_out}

    cb = HFCircuitreelCallback(
        [[to_gpt2[t] for t in s] for s, _ in probes], [to_gpt2[y] for _, y in probes], every=args.every, out_dir=args.out,
        decode=lambda i: tok.decode([i]), prompt_labels=[task.decode(s) for s, _ in probes],
        eval_fn=lambda m: {"heldout_accuracy": accuracy(m, monitor, to_gpt2)},
        reference_prompts=reference,
        run_info={"name": "gpt2-pretrained-assoc-recall", "seed": args.seed,
                  "task": "associative recall: k1 v1 ... kn vn kq -> v(kq), GPT-2 tokens ' A'..' H', ' 0'..' 9'",
                  "model": {"class": "transformers.GPT2LMHeadModel.from_pretrained('gpt2')", "n_layers": 12, "n_heads": 12, "d_model": 768},
                  "train": {"steps": args.steps, "lr": args.lr, "batch": args.batch, "optimizer": "AdamW (Trainer default)",
                            "loss": "cross-entropy on the answer token only"},
                  "chance": {"uniform_label": 0.1, "copy_random_context_label": (1 / 2 + 1 / 3 + 1 / 4) / 3},
                  "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor)}-sequence held-out subset (argmax over the full GPT-2 vocabulary)"})
    targs = TrainingArguments(output_dir=str(Path(args.out) / "trainer"), max_steps=args.steps, per_device_train_batch_size=args.batch,
                              learning_rate=args.lr, lr_scheduler_type="constant", logging_steps=args.every, report_to=[],
                              save_strategy="no", use_cpu=True, seed=args.seed, disable_tqdm=True, dataloader_num_workers=0)
    print(f"step-0 held-out accuracy (all {len(held_out)}): {accuracy(model.eval(), held_out, to_gpt2):.4f}", flush=True)
    Trainer(model=model, args=targs, train_dataset=Stream(args.seed, args.batch, exclude, to_gpt2), callbacks=[cb]).train()
    print(f"final held-out accuracy (all {len(held_out)}): {accuracy(model.eval(), held_out, to_gpt2):.4f}")
    print(f"wrote {args.out}/dashboard.html")


if __name__ == "__main__":
    main()
