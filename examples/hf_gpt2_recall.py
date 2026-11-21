"""A stock Hugging Face GPT-2 (no code edits) trained with transformers.Trainer on the
associative-recall task, recorded by circuitreel through the attention-interface adapter.

    python examples/hf_gpt2_recall.py              # -> runs/hf-gpt2/{run.json,dashboard.html,replay.html}
    circuitreel serve runs/hf-gpt2 --port 8040     # optional: watch it live from another terminal
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent / "assoc_recall"))
import task  # noqa: E402  (data only; no model code is shared with the other demo)

from circuitreel.integrations.hf import HFCircuitreelCallback  # noqa: E402
from circuitreel.integrations.hf_attention import attach  # noqa: E402

PAIR_RANGE = (2, 4)


class RecallStream(torch.utils.data.IterableDataset):
    """Training examples; each consecutive run of `batch` examples shares one length."""

    def __init__(self, seed, batch, exclude):
        self.seed, self.batch, self.exclude = seed, batch, exclude

    def __iter__(self):
        stream = task.TrainStream(self.seed, self.batch, PAIR_RANGE, self.exclude)
        while True:
            xs, ys = stream.next()
            for x, y in zip(xs.tolist(), ys.tolist()):
                ids = x + [y]                                    # loss only on the answer position
                yield {"input_ids": torch.tensor(ids), "labels": torch.tensor([-100] * len(x) + [y])}


@torch.no_grad()
def accuracy(model, examples):
    by_len = {}
    for s, y in examples:
        by_len.setdefault(len(s), []).append((s, y))
    correct = 0
    for exs in by_len.values():
        logits = model(torch.tensor([s for s, _ in exs])).logits[:, -1]
        correct += (logits.argmax(-1) == torch.tensor([y for _, y in exs])).sum().item()
    return correct / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hf-gpt2")
    ap.add_argument("--lr", type=float, default=1e-3)
    # Measured (seed 0, 1500 steps): with the stock initializer_range=0.02 the model stays on the
    # "copy a random in-context label" plateau (~36% held-out), even at lr 3e-3, after 4000 steps,
    # or with untied embeddings. With 0.1 it reaches >=99% by step 170. See README.
    ap.add_argument("--init-range", type=float, default=0.1, help="GPT2Config.initializer_range (stock GPT-2: 0.02)")
    ap.add_argument("--untie", action="store_true", help="separate input and output embeddings (stock GPT-2 ties them)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    set_seed(args.seed)

    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(task.VOCAB), n_positions=2 * PAIR_RANGE[1] + 2, n_embd=64,
                                       n_layer=2, n_head=4, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                                       bos_token_id=0, eos_token_id=0, attn_implementation="sdpa",
                                       initializer_range=args.init_range, tie_word_embeddings=not args.untie))
    attach(model)                                                # the only model-side step

    probes = task.probe_set(args.seed, 5, PAIR_RANGE)
    held_out = task.eval_set(args.seed, 1000, PAIR_RANGE)
    monitor = [e for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1) for e in [x for x in held_out if len(x[0]) == 2 * n + 1][:200]]
    # mean-ablation reference: 63 other held-out sequences (21 per pair count), inputs only
    reference = [list(s) for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                 for s, _ in [e for e in held_out if len(e[0]) == 2 * n + 1][200:221]]
    exclude = {s for s, _ in probes} | {s for s, _ in held_out}

    callback = HFCircuitreelCallback(
        [list(s) for s, _ in probes], [y for _, y in probes], every=args.every, out_dir=args.out,
        vocab=task.VOCAB, prompt_labels=[task.decode(s) for s, _ in probes],
        eval_fn=lambda m: {"heldout_accuracy": accuracy(m, monitor)},
        reference_prompts=reference,
        run_info={"name": "hf-gpt2-assoc-recall", "seed": args.seed, "task": "associative recall: k1 v1 ... kn vn kq -> v(kq)",
                  "model": {"class": "transformers.GPT2LMHeadModel (stock)", "n_layers": 2, "n_heads": 4, "d_model": 64},
                  "chance": {"uniform_label": 0.1, "copy_random_context_label": (1 / 2 + 1 / 3 + 1 / 4) / 3},
                  "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor)}-sequence held-out subset"})
    targs = TrainingArguments(output_dir=str(Path(args.out) / "trainer"), max_steps=args.steps, per_device_train_batch_size=128,
                              learning_rate=args.lr, weight_decay=0.01, lr_scheduler_type="constant", logging_steps=args.every,
                              report_to=[], save_strategy="no", use_cpu=True, seed=args.seed, disable_tqdm=True,
                              dataloader_num_workers=0)
    Trainer(model=model, args=targs, train_dataset=RecallStream(args.seed, 128, exclude), callbacks=[callback]).train()
    print(f"held-out accuracy (all {len(held_out)}): {accuracy(model.eval(), held_out):.4f}")
    print(f"wrote {args.out}/dashboard.html")


if __name__ == "__main__":
    main()
