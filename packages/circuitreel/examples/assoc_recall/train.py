"""Train the associative-recall demo and record a circuitreel replay.

    python examples/assoc_recall/train.py --config smoke
    python examples/assoc_recall/train.py --config demo
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task  # noqa: E402
from model import Config, TinyTransformer  # noqa: E402

from circuitreel import DirectReadout, Recorder  # noqa: E402

CONFIGS = {
    # seconds on a laptop CPU; checks the plumbing, not learning
    "smoke": dict(steps=60, every=20, batch_size=32, d_model=32, d_mlp=64, lr=1e-3, eval_per_n=100, n_probes=3),
    # minutes on a laptop CPU; long enough for the recall circuit to form
    "demo": dict(steps=1500, every=10, batch_size=128, d_model=64, d_mlp=256, lr=1e-3, eval_per_n=1000, n_probes=5),
}
PAIR_RANGE = (2, 4)


@torch.no_grad()
def evaluate(model, examples, device):
    model.eval()
    by_n = {}
    for seq, y in examples:
        by_n.setdefault(len(seq), []).append((seq, y))
    res = {}
    for L, exs in sorted(by_n.items()):
        x = torch.tensor([s for s, _ in exs], device=device)
        y = torch.tensor([t for _, t in exs], device=device)
        pred = model(x)[:, -1].argmax(-1)
        n = (L - 1) // 2
        res[f"{n}_pairs"] = {"n": len(exs), "accuracy": (pred == y).float().mean().item(),
                             "chance_uniform_label": 1 / len(task.LABELS),
                             "chance_copy_random_context_label": 1 / n}
    model.train()
    total = sum(r["n"] for r in res.values())
    res["all"] = {"n": total, "accuracy": sum(r["accuracy"] * r["n"] for r in res.values()) / total,
                  "chance_uniform_label": 1 / len(task.LABELS),
                  "chance_copy_random_context_label":
                      sum(r["chance_copy_random_context_label"] * r["n"] for r in res.values()) / total}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, default="smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (default runs/<config>-seed<seed>)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 is fastest for this tiny model)")
    ap.add_argument("--no-record", action="store_true", help="train without the recorder (for timing)")
    ap.add_argument("--tracker", action="append", default=[], choices=["tensorboard", "trackio", "wandb"],
                    help="also send circuitreel metrics to a tracker (repeatable); wandb honours WANDB_MODE")
    args = ap.parse_args(argv)
    c = CONFIGS[args.config]
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out or f"runs/{args.config}-seed{args.seed}")
    device = torch.device(args.device)

    torch.manual_seed(args.seed)
    cfg = Config(vocab_size=len(task.VOCAB), max_len=2 * PAIR_RANGE[1] + 1,
                 d_model=c["d_model"], d_mlp=c["d_mlp"])
    model = TinyTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.01)

    probes = task.probe_set(args.seed, c["n_probes"], PAIR_RANGE)
    held_out = task.eval_set(args.seed, c["eval_per_n"], PAIR_RANGE)
    exclude = {s for s, _ in probes} | {s for s, _ in held_out}
    stream = task.TrainStream(args.seed, c["batch_size"], PAIR_RANGE, exclude)

    # ---- circuitreel: 1) setup (also records step 0) ----
    # fixed held-out subset evaluated at every sampled step (the full set is used at the end)
    # mean-ablation reference: 63 other held-out sequences (21 per pair count), inputs only
    reference = [list(s) for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                 for s, _ in [e for e in held_out if len(e[0]) == 2 * n + 1][200:221]]
    monitor_set = [ex for n in range(PAIR_RANGE[0], PAIR_RANGE[1] + 1)
                   for ex in [e for e in held_out if len(e[0]) == 2 * n + 1][:200]]
    sinks, finish = [], []
    if "tensorboard" in args.tracker:
        from circuitreel.integrations import TensorBoardSink
        sinks.append(TensorBoardSink(out / "tensorboard"))
    if "trackio" in args.tracker:
        import trackio
        from circuitreel.integrations import TrackioSink
        trackio.init(project="circuitreel", name=f"{args.config}-seed{args.seed}", config=c, embed=False)
        sinks.append(TrackioSink()); finish.append(trackio.finish)
    if "wandb" in args.tracker:
        import wandb
        from circuitreel.integrations import WandbSink
        wandb.init(project="circuitreel", name=f"{args.config}-seed{args.seed}", config=c, dir=str(out))
        sinks.append(WandbSink()); finish.append(wandb.finish)
    rec = None
    n_mix = [(PAIR_RANGE[0] + i) for i in range(PAIR_RANGE[1] - PAIR_RANGE[0] + 1)]
    chance = {"uniform_label": 1 / len(task.LABELS),
              "copy_random_context_label": sum(1 / n for n in n_mix) / len(n_mix)}   # equal-size groups
    if not args.no_record:
        # optional: also record what each head writes straight to the answer (direct logit attribution)
        direct = DirectReadout({i: b.attn.out_proj for i, b in enumerate(model.blocks)}, model.ln_f, model.head)
        rec = Recorder(model, prompts=[s for s, _ in probes], targets=[y for _, y in probes],
                       every=c["every"], heads="all", vocab=task.VOCAB, direct=direct,
                       # optional: activation patching from each prompt's corrupted twin (answer label swapped)
                       corrupted_prompts=[task.corrupt(s, y) for s, y in probes],
                       prompt_labels=[task.decode(s) for s, _ in probes],
                       run_info={"name": f"assoc-recall-{args.config}", "seed": args.seed,
                                 "model": {"class": "TinyTransformer", **cfg.__dict__},
                                 "train": {**c, "optimizer": "AdamW", "pair_range": PAIR_RANGE,
                                           "loss": "cross-entropy on the final position only"},
                                 "task": "associative recall: k1 v1 ... kn vn kq -> v(kq)",
                                 "chance": chance,
                                 "eval_hook": f"heldout_accuracy = accuracy on a fixed {len(monitor_set)}-sequence subset "
                                              f"of the held-out set (200 per pair count)"},
                       # measured inside the recorder's isolated probe (eval, no_grad, forked RNG)
                       eval_fn=lambda m: {"heldout_accuracy": evaluate(m, monitor_set, device)["all"]["accuracy"]},
                       live_path=out / "run.json", total_steps=c["steps"], sinks=sinks,
                       reference_prompts=reference)

    t0 = time.perf_counter()
    probe_time = 0.0
    for step in range(1, c["steps"] + 1):
        x, y = stream.next()
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x)[:, -1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if rec:
            tp = time.perf_counter()
            rec.after_step(step, loss=loss)        # ---- circuitreel: 2) after each update ----
            probe_time += time.perf_counter() - tp
    elapsed = time.perf_counter() - t0

    results = evaluate(model, held_out, device)
    final = {}
    model.eval()
    with torch.no_grad():
        for seq, yt in probes:
            p = torch.softmax(model(torch.tensor([seq], device=device))[0, -1], -1)
            final[task.decode(seq)] = {"target": task.VOCAB[yt], "p_target": p[yt].item(),
                                       "predicted": task.VOCAB[p.argmax().item()]}
    metrics = {
        "held_out": results,
        "probe_prompts_final": final,
        "train_seconds": elapsed, "probe_seconds": probe_time,
        "train_sequences_rejected_as_held_out": stream.rejected,
        "hardware": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                     "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                     "python": platform.python_version(), "torch": torch.__version__, "device": str(device)},
    }
    print(json.dumps({"elapsed_s": round(elapsed, 2), "probe_s": round(probe_time, 2),
                      "held_out_accuracy": round(results["all"]["accuracy"], 4),
                      "per_n": {k: round(v["accuracy"], 4) for k, v in results.items() if k != "all"},
                      "final_loss": round(loss.item(), 4)}, indent=1))
    if rec:
        # ---- circuitreel: 3) export ----
        run = rec.export(out / "run.json", dashboard=out / "dashboard.html", html=out / "replay.html", metrics=metrics)
        print(f"recorded {len(run['steps'])} steps x {len(run['prompts'])} prompts x "
              f"{len(run['probe']['heads'])} heads -> {out/'dashboard.html'} (+ replay.html)")
    for f in finish:
        f()
    return model, metrics


if __name__ == "__main__":
    main()
