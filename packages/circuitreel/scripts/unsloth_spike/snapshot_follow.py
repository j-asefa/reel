"""Snapshot streaming on a real fine-tune (docs/snapshot-streaming-measurements.md, "Two-machine check").

    python snapshot_follow.py train warm|plain|snap|inloop   [name]     # machine A
    python snapshot_follow.py probe <spool> <name> [follow] [all|latest] # machine B (or A, after training)
    python snapshot_follow.py compare <a.run.json> <b.run.json> <name>

Qwen3-0.6B, Unsloth, bf16, LoRA r=16, SST-2, 1000 steps of 16 x 512 tokens (the base_patch.py setup).
  plain   no circuitreel at all
  snap    SnapshotWriter only (10 snapshots + step 0), spool in $SPOOL_ROOT
  inloop  the Unsloth adapter's default in-loop recorder AND a SnapshotWriter on the same run, so the
          same weights can be probed both ways
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
CMD = sys.argv[1]
if CMD != "compare":
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
import torch  # noqa: E402

import common as C  # noqa: E402

STEPS = int(os.environ.get("FOLLOW_STEPS", 1000))
BLOCK, BATCH = 512, 16
SPOOL_ROOT = os.environ.get("SPOOL_ROOT", "/dev/shm/circuitreel")
REPLAYS = C.OUT.parent / "replays"


FP32 = os.environ.get("FOLLOW_DTYPE") == "fp32"          # prober only: the bf16 base, cast to float32
if os.environ.get("FOLLOW_DETERMINISTIC") == "1":       # reported experiment: do deterministic settings make processes agree?
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def load(seed):
    torch.manual_seed(seed)
    model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                                   max_seq_length=BLOCK, dtype=torch.bfloat16, load_in_4bit=False)
    if FP32:
        model = model.float()                           # the same bf16 values, held in float32
    model = FastLanguageModel.get_peft_model(model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=0.0, bias="none",
                                             target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False, random_state=seed)
    return model, tok


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


if CMD == "train":
    MODE = sys.argv[2]
    NAME = sys.argv[3] if len(sys.argv) > 3 else MODE
    steps = 30 if MODE == "warm" else STEPS
    model, tok = load(C.SEED)
    from datasets import load_dataset
    stream = []
    for row in load_dataset("stanfordnlp/sst2", split="train"):
        stream.extend(tok.encode(f"Review: {row['sentence'].strip()}\nSentiment: {'positive' if row['label'] == 1 else 'negative'}\n\n", add_special_tokens=False))
    data = torch.tensor(stream[:len(stream) // BLOCK * BLOCK]).view(-1, BLOCK)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(C.SEED))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    probes = C.probe_set(tok)
    res = {"env": C.env_info(), "mode": MODE, "name": NAME, "steps": steps}
    model.train()
    rec = snap = ad = None
    t0 = now()                                    # everything circuitreel does is inside the timed window
    if MODE == "inloop":
        from circuitreel.integrations.unsloth import attach
        ad = attach(model)
        rec = ad.recorder([p[1] for p in probes], [p[2] for p in probes], total_steps=steps, decode=tok.decode,
                          prompt_labels=[p[0] for p in probes], run_info={"name": f"follow-{NAME}-inloop", "seed": C.SEED})
    if MODE in ("snap", "inloop"):
        from circuitreel import SnapshotWriter
        snap = SnapshotWriter(model, f"{SPOOL_ROOT}/{NAME}", probes=10, total_steps=steps, run_info={"name": NAME})
    for s in range(1, steps + 1):
        batch = data[order[torch.arange((s - 1) * BATCH, s * BATCH) % len(order)]].cuda(non_blocking=True)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if rec is not None:
            rec.after_step(s, loss)
        if snap is not None:
            snap.after_step(s, loss)
    res["timed_s"] = now() - t0                   # the training loop; closing the spool is after it
    if snap is not None:
        t = time.perf_counter(); snap.close(); res["close_s"] = time.perf_counter() - t
        from circuitreel.snapshots import read_spool
        _, rows = read_spool(f"{SPOOL_ROOT}/{NAME}")
        res["snapshots"] = len(rows)
        res["clone_s_total"] = sum(r["clone_s"] for r in rows); res["clone_s_max"] = max(r["clone_s"] for r in rows)
        res["write_s_max"] = max(r["write_s"] for r in rows); res["snapshot_bytes"] = rows[0]["bytes"]
    if rec is not None:
        res["recorder_cost"] = rec.cost()
        REPLAYS.mkdir(exist_ok=True)
        rec.export(str(REPLAYS / f"follow_{NAME}_inloop.run.json"))
        ad.detach()
    print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1), flush=True)
    C.write(f"follow_train_{NAME}.json", res)

elif CMD == "probe":
    spool, NAME = sys.argv[2], sys.argv[3]
    follow = len(sys.argv) > 4 and sys.argv[4] == "follow"
    backlog = sys.argv[5] if len(sys.argv) > 5 else "all"
    from circuitreel.integrations.unsloth import attach
    from circuitreel.snapshots import MANIFEST, SpoolProber, gpu_identity
    model, tok = load(C.SEED + 1)                 # a different adapter initialisation: every weight must come from the spool
    ad = attach(model)
    probes = C.probe_set(tok)
    t_ready = time.time()
    deadline = time.time() + 300
    while not os.path.exists(os.path.join(spool, MANIFEST)):      # the trainer may still be loading
        if time.time() > deadline:
            raise SystemExit(f"no spool appeared at {spool}")
        time.sleep(0.5)
    rec = ad.recorder([p[1] for p in probes], [p[2] for p in probes], total_steps=STEPS, every=1, capture_initial=False,
                      cost_budget=None, decode=tok.decode, prompt_labels=[p[0] for p in probes],
                      run_info={"name": f"follow-{NAME}-prober", "seed": C.SEED})
    prober = SpoolProber(model, spool, rec, backlog=backlog, poll_s=0.2, allow_cast=FP32)
    res = {"env": C.env_info(), "name": NAME, "follow": follow, "backlog": backlog, "gpu": gpu_identity(model),
           "fp32": FP32, "deterministic": os.environ.get("FOLLOW_DETERMINISTIC") == "1"}
    try:
        t0 = time.time()
        order = prober.run(follow=follow, timeout_s=1500)
        res.update(order=order, skipped_while_following=prober.skipped_live, wall_s=time.time() - t0,
                   lag_s={str(k): v for k, v in prober.lag_s.items()}, probe_s={str(k): v for k, v in prober.probe_s.items()},
                   prober_ready_unix=t_ready, snapshots_info=rec.run_info.get("snapshots"))
        REPLAYS.mkdir(exist_ok=True)
        rec.export(str(REPLAYS / f"follow_{NAME}_prober.run.json"), dashboard=str(REPLAYS / f"follow_{NAME}_prober_dashboard.html"))
    except Exception as e:                        # noqa: BLE001  (the guard check expects a refusal)
        res["error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "snapshots_info")}, indent=1), flush=True)
    C.write(f"follow_probe_{NAME}.json", res)

elif CMD == "compare":
    from circuitreel.recorder import effect_delta
    a, b, NAME = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), sys.argv[4]
    oa = {(o["step"], o["prompt"]): o for o in a["observations"]}
    ob = {(o["step"], o["prompt"]): o for o in b["observations"]}
    res = {"name": NAME, "steps_equal": a["steps"] == b["steps"], "observations": [len(oa), len(ob)],
           "focus_equal": (a["probe"].get("focus") or {}).get("steps") == (b["probe"].get("focus") or {}).get("steps")}
    worst = {"baseline_margin": 0.0, "baseline_logprob": 0.0, "effect_margin": 0.0, "effect_logprob": 0.0, "direct": 0.0}
    missing = 0
    for key in oa.keys() & ob.keys():
        x, y = oa[key], ob[key]
        for q in ("margin", "logprob"):
            worst[f"baseline_{q}"] = max(worst[f"baseline_{q}"], abs(x["baseline"][q] - y["baseline"][q]))
        if set(x["effects"]) != set(y["effects"]):
            missing += 1
        for iid in x["effects"].keys() & y["effects"].keys():
            for q in ("margin", "logprob"):
                worst[f"effect_{q}"] = max(worst[f"effect_{q}"], abs(effect_delta(x, iid, q) - effect_delta(y, iid, q)))
        for hid in (x.get("direct") or {}).keys() & (y.get("direct") or {}).keys():
            for k in x["direct"][hid]:
                worst["direct"] = max(worst["direct"], abs(x["direct"][hid][k] - y["direct"][hid][k]))
    # prompt-averaged agreement: per cell (step x intervention, all prompts pooled), do the two means
    # differ by no more than the wider of the two 95% bootstrap intervals' half-widths?
    from circuitreel.stats import run_stats
    sa = run_stats(a, kinds=["zero", "mean"], metric="margin", by_group=False, changes=False)["cells"]
    sb = {(c["kind"], c["step"], c["target"]): c for c in run_stats(b, kinds=["zero", "mean"], metric="margin", by_group=False, changes=False)["cells"]}
    n = ok = same_verdict = 0
    worst_mean = 0.0
    worst_cell = None
    for c in sa:
        d = sb.get((c["kind"], c["step"], c["target"]))
        if d is None or c.get("mean") is None or d.get("mean") is None or not c.get("ci") or not d.get("ci"):
            continue
        n += 1
        half = max((c["ci"][1] - c["ci"][0]) / 2, (d["ci"][1] - d["ci"][0]) / 2)
        diff = abs(c["mean"] - d["mean"])
        ok += diff <= half
        same_verdict += c["verdict"] == d["verdict"]
        if diff > worst_mean:
            worst_mean, worst_cell = diff, [c["kind"], c["step"], c["target"], c["mean"], d["mean"], half]
    res["prompt_averaged"] = {"cells_compared": n, "within_interval": ok, "share_within_interval": ok / n if n else None,
                              "same_verdict_share": same_verdict / n if n else None,
                              "max_abs_difference_of_means": worst_mean, "worst_cell": worst_cell}
    res.update(max_abs_difference=worst, observations_with_different_effect_sets=missing,
               has_direct=[bool(next(iter(oa.values())).get("direct")), bool(next(iter(ob.values())).get("direct"))])
    print(json.dumps(res, indent=1))
    C.write(f"follow_compare_{NAME}.json", res)
