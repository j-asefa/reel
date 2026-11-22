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


def load(seed):
    torch.manual_seed(seed)
    model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                                   max_seq_length=BLOCK, dtype=torch.bfloat16, load_in_4bit=False)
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
    prober = SpoolProber(model, spool, rec, backlog=backlog, poll_s=0.2)
    res = {"env": C.env_info(), "name": NAME, "follow": follow, "backlog": backlog, "gpu": gpu_identity(model)}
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
    res.update(max_abs_difference=worst, observations_with_different_effect_sets=missing,
               has_direct=[bool(next(iter(oa.values())).get("direct")), bool(next(iter(ob.values())).get("direct"))])
    print(json.dumps(res, indent=1))
    C.write(f"follow_compare_{NAME}.json", res)
