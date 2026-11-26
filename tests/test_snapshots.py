"""Snapshot spool: the trainer writes weights, a second model copy probes them.

The central test trains once with an in-loop Recorder and once with only a SnapshotWriter,
probes the spool afterwards in a separately built model, and requires identical records."""
import copy
import json
import threading
import time

import pytest
import torch

pytest.importorskip("safetensors")

from circuitreel import Recorder, validate_run  # noqa: E402
from circuitreel.snapshots import (INDEX, MANIFEST, SnapshotWriter, SpoolError, SpoolProber, base_fingerprint,  # noqa: E402
                                   read_spool, refuse_same_gpu, step_file)
from tiny_model import Tiny  # noqa: E402

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
STEPS = 12


def build(seed=7, dropout=0.2):
    """A model where only the attention q and o projections train, like an adapter."""
    torch.manual_seed(seed)
    m = Tiny(dropout=dropout)
    for n, p in m.named_parameters():
        p.requires_grad_(".q." in n or ".o." in n)
    return m


def train(model, hook, steps=STEPS):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-2)
    g = torch.Generator().manual_seed(11)
    data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(steps)]
    torch.manual_seed(1234)                                   # training RNG (dropout)
    for s, x in enumerate(data, 1):
        model.train()
        loss = torch.nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        hook(s, loss)
    return model


def recorder(model, **kw):
    return Recorder(model, PROMPTS, TARGETS, every=1, capture_initial=False, cost_budget=None, **kw)


def comparable(run):
    """The measured content of a record: observations and losses, without timings or identity."""
    return json.dumps({"steps": run["steps"], "observations": run["observations"], "train_loss": run["train_loss"],
                       "interventions": run["interventions"]["list"]}, sort_keys=True)


def test_probing_the_spool_afterwards_equals_probing_in_the_loop(tmp_path):
    # in the loop
    m1 = build()
    rec1 = Recorder(m1, PROMPTS, TARGETS, every=3, cost_budget=None)
    train(m1, rec1.after_step)
    # snapshots only; training itself must come out bit-identical
    m2 = build()
    with SnapshotWriter(m2, tmp_path / "spool", every=3, total_steps=STEPS) as snap:
        train(m2, snap.after_step)
    for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), n
    manifest, rows = read_spool(tmp_path / "spool")
    assert manifest["state"] == "finished" and [r["step"] for r in rows] == [0, 3, 6, 9, 12]
    assert not list((tmp_path / "spool").glob("*.tmp"))
    # a separately built copy of the model probes the spool
    worker = build()
    rec2 = recorder(worker, total_steps=STEPS)
    order = SpoolProber(worker, tmp_path / "spool", rec2).run()
    assert order == [0, 3, 6, 9, 12]
    run1, run2 = rec1.to_dict(), rec2.to_dict()
    validate_run(run2)
    assert comparable(run1) == comparable(run2)
    info = run2["run"]["snapshots"]
    assert info["spool_state"] == "finished" and info["skipped_while_following"] == []
    assert info["trainer_blocked_s"]["total"] >= 0 and set(info["lag_s"]) == {"0", "3", "6", "9", "12"}


def test_writer_schedule_files_and_inline_mode(tmp_path):
    m = build()
    snap = SnapshotWriter(m, tmp_path / "s", probes=3, total_steps=10, background=False)
    took = [s for s in range(1, 11) if snap.after_step(s, loss=0.5)]
    assert took == [4, 8, 10]                                  # ceil(10/3)=4, plus the last step
    assert not snap.after_step(8)                              # never twice
    snap.close()
    manifest, rows = read_spool(tmp_path / "s")
    assert [r["step"] for r in rows] == [0, 4, 8, 10] and rows[1]["loss"] == 0.5 and rows[0]["loss"] is None
    assert all((tmp_path / "s" / step_file(r["step"])).stat().st_size == r["bytes"] for r in rows)
    assert manifest["trainable_bytes"] == sum(p.numel() * 4 for p in m.parameters() if p.requires_grad)
    with pytest.raises(SpoolError, match="already holds a spool"):
        SnapshotWriter(m, tmp_path / "s", every=1)
    with pytest.raises(ValueError, match="exactly one"):
        SnapshotWriter(m, tmp_path / "t")


def test_snapshots_hold_the_weights_of_their_step_not_later_ones(tmp_path):
    m = build()
    seen = {}

    def hook(s, loss):
        if snap.after_step(s, loss):
            seen[s] = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    with SnapshotWriter(m, tmp_path / "s", every=4, total_steps=STEPS) as snap:
        train(m, hook)
    worker = build()
    prober = SpoolProber(worker, tmp_path / "s", recorder(worker))
    _, rows = read_spool(tmp_path / "s")
    for row in rows[1:]:
        prober.load(row)
        for n, p in worker.named_parameters():
            if p.requires_grad:
                assert torch.equal(p, seen[row["step"]][n]), (row["step"], n)


def test_mismatched_models_are_refused(tmp_path):
    m = build()
    with SnapshotWriter(m, tmp_path / "s", every=6, total_steps=STEPS, background=False) as snap:
        train(m, snap.after_step)
    other_base = build(seed=8)                                 # different frozen weights
    with pytest.raises(SpoolError, match="frozen weights"):
        SpoolProber(other_base, tmp_path / "s", recorder(other_base))
    other_adapter = build()
    next(p for n, p in other_adapter.named_parameters() if ".k." in n).requires_grad_(True)   # trains more than the spool has
    with pytest.raises(SpoolError, match="do not match the spool"):
        SpoolProber(other_adapter, tmp_path / "s", recorder(other_adapter))
    with pytest.raises(SpoolError, match="not a circuitreel spool"):
        read_spool(tmp_path / "nowhere")
    assert base_fingerprint(build()) == base_fingerprint(build()) != base_fingerprint(build(seed=8))
    # a snapshot file that lost a tensor is refused when loaded
    worker = build()
    prober = SpoolProber(worker, tmp_path / "s", recorder(worker))
    from safetensors.torch import load_file, save_file
    _, rows = read_spool(tmp_path / "s")
    sd = load_file(str(tmp_path / "s" / rows[0]["file"]))
    sd.pop(next(iter(sd)))
    save_file(sd, str(tmp_path / "s" / rows[0]["file"]))
    with pytest.raises(SpoolError, match="exactly the model's trainable parameters"):
        prober.load(rows[0])


def test_following_a_running_spool_latest_first_then_backfill(tmp_path):
    spool = tmp_path / "s"
    m = build()
    snap = SnapshotWriter(m, spool, every=1, total_steps=STEPS)
    worker = build()
    rec = recorder(worker, total_steps=STEPS)
    prober = SpoolProber(worker, spool, rec, backlog="latest", poll_s=0.02)
    slow = rec.probe

    def slow_probe(step):                                      # probes slower than the trainer produces snapshots
        time.sleep(0.08)
        return slow(step)
    rec.probe = slow_probe
    result = {}
    t = threading.Thread(target=lambda: result.update(order=prober.run(follow=True, timeout_s=60)))
    t.start()
    train(m, lambda s, loss: (snap.after_step(s, loss), time.sleep(0.02)))
    snap.close()
    t.join(60)
    assert not t.is_alive()
    order = result["order"]
    assert sorted(order) == list(range(STEPS + 1))            # nothing lost: every snapshot ends up probed
    assert order != sorted(order)                              # ...but not in order: the newest went first
    assert prober.skipped_live and set(prober.skipped_live) <= set(order)
    run = rec.to_dict()
    validate_run(run)
    assert run["steps"] == list(range(STEPS + 1))
    assert run["run"]["snapshots"]["skipped_while_following"] == prober.skipped_live
    # the same spool probed in order afterwards gives the same measurements
    again = build()
    rec2 = recorder(again, total_steps=STEPS)
    assert SpoolProber(again, spool, rec2).run() == list(range(STEPS + 1))
    assert comparable(run) == comparable(rec2.to_dict())


def test_backlog_all_follows_in_order(tmp_path):
    spool = tmp_path / "s"
    m = build()
    snap = SnapshotWriter(m, spool, every=2, total_steps=STEPS)
    worker = build()
    prober = SpoolProber(worker, spool, recorder(worker), backlog="all", poll_s=0.02)
    result = {}
    t = threading.Thread(target=lambda: result.update(order=prober.run(follow=True, timeout_s=60)))
    t.start()
    train(m, snap.after_step)
    snap.close()
    t.join(60)
    assert result["order"] == [0, 2, 4, 6, 8, 10, 12] and prober.skipped_live == []


def test_one_gpu_means_probe_after_training():
    assert refuse_same_gpu("host/GPU-1", "host/GPU-1", "running")            # same GPU, run in progress: refused
    assert refuse_same_gpu("host/GPU-1", "host/GPU-1", "finished") is None   # after training: fine
    assert refuse_same_gpu("host/GPU-1", "host/GPU-2", "running") is None    # another GPU: fine
    assert refuse_same_gpu("host/GPU-1", "other/GPU-1", "running") is None   # another machine: fine
    assert refuse_same_gpu("host/GPU-1", None, "running") is None            # prober on CPU: fine
    assert refuse_same_gpu(None, None, "running") is None                    # CPU training (tests, toys)


def test_a_failed_write_surfaces_on_the_training_thread(tmp_path, monkeypatch):
    m = build()
    snap = SnapshotWriter(m, tmp_path / "s", every=1, capture_initial=False)
    import circuitreel.snapshots as S
    monkeypatch.setattr(S, "_safetensors", lambda: (None, lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))))
    snap.snapshot(1)
    deadline = time.time() + 5
    while snap._error is None and time.time() < deadline:
        time.sleep(0.01)
    with pytest.raises(SpoolError, match="writer thread failed"):
        snap.snapshot(2)
    with pytest.raises(SpoolError):
        snap.close()


def test_a_synced_spool_whose_files_lag_the_index(tmp_path):
    """A file sync can deliver the index before a snapshot file. A following prober waits for
    the file; a finished spool with a file still missing is refused as incomplete."""
    import shutil

    def publish(path, destination):
        # Match SnapshotWriter and ordinary rsync: transfer to a temporary file, then
        # rename. Copying over the live manifest can expose an empty/partial JSON file.
        pending = destination.with_suffix(destination.suffix + ".partial")
        shutil.copy(path, pending)
        pending.replace(destination)

    src, dst = tmp_path / "src", tmp_path / "dst"
    m = build()
    with SnapshotWriter(m, src, every=6, total_steps=STEPS, background=False) as snap:
        train(m, snap.after_step)
    dst.mkdir()
    running = json.loads((src / MANIFEST).read_text()); running["state"] = "running"
    (dst / MANIFEST).write_text(json.dumps(running))
    shutil.copy(src / INDEX, dst / INDEX)                       # the whole index, but only the first file
    shutil.copy(src / step_file(0), dst / step_file(0))
    worker = build()
    rec = recorder(worker)
    # This test requires chronological order. The default latest policy can correctly
    # choose step 12 before step 6 while the finished manifest is still in flight.
    prober = SpoolProber(worker, dst, rec, backlog="all", poll_s=0.02)
    result = {}
    t = threading.Thread(target=lambda: result.update(order=prober.run(follow=True, timeout_s=30)))
    t.start()
    time.sleep(0.3)
    assert sorted(rec.observations) == [0]                      # probed what arrived, waiting for the rest
    for s in (6, 12):
        publish(src / step_file(s), dst / step_file(s))
    publish(src / MANIFEST, dst / MANIFEST)                     # now finished
    t.join(30)
    assert not t.is_alive()
    assert result["order"] == [0, 6, 12]
    # incomplete copy of a finished spool
    bad = tmp_path / "bad"
    shutil.copytree(src, bad)
    (bad / step_file(6)).unlink()
    w2 = build()
    with pytest.raises(SpoolError, match="incomplete"):
        SpoolProber(w2, bad, recorder(w2)).run()


def test_a_prober_in_a_wider_precision_needs_allow_cast(tmp_path):
    m = build()
    with SnapshotWriter(m, tmp_path / "s", every=6, total_steps=STEPS, background=False) as snap:
        train(m, snap.after_step)
    wide = build()
    for p in wide.parameters():
        if not p.requires_grad:
            p.data = p.data.double()                             # same values, wider type
    with pytest.raises(SpoolError, match="allow_cast=True"):
        SpoolProber(wide, tmp_path / "s", recorder(wide))
    prober = SpoolProber(wide, tmp_path / "s", recorder(wide), allow_cast=True)
    assert prober.cast
    other = build(seed=8)                                        # different values: refused even with allow_cast
    for p in other.parameters():
        if not p.requires_grad:
            p.data = p.data.double()
    with pytest.raises(SpoolError, match="frozen weights"):
        SpoolProber(other, tmp_path / "s", recorder(other), allow_cast=True)


def test_adaptive_snapshots_follow_the_loss():
    """Extra snapshots where the loss given to after_step moves, none where it is flat, a cap, and a manifest entry."""
    import json
    import tempfile
    from pathlib import Path

    import torch

    from circuitreel import SnapshotWriter
    from circuitreel.snapshots import MANIFEST, read_spool

    def run(losses, **kw):
        d = Path(tempfile.mkdtemp())
        w = SnapshotWriter(torch.nn.Linear(3, 2), d, every=1000, total_steps=len(losses), background=False, **kw)
        for s, v in enumerate(losses, 1):
            w.after_step(s, v)
        w.close()
        return [r["step"] for r in read_spool(d)[1]], json.loads((d / MANIFEST).read_text())

    falling = [3.0] * 20 + [3.0 - 0.1 * i for i in range(20)] + [1.0] * 20          # flat, a fall, flat
    steps, manifest = run(falling, adaptive=0.1)
    added = manifest["adaptive"]["steps"]
    assert steps == sorted({0, 60, *added}) and added
    assert all(20 < s <= 55 for s in added), added                 # only where the loss was moving (the smoothing lags a little)
    assert manifest["adaptive"]["relative_change"] == 0.1
    assert run(falling)[0] == [0, 60] and "adaptive" not in run(falling)[1]          # off by default
    assert run([3.0] * 60, adaptive=0.1)[0] == [0, 60]                               # a flat loss adds nothing
    assert len(run(falling, adaptive=0.1, adaptive_max=2)[1]["adaptive"]["steps"]) == 2
    assert run([float("nan")] * 10 + falling, adaptive=0.1)[0][0] == 0               # a NaN loss is ignored, not a trigger
    assert len(run(falling, adaptive=0.02)[1]["adaptive"]["steps"]) > len(added)     # a finer threshold, more snapshots
    import pytest
    with pytest.raises(ValueError, match="positive"):
        SnapshotWriter(torch.nn.Linear(3, 2), Path(tempfile.mkdtemp()), every=1, adaptive=0)


def test_byte_fingerprint_decides_and_older_runs_still_verify(tmp_path):
    """The device-independent fingerprint is what a prober compares when the run has one; a run written before it
    existed is still verified by the older sum; and a model with other frozen weights is refused either way."""
    from circuitreel.snapshots import byte_fingerprint, fingerprints
    m = build()
    assert byte_fingerprint(build()) == byte_fingerprint(m) != byte_fingerprint(build(seed=8))
    assert byte_fingerprint(m).startswith("b1:")
    wide = build()
    for p in wide.parameters():
        if not p.requires_grad:
            p.data = p.data.double()                             # the same frozen values in a wider type
    assert byte_fingerprint(wide) != byte_fingerprint(m)
    assert byte_fingerprint(wide, with_dtype=False) == byte_fingerprint(m, with_dtype=False)
    with SnapshotWriter(m, tmp_path / "s", every=6, total_steps=STEPS, background=False) as snap:
        train(m, snap.after_step)
    path = tmp_path / "s" / MANIFEST
    manifest = json.loads(path.read_text())
    assert {k: manifest[k] for k in fingerprints(build())} == fingerprints(build())

    # the older sum as another device might have rounded it: the byte fingerprint still accepts the same weights
    manifest["base_fingerprint"] = manifest["base_fingerprint"][:-1] + ("0" if manifest["base_fingerprint"][-1] != "0" else "1")
    path.write_text(json.dumps(manifest))
    worker = build()
    assert SpoolProber(worker, tmp_path / "s", recorder(worker)).verified
    other = build(seed=8)
    with pytest.raises(SpoolError, match="frozen weights"):
        SpoolProber(other, tmp_path / "s", recorder(other))
    with pytest.raises(SpoolError, match="allow_cast=True"):
        SpoolProber(wide, tmp_path / "s", recorder(wide))
    assert SpoolProber(wide, tmp_path / "s", recorder(wide), allow_cast=True).cast

    # a run recorded before the byte fingerprint existed
    old = {k: v for k, v in json.loads(path.read_text()).items() if "bytes" not in k}
    old["base_fingerprint"] = base_fingerprint(build())
    path.write_text(json.dumps(old))
    worker = build()
    assert SpoolProber(worker, tmp_path / "s", recorder(worker)).verified
    with pytest.raises(SpoolError, match="frozen weights"):
        SpoolProber(other, tmp_path / "s", recorder(other))
