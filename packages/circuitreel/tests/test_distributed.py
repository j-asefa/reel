"""Recorder under torch.distributed (gloo on CPU, 2 and 3 ranks).

1. A probe whose intervention passes are shared out across ranks records exactly what a
   single process records: every baseline, effect, null reference, noise value, answer
   group and focus choice.
2. Data-parallel training (each rank a replica, gradients all-reduced) ends with
   bit-identical weights with and without probing, and the replicas agree.
3. Only rank 0 writes files.
"""
import json
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from circuitreel import Recorder
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1], [4, 9, 2, 6, 1]]
TARGETS = [5, 8, 10, 6]
REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4]]
KW = dict(reference_prompts=REFERENCE, ablations=("zero", "mean"), answer_group_k=2, focus_k=3,
          ablation_batch=3, cost_budget=None)
KEYS = ("observations", "group_members", "focus")


def model():
    torch.manual_seed(0)
    return Tiny(n_heads=4, d=16, dropout=0.0)


def record(rec):
    d = rec.to_dict()
    return {k: d.get(k) for k in KEYS}


def _init(rank, world, init_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.set_num_threads(1)


def _probe_worker(rank, world, init_file, out_dir):
    _init(rank, world, init_file)
    try:
        m = model()
        rec = Recorder(m, PROMPTS, TARGETS, every=1, total_steps=4, **KW)
        for step in (1, 2, 3, 4):                     # focus_k: full probes at 0 and 4, cheap in between
            rec.after_step(step)
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(record(rec), f)
        rec.export(os.path.join(out_dir, f"export_rank{rank}.json"))
    finally:
        dist.destroy_process_group()


def _train_worker(rank, world, init_file, out_dir, probe):
    _init(rank, world, init_file)
    try:
        m = model()
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        g = torch.Generator().manual_seed(100 + rank)          # each rank its own data shard
        rec = Recorder(m, PROMPTS, TARGETS, every=2, total_steps=6, **KW) if probe else None
        for step in range(1, 7):
            m.train()
            x = torch.randint(0, 12, (4, 6), generator=g)
            loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            for p in m.parameters():
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world
            opt.step()
            if rec:
                rec.after_step(step, loss=loss)
        torch.save(m.state_dict(), os.path.join(out_dir, f"w_{'p' if probe else 'n'}{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3])
def test_shared_probe_equals_single_process(world, tmp_path):
    single = Recorder(model(), PROMPTS, TARGETS, every=1, total_steps=4, distributed=False, **KW)
    for step in (1, 2, 3, 4):
        single.after_step(step)
    expected = json.loads(json.dumps(record(single)))
    mp.spawn(_probe_worker, args=(world, str(tmp_path / "init"), str(tmp_path)), nprocs=world, join=True)
    for r in range(world):
        got = json.loads((tmp_path / f"rank{r}.json").read_text())
        for k in KEYS:
            assert got[k] == expected[k], (world, r, k)
    assert (tmp_path / "export_rank0.json").exists()
    assert not any((tmp_path / f"export_rank{r}.json").exists() for r in range(1, world)), "only rank 0 writes"
    obs = expected["observations"]
    assert any(o["effects"] for o in obs), "the comparison must cover interventions"
    assert any("null" in o for o in obs) and expected["group_members"], "null references and groups covered"


def test_probing_leaves_data_parallel_training_bit_identical(tmp_path):
    world = 2
    for probe in (False, True):
        init = str(tmp_path / f"init{int(probe)}")
        mp.spawn(_train_worker, args=(world, init, str(tmp_path), probe), nprocs=world, join=True)
    w = {f"{k}{r}": torch.load(tmp_path / f"w_{k}{r}.pt") for k in "np" for r in range(world)}
    for name in w["n0"]:
        assert torch.equal(w["n0"][name], w["n1"][name]), f"replicas disagree: {name}"
        assert torch.equal(w["n0"][name], w["p0"][name]), f"probing changed training: {name}"
        assert torch.equal(w["p0"][name], w["p1"][name]), f"probed replicas disagree: {name}"


def test_distributed_true_without_a_group_raises():
    with pytest.raises(RuntimeError, match="not initialised"):
        Recorder(model(), PROMPTS, TARGETS, every=1, distributed=True)
