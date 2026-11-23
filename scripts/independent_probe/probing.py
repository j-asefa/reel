"""Offline probing of one run's snapshots with the frozen primary suite (suite.PRIMARY)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import suite


def probe_primary(run_dir, probes_path, device="cuda", log=print, only_steps=None, ablation_batch=None) -> dict:
    """Rebuild the model from `run_dir/spool`, attach the Unsloth adapter with MLP taps and probe
    every snapshot (steps 0, 60, ..., 600) with the frozen suite. Returns timing and counts."""
    from circuitreel import offline
    from circuitreel.integrations.unsloth import attach
    from circuitreel.snapshots import SpoolProber, SpoolSource, read_spool
    run_dir = Path(run_dir)
    spool = offline.spool_dir(run_dir)
    manifest, _ = read_spool(spool)
    model, tok, loader = offline.build_model(spool, device, None)
    assert loader == "unsloth", f"expected the Unsloth loader, got {loader}"
    chosen = offline.load_probe_file(probes_path, tok)
    kw = suite.primary_kwargs(model, [p["foil"] for p in chosen])
    if ablation_batch:
        kw["ablation_batch"] = ablation_batch
    if not any(p["foil"] is not None for p in chosen):
        kw.pop("foils")
    ad = attach(model, mlp=True)
    rec = ad.recorder([p["ids"] for p in chosen], [p["target"] for p in chosen],
                      total_steps=int(manifest["total_steps"]), prompt_labels=[p["label"] for p in chosen],
                      decode=lambda i: tok.decode([i]),
                      run_info={"name": run_dir.name, "probed_from": str(spool), **(manifest.get("run") or {})}, **kw)
    t0 = time.time()
    source = SpoolSource(spool)
    if only_steps is not None:                                   # timing measurements only; never used for the study
        class Subset(SpoolSource):
            def read(self):
                m, rows = read_spool(self.path)
                return m, [r for r in rows if r["step"] in only_steps]
        source = Subset(spool)
    prober = SpoolProber(model, source, rec)
    order = prober.run(follow=False)
    losses = [json.loads(l) for l in (spool / offline.LOSSES).read_text().splitlines() if l.strip()]
    for row in losses:
        rec.record_loss(row["step"], row["loss"])
    rec.export(str(run_dir / "run.json"), dashboard=None)
    seconds = time.time() - t0
    log(f"probed {len(order)} snapshots in {seconds:.0f} s")
    return {"steps": sorted(order), "probes": len(chosen), "probe_seconds": seconds, "per_step_seconds": dict(prober.probe_s),
            "ablation_batch": kw["ablation_batch"],
            "frozen_weights_verified": prober.verified}
