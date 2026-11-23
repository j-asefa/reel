"""Two-process preflight: do two fresh processes holding the same weights give identical records here?

    python scripts/process_repro/preflight.py [--out DIR] [--deterministic] [--gpu N]

Run it once on any new machine type before trusting comparisons made there (docs/cross-process-repro.md).
It starts ``repro_probe.py`` twice, one process after the other on the same device (the layout of the
H200 mismatch), each loading Qwen3-0.6B through Unsloth in bf16 and recording five probes of a fixed
adapter, then compares the two records with ``snapshot_follow.py compare``. About a minute after the
model loads. Exit 0: identical (steps, focus heads, interventions, adapter bytes, and a largest
difference of 0.0 in every baseline, paired effect and direct value). Exit 1: they differ, with the
largest differences printed. Exit 2: a process or the comparison failed (nothing was established).

The record contains the GPU, driver and torch versions (``<out>/pf_a.json``), so the result can be
quoted with the machine it was measured on. Environment: REPRO_LOADER=hf with REPRO_MODEL and
REPRO_TOKENIZER runs a CPU stand-in (plain transformers + PEFT) for testing the script itself."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPIKE = os.path.join(HERE, "..", "unsloth_spike")
ZERO = ("baseline_margin", "baseline_logprob", "effect_margin", "effect_logprob", "direct")


def verdict(cmp: dict, hashes: list) -> tuple:
    """(identical, reasons) from a ``compare`` result and the two processes' adapter hashes."""
    why = []
    if not cmp.get("steps_equal"):
        why.append("different steps")
    if not cmp.get("focus_equal"):
        why.append("different focus heads")
    if cmp["observations"][0] != cmp["observations"][1]:
        why.append(f"observation counts {cmp['observations']}")
    if cmp.get("observations_with_different_effect_sets"):
        why.append(f"{cmp['observations_with_different_effect_sets']} observations with different interventions")
    if hashes[0] != hashes[1]:
        why.append("the adapter bytes differ (the weights were not the same)")
    bad = {k: v for k, v in cmp["max_abs_difference"].items() if v != 0.0}
    if bad:
        why.append("largest differences " + ", ".join(f"{k} {v:.4g}" for k, v in bad.items()))
    return not why, why


def run_process(name: str, out: str, env: dict) -> dict:
    t = time.time()
    with open(os.path.join(out, f"{name}.log"), "w") as log:
        p = subprocess.run([sys.executable, os.path.join(HERE, "repro_probe.py"), name], env=env, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode:
        raise SystemExit(f"preflight: process {name} failed (exit {p.returncode}); see {out}/{name}.log")
    rec = json.load(open(os.path.join(out, f"{name}.json")))
    rec["wall_s"] = time.time() - t
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="preflight_out")
    ap.add_argument("--deterministic", action="store_true", help="also set torch deterministic algorithms in both processes")
    ap.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES for both processes (default: leave as is)")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, REPRO_OUT=out, SPIKE_OUT=os.path.join(out, "cmp"), PYTHONUNBUFFERED="1",
               REPRO_DETERMINISTIC="1" if a.deterministic else "0", TOKENIZERS_PARALLELISM="false")
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu
    t0 = time.time()
    try:
        ra, rb = run_process("pf_a", out, env), run_process("pf_b", out, env)
        p = subprocess.run([sys.executable, os.path.join(SPIKE, "snapshot_follow.py"), "compare", os.path.join(out, "pf_a.run.json"),
                            os.path.join(out, "pf_b.run.json"), "pf"], env=env, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"preflight: comparison failed:\n{p.stderr[-2000:]}")
        cmp = json.JSONDecoder().raw_decode(p.stdout[p.stdout.index("{"):])[0]
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    ok, why = verdict(cmp, [ra["first"]["adapter_sha256"], rb["first"]["adapter_sha256"]])
    e = ra.get("env", {})
    pa = cmp["prompt_averaged"]
    print(f"machine: {ra.get('gpu_name', ra.get('device'))}, torch {e.get('torch', '?')}, deterministic={ra['deterministic']}, "
          f"loader={ra['loader']}")
    print(f"processes: pf_a pid {ra['pid']}, pf_b pid {rb['pid']}; wall {ra['wall_s']:.0f} s + {rb['wall_s']:.0f} s "
          f"(probing {sum(ra['first']['probe_s'].values()):.0f} s each)")
    print(f"observations {cmp['observations'][0]}; prompt-averaged cells {pa['cells_compared']}, "
          f"same verdict {100 * (pa['same_verdict_share'] or 0):.1f}%")
    if ok:
        print(f"PREFLIGHT OK: two fresh processes gave identical records ({time.time() - t0:.0f} s)")
        return 0
    print("PREFLIGHT MISMATCH: two fresh processes holding the same weights gave different records: " + "; ".join(why))
    print(f"records and logs in {out}; do not trust comparisons between runs on this machine type until this is understood")
    return 1


if __name__ == "__main__":
    sys.exit(main())
