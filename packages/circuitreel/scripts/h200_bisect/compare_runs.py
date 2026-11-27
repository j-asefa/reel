"""Two run records of the same snapshots, probed in separate fresh processes: identical?

    python compare_runs.py A/run.json B/run.json

Uses circuitreel.preflight's comparison and verdict (0.0 in every baseline, paired effect and direct value;
same steps, focus heads and interventions). Also prints each record's run.cudnn_version and GPU. Exit 0 identical,
1 different.
"""
import json
import sys

from circuitreel.preflight import compare_records, verdict

a, b = (json.load(open(p)) for p in sys.argv[1:3])
cmp = compare_records(a, b)
ok, why = verdict(cmp, ["same", "same"])                 # adapter bytes come from the same snapshots
envs = [{k: r["run"].get(k) for k in ("gpu_model", "torch_version", "cudnn_version", "nvidia_driver")} for r in (a, b)]
print(json.dumps({"identical": ok, "why": why, "observations": cmp["observations"],
                  "same_verdict_share": cmp["prompt_averaged"]["same_verdict_share"], "env": envs}))
sys.exit(0 if ok else 1)
