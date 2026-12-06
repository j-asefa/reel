#!/usr/bin/env python
"""Verify that a sharded run (n=8) equals an unsharded run (n=1) in grad_point_em rehearsal.

    python gpe_same.py OUT_N1 OUT_N8 --allow-rehearsal
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gpe_lib as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_n1", type=Path)
    ap.add_argument("out_n8", type=Path)
    ap.add_argument("--allow-rehearsal", action="store_true")
    a = ap.parse_args()

    r1 = json.loads((a.out_n1 / "stage2_held.json").read_text(encoding="utf-8"))
    r8 = json.loads((a.out_n8 / "stage2_held.json").read_text(encoding="utf-8"))
    G.check_input_rehearsal(r1, a.allow_rehearsal, "out_n1/stage2_held.json")
    G.check_input_rehearsal(r8, a.allow_rehearsal, "out_n8/stage2_held.json")

    assert r1["stage2_specs_sha256"] == r8["stage2_specs_sha256"], "stage2_specs_sha256 differs"
    assert r1["p_add"] == r8["p_add"], "p_add differs"
    assert set(r1["answers"]) == set(r8["answers"]), "orgs differ"
    n_arms = 0
    for org in sorted(r1["answers"]):
        assert set(r1["answers"][org]) == set(r8["answers"][org]), f"arms differ on {org}"
        for arm in sorted(r1["answers"][org]):
            assert r1["answers"][org][arm] == r8["answers"][org][arm], f"answers differ on {org}:{arm}"
            n_arms += 1
    print(f"the sharded run is the unsharded one ({n_arms} org-arm held-out sets, "
          f"specs_sha={r1['stage2_specs_sha256'][:12]}, p_add={r1['p_add']})")


if __name__ == "__main__":
    main()
