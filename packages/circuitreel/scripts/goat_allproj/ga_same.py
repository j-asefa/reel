#!/usr/bin/env python
"""Verify that a sharded run (n=8) equals an unsharded run (n=1) in small-model rehearsal.

    python ga_same.py OUT_N1 OUT_N8

Asserts:
  * Exact identity on base, tuned, and every edited condition's per-task predicted token IDs.
  * Max abs difference <= 1e-5 on every score (svd_grad_goat, svd_grad_base, head_grad, eap, patch,
    contribution_patch) and on every condition's per-task M_held.
  * Identical sets_sha256 (same selected triples and heads for all 97 sets).
"""
import gzip
import json
import sys
from pathlib import Path


def load_res(d: Path):
    return json.load(gzip.open(d / "result.json.gz", "rt"))


def max_diff_nested(a, b) -> float:
    if isinstance(a, dict):
        assert set(a) == set(b), f"key mismatch: {set(a) ^ set(b)}"
        return max((max_diff_nested(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b), f"len mismatch: {len(a)} vs {len(b)}"
        return max((max_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
    return abs(float(a) - float(b))


def main():
    d1, d8 = Path(sys.argv[1]), Path(sys.argv[2])
    r1, r8 = load_res(d1), load_res(d8)
    s1, s8 = json.loads((d1 / "scores.json").read_text()), json.loads((d8 / "scores.json").read_text())

    assert r1["base"] == r8["base"], "base predictions differ between n=1 and n=8"
    assert r1["tuned"] == r8["tuned"], "tuned predictions differ between n=1 and n=8"
    assert set(r1["predictions"]) == set(r8["predictions"]), "condition sets differ"
    for k in sorted(r1["predictions"]):
        assert r1["predictions"][k] == r8["predictions"][k], f"predictions differ on {k}"

    score_diff = max_diff_nested(s1, s8)
    mheld_diff = max_diff_nested(r1["m_held"], r8["m_held"])
    assert score_diff <= 1e-5, f"score max diff {score_diff:.3e} > 1e-5"
    assert mheld_diff <= 1e-5, f"M_held max diff {mheld_diff:.3e} > 1e-5"
    assert r1["sets_sha256"] == r8["sets_sha256"], "sets.json SHA-256 differs between n=1 and n=8"
    print(f"the sharded run is the unsharded one ({len(r1['predictions'])} conditions, "
          f"max score diff {score_diff:.3e}, max M_held diff {mheld_diff:.3e})")


if __name__ == "__main__":
    main()
