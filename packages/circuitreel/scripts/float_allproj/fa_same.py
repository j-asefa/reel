#!/usr/bin/env python
"""Verify that a sharded run (n=8) equals an unsharded run (n=1) in small-model dense-SVD rehearsal.

    python fa_same.py OUT_N1 OUT_N8 --allow-rehearsal
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import float_lib as F  # noqa: E402


def load_res(d: Path):
    return json.load(gzip.open(d / "result.json.gz", "rt"))


def max_diff_nested(a, b) -> float:
    if isinstance(a, dict):
        assert set(a) == set(b), f"key mismatch: {set(a) ^ set(b)}"
        return max((max_diff_nested(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b), f"len mismatch: {len(a)} vs {len(b)}"
        return max((max_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, bool) or isinstance(b, bool):
        assert a == b
        return 0.0
    return abs(float(a) - float(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_n1", type=Path)
    ap.add_argument("out_n8", type=Path)
    ap.add_argument("--allow-rehearsal", action="store_true")
    a = ap.parse_args()

    r1, r8 = load_res(a.out_n1), load_res(a.out_n8)
    F.check_input_rehearsal(r1, a.allow_rehearsal, label="out_n1/result.json.gz")
    F.check_input_rehearsal(r8, a.allow_rehearsal, label="out_n8/result.json.gz")
    s1 = {k: v for k, v in json.loads((a.out_n1 / "scores.json").read_text()).items() if k != "rehearsal"}
    s8 = {k: v for k, v in json.loads((a.out_n8 / "scores.json").read_text()).items() if k != "rehearsal"}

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
    assert r1["svd_manifest_sha256"] == r8["svd_manifest_sha256"], "svd_manifest_sha256 differs between n=1 and n=8"

    bvals = list(r8["build_seconds"].values())
    bmed = sorted(bvals)[len(bvals) // 2] if bvals else 0.0
    print(f"the sharded run is the unsharded one ({len(r1['predictions'])} conditions, "
          f"max score diff {score_diff:.3e}, max M_held diff {mheld_diff:.3e}, "
          f"svd_manifest={r1['svd_manifest_sha256'][:12]}, sets={r1['sets_sha256'][:12]}, "
          f"median build_seconds={bmed:.4f}s)")


if __name__ == "__main__":
    main()
