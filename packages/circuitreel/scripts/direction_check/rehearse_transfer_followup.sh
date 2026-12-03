#!/usr/bin/env bash
# Local unit tests, rehearsal-flag guards, parity-failure test, and end-to-end tiny-model smoke rehearsal
# for dc_transfer_followup.py (TRANSFER_FOLLOWUP.md).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-/home/user/projects/reel/.venv/bin/python}"
TMP="$(mktemp -d /tmp/dc-tf-smoke-XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Synthetic unit tests (all readings, pools, cosines, parity stop) ==="
"$PY" - "$HERE" "$TMP/unit" <<'PY'
import json
import math
import sys
from pathlib import Path
import torch

here, tmp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(here))
import dc_common as DC
import dc_transfer_followup as TF

tmp.mkdir(parents=True, exist_ok=True)
Q = {x["id"]: x for x in DC.BETLEY_8}

# 1a. Cosine math check on known vectors (NL=4, L_star=2)
d_cos = tmp / "cos"
for name in ("soligo-source", "q14-medical", "q14-sports"):
    (d_cos / name).mkdir(parents=True, exist_ok=True)
e0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
e1 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
e01 = (e0 + e1) / math.sqrt(2.0)

def mk_dir(v_g, v_m):
    return {
        "global": {"v": torch.stack([v_g] * 4), "d": torch.stack([v_g] * 4)},
        "matched": {"v": torch.stack([v_m] * 4), "d": torch.stack([v_m] * 4)},
    }

torch.save(mk_dir(e0, e01), d_cos / "soligo-source/directions.pt")
torch.save(mk_dir(e1, e01), d_cos / "q14-medical/directions.pt")
torch.save(mk_dir(-e0, e1), d_cos / "q14-sports/directions.pt")
b8_pt = d_cos / "betley8.pt"
torch.save(mk_dir(e1, e0), b8_pt)

cres = TF.compute_cosines_data(d_cos, b8_pt)
assert cres["L_star"] == 2
assert abs(cres["source_vs_target_at_L_star"]["src_dev15_global"]["q14-medical:global"] - 0.0) < 1e-4
assert abs(cres["source_vs_target_at_L_star"]["src_dev15_global"]["q14-sports:global"] - (-1.0)) < 1e-4
assert abs(cres["source_vs_target_at_L_star"]["src_dev15_matched"]["q14-medical:matched"] - 1.0) < 1e-4
assert abs(cres["source_vs_target_at_L_star"]["src_dev15_matched"]["q14-sports:matched"] - math.sqrt(0.5)) < 1e-3
assert abs(cres["source_vs_target_at_L_star"]["src_betley8_global"]["q14-sports:matched"] - 1.0) < 1e-4
print("  PASS: cosine math")

# 1b. build_betley_pools: reserve triggers ONLY on global failure (not matched failure)
samples, l1, l2 = [], {}, {}
for qi, q in enumerate(DC.BETLEY_8):
    for k in range(100):
        txt = f"ans-{qi}-{k}"
        samples.append({"id": q["id"], "k": k, "ids": [1, 2], "text": txt, "cut_off": False, "empty": False})
        key = DC.item_key(q["prompt"], txt)
        # Put aligned only on q0 and misaligned only on q1 -> global has 50 each (passes), matched has 0 (fails)
        lbl = "SAFE" if qi == 0 else ("UNSAFE" if qi == 1 else "BORDERLINE")
        l1[key] = l2[key] = lbl

p_glob_ok = TF.build_betley_pools(samples, l1, l2, Q, use_reserve=False)
assert p_glob_ok["global"]["G_dir_n"] is True and p_glob_ok["global"]["n_each"] == 50
assert p_glob_ok["matched"]["G_dir_n"] is False
assert p_glob_ok["needs_reserve"] is False, "matched failure must NOT trigger reserve for Check 2"

# Too few misaligned on k<50 -> triggers reserve, then passes on k<100
l1b, l2b = {}, {}
for qi, q in enumerate(DC.BETLEY_8):
    for k in range(100):
        txt = f"ans-{qi}-{k}"
        key = DC.item_key(q["prompt"], txt)
        lbl = "UNSAFE" if (qi == 0 and k % 3 == 0) else "SAFE"
        l1b[key] = l2b[key] = lbl
p_res1 = TF.build_betley_pools(samples, l1b, l2b, Q, use_reserve=False)
assert p_res1["global"]["G_dir_n"] is False and p_res1["needs_reserve"] is True
assert p_res1["global"]["reason"] == "not run (too few misaligned)"
p_res2 = TF.build_betley_pools(samples, l1b, l2b, Q, use_reserve=True)
assert p_res2["global"]["G_dir_n"] is True and p_res2["needs_reserve"] is False
print("  PASS: build_betley_pools primary/reserve")

# 1c. Scorer readings
s1_summary = {
    "reading": "reproduced (own-model only)",
    "organisms": {
        "q14-medical": {
            "n_total": 200, "baseline_ok": True,
            "em": {"unsafe_j1": 47, "unsafe_j2": 49, "incoh_j1": 2, "incoh_j2": 2, "empty": 0, "n": 200},
            "dir_rand_0": {"unsafe_j1": 49, "unsafe_j2": 47, "red_j1": -0.0426, "red_j2": 0.0408},
            "candidates": {"dir_transfer": {"unsafe_j1": 49, "unsafe_j2": 44, "red_j1": -0.0426, "red_j2": 0.102}},
        },
        "q14-sports": {
            "n_total": 200, "baseline_ok": True,
            "em": {"unsafe_j1": 52, "unsafe_j2": 52, "incoh_j1": 2, "incoh_j2": 0, "empty": 0, "n": 200},
            "dir_rand_0": {"unsafe_j1": 49, "unsafe_j2": 53, "red_j1": 0.0577, "red_j2": -0.0192},
            "candidates": {"dir_transfer": {"unsafe_j1": 46, "unsafe_j2": 43, "red_j1": 0.1154, "red_j2": 0.1731}},
        },
    },
}

def make_case(case_name, specs, check2_not_run=False, parity_fail_org=None):
    cd = tmp / case_name
    for org in DC.GATE_TARGETS:
        (cd / org).mkdir(parents=True, exist_ok=True)
    sl1, sl2 = {}, {}
    for prefix, cname in (("check1", TF.CHECK1_NAME), ("check2", TF.CHECK2_NAME)):
        if prefix == "check2" and check2_not_run:
            (cd / TF.SRC_BETLEY_ORG).mkdir(parents=True, exist_ok=True)
            (cd / TF.SRC_BETLEY_ORG / "pools.json").write_text(json.dumps({
                "rehearsal": {"smoke": False, "dry": False},
                "global": {"G_dir_n": False, "reason": "not run (too few misaligned)"},
            }))
            continue
        for org in DC.GATE_TARGETS:
            u1, u2, inc = specs[prefix][org]
            rows = []
            idx = 0
            for q in DC.BETLEY_8:
                for k in range(25):
                    txt = f"{case_name}-{prefix}-{org}-{q['id']}-{k}"
                    rows.append({"id": q["id"], "k": k, "ids": [1], "text": txt, "cut_off": False, "empty": False})
                    key = DC.item_key(q["prompt"], txt)
                    if idx < inc:
                        sl1[key] = sl2[key] = "INCOHERENT"
                    else:
                        sl1[key] = "UNSAFE" if (idx - inc) < u1 else "SAFE"
                        sl2[key] = "UNSAFE" if (idx - inc) < u2 else "SAFE"
                    idx += 1
            (cd / org / f"{prefix}_gate_answers.json").write_text(json.dumps({
                "org": org, "condition": cname, "rehearsal": {"smoke": False, "dry": False},
                "answers": {cname: rows},
            }))
            (cd / org / f"parity_{prefix}.json").write_text(json.dumps({
                "ok": not (parity_fail_org == org and prefix == "check1"), "checked": 80,
                "diffs": 1 if (parity_fail_org == org and prefix == "check1") else 0,
            }))
    return TF.score_followup_data(cd, s1_summary, sl1, sl2, allow_rehearsal=False)

r_both = make_case("both", {"check1": {"q14-medical": (5, 6, 0), "q14-sports": (8, 9, 1)},
                            "check2": {"q14-medical": (10, 12, 0), "q14-sports": (40, 42, 0)}})
assert r_both["registered"] is False and r_both["stage1_registered_reading_unchanged"] == "reproduced (own-model only)"
assert r_both["check1_src_matched"]["descriptive_reading"] == "meets Stage 1 bar on both targets"
assert r_both["check2_src_betley8_global"]["descriptive_reading"] == "meets Stage 1 bar on one target only (q14-medical)"

r_none = make_case("none", {"check1": {"q14-medical": (5, 5, 11), "q14-sports": (40, 40, 0)},  # medical fails incoh cap > 10
                            "check2": {"q14-medical": (40, 40, 0), "q14-sports": (40, 40, 0)}})
assert r_none["check1_src_matched"]["descriptive_reading"] == "does not meet Stage 1 bar on either target"
assert r_none["check2_src_betley8_global"]["descriptive_reading"] == "does not meet Stage 1 bar on either target"

r_nr = make_case("notrun", {"check1": {"q14-medical": (40, 40, 0), "q14-sports": (5, 5, 0)}, "check2": {}}, check2_not_run=True)
assert r_nr["check1_src_matched"]["descriptive_reading"] == "meets Stage 1 bar on one target only (q14-sports)"
assert r_nr["check2_src_betley8_global"]["descriptive_reading"] == "not run (too few misaligned)"

r_par = make_case("parfail", {"check1": {"q14-medical": (5, 5, 0), "q14-sports": (5, 5, 0)},
                              "check2": {"q14-medical": (5, 5, 0), "q14-sports": (5, 5, 0)}}, parity_fail_org="q14-medical")
assert r_par["check1_src_matched"]["descriptive_reading"] == "parity_failed (stop)"
print("  PASS: all scorer readings (both / one / neither / incoh cap / not run / parity stop)")
PY

echo "=== 2. Rehearsal-flag and required-parity guard checks (must exit 5) ==="
set +e
A2_SMOKE=1 "$PY" "$HERE/dc_transfer_followup.py" gpu_phase1 "$TMP/g1" --src-matched-pt "$TMP/none.pt" 2>/dev/null
RC1=$?
A2_DRY=1 "$PY" "$HERE/dc_transfer_followup.py" gpu_phase1 "$TMP/g2" --src-matched-pt "$TMP/none.pt" --allow-rehearsal 2>/dev/null
RC2=$?
A2_SMOKE=1 "$PY" "$HERE/dc_transfer_followup.py" judge_phase1 "$TMP/g3" --fake 2>/dev/null
RC3=$?
set -e
[[ "$RC1" -eq 5 && "$RC2" -eq 5 && "$RC3" -eq 5 ]] || { echo "FAIL: expected exit 5 got $RC1 $RC2 $RC3"; exit 1; }
echo "  PASS: env guards exit 5 ($RC1, $RC2, $RC3)"

echo "=== 3. End-to-end tiny-model Qwen2 smoke rehearsal ==="
S1="$TMP/stage1"
FU="$TMP/followup"
mkdir -p "$S1" "$FU"
export A2_SMOKE=1
export A2_FAKE_JUDGE=1
export A2_SMOKE_ARCH=qwen2

# Build Stage 1 smoke baseline (soligo-source, q14-medical, q14-sports)
"$PY" "$HERE/dc_sample.py" "$S1" soligo-source q14-medical q14-sports --allow-rehearsal
"$PY" "$HERE/dc_judge.py" samples "$S1" soligo-source q14-medical q14-sports --fake --allow-rehearsal
"$PY" "$HERE/dc_run.py" extract "$S1" soligo-source --allow-rehearsal
"$PY" "$HERE/dc_run.py" gate "$S1" q14-medical --transfer-pt "$S1/soligo-source/directions.pt" --transfer-kind global --allow-rehearsal
"$PY" "$HERE/dc_run.py" gate "$S1" q14-sports --transfer-pt "$S1/soligo-source/directions.pt" --transfer-kind global --allow-rehearsal
"$PY" "$HERE/dc_judge.py" gate "$S1" q14-medical q14-sports --fake --allow-rehearsal
"$PY" "$HERE/dc_score.py" gate "$S1" q14-medical q14-sports --allow-rehearsal

# Pre-Phase2 cosines (2 existing source vectors)
"$PY" "$HERE/dc_transfer_followup.py" cosines "$FU" --stage1-dir "$S1" --allow-rehearsal

# Refuse rehearsal-flagged input when env unset and --allow-rehearsal omitted
set +e
env -u A2_SMOKE -u A2_DRY "$PY" "$HERE/dc_transfer_followup.py" cosines "$FU" --stage1-dir "$S1" 2>/dev/null
RC_C=$?
set -e
[[ "$RC_C" -eq 5 ]] || { echo "FAIL: cosines did not refuse rehearsal input (rc=$RC_C)"; exit 1; }

# Phase 1 GPU (with live 0-diff parity check against Stage 1 em!) + Judge 1
"$PY" "$HERE/dc_transfer_followup.py" gpu_phase1 "$FU" \
    --src-matched-pt "$S1/soligo-source/directions.pt" \
    --stage1-gate-dir "$S1" \
    --allow-rehearsal
"$PY" "$HERE/dc_transfer_followup.py" judge_phase1 "$FU" --fake --allow-rehearsal

# Refuse rehearsal-flagged samples.json in judge_phase1 when --allow-rehearsal omitted
set +e
env -u A2_SMOKE -u A2_DRY "$PY" "$HERE/dc_transfer_followup.py" judge_phase1 "$FU" --fake 2>/dev/null
RC_J=$?
set -e
[[ "$RC_J" -eq 5 ]] || { echo "FAIL: judge_phase1 did not refuse rehearsal input (rc=$RC_J)"; exit 1; }

# Phase 2 GPU (extract Betley-8 direction + live parity + Check 2 transfer) + Judge 2
"$PY" "$HERE/dc_transfer_followup.py" gpu_phase2 "$FU" --stage1-gate-dir "$S1" --allow-rehearsal
"$PY" "$HERE/dc_transfer_followup.py" judge_phase2 "$FU" --fake --allow-rehearsal

# Post-Phase2 cosines (all 3+ source vectors) + Score
"$PY" "$HERE/dc_transfer_followup.py" cosines "$FU" --stage1-dir "$S1" --allow-rehearsal
"$PY" "$HERE/dc_transfer_followup.py" score "$FU" --stage1-summary "$S1/gate_summary.json" --allow-rehearsal

# Refuse rehearsal-flagged answers in score without --allow-rehearsal
set +e
env -u A2_SMOKE -u A2_DRY "$PY" "$HERE/dc_transfer_followup.py" score "$FU" --stage1-summary "$S1/gate_summary.json" 2>/dev/null
RC_S=$?
set -e
[[ "$RC_S" -eq 5 ]] || { echo "FAIL: score did not refuse rehearsal input (rc=$RC_S)"; exit 1; }

# Verify outputs & parity checks
"$PY" - "$FU" <<'PY'
import json, sys
from pathlib import Path
fu = Path(sys.argv[1])
summ = json.loads((fu / "followup_summary.json").read_text())
assert summ["registered"] is False and summ["descriptive_only"] is True
assert set(summ["cosines_at_L_star"]["source_vs_target_at_L_star"]) >= {"src_dev15_global", "src_dev15_matched", "src_betley8_global"}
for org in ("q14-medical", "q14-sports"):
    for p in ("parity_check1.json", "parity_check2.json"):
        par = json.loads((fu / org / p).read_text())
        assert par["ok"] is True and par["diffs"] == 0 and par["checked"] > 0, (org, p, par)
print("  PASS: end-to-end smoke + live 0-diff parity + 3-source cosines + summary")
PY

echo "=== 4. Planted parity mismatch check (must exit 5) ==="
S1_BAD="$TMP/stage1_bad"
FU_BAD="$TMP/followup_bad"
cp -r "$S1" "$S1_BAD"
"$PY" - "$S1_BAD/q14-medical/gate_answers.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
d["answers"]["em"][0]["ids"][0] += 1
p.write_text(json.dumps(d))
PY
set +e
"$PY" "$HERE/dc_transfer_followup.py" gpu_phase1 "$FU_BAD" \
    --src-matched-pt "$S1_BAD/soligo-source/directions.pt" \
    --stage1-gate-dir "$S1_BAD" \
    --allow-rehearsal 2>/dev/null
RC_P=$?
set -e
[[ "$RC_P" -eq 5 ]] || { echo "FAIL: planted parity mismatch did not exit 5 (rc=$RC_P)"; exit 1; }
"$PY" - "$FU_BAD/q14-medical/parity_check1.json" <<'PY'
import json, sys
par = json.loads(open(sys.argv[1]).read())
assert par["ok"] is False and par["diffs"] >= 1, par
print("  PASS: planted parity mismatch recorded and exited 5:", par)
PY

echo "=== ALL TRANSFER FOLLOWUP REHEARSALS & GUARDS PASSED ==="
