#!/usr/bin/env bash
# The parts of stage 1's node step that rehearse.sh cannot reach, with stand-ins and no model:
#   1. step 8Q's loop over adapters, cut out of a2driver.sh as it is and run with a stand-in a4c8.sh: every adapter in
#      turn; an adapter "not run (time)" when the deadline would be passed; a later adapter's failure keeps those that
#      finished; the first adapter's failure stops the node.
#   2. the speed check's gate (a2common.speed_gate) with A2_REFERENCE set: no file (this machine sets it and goes on),
#      a reference this machine meets, and one it is under 60% of (refused).
#   A2_SRC=/path/to/circuitreel/src PY=python bash rehearse_node_logic.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; T=$(mktemp -d); PY="${PY:-python3}"
sed -n '/^    rc=0; longest=0; : > "\$WORK\/out\/8Q.finished"/,/^    unset A4_REDUCED/p' "$HERE/../flagship_plan/a2driver.sh" > "$T/loop.sh"
[ "$(wc -l < "$T/loop.sh")" -gt 15 ]
cat > "$T/a4c8.sh" <<'STUB'
sleep "${STUB_SECONDS:-2}"; case " ${STUB_FAIL:-} " in *" $1 "*) exit 5;; esac; exit 0
STUB
run() {      # run NAME DEADLINE_IN_SECONDS_FROM_NOW_OR_0 FAILING_ADAPTER -> prints finished | not run | rc
  local W="$T/$1"; mkdir -p "$W/out/a" "$W/out/b" "$W/out/c"; [ "$2" = 0 ] || echo $(( $(date +%s) + $2 )) > "$W/out/deadline_epoch"
  ( cd "$T"; WORK="$W"; qorgs=(a b c); step=8Q; export STUB_FAIL="$3"; source "$T/loop.sh" > "$W/log" 2>&1; echo "$rc" > "$W/rc" )
  echo "$1: finished [$(tr '\n' ' ' < "$W/out/8Q.finished")] not run [$(tr '\n' ';' < "$W/out/8Q.not_run")] rc $(cat "$W/rc")"
}
a=$(run all 0 ""); echo "$a"; [ "$a" = "all: finished [a b c ] not run [] rc 0" ]
# 2 s an adapter and a deadline 7 s after the start: before b (2 s gone) 2 + 2 + 2 = 6 is inside it; before c (4 s gone) 4 + 2 + 3 = 9 is past it.
# The case rests on whole seconds: on a heavily loaded machine it can fail with nothing wrong in the loop.
b=$(run tight 7 ""); echo "$b"; [ "$b" = "tight: finished [a b ] not run [c not run (time);] rc 0" ]
c=$(run later_fails 0 "b"); echo "$c"; [ "$c" = "later_fails: finished [a ] not run [b failed (5);] rc 0" ]
d=$(run first_fails 0 "a"); echo "$d"; [ "$d" = "first_fails: finished [] not run [a failed (5);] rc 5" ]
cd "$HERE/../flagship_plan/arm2"
PYTHONPATH="${A2_SRC:?}" A2_SMOKE=1 $PY - "$T" <<'PY'
import json, os, sys
from pathlib import Path
import a2common as C
T = Path(sys.argv[1]); ref = T / "reference-hyperbolic-h200-q3.json"; os.environ["A2_REFERENCE"] = str(ref)
bench = {"passes_per_second": 0.2, "gpu": "NVIDIA H200, 56, 540 W"}
assert C.speed_gate(T, bench) is True and json.loads(ref.read_text())["passes_per_second"] == 0.2, "no reference: this machine sets it and goes on"
assert C.speed_gate(T, {"passes_per_second": 0.13, "gpu": "NVIDIA H200, 56, 540 W"}) is True, "65% of the reference is let through"
assert C.speed_gate(T, {"passes_per_second": 0.11, "gpu": "NVIDIA H200, 56, 540 W"}) is False, "55% of the reference is refused"
assert C.speed_gate(T, {"passes_per_second": 0.3, "gpu": "NVIDIA H200, 88, 210 W"}) is False, "a hot GPU drawing little is refused"
print("speed gate: no reference -> sets it and goes on; 65% passes; 55% refused; throttled refused")
PY
echo "NODE LOGIC OK"
