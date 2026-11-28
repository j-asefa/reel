#!/usr/bin/env bash
# Start one rented machine for the emergent-misalignment heads check, from the test VM (cpu-test-vm), unattended.
#   HYPERBOLIC_API_TOKEN=... scripts/em_heads_check/elaunch.sh gate             # phase 1: state ~/cr-em-p1
#   HYPERBOLIC_API_TOKEN=... scripts/em_heads_check/elaunch.sh run I N [COND]   # phase 2, machine I of N: state ~/cr-em-p2-sI
# Every machine has its own state directory and its own rental label, so none writes into another check's directory
# and none is refused as "already live". The time limit is explicit: the rental is ended at it whatever the state.
# H100 only: edriver.sh stops at once on any other GPU, so the orchestrator's H200 fallback ends its rental after about a
# minute; conditions on different GPU models are not compared (ejudge.py pool refuses them).
# Cost: 60 minutes for phase 1 and 65 for each of four phase 2 machines is $18.61 at $3.49 an hour, inside the owner's
# $20. A gate retry or a separate machine for the one-decoder c does not fit beside four full machines: phase 2 then
# runs on three machines with EM_MINUTES chosen from phase 1's measured speed so that the total stays under $20, and if
# that cannot be done the owner is asked before anything more is rented.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HYPERBOLIC_API_TOKEN:?the token is piped in from the VM that holds it; it is never written to disk here}"
phase="$1"
if [ "$phase" = gate ]; then
  state=cr-em-p1; label=circuitreel-em-heads-p1; minutes="${EM_MINUTES:-60}"; envs="EM_PHASE=gate"
else
  state="cr-em-p2-s$2${4:+-$4}"; label="circuitreel-em-heads-p2-s$2${4:+-$4}"; minutes="${EM_MINUTES:-65}"
  envs="EM_PHASE=run EM_SHARD=$2 EM_OF=$3${4:+ EM_ONLY=$4}"
fi
mkdir -p "$HOME/$state"
KORCH_STATE="$state" KORCH_LABEL="$label" WORCH_TOTAL_MIN="$minutes" KORCH_TOTAL_MIN="$minutes" \
WORCH_DRIVER=scripts/em_heads_check/edriver.sh WORCH_ENV="$envs" \
  setsid nohup python3 scripts/sycophant_check/worch.py > "$HOME/$state-orch.out" 2>&1 < /dev/null &
echo "started $phase: state ~/$state, label $label, limit $minutes minutes"
