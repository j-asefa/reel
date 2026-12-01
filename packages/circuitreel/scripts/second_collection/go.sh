#!/usr/bin/env bash
# usage: go.sh HOST USER "ORG ORG ORG" STAGE0B_DIR DEADLINE_EPOCH REFERENCE_DIR
# Stage 1 (PLAN.md) on one rented 8x H200 node: puts each adapter's screen files (A.json, kept.json, prompt_ids.sha256,
# held_kept.json, as stage 0b recorded them) on the node and starts the driver with the seeded Qwen3 check (twice), the rehearsal, step 8Q (section
# 16's reduced phase C, one adapter after another on eight GPUs) and step 8R13 (section 18's mlppatch25 and benign).
set -eu
H=$1; U=$2; ORGS=$3; R=$4; DEADLINE=$5; REF=$6
now=$(date +%s)      # the deadline is a number, ahead of now and at most 3.25 hours ahead (antelope): an empty or past one would switch the time rule off or skip adapters without a word
case "$DEADLINE" in ''|*[!0-9]*) echo "DEADLINE_EPOCH is not a number: $DEADLINE"; exit 1;; esac
[ "$DEADLINE" -gt "$now" ] && [ "$DEADLINE" -le $(( now + 11700 )) ] || { echo "DEADLINE_EPOCH $DEADLINE is not within 3.25 hours ahead of now ($now)"; exit 1; }
echo "deadline for step 8R13: $(date -u -d @"$DEADLINE") (now $(date -u))"
S="ssh -i $HOME/.ssh/hyperbolic_ed25519 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes"
HERE="$(cd "$(dirname "$0")" && pwd)"
for i in 1 2 3 4 5 6 7 8; do timeout 30 $S $U@$H "mkdir -p ~/a2/circuitreel ~/a2/out" && break; sleep 15; done
joined=""
for ORG in $ORGS; do
  for f in A.json kept.json prompt_ids.sha256 held_kept.json; do [ -s "$R/$ORG/$f" ] || { echo "$R/$ORG/$f is missing"; exit 1; }; done
  timeout 30 $S $U@$H "mkdir -p ~/a2/out/$ORG"
  rsync -azL -e "$S" "$R/$ORG/A.json" "$R/$ORG/kept.json" "$R/$ORG/prompt_ids.sha256" "$R/$ORG/held_kept.json" $U@$H:a2/out/$ORG/
  joined="${joined:+$joined+}$ORG"
done
# when step 8R13 has to be over: DEADLINE_EPOCH (the rental's start + 3.25 hours, less ten minutes for copying the results)
timeout 30 $S $U@$H "echo $DEADLINE > ~/a2/out/deadline_epoch"
# the speed reference of this base model on this provider's H200s is stage 0b's machine's (reference-hyperbolic-h200-q3.json):
# the node's first adapter is refused (exit 8) under 60% of it
ls "$REF"/reference-hyperbolic-h200-q3.json > /dev/null
bash "$HERE/../flagship_plan/ops/a2go.sh" "$H" "$U" hyperbolic "checkQ rehearseQ 8Q:$joined 8R13:@8Q" "$REF"
