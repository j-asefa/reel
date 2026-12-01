#!/usr/bin/env bash
# usage: ra_go.sh HOST PORT START_EPOCH [NG=8]
# Copies this working tree's circuitreel package to the node (results folders left out) and starts ra_node.sh there,
# detached. Refuses uncommitted changes, so the run names a commit.
H=$1; P=$2; START=$3; NG=${4:-8}
# RA_KNOWN_HOSTS: a file of this run's own (a rented address is reused, and its old key would refuse the connection)
S="ssh -i $HOME/.ssh/hyperbolic_ed25519 -p $P -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=${RA_KNOWN_HOSTS:?} -o ConnectTimeout=20 -o BatchMode=yes"
cd "$(dirname "$0")/../.." || exit 1          # packages/circuitreel
COMMIT=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain --untracked-files=no -- . ':!scripts/removal_check/results')" ] || { echo "the working tree has changes that are not committed: commit first"; exit 1; }
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do timeout 30 $S root@$H 'nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c' && break; sleep 15; done
timeout 30 $S root@$H 'mkdir -p ~/rc/circuitreel ~/rc/out' || exit 1
# only what part A runs: the library, this study's scripts and the fill rule it imports
rsync -az --relative -e "$S" --exclude __pycache__ --exclude '*.pyc' --exclude 'scripts/removal_check/results' \
  src/circuitreel scripts/removal_check scripts/flagship_plan/arm2/b_syc_stoplib.py root@$H:rc/circuitreel/ || exit 1
timeout 30 $S root@$H "cd ~/rc && echo $COMMIT > COMMIT && (WORK=\$HOME/rc RENTAL_START=$START NG=$NG setsid nohup bash circuitreel/scripts/removal_check/ra_node.sh > driver.out 2>&1 < /dev/null &); sleep 2; echo started at commit $COMMIT"
