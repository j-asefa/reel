#!/usr/bin/env bash
# One SkyPilot job = one planted-fault run on its own GPU: fine-tune, probe, and (MLP=1) the MLP
# pass, one after another. Env: CODE COND SEED MLP. COND=base makes the untrained generations only.
set -u
cd ~/sky_workdir || exit 1
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=$HOME/pf_venv/bin/python; O=$HOME/pf_out; D=scripts/planted_fault; r=$O/$CODE
[[ "$CODE" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid CODE" >&2; exit 1; }
[ ! -e "$r/JOB_DONE" ] || { echo "refusing to reuse completed job $CODE" >&2; exit 1; }
mkdir -p "$r" "$O/logs" || exit 1
completed() {
  local result=$?
  # All training/probing processes have exited and their files are closed here.
  # A failed job is also complete: retain its diagnostics before ending the rental.
  printf '%s\n' "$result" > "$r/JOB_DONE.tmp" && mv "$r/JOB_DONE.tmp" "$r/JOB_DONE"
}
trap completed EXIT
# A signal to this shell can leave its foreground trainer alive. Never publish
# completion in that case, even if Bash reports $?=0 to the EXIT trap.
trap 'trap - EXIT; exit 143' TERM
trap 'trap - EXIT; exit 130' INT
trap 'trap - EXIT; exit 129' HUP
date -u +"%T start $CODE"
if [ "$COND" = base ]; then $PY $D/run.py base 0 "$O/base" - > "$O/logs/base.log" 2>&1; e=$?; date -u +"%T base exit $e"; exit $e; fi
$PY $D/run.py "$COND" "$SEED" "$r" "$O/probes.jsonl" > "$O/logs/$CODE.train.log" 2>&1 || { echo "FAILED train $CODE"; tail -5 "$O/logs/$CODE.train.log"; exit 1; }
rm -rf "$r-hf"; date -u +"%T trained $CODE"
$HOME/pf_venv/bin/circuitreel probe "$r" > "$r/probe_stdout.txt" 2> "$r/probe_stderr.txt"; e=$?; echo $e > "$r/probe_exit"
[ $e = 0 ] || { echo "probe exit $e for $CODE"; tail -3 "$r/probe_stderr.txt"; exit 1; }
date -u +"%T probed $CODE"
if [ "$MLP" = 1 ]; then
  $PY $D/mlp_pass.py "$r/spool" "$r/mlp" > "$O/logs/$CODE.mlp.log" 2>&1 || { echo "FAILED mlp pass $CODE"; tail -3 "$O/logs/$CODE.mlp.log"; exit 1; }
  date -u +"%T mlp pass done $CODE"
fi
touch "$r/JOB_OK"; date -u +"%T done $CODE"
