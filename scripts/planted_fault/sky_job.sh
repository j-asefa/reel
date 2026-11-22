#!/usr/bin/env bash
# One SkyPilot job = one planted-fault run on its own GPU: fine-tune, probe, and (MLP=1) the MLP
# pass, one after another. Env: CODE COND SEED MLP. COND=base makes the untrained generations only.
set -u
cd ~/sky_workdir
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=$HOME/pf_venv/bin/python; O=$HOME/pf_out; D=scripts/planted_fault; r=$O/$CODE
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
