#!/usr/bin/env bash
# Fifth run, last step: rung d under flash attention (the recorder's record, 3 fresh processes), then rung b in 8
# fresh processes with cuDNN's API log on (variable names as found in the installed libcudnn), then DONE.
set -u
cd "$WORK/circuitreel"; O=$WORK/out/q5e; mkdir -p $O
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_OFFLINE=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false
PY=$WORK/venv/bin/python X=scripts/h200_bisect/xbisect.py
exec >> $O/q5e.log 2>&1
trap 'nvidia-smi -q > $WORK/out/machine/nvidia-smi-q.after.txt; nvidia-smi -q -d ECC > $WORK/out/machine/ecc.after.txt; touch $WORK/out/DONE' EXIT
left() { echo $(( ${DEADLINE:-9999999999} - $(date +%s) )); }
SP=$($PY -c "import torch,os;print(os.path.dirname(torch.__file__))")
for f in $(ls $SP/../nvidia/cudnn/lib/libcudnn*.so* $SP/../nvidia/cu13/lib/libcudnn*.so* 2>/dev/null); do echo "== $f"; strings -n 8 $f | grep -E '^CUDNN_[A-Z_]*(LOG|DBG|FRONTEND)[A-Z_]*$' | sort -u; done > $O/cudnn-env-strings.txt
echo "$(date -u +%T) start"
for i in 1 2 3; do [ $(left) -lt 200 ] && break; $PY $X ladder --out $O/d_flash/p$i --rungs d --set sdpa_flash > $O/d_flash.p$i.log 2>&1; done
echo "$(date -u +%T) d_flash done"
for i in 1 2 3 4 5 6 7 8; do [ $(left) -lt 90 ] && break
  mkdir -p $O/cudnnlog/p$i
  CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=$O/cudnnlog/p$i/cudnn.log CUDNN_FRONTEND_LOG_INFO=1 CUDNN_FRONTEND_LOG_FILE=$O/cudnnlog/p$i/fe.log \
    $PY $X ladder --out $O/cudnnlog/p$i --rungs b > $O/cudnnlog.p$i.log 2>&1
done
echo "$(date -u +%T) done"
