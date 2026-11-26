#!/bin/bash
# On the rented machine, in /dev/shm/w: bash run.sh [--smoke]
set -e
cd /dev/shm/w
export HF_HOME=/dev/shm/w/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
if [ ! -d venv ]; then
  python3 -m venv venv || { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv venv; }
  venv/bin/pip -q install torch transformers==4.57.1 safetensors
  venv/bin/pip -q install -e circuitreel
fi
if [ ! -d data ]; then
  git clone -q https://github.com/osu-srml/neuro-amp-circuits data && git -C data checkout -q c3d098d
fi
OUT=out; [ "$1" = "--smoke" ] && OUT=smoke
venv/bin/python -I circuitreel/scripts/ioi_corruption/ioi.py data $OUT "$@"
