#!/bin/bash
# On the rented machine, in /dev/shm/w: bash run.sh [--smoke]
set -e
cd /dev/shm/w
export HF_HOME=/dev/shm/w/hf PYTHONUNBUFFERED=1
if [ ! -d venv ]; then
  python3 -m venv venv || { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv venv; }
  venv/bin/pip -q install torch transformers==4.57.1 safetensors sentencepiece protobuf accelerate huggingface_hub
  venv/bin/pip -q install -e circuitreel
fi
OUT=out; [ "$1" = "--smoke" ] && OUT=smoke
venv/bin/python circuitreel/scripts/safety_neurons/sn.py $OUT "$@"
