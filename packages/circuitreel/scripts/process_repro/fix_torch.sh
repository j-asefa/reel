#!/usr/bin/env bash
# SkyPilot's Lambda image has NVIDIA driver 570 (CUDA 12.8); unsloth 2026.11.9 pulls torch 2.14.1+cu130,
# which cannot use it. Replace torch with the newest cu128 build (2.11.0) before probing.
set -e
if ! ~/venv/bin/python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  ~/venv/bin/pip install -q --force-reinstall "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
  ~/venv/bin/pip uninstall -y -q xformers || true
fi
~/venv/bin/python -c "import torch;print('torch', torch.__version__, torch.cuda.is_available())"
