#!/usr/bin/env bash
# Put torch 2.11.0+cu128 (the newest cu128 build) into ~/venv, whatever is there now, and say what is installed.
# fix_torch.sh only does this when torch cannot see the GPU; this does it unconditionally (second run: torch build vs GPU).
set -e
~/venv/bin/pip install -q --force-reinstall "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
~/venv/bin/pip uninstall -y -q xformers || true
~/venv/bin/python -c "import torch;print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available())"
