#!/usr/bin/env bash
# SkyPilot setup step (once per cluster): the same environment driver.sh builds, kept outside the
# synced workdir. Outputs go to ~/pf_out.
set -e
cd ~/sky_workdir
python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && /usr/bin/python3 -c "import ensurepip" 2>/dev/null \
  || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
if [ ! -f ~/pf_venv/.ok ]; then
  /usr/bin/python3 -m venv ~/pf_venv && ~/pf_venv/bin/pip install -q --upgrade pip && ~/pf_venv/bin/pip install -q "unsloth==2026.11.9" \
    && ~/pf_venv/bin/pip install -q --no-deps -e . && touch ~/pf_venv/.ok
fi
mkdir -p ~/pf_out/logs
~/pf_venv/bin/python scripts/planted_fault/pf.py selftest
~/pf_venv/bin/python -c "import sys;sys.path.insert(0,'scripts/planted_fault');import pf;pf.write_probe_file('$HOME/pf_out/probes.jsonl','<|im_end|>')"
nvidia-smi --query-gpu=name --format=csv,noheader > ~/pf_out/gpu.txt
