#!/usr/bin/env bash
# Runs the whole second snapshot-streaming check on one multi-GPU machine, unattended.
# (docs/snapshot-streaming-measurements.md, "Second check"). Trainer on GPU 0, probers on GPUs 1-6.
# Writes ~/circuitreel/DONE when finished (also on failure, with the failing step in driver.log).
cd ~/circuitreel
export SPIKE_OUT=$HOME/circuitreel/spike_out HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 UNSLOTH_RETURN_LOGITS=1
mkdir -p "$SPIKE_OUT" replays
exec > "$SPIKE_OUT/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch ~/circuitreel/DONE' EXIT
step() { date -u +"%H:%M:%S == $*"; }
py() { .venv/bin/python scripts/unsloth_spike/snapshot_follow.py "$@"; }
run() { local gpu=$1 log=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu py "$@" > "$SPIKE_OUT/$log.log" 2>&1 || echo "FAILED $log"; }

step setup
if [ ! -f .venv/.ok ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" \
    || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q "unsloth==2026.11.9" && .venv/bin/pip install -q --no-deps -e . && touch .venv/.ok
fi
.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))" || exit 1
nvidia-smi > "$SPIKE_OUT/nvidia-smi-follow.txt"

step warm;   run 0 follow_log_warm   train warm
step plain1; run 0 follow_log_plain1 train plain plain1
step plain2; run 0 follow_log_plain2 train plain plain2
step "snap with a live follower on GPU 1"
CUDA_VISIBLE_DEVICES=1 py probe /dev/shm/circuitreel/snap snap follow all > "$SPIKE_OUT/follow_log_probe_snap.log" 2>&1 &
follower=$!
run 0 follow_log_snap train snap snap
wait $follower || echo "FAILED follower"
step inloop; run 0 follow_log_inloop train inloop inloop
step "six probers on the inloop spool, in parallel on GPUs 1-6"
run 1 follow_log_p1 probe /dev/shm/circuitreel/inloop bf16a &
run 2 follow_log_p2 probe /dev/shm/circuitreel/inloop bf16b &
FOLLOW_DTYPE=fp32 run 3 follow_log_f1 probe /dev/shm/circuitreel/inloop fp32a &
FOLLOW_DTYPE=fp32 run 4 follow_log_f2 probe /dev/shm/circuitreel/inloop fp32b &
FOLLOW_DETERMINISTIC=1 run 5 follow_log_d1 probe /dev/shm/circuitreel/inloop deta &
FOLLOW_DETERMINISTIC=1 run 6 follow_log_d2 probe /dev/shm/circuitreel/inloop detb &
wait
step compare
R=replays
cmp() { py compare "$R/$1" "$R/$2" "$3" > "$SPIKE_OUT/follow_log_cmp_$3.log" 2>&1 || echo "FAILED compare $3"; }
cmp follow_inloop_inloop.run.json follow_bf16a_prober.run.json S4a_inloop_vs_bf16
cmp follow_bf16a_prober.run.json  follow_bf16b_prober.run.json bf16_vs_bf16
cmp follow_fp32a_prober.run.json  follow_fp32b_prober.run.json S4b_fp32_vs_fp32
cmp follow_deta_prober.run.json   follow_detb_prober.run.json  det_vs_det
cmp follow_inloop_inloop.run.json follow_fp32a_prober.run.json inloop_bf16_vs_fp32
step "one-GPU refusal"
(CUDA_VISIBLE_DEVICES=0 py train snap guard > "$SPIKE_OUT/follow_log_guard_train.log" 2>&1 &)
CUDA_VISIBLE_DEVICES=0 py probe /dev/shm/circuitreel/guard guard follow > "$SPIKE_OUT/follow_log_guard_probe.log" 2>&1
pkill -f "snapshot_follow.py train snap guard"
step done
