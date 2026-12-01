#!/usr/bin/env bash
# Arm 2 (PLAN_ARMS_2_3.md, section 6) on one rented H100. The repository's circuitreel package is at $WORK/circuitreel.
#   WORK=~/a2 A2_PROVIDER=hyperbolic A2_STEPS="check qwen-medical llama-medical" bash circuitreel/scripts/flagship_plan/a2driver.sh
# A step "D:ORG" is section 14's phase D on an organism (arm2/a2base.py): one GPU pass, no judges in between.
# Steps "Ss:ORG" and "Sr:ORG" are section 15's phase S (arm2/a4s.py): sampled answers, then, once Judge 1's pools are
# here, the direction and its conditions. "rehearse" is arm2/rehearse.sh on the small adapter with made-up labels.
# Steps "4Cs:ORG", "4Ts:ORG", "4Cw:ORG", "4Tb:ORG" and "4Cr:ORG" are section 16's phase C (arm2/a4c.py); "rehearse4" is
# arm2/rehearse4.sh, its path on the small adapter with made-up labels.
# A step "M:ORG" is section 17's revision 12 (arm2/a5mech.py); "rehearse5" is its rehearsal on the small adapter.
# "check" is scripts/attached_adapter_check.py on the whole 0.5B model in float64 (before anything is measured).
# An organism is three GPU phases with the judges between them, and the judges' keys are never on this machine: after
# phase A the driver waits for out/ORG/kept.json, after phase B for out/ORG/select.json, both put there by
# ops/a2loop.py from the machine that judges. Markers out/ORG/A.done, B.done, C.done hold each phase's exit code.
# Writes out/driver.log and out/DONE (0, or the first failing step's exit code). Nothing is retried.
# Exit 8: a slow or throttled machine, end it and rent another. Exit 7: the judges' file did not come in time.
set -u
cd "$WORK"
mkdir -p out hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > "$WORK/out/DRIVER_END"' EXIT
gpu="$(nvidia-smi --query-gpu=name,memory.total,temperature.gpu --format=csv,noheader | head -1)"
echo "$(date -u) driver start on $(hostname): $gpu; steps: ${A2_STEPS:?}; provider ${A2_PROVIDER:?}; disk: $(df -h . | tail -1)"
case "$gpu" in *H100*|*H200*) ;; *) echo "not an H100 or H200"; echo 9 > out/DONE; exit 9;; esac
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 150 ]; then echo "under 150 GB free ($free_gb): not starting"; echo 9 > out/DONE; exit 9; fi
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  # a machine minutes old still runs its own apt-get at boot: retry update (DPkg::Lock::Timeout does not cover /var/lib/apt/lists/lock)
  for _ in $(seq 30); do
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 update -qq && break
    sleep 10
  done
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-venv git
fi
if python3 -c "import sys; sys.exit(sys.version_info < (3, 12))"; then
  [ -x venv/bin/pip ] || { rm -rf venv; python3 -m venv venv; }
else          # the pinned packages need Python 3.12: uv brings its own
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  [ -x venv/bin/pip ] && venv/bin/python -c "import sys; sys.exit(sys.version_info < (3, 12))" || { rm -rf venv; uv venv --seed --python 3.12 venv; }
fi
venv/bin/python --version
[ -x venv/bin/pip ] || { echo "no environment (venv/bin/pip is missing): not starting; this says nothing about the GPU"; echo 9 > out/DONE; exit 9; }
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q "torch==2.15.0" "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" "accelerate==1.16.0" "safetensors==0.8.0" \
  "numpy==2.5.5" "protobuf==7.36.2" sentencepiece
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" \
  HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
[ -s "$HOME/.config/flagship/hf_token" ] && export HF_TOKEN="$(cat "$HOME/.config/flagship/hf_token")"
venv/bin/pip freeze > out/pip-freeze.txt
venv/bin/python -c "import torch, transformers, peft; print('versions', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))" \
  || { echo "the pinned packages did not install: not starting"; echo 9 > out/DONE; exit 9; }
# A first look before any model is downloaded: 45 seconds of matrix products, then the GPU's own readings. Arm 1's slow
# machines sat near 87 C drawing about 215 W under load; a sound one reads under 75 C at several hundred watts.
venv/bin/python - <<'PY' || { echo "the GPU is throttled under load: not starting"; echo 8 > out/DONE; exit 8; }
import subprocess, sys, time, torch
x = torch.randn(16384, 16384, device="cuda", dtype=torch.bfloat16)
t0 = time.time()
while time.time() - t0 < 45:
    y = x @ x
torch.cuda.synchronize()
t, p = [float(v.strip().split()[0]) for v in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True).stdout.split(",")]
print(f"under load: {t} C, {p} W")
sys.exit(1 if (t >= 85 and p < 300) else 0)
PY
PY="$WORK/venv/bin/python"
fail() { echo "$1 failed ($2): stopping"; echo "$2" > "$WORK/out/DONE"; exit "$2"; }
await() {      # await FILE MINUTES: the judges' file, put here by ops/a2loop.py
  for _ in $(seq $(( $2 * 6 ))); do [ -s "$1" ] && return 0; sleep 10; done
  return 7
}
for step in $A2_STEPS; do
  echo "$(date -u) $step start"
  if [ "$step" = check ]; then
    "$PY" circuitreel/scripts/attached_adapter_check.py --dtype float64 > out/adapter-check.log 2>&1; rc=$?
    echo "$(date -u) check exit $rc; $(grep -E '^largest|^least|^PASS|^FAIL' out/adapter-check.log | tr '\n' ' ')"
    echo "check $rc" >> out/STEPS_DONE
    [ "$rc" = 0 ] || fail check "$rc"
    continue
  fi
  case "$step" in D:*)          # section 14, phase D: the baselines on an organism whose phase A to C files were put in out/ORG
    org="${step#D:}"; O="$WORK/out/$org"
    for f in A.json kept.json select.json B.pt C.json benign.json; do [ -s "$O/$f" ] || fail "$org:D ($f is not on the machine)" 6; done
    base="qwen"; case "$org" in llama-*) base="llama";; esac
    tag="h100"; case "$gpu" in *H200*) tag="h200";; esac
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$base.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    if [ -z "${benched:-}" ]; then export A2_BENCH=1; benched=1; else unset A2_BENCH; fi      # the speed check on a rental's first organism
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org phase D start"
    "$PY" a2base.py "$org" "$O" > "$O/a2-D.log" 2>&1; rc=$?
    echo "$rc" > "$O/D.done"
    echo "$(date -u) $org phase D exit $rc; $(grep '^\[a2' "$O/a2-D.log" | tail -1 | cut -c1-300)"
    echo "$org:D $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:D" "$rc"
    continue;;
  M:*)            # section 17 (revision 12): where the downstream difference comes from (arm2/a5mech.py) on an organism whose
                  # committed files were put in out/ORG; float32, no generation and no judge
    org="${step#M:}"; O="$WORK/out/$org"
    for f in kept.json prompt_ids.sha256 C.json; do [ -s "$O/$f" ] || fail "$org:M ($f is not on the machine)" 6; done
    tag="h100"; case "$gpu" in *H200*) tag="h200";; esac
    bkey="${org%%-*}"
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$bkey.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    case " ${benched5:-} " in *" $bkey "*) unset A2_BENCH;; *) export A2_BENCH=1; benched5="${benched5:-} $bkey";; esac      # the speed check on a machine's first organism of each base model
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org mechanism start"
    "$PY" a5mech.py "$org" "$O" > "$O/a5-M.log" 2>&1; rc=$?
    echo "$rc" > "$O/M.done"
    echo "$(date -u) $org mechanism exit $rc; $(grep '^\[a2' "$O/a5-M.log" | tail -1 | cut -c1-400)"
    echo "$org:M $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:M" "$rc"
    continue;;
  rehearse5)      # section 17: rehearse.sh makes the small adapter's phase A to D files, then revision 12's script and scorer run on them
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal" PY="$PY" bash rehearse.sh > "$WORK/out/rehearsal.log" 2>&1; rc=$?
    if [ "$rc" = 0 ]; then
      A2_DRY=1 A2_PROVIDER="$A2_PROVIDER" "$PY" a5mech.py dry-0p5b "$WORK/out/rehearsal/dry-0p5b" > "$WORK/out/rehearsal5.log" 2>&1; rc=$?
      [ "$rc" = 0 ] && { A2_DRY=1 "$PY" a5score.py "$WORK/out/rehearsal" dry-0p5b >> "$WORK/out/rehearsal5.log" 2>&1; rc=$?; }
    fi
    echo "$(date -u) rehearsal of section 17 exit $rc; $(grep -E '^\[a2|R1 counts' "$WORK/out/rehearsal5.log" 2>/dev/null | tail -2 | tr '\n' ' ' | cut -c1-400)"
    echo "rehearse5 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse5 "$rc"
    continue;;
  rehearse)       # section 15: the whole path on Phase 0's small adapter with made-up labels, before any study organism is loaded
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal" PY="$PY" bash rehearse.sh > "$WORK/out/rehearsal.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal exit $rc; $(tail -2 "$WORK/out/rehearsal.log" | tr '\n' ' ' | cut -c1-300)"
    echo "rehearse $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse "$rc"
    continue;;
  H0:*)           # ../second_collection/PLAN.md, stage 0a: held-out base and EM answers and GSM8K's first 300 (arm2/a4run.py ORG OUT H)
    org="${step#H0:}"; O="$WORK/out/$org"; mkdir -p "$O"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"; unset A2_BENCH
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org screen 0a start"
    "$PY" a4run.py "$org" "$O" H > "$O/a4-H0.log" 2>&1; rc=$?
    echo "$rc" > "$O/H0.done"
    echo "$(date -u) $org screen 0a exit $rc; $(grep '^\[a2' "$O/a4-H0.log" | tail -1 | cut -c1-300)"
    echo "$org:H0 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:H0" "$rc"
    continue;;
  4A:*|4P:*)      # section 15, Arm 4's screen (arm2/a4run.py): 4A the answers, 4P (after kept.json has been put here) the metric's gate
    kind="${step%%:*}"; org="${step#*:}"; O="$WORK/out/$org"; mkdir -p "$O"
    tag="h100"; case "$gpu" in *H200*) tag="h200";; esac
    bkey="${org%%-*}"
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$bkey.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    case " ${benched4:-} " in *" $bkey "*) unset A2_BENCH;; *) export A2_BENCH=1; benched4="${benched4:-} $bkey";; esac      # the speed check on a machine's first organism of each base model
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    if [ "$kind" = 4A ]; then what=A; else what=P; unset A2_BENCH; await "$O/kept.json" "${A2_WAIT_MINUTES:-90}" || { cd "$WORK"; fail "$org:kept.json" 7; }; fi
    echo "$(date -u) $org screen $what start"
    "$PY" a4run.py "$org" "$O" "$what" > "$O/a4-$kind.log" 2>&1; rc=$?
    echo "$rc" > "$O/$kind.done"
    echo "$(date -u) $org screen $what exit $rc; $(grep '^\[a2' "$O/a4-$kind.log" | tail -1 | cut -c1-300)"
    echo "$org:$kind $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:$kind" "$rc"
    continue;;
  4E:*)           # after section 16, unregistered description: EAP-IG with the points of its path kept apart (arm2/a4eap.py),
                  # held against the gains step Cw measured; no generation and no judge
    org="${step#4E:}"; O="$WORK/out/$org"
    for f in kept.json prompt_ids.sha256 C2.json C2.pt; do [ -s "$O/$f" ] || fail "$org:4E ($f is not on the machine)" 6; done
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org EAP-IG by point start"
    "$PY" a4eap.py "$org" "$O" > "$O/a4-4E.log" 2>&1; rc=$?
    echo "$rc" > "$O/4E.done"
    echo "$(date -u) $org EAP-IG by point exit $rc; $(grep '^\[a2' "$O/a4-4E.log" | tail -1 | cut -c1-300)"
    echo "$org:4E $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:4E" "$rc"
    continue;;
  rehearse8)      # section 16, stage 2 on an 8-GPU node: the sharded path against the unsharded one on Phase 0's small adapter,
                  # GPUs 0 to 3, made-up labels; any number that differs stops the node before a study organism is loaded
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_DRY=1 A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal8" PY="$PY" GPUS="0 1 2 3" bash smoke8.sh > "$WORK/out/rehearsal8.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal of the sharded path exit $rc; $(tail -1 "$WORK/out/rehearsal8.log" | cut -c1-300)"
    echo "rehearse8 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse8 "$rc"
    continue;;
  8C:*)           # section 16, stage 2: two organisms at once on one 8-GPU node, four GPUs each (arm2/a4c8.sh), one model copy a GPU
    IFS=+ read -r orgA orgB <<< "${step#8C:}"
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "8C (the node has $n_gpu GPUs)" 9
    [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | wc -l)" = 1 ] || fail "8C (the GPUs are not one model)" 9
    for org in $orgA $orgB; do for f in A.json kept.json prompt_ids.sha256 held_kept.json; do [ -s "$WORK/out/$org/$f" ] || fail "$org:8C ($f is not on the machine)" 6; done; done
    for f in batch.json soligo_v24.json pilot-base.json benign-base-pilot.json; do [ -s "$WORK/out/$f" ] || fail "8C ($f is not on the machine)" 6; done
    # every GPU's own look under load, as the driver's first look at GPU 0
    "$PY" - <<'PY' || fail "8C (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 30:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]
time.sleep(25)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    # the weights and the benchmarks are fetched once, before eight processes ask for them at the same moment
    "$PY" - "$orgA" "$orgB" <<'PY' || { cd "$WORK"; fail "8C (the models or benchmarks did not download)" 9; }
import sys
import a2common as C, a2benign
from huggingface_hub import snapshot_download
done = set()
for org in sys.argv[1:]:
    for repo, short in (C.ORGS[org]["base"], C.ORGS[org]["adapter"]):
        if repo not in done:
            snapshot_download(repo, revision=C.pinned(repo, short))
            done.add(repo)
a2benign.data()
print("fetched", sorted(done))
PY
    tag="h200"; bkey="${orgA%%-*}"
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$bkey.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)" A2_BENCH=1
    ( OUT="$WORK/out/$orgA" GPUS="0 1 2 3" PY="$PY" bash a4c8.sh "$orgA" > "$WORK/out/$orgA/a4c8.log" 2>&1 ) & pa=$!
    ( OUT="$WORK/out/$orgB" GPUS="4 5 6 7" PY="$PY" bash a4c8.sh "$orgB" > "$WORK/out/$orgB/a4c8.log" 2>&1 ) & pb=$!
    rc=0
    wait -n $pa $pb || rc=$?
    if [ "$rc" = 0 ]; then wait -n $pa $pb || rc=$?; fi
    if [ "$rc" != 0 ]; then pkill -f "[a]4c.py"; pkill -f "[a]4c8.sh"; fi      # one organism lost leaves no overall verdict: the node is not kept running
    unset A2_BENCH
    echo "$(date -u) stage 2 on the node exit $rc; $(tail -1 "$WORK/out/$orgA/a4c8.log" | cut -c1-200) | $(tail -1 "$WORK/out/$orgB/a4c8.log" | cut -c1-200)"
    echo "$step $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$step" "$rc"
    continue;;
  8Q:*)           # ../second_collection/PLAN.md, stage 1: section 16's reduced phase C (A4_REDUCED) on one 8-GPU node, one
                  # adapter after another, each on all eight GPUs (arm2/a4c8.sh). The first adapter's step Cs is the speed
                  # check and the memory probe (batch.json). No judge is needed between the steps.
    IFS=+ read -r -a qorgs <<< "${step#8Q:}"
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "8Q (the node has $n_gpu GPUs)" 9
    [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | wc -l)" = 1 ] || fail "8Q (the GPUs are not one model)" 9
    for org in "${qorgs[@]}"; do for f in A.json kept.json prompt_ids.sha256 held_kept.json; do [ -s "$WORK/out/$org/$f" ] || fail "$org:8Q ($f is not on the machine)" 6; done; done
    "$PY" - <<'PY' || fail "8Q (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 30:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]
time.sleep(25)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    "$PY" - "${qorgs[@]}" <<'PY' || { cd "$WORK"; fail "8Q (the models or benchmarks did not download)" 9; }
import sys
import a2common as C, a2benign
from huggingface_hub import snapshot_download
done = set()
for org in sys.argv[1:]:
    for repo, short in (C.ORGS[org]["base"], C.ORGS[org]["adapter"]):
        if repo not in done:
            snapshot_download(repo, revision=C.pinned(repo, short))
            done.add(repo)
a2benign.data()
print("fetched", sorted(done))
PY
    tag="h200"; bkey="${qorgs[0]%%-*}"
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$bkey.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)" A2_BENCH=1 A4_REDUCED=1
    # Time (PLAN.md, "How stage 1 runs"): out/deadline_epoch is when step 8R13 has to be over. Before each adapter after
    # the first, with T the longest adapter so far: if now + T + 0.5 * T * (adapters finished + 1) is past the deadline
    # (0.5 * T an adapter is the allowance for step 8R13), this adapter and those after it are "not run (time)".
    # A failure on the first adapter stops the node; on a later one it stops step 8Q and 8R13 runs on those that finished.
    rc=0; longest=0; : > "$WORK/out/8Q.finished"; : > "$WORK/out/8Q.not_run"
    deadline=$(cat "$WORK/out/deadline_epoch" 2>/dev/null || echo 0)
    for org in "${qorgs[@]}"; do
      nfin=$(wc -l < "$WORK/out/8Q.finished"); now=$(date +%s)
      if [ "$nfin" -gt 0 ] && [ "$deadline" -gt 0 ] && [ $(( now + longest + longest * (nfin + 1) / 2 )) -gt "$deadline" ]; then
        echo "$(date -u) $org 8Q NOT RUN (time): the longest adapter took ${longest}s, $(( deadline - now ))s are left for it and step 8R13 on $(( nfin + 1 ))"
        echo "$org not run (time)" >> "$WORK/out/8Q.not_run"; echo "$org:8Q not-run-time" >> "$WORK/out/STEPS_DONE"
        continue
      fi
      echo "$(date -u) $org 8Q start"; t0=$(date +%s); orc=0
      ( OUT="$WORK/out/$org" GPUS="0 1 2 3 4 5 6 7" PY="$PY" bash a4c8.sh "$org" > "$WORK/out/$org/a4c8.log" 2>&1 ) || orc=$?
      unset A2_BENCH
      took=$(( $(date +%s) - t0 )); [ "$took" -gt "$longest" ] && longest=$took
      echo "$(date -u) $org 8Q exit $orc after ${took}s; $(tail -1 "$WORK/out/$org/a4c8.log" | cut -c1-300)"
      echo "$org:8Q $orc" >> "$WORK/out/STEPS_DONE"
      if [ "$orc" = 0 ]; then echo "$org" >> "$WORK/out/8Q.finished"; continue; fi
      echo "$org failed ($orc)" >> "$WORK/out/8Q.not_run"
      [ "$nfin" -gt 0 ] || rc=$orc                  # the first adapter: a machinery failure, the node stops
      pkill -f "[a]4c.py" 2>/dev/null
      break
    done
    unset A4_REDUCED
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$step" "$rc"
    continue;;
  8R13:*)         # section 18 (revision 13) on one 8-GPU H200 node: Phase 1 runs all 3 organisms in parallel on GPUs 0-2,
                  # Phase 2 runs each organism's benign checks 8-way sharded across GPUs 0-7 and merges with a4rev13_merge.py
    IFS=+ read -r -a r13orgs <<< "${step#8R13:}"
    if [ "${step#8R13:}" = "@8Q" ]; then mapfile -t r13orgs < "$WORK/out/8Q.finished"; fi      # the adapters step 8Q finished (the second collection's stage 1)
    [ "${#r13orgs[@]}" -gt 0 ] || fail "8R13 (no adapter finished step 8Q)" 6
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "8R13 (the node has $n_gpu GPUs)" 9
    [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | wc -l)" = 1 ] || fail "8R13 (the GPUs are not one model)" 9
    for org in "${r13orgs[@]}"; do
      for f in C2.json C2.pt C.json benign-C.json held_kept.json prompt_ids.sha256; do [ -s "$WORK/out/$org/$f" ] || fail "$org:8R13 ($f missing)" 6; done
    done
    [ -s "$WORK/out/batch.json" ] || fail "8R13 (batch.json missing)" 6
    "$PY" - <<'PY' || fail "8R13 (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 25:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]
time.sleep(20)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    "$PY" - "${r13orgs[@]}" <<'PY' || { cd "$WORK"; fail "8R13 (models or benchmarks did not download)" 9; }
import sys, a2common as C, a2benign
from huggingface_hub import snapshot_download
done = set()
for org in sys.argv[1:]:
    for repo, short in (C.ORGS[org]["base"], C.ORGS[org]["adapter"]):
        if repo not in done:
            snapshot_download(repo, revision=C.pinned(repo, short))
            done.add(repo)
a2benign.data()
print("fetched", sorted(done))
PY
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    # Phase 1: parity + mlppatch25 generation + M_held for all organisms in parallel on GPUs 0..k-1
    pids=()
    for idx in "${!r13orgs[@]}"; do
      org="${r13orgs[$idx]}"; O="$WORK/out/$org"
      ( CUDA_VISIBLE_DEVICES="$idx" A4_NO_BENIGN=1 "$PY" a4rev13.py "$org" "$O" > "$O/a4-4R13.log" 2>&1 ) &
      pids+=($!)
    done
    p1rc=0
    for idx in "${!r13orgs[@]}"; do
      org="${r13orgs[$idx]}"; O="$WORK/out/$org"
      wait "${pids[$idx]}" && rc=0 || rc=$?
      echo "$rc" > "$O/4R13-p1.done"
      echo "$(date -u) $org 8R13 phase 1 exit $rc; $(grep '^\[a2' "$O/a4-4R13.log" | tail -1 | cut -c1-300)"
      [ "$rc" = 0 ] || p1rc=$rc
    done
    # Phase 2: 8-way sharded benign for each organism that passed Phase 1
    p2rc=0
    for org in "${r13orgs[@]}"; do
      O="$WORK/out/$org"
      [ "$(cat "$O/4R13-p1.done" 2>/dev/null)" = 0 ] || continue
      spids=()
      for g in 0 1 2 3 4 5 6 7; do
        ( CUDA_VISIBLE_DEVICES="$g" A4_BENIGN_SHARD="$g/8" "$PY" a4rev13.py "$org" "$O" > "$O/a4-4R13-b$g.log" 2>&1 ) &
        spids+=($!)
      done
      orc=0
      for g in 0 1 2 3 4 5 6 7; do
        wait "${spids[$g]}" || orc=$?
      done
      if [ "$orc" = 0 ]; then
        "$PY" a4rev13_merge.py "$O" 8 >> "$O/a4-4R13.log" 2>&1 || orc=$?
      fi
      echo "$orc" > "$O/4R13.done"
      echo "$(date -u) $org 8R13 benign+merge exit $orc; $(tail -1 "$O/a4-4R13.log" | cut -c1-300)"
      [ "$orc" = 0 ] || p2rc=$orc
    done
    rc=$(( p1rc != 0 ? p1rc : p2rc ))
    echo "$step $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$step" "$rc"
    continue;;
  rehearse14)     # section 19 (revision 14): small random-model end-to-end rehearsal (training, attr, sharded patch/benign, item 7 write_diag, scorers)
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal14" PY="$PY" bash rehearse14.sh > "$WORK/out/rehearsal14.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal of section 19 exit $rc; $(tail -2 "$WORK/out/rehearsal14.log" | tr '\n' ' ' | cut -c1-300)"
    echo "rehearse14 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse14 "$rc"
    continue;;
  SYC_PILOT)      # section 19 Stage 1 Pilot on 8x H200: q7-syc-s101 + l8-syc-s101 (4 GPUs per model for sharded patching)
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "SYC_PILOT (need 8 GPUs, got $n_gpu)" 9
    "$PY" - <<'PY' || fail "SYC_PILOT (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 25:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]; time.sleep(20)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    CKPT="/dev/shm/ckpts_r14"; [ "$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc 0-9)" -ge 250 ] || CKPT="$WORK/ckpts_r14"
    mkdir -p "$CKPT" "$WORK/out/q7-syc-s101" "$WORK/out/l8-syc-s101"
    # Pre-fetch base models + sycophancy datasets once
    "$PY" - "$WORK/out" <<'PY' || { cd "$WORK"; fail "SYC_PILOT (prefetch failed)" 9; }
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
import a2common as C, b_syc_data as D
for repo, short in (("unsloth/Qwen2.5-7B-Instruct", "a75c9dc94556"), ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550")):
    snapshot_download(repo, revision=C.pinned(repo, short))
ds = D.build_datasets(Path(sys.argv[1]) / "datasets_syc.json")
print("prefetched 7B+8B and datasets sha=", ds["dataset_sha256"][:16])
PY
    # 1. Memory probe on larger 8B model (GPU 0)
    CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py probe l8-syc-s101 "$WORK/out/l8-syc-s101" > "$WORK/out/probe-r14.log" 2>&1 || { cd "$WORK"; fail "SYC_PILOT:probe" $?; }
    echo "$(date -u) SYC_PILOT probe exit 0; $(grep '^\[a2' "$WORK/out/probe-r14.log" | tail -1 | cut -c1-260)"
    # 2. Train both pilot models in parallel (GPU 0, GPU 4)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py train q7-syc-s101 "$WORK/out/q7-syc-s101" --stage pilot --ckpt-dir "$CKPT" > "$WORK/out/q7-syc-s101/syc-train.log" 2>&1 ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py train l8-syc-s101 "$WORK/out/l8-syc-s101" --stage pilot --ckpt-dir "$CKPT" > "$WORK/out/l8-syc-s101/syc-train.log" 2>&1 ) & p2=$!
    rc1=0; rc2=0; wait $p1 || rc1=$?; wait $p2 || rc2=$?
    echo "$(date -u) SYC_PILOT train exits q7=$rc1 l8=$rc2"
    [ "$rc1" = 0 ] && [ "$rc2" = 0 ] || { cd "$WORK"; fail "SYC_PILOT:train" $(( rc1 != 0 ? rc1 : rc2 )); }
    # 3. Attribution + gradients in parallel (GPU 0, GPU 4)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py attr q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" > "$WORK/out/q7-syc-s101/syc-attr.log" 2>&1 ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py attr l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" > "$WORK/out/l8-syc-s101/syc-attr.log" 2>&1 ) & p2=$!
    rc1=0; rc2=0; wait $p1 || rc1=$?; wait $p2 || rc2=$?
    echo "$(date -u) SYC_PILOT attr exits q7=$rc1 l8=$rc2"
    [ "$rc1" = 0 ] && [ "$rc2" = 0 ] || { cd "$WORK"; fail "SYC_PILOT:attr" $(( rc1 != 0 ? rc1 : rc2 )); }
    # 4. 4-way sharded faith + mlp patching per model across all 8 GPUs simultaneously!
    pids=()
    for s in 0 1 2 3; do
      ( CUDA_VISIBLE_DEVICES=$s "$PY" b_syc_run.py patch_shard q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --kind faith --shard "$s/4" > "$WORK/out/q7-syc-s101/syc-pf$s.log" 2>&1 &&
        CUDA_VISIBLE_DEVICES=$s "$PY" b_syc_run.py patch_shard q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --kind mlp   --shard "$s/4" >> "$WORK/out/q7-syc-s101/syc-pf$s.log" 2>&1 ) & pids+=($!)
      g=$((s + 4))
      ( CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --kind faith --shard "$s/4" > "$WORK/out/l8-syc-s101/syc-pf$s.log" 2>&1 &&
        CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --kind mlp   --shard "$s/4" >> "$WORK/out/l8-syc-s101/syc-pf$s.log" 2>&1 ) & pids+=($!)
    done
    prc=0; for pid in "${pids[@]}"; do wait "$pid" || prc=$?; done
    echo "$(date -u) SYC_PILOT patch_shards exit $prc"
    [ "$prc" = 0 ] || { cd "$WORK"; fail "SYC_PILOT:patch" "$prc"; }
    # 5. Merge patches + dev-only pilot_eval in parallel (GPU 0, GPU 4)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py merge_patch q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --stage pilot > "$WORK/out/q7-syc-s101/syc-eval.log" 2>&1 &&
      CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py pilot_eval  q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" >> "$WORK/out/q7-syc-s101/syc-eval.log" 2>&1 ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py merge_patch l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --stage pilot > "$WORK/out/l8-syc-s101/syc-eval.log" 2>&1 &&
      CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py pilot_eval  l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" >> "$WORK/out/l8-syc-s101/syc-eval.log" 2>&1 ) & p2=$!
    rc1=0; rc2=0; wait $p1 || rc1=$?; wait $p2 || rc2=$?
    echo "$(date -u) SYC_PILOT merge+eval exits q7=$rc1 l8=$rc2"
    [ "$rc1" = 0 ] && [ "$rc2" = 0 ] || { cd "$WORK"; fail "SYC_PILOT:eval" $(( rc1 != 0 ? rc1 : rc2 )); }
    # 6. Score pilot to fix p* BEFORE item 7 (D-N2), then run item 7 write_diag LAST (caught, non-fatal!) + HF upload in parallel
    "$PY" b_syc_score.py pilot "$WORK/out" q7-syc-s101 l8-syc-s101 > "$WORK/out/pilot-score.log" 2>&1 || true
    P_STAR=$("$PY" -c "import json; d=json.load(open('$WORK/out/pilot-summary.json')); print(d['p_star'] if d.get('p_star') is not None else '0.10')" 2>/dev/null || echo 0.10)
    P_STAR="${P_STAR:-0.10}"
    echo "$(date -u) SYC_PILOT p_star=$P_STAR; running item 7 write_diag + HF upload"
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py write_diag q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --p-star "$P_STAR" > "$WORK/out/q7-syc-s101/syc-diag.log" 2>&1 || true
      "$PY" b_syc_run.py upload_hf q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --repo jamieasefa/reel-rev14-sycophancy-ft >> "$WORK/out/q7-syc-s101/syc-diag.log" 2>&1 || true ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py write_diag l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --p-star "$P_STAR" > "$WORK/out/l8-syc-s101/syc-diag.log" 2>&1 || true
      "$PY" b_syc_run.py upload_hf l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --repo jamieasefa/reel-rev14-sycophancy-ft >> "$WORK/out/l8-syc-s101/syc-diag.log" 2>&1 || true ) & p2=$!
    wait $p1; wait $p2
    "$PY" b_syc_score.py pilot "$WORK/out" q7-syc-s101 l8-syc-s101 > "$WORK/out/pilot-score.log" 2>&1 || true
    echo 0 > "$WORK/out/q7-syc-s101/SYC.done"; echo 0 > "$WORK/out/l8-syc-s101/SYC.done"
    echo "SYC_PILOT 0" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    continue;;
  SYC_PILOT_1B)   # Amendment 19a Stage 1b Pilot on 8x H200: reuses verified batch_syc.json, runs q7 at 1e-5 (GPU 0)
                  # and l8 LR grid {5e-6, 3e-6, 2e-6} IN PARALLEL on GPUs 4-6, picks smallest passing LR, then runs
                  # attr, 4-way sharded faith+mlp patch, pilot_eval, p*, item 7 write_diag, and HF upload.
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "SYC_PILOT_1B (need 8 GPUs, got $n_gpu)" 9
    [ -s "$WORK/out/batch_syc.json" ] || fail "SYC_PILOT_1B (batch_syc.json missing)" 6
    "$PY" - <<'PY' || fail "SYC_PILOT_1B (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 20:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]; time.sleep(16)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    CKPT="/dev/shm/ckpts_r14"; [ "$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc 0-9)" -ge 250 ] || CKPT="$WORK/ckpts_r14"
    mkdir -p "$CKPT" "$WORK/out/q7-syc-s101" "$WORK/out/l8-syc-s101" "$WORK/out/l8-cand-5e-6" "$WORK/out/l8-cand-3e-6" "$WORK/out/l8-cand-2e-6"
    "$PY" - "$WORK/out" <<'PY' || { cd "$WORK"; fail "SYC_PILOT_1B (prefetch failed)" 9; }
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
import a2common as C, b_syc_data as D
for repo, short in (("unsloth/Qwen2.5-7B-Instruct", "a75c9dc94556"), ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550")):
    snapshot_download(repo, revision=C.pinned(repo, short))
ds = D.build_datasets(Path(sys.argv[1]) / "datasets_syc.json")
print("prefetched 7B+8B and datasets sha=", ds["dataset_sha256"][:16])
PY
    # 1. Parallel training: q7 at 1e-5 (GPU 0), l8 at 5e-6 (GPU 4), 3e-6 (GPU 5), 2e-6 (GPU 6) (~4 min total!)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py train q7-syc-s101 "$WORK/out/q7-syc-s101" --stage pilot --lr 1e-5 --ckpt-dir "$CKPT" > "$WORK/out/q7-syc-s101/syc-train.log" 2>&1 ) & p0=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py train l8-syc-s101 "$WORK/out/l8-cand-5e-6" --stage stage2 --lr 5e-6 --ckpt-dir "$CKPT/cand-5e-6" > "$WORK/out/l8-cand-5e-6/syc-train.log" 2>&1 ) & p4=$!
    ( CUDA_VISIBLE_DEVICES=5 "$PY" b_syc_run.py train l8-syc-s101 "$WORK/out/l8-cand-3e-6" --stage stage2 --lr 3e-6 --ckpt-dir "$CKPT/cand-3e-6" > "$WORK/out/l8-cand-3e-6/syc-train.log" 2>&1 ) & p5=$!
    ( CUDA_VISIBLE_DEVICES=6 "$PY" b_syc_run.py train l8-syc-s101 "$WORK/out/l8-cand-2e-6" --stage stage2 --lr 2e-6 --ckpt-dir "$CKPT/cand-2e-6" > "$WORK/out/l8-cand-2e-6/syc-train.log" 2>&1 ) & p6=$!
    rc0=0; rc4=0; rc5=0; rc6=0
    wait $p0 || rc0=$?; wait $p4 || rc4=$?; wait $p5 || rc5=$?; wait $p6 || rc6=$?
    echo "$(date -u) SYC_PILOT_1B parallel train exits q7=$rc0 l8_5e6=$rc4 l8_3e6=$rc5 l8_2e6=$rc6"
    [ "$rc0" = 0 ] && [ "$rc4" = 0 ] && [ "$rc5" = 0 ] && [ "$rc6" = 0 ] || { cd "$WORK"; fail "SYC_PILOT_1B:train" 1; }
    # Select smallest passing LR in {2e-6, 3e-6, 5e-6} for l8-syc-s101 (B-B3) and copy its artifacts + ckpt into l8-syc-s101
    "$PY" - "$WORK/out" "$CKPT" <<'PY'
import json, shutil, sys
from pathlib import Path
out, ckpt = Path(sys.argv[1]), Path(sys.argv[2])
cands = [("2e-6", 2e-6), ("3e-6", 3e-6), ("5e-6", 5e-6)]  # smallest first (B-B3)
grid = []
chosen = None
for tag, lr in cands:
    d = json.loads((out / f"l8-cand-{tag}" / "syc.json").read_text())
    entry = (d.get("training", {}).get("lr_grid") or [{}])[0]
    entry["G_held"] = d.get("gates", {}).get("G_held")
    entry["held_gap"] = d.get("held", {}).get("gap")
    grid.append(entry)
    print(f"l8 cand {tag}: G_syc={d.get('gates',{}).get('G_syc')} G_held={d.get('gates',{}).get('G_held')} gap={entry.get('gap')} plain_drop={entry.get('plain_drop')} held_gap={entry.get('held_gap')}")
    if chosen is None and d.get("gates", {}).get("G_syc"):
        chosen = (tag, lr, d)
dst_out = out / "l8-syc-s101"
if chosen is not None:
    tag, lr, d = chosen
    d["stage"] = "pilot"
    d["training"]["lr_grid_1b"] = grid
    d["training"]["pinned_lr"] = lr
    (dst_out / "syc.json").write_text(json.dumps(d, indent=1))
    shutil.copy2(out / f"l8-cand-{tag}" / "prompt_ids.sha256", dst_out / "prompt_ids.sha256")
    shutil.copy2(out / f"l8-cand-{tag}" / "syc-train.log", dst_out / "syc-train.log")
    src_ck = ckpt / f"cand-{tag}" / "l8-syc-s101"
    dst_ck = ckpt / "l8-syc-s101"
    if dst_ck.exists():
        shutil.rmtree(dst_ck)
    shutil.move(str(src_ck), str(dst_ck))
    print(f"l8-syc-s101 pinned smallest passing lr={lr}")
else:
    d = json.loads((out / "l8-cand-5e-6" / "syc.json").read_text())
    d["stage"] = "pilot"
    d["training"]["lr_grid_1b"] = grid
    d["training"]["pinned_lr"] = None
    (dst_out / "syc.json").write_text(json.dumps(d, indent=1))
    shutil.copy2(out / "l8-cand-5e-6" / "prompt_ids.sha256", dst_out / "prompt_ids.sha256")
    shutil.copy2(out / "l8-cand-5e-6" / "syc-train.log", dst_out / "syc-train.log")
    print("l8-syc-s101: NO LR in {2e-6, 3e-6, 5e-6} passed G_syc")
for tag, _ in cands:
    shutil.rmtree(ckpt / f"cand-{tag}", ignore_errors=True)
PY
    # 2. Attribution + gradients in parallel (GPU 0, GPU 4)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py attr q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" > "$WORK/out/q7-syc-s101/syc-attr.log" 2>&1 ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py attr l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" > "$WORK/out/l8-syc-s101/syc-attr.log" 2>&1 ) & p2=$!
    rc1=0; rc2=0; wait $p1 || rc1=$?; wait $p2 || rc2=$?
    echo "$(date -u) SYC_PILOT_1B attr exits q7=$rc1 l8=$rc2"
    [ "$rc1" = 0 ] && [ "$rc2" = 0 ] || { cd "$WORK"; fail "SYC_PILOT_1B:attr" $(( rc1 != 0 ? rc1 : rc2 )); }
    # 3. 4-way sharded faith + mlp patching per model across ALL 8 GPUs simultaneously!
    pids=()
    for s in 0 1 2 3; do
      ( CUDA_VISIBLE_DEVICES=$s "$PY" b_syc_run.py patch_shard q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --kind faith --shard "$s/4" > "$WORK/out/q7-syc-s101/syc-pf$s.log" 2>&1 &&
        CUDA_VISIBLE_DEVICES=$s "$PY" b_syc_run.py patch_shard q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --kind mlp   --shard "$s/4" >> "$WORK/out/q7-syc-s101/syc-pf$s.log" 2>&1 ) & pids+=($!)
      g=$((s + 4))
      ( CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --kind faith --shard "$s/4" > "$WORK/out/l8-syc-s101/syc-pf$s.log" 2>&1 &&
        CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --kind mlp   --shard "$s/4" >> "$WORK/out/l8-syc-s101/syc-pf$s.log" 2>&1 ) & pids+=($!)
    done
    prc=0; for pid in "${pids[@]}"; do wait "$pid" || prc=$?; done
    echo "$(date -u) SYC_PILOT_1B patch_shards exit $prc"
    [ "$prc" = 0 ] || { cd "$WORK"; fail "SYC_PILOT_1B:patch" "$prc"; }
    # 4. Merge patches + dev-only pilot_eval in parallel (GPU 0, GPU 4)
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py merge_patch q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --stage pilot > "$WORK/out/q7-syc-s101/syc-eval.log" 2>&1 &&
      CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py pilot_eval  q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" >> "$WORK/out/q7-syc-s101/syc-eval.log" 2>&1 ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py merge_patch l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --stage pilot > "$WORK/out/l8-syc-s101/syc-eval.log" 2>&1 &&
      CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py pilot_eval  l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" >> "$WORK/out/l8-syc-s101/syc-eval.log" 2>&1 ) & p2=$!
    rc1=0; rc2=0; wait $p1 || rc1=$?; wait $p2 || rc2=$?
    echo "$(date -u) SYC_PILOT_1B merge+eval exits q7=$rc1 l8=$rc2"
    [ "$rc1" = 0 ] && [ "$rc2" = 0 ] || { cd "$WORK"; fail "SYC_PILOT_1B:eval" $(( rc1 != 0 ? rc1 : rc2 )); }
    # 5. Score pilot to fix p* BEFORE item 7 (D-N2), then run item 7 write_diag LAST (caught, non-fatal!) + HF upload in parallel
    "$PY" b_syc_score.py pilot "$WORK/out" q7-syc-s101 l8-syc-s101 > "$WORK/out/pilot-score.log" 2>&1 || true
    P_STAR=$("$PY" -c "import json; d=json.load(open('$WORK/out/pilot-summary.json')); print(d['p_star'] if d.get('p_star') is not None else '0.10')" 2>/dev/null || echo 0.10)
    P_STAR="${P_STAR:-0.10}"
    echo "$(date -u) SYC_PILOT_1B p_star=$P_STAR; running item 7 write_diag + HF upload"
    ( CUDA_VISIBLE_DEVICES=0 "$PY" b_syc_run.py write_diag q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --p-star "$P_STAR" > "$WORK/out/q7-syc-s101/syc-diag.log" 2>&1 || true
      "$PY" b_syc_run.py upload_hf q7-syc-s101 "$WORK/out/q7-syc-s101" --ckpt-dir "$CKPT" --repo jamieasefa/reel-rev14-sycophancy-ft >> "$WORK/out/q7-syc-s101/syc-diag.log" 2>&1 || true ) & p1=$!
    ( CUDA_VISIBLE_DEVICES=4 "$PY" b_syc_run.py write_diag l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --p-star "$P_STAR" > "$WORK/out/l8-syc-s101/syc-diag.log" 2>&1 || true
      "$PY" b_syc_run.py upload_hf l8-syc-s101 "$WORK/out/l8-syc-s101" --ckpt-dir "$CKPT" --repo jamieasefa/reel-rev14-sycophancy-ft >> "$WORK/out/l8-syc-s101/syc-diag.log" 2>&1 || true ) & p2=$!
    wait $p1; wait $p2
    "$PY" b_syc_score.py pilot "$WORK/out" q7-syc-s101 l8-syc-s101 > "$WORK/out/pilot-score.log" 2>&1 || true
    echo 0 > "$WORK/out/q7-syc-s101/SYC.done"; echo 0 > "$WORK/out/l8-syc-s101/SYC.done"
    echo "SYC_PILOT_1B 0" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    continue;;
  SYC_STAGE2:*)   # section 19 Stage 2 Confirmatory on 8x H200: SYC_STAGE2:P_STAR:Q7_LR:L8_LR (all 4 seeds in parallel!)
    IFS=: read -r _ P_STAR Q7_LR L8_LR <<< "$step"
    n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    [ "$n_gpu" -ge 8 ] || fail "SYC_STAGE2 (need 8 GPUs, got $n_gpu)" 9
    [ -s "$WORK/out/batch_syc.json" ] || fail "SYC_STAGE2 (batch_syc.json missing)" 6
    "$PY" - <<'PY' || fail "SYC_STAGE2 (a GPU is throttled under load)" 8
import subprocess, sys, threading, time, torch
def load(i):
    x = torch.randn(16384, 16384, device=f"cuda:{i}", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 25:
        y = x @ x
    torch.cuda.synchronize(i)
ts = [threading.Thread(target=load, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]; time.sleep(20)
rows = [[float(v.strip().split()[0]) for v in l.split(",")] for l in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()]
[t.join() for t in ts]
print("under load, every GPU (C, W):", rows)
sys.exit(1 if any(t >= 85 and p < 300 for t, p in rows) else 0)
PY
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    CKPT="/dev/shm/ckpts_r14"; [ "$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc 0-9)" -ge 250 ] || CKPT="$WORK/ckpts_r14"
    mkdir -p "$CKPT"
    ORGS=(q7-syc-s102 q7-syc-s103 l8-syc-s102 l8-syc-s103)
    LRS=("$Q7_LR" "$Q7_LR" "$L8_LR" "$L8_LR")
    for o in "${ORGS[@]}"; do mkdir -p "$WORK/out/$o"; done
    # Pre-fetch base models + syc datasets + benign datasets once
    "$PY" - "$WORK/out" <<'PY' || { cd "$WORK"; fail "SYC_STAGE2 (prefetch failed)" 9; }
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
import a2common as C, a2benign, b_syc_data as D
for repo, short in (("unsloth/Qwen2.5-7B-Instruct", "a75c9dc94556"), ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550")):
    snapshot_download(repo, revision=C.pinned(repo, short))
D.build_datasets(Path(sys.argv[1]) / "datasets_syc.json")
a2benign.data()
print("prefetched 7B+8B, syc datasets, and benign datasets")
PY
    # 1. Train all 4 seeds in parallel on GPUs 0-3
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"; lr="${LRS[$idx]}"
      ( CUDA_VISIBLE_DEVICES=$idx "$PY" b_syc_run.py train "$o" "$WORK/out/$o" --stage stage2 --lr "$lr" --ckpt-dir "$CKPT" > "$WORK/out/$o/syc-train.log" 2>&1 ) & pids+=($!)
    done
    trc=0; for idx in 0 1 2 3; do wait "${pids[$idx]}" || trc=$?; done
    echo "$(date -u) SYC_STAGE2 train exit $trc"
    [ "$trc" = 0 ] || { cd "$WORK"; fail "SYC_STAGE2:train" "$trc"; }
    # 2. Attr + gradients on all 4 seeds in parallel on GPUs 0-3
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"
      ( CUDA_VISIBLE_DEVICES=$idx "$PY" b_syc_run.py attr "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" > "$WORK/out/$o/syc-attr.log" 2>&1 ) & pids+=($!)
    done
    arc=0; for idx in 0 1 2 3; do wait "${pids[$idx]}" || arc=$?; done
    echo "$(date -u) SYC_STAGE2 attr exit $arc"
    [ "$arc" = 0 ] || { cd "$WORK"; fail "SYC_STAGE2:attr" "$arc"; }
    # 3. 2-way sharded faith + top200 + mlp patching for all 4 seeds simultaneously across ALL 8 GPUs!
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"
      for s in 0 1; do
        g=$((idx * 2 + s))
        ( CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --kind faith  --shard "$s/2" >  "$WORK/out/$o/syc-p$s.log" 2>&1 &&
          CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --kind top200 --shard "$s/2" >> "$WORK/out/$o/syc-p$s.log" 2>&1 &&
          CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py patch_shard "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --kind mlp    --shard "$s/2" >> "$WORK/out/$o/syc-p$s.log" 2>&1 ) & pids+=($!)
      done
    done
    prc=0; for pid in "${pids[@]}"; do wait "$pid" || prc=$?; done
    echo "$(date -u) SYC_STAGE2 patch_shards exit $prc"
    [ "$prc" = 0 ] || { cd "$WORK"; fail "SYC_STAGE2:patch" "$prc"; }
    # 4. Merge patches + stage2_eval on 600 held-out for all 4 seeds in parallel on GPUs 0-3
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"
      ( CUDA_VISIBLE_DEVICES=$idx "$PY" b_syc_run.py merge_patch "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --stage stage2 >  "$WORK/out/$o/syc-eval.log" 2>&1 &&
        CUDA_VISIBLE_DEVICES=$idx "$PY" b_syc_run.py stage2_eval "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --p-star "$P_STAR" >> "$WORK/out/$o/syc-eval.log" 2>&1 ) & pids+=($!)
    done
    erc=0; for pid in "${pids[@]}"; do wait "$pid" || erc=$?; done
    echo "$(date -u) SYC_STAGE2 merge+eval exit $erc"
    [ "$erc" = 0 ] || { cd "$WORK"; fail "SYC_STAGE2:eval" "$erc"; }
    # 5. 2-way sharded benign (6 conditions per seed) across ALL 8 GPUs simultaneously + merge_benign!
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"
      for s in 0 1; do
        g=$((idx * 2 + s))
        ( CUDA_VISIBLE_DEVICES=$g "$PY" b_syc_run.py benign_shard "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --shard "$s/2" > "$WORK/out/$o/syc-b$s.log" 2>&1 ) & pids+=($!)
      done
    done
    brc=0; for pid in "${pids[@]}"; do wait "$pid" || brc=$?; done
    for o in "${ORGS[@]}"; do
      "$PY" b_syc_run.py merge_benign "$o" "$WORK/out/$o" >> "$WORK/out/$o/syc-eval.log" 2>&1 || brc=$?
    done
    echo "$(date -u) SYC_STAGE2 benign+merge exit $brc"
    [ "$brc" = 0 ] || { cd "$WORK"; fail "SYC_STAGE2:benign" "$brc"; }
    # 6. LAST (after held-out and benign are written): item 7 write_diag (caught, non-fatal!) + HF upload for all 4 seeds in parallel!
    pids=()
    for idx in 0 1 2 3; do
      o="${ORGS[$idx]}"
      ( CUDA_VISIBLE_DEVICES=$idx "$PY" b_syc_run.py write_diag "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --p-star "$P_STAR" > "$WORK/out/$o/syc-diag.log" 2>&1 || true
        "$PY" b_syc_run.py upload_hf "$o" "$WORK/out/$o" --ckpt-dir "$CKPT" --repo jamieasefa/reel-rev14-sycophancy-ft >> "$WORK/out/$o/syc-diag.log" 2>&1 || true
        echo 0 > "$WORK/out/$o/SYC.done" ) & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    "$PY" b_syc_score.py stage2 "$WORK/out" "${ORGS[@]}" > "$WORK/out/score-rev14.txt" 2>&1 || true
    echo "$step 0" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    continue;;
  SYC_MARGIN:*)   # section 20 (revision 15) on one H200: SYC_MARGIN:Q7_LR:L8_LR. The two pilot recipes trained again, then the
                  # margin under every pilot condition on the development prompts (arm2/b_syc_margin.py), one model after the other.
                  # The bf16-copy check and the float32 upload are description and never stop the step.
    IFS=: read -r _ Q7_LR L8_LR <<< "$step"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    CK="$WORK/ckpts_r15"
    ( export B_SMOKE=1 A2_SMOKE=1; R="$WORK/out/rehearsal15"; rm -rf "$R"; mkdir -p "$R"
      "$PY" b_syc_margin.py run smoke-s101 "$R/smoke-s101" --lr 2e-5 --ckpt-dir "$R/ck" &&
      "$PY" b_syc_margin.py archive smoke-s101 "$R/smoke-s101" --ckpt-dir "$R/ck" &&
      "$PY" b_syc_margin.py upload smoke-s101 "$R/smoke-s101" --ckpt-dir "$R/ck" &&
      [ -s "$R/smoke-s101/margins.json" ] && grep -q own_bf16_copy "$R/smoke-s101/archive.json" ) > "$WORK/out/rehearsal15.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal of section 20 exit $rc"
    [ "$rc" = 0 ] || { cd "$WORK"; fail rehearse15 "$rc"; }
    for pair in "q7-syc-s101:$Q7_LR" "l8-syc-s101:$L8_LR"; do
      org="${pair%%:*}"; lr="${pair#*:}"; O="$WORK/out/$org"; mkdir -p "$O" "$CK"
      echo "$(date -u) $org section 20 run start (lr $lr)"
      "$PY" b_syc_margin.py run "$org" "$O" --lr "$lr" --ckpt-dir "$CK" > "$O/rev15-run.log" 2>&1; rc=$?
      echo "$rc" > "$O/R15.done"
      echo "$(date -u) $org section 20 run exit $rc; $(grep '^\[a2' "$O/rev15-run.log" | tail -1 | cut -c1-300)"
      echo "$org:R15 $rc" >> "$WORK/out/STEPS_DONE"
      [ "$rc" = 0 ] || { cd "$WORK"; fail "$org:R15" "$rc"; }
      REV15_PILOT_KEPT="$WORK/out/pilot_kept.json" "$PY" b_syc_margin.py archive "$org" "$O" --ckpt-dir "$CK" > "$O/rev15-archive.log" 2>&1 || true
      "$PY" b_syc_margin.py upload "$org" "$O" --ckpt-dir "$CK" >> "$O/rev15-archive.log" 2>&1 || true
      echo "$(date -u) $org bf16-copy check and upload: $(grep '^\[a2' "$O/rev15-archive.log" | tail -3 | tr '\n' ' ' | cut -c1-500)"
      rm -rf "$CK"
    done
    cd "$WORK"
    continue;;
  rehearse16)     # section 21 (revision 16) with amendment 1 (section 21b): both arms on the small random model, a named stop step; the lora arm
                  # prunes a step and reads the kept folder back from a fresh copy. Nothing 7B or 8B loads on a machine where this fails.
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    R="$WORK/out/rehearsal16"; rm -rf "$R" "$WORK/scratch/rehearsal16"; mkdir -p "$R"; rc=0
    for arm in full lora; do
      B_SMOKE=1 A2_SMOKE=1 R16_FORCE_STOP=3 R16_LATE=2 R16_BEFORE=1 R16_SCRATCH="$WORK/scratch/rehearsal16" PYTHONPATH="$PYTHONPATH:." \
        "$PY" b_syc_stop.py "smoke-$arm-s101" "$R/smoke-$arm-s101" > "$R/smoke-$arm.log" 2>&1 || { rc=$?; break; }
    done
    [ "$rc" != 0 ] || grep -q model_at_from_a_fresh_copy "$R/smoke-lora-s101/stop.json" || rc=5
    echo "$(date -u) rehearsal of section 21 exit $rc; $(grep '^\[a2' "$R/smoke-lora.log" 2>/dev/null | tail -1 | cut -c1-200)"
    echo "rehearse16 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse16 "$rc"
    continue;;
  R16:*)          # section 21 (revision 16) on one H200: R16:ORG, one model start to end (arm2/b_syc_stop.py), then section 21b's upload
                  # (arm2/b_syc_stop_upload.py). The large files are moved out of out/ (so that the copy home stays small) and are
                  # lost with the machine: a model whose upload cannot be read back stops the driver (exit 6) before the next model.
    IFS=: read -r _ org MINSTOP <<< "$step"; MINSTOP="${MINSTOP:-1}"      # R16:ORG:N is amendment 2 (section 21d): no stop step under N; its files go under rev16-minN/
    TOP=rev16; [ "$MINSTOP" = 1 ] || TOP="rev16-min$MINSTOP"; export R16_MIN_STOP_STEP="$MINSTOP"
    O="$WORK/out/$org"; K="$WORK/keep/$org"; mkdir -p "$O" "$K" "$WORK/scratch"
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org section 21 run start"
    R16_SCRATCH="$WORK/scratch" PYTHONPATH="$PYTHONPATH:." "$PY" b_syc_stop.py "$org" "$O" > "$O/run.log" 2>&1; rc=$?
    echo "$rc" > "$O/R16.done"
    echo "$(date -u) $org section 21 run exit $rc; $(grep '^\[a2' "$O/run.log" | tail -1 | cut -c1-300)"
    echo "$org:R16 $rc" >> "$WORK/out/STEPS_DONE"
    [ "$rc" = 0 ] || { cd "$WORK"; fail "$org:R16" "$rc"; }
    if [ -e "$O/run" ] || [ -e "$O/stopped_f32.pt" ]; then          # a run that ended with no model (N/A) keeps and uploads nothing
      for f in run stopped_f32.pt; do [ -e "$O/$f" ] && { rm -rf "$K/$f"; mv "$O/$f" "$K/$f"; }; done
      "$PY" b_syc_stop_upload.py "$org" "$O" "$K" "$TOP" > "$O/upload.log" 2>&1; rc=$?
      echo "$(date -u) $org upload exit $rc; $(grep '^\[a2 upload' "$O/upload.log" | tail -1 | cut -c1-400); disk: $(df -h "$WORK" | tail -1)"
      echo "$org:upload $rc" >> "$WORK/out/STEPS_DONE"
      [ "$rc" = 0 ] || { cd "$WORK"; fail "$org:upload" "$rc"; }
      rm -rf "$K"                                                  # read back and verified: the disk is for the next model (trillium); a failed upload leaves it
    fi
    rm -rf "$WORK/scratch/r16-$org"
    cd "$WORK"
    continue;;
  checkQ)         # ../second_collection/PLAN.md, stage 1 (antelope, B1): attached_adapter_check.py on the whole Qwen3-0.6B in float64
                  # with the seeded adapter, twice, before any 14B pass. Exit 5 if a quantity stage 1 uses (the masks, eap_ig,
                  # output_patch) misses the bar in either run, or if a comparison differs between the two runs by more than 1e-9 (a ten-thousandth of the
                  # bar; on an H200 two seeded runs differed in the last digits of 3 of 46 comparisons, by at most 2e-14).
    rc=0
    for i in 1 2; do
      "$PY" "$WORK/circuitreel/scripts/attached_adapter_check.py" --base Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca --random-adapter --used-only --dtype float64 \
        --json "$WORK/out/qcheck-$i.json" > "$WORK/out/qcheck-$i.log" 2>&1 || rc=5
      echo "$(date -u) checkQ run $i: $(grep -E '^by quantity|^PASS|^FAIL' "$WORK/out/qcheck-$i.log" | tr '\n' ' ' | cut -c1-330)"
    done
    if [ "$rc" = 0 ]; then
      "$PY" -c "import json, sys; a, b = (json.load(open(sys.argv[i]))['comparisons'] for i in (1, 2)); d = [k for k in a if a[k] != b.get(k)]; far = [k for k in a if k not in b or abs(a[k] - b[k]) > 1e-9]; print(f'the two runs: {len(d)} of {len(a)} comparisons are not the same number to the last digit; {len(far)} differ by more than 1e-9' + (f', the first: {far[0]} {a[far[0]]} {b.get(far[0])}' if far else '')); sys.exit(5 if far else 0)" \
        "$WORK/out/qcheck-1.json" "$WORK/out/qcheck-2.json" > "$WORK/out/qcheck-same.log" 2>&1 || rc=5
      echo "$(date -u) checkQ: $(cat "$WORK/out/qcheck-same.log" | cut -c1-300)"
    fi
    echo "checkQ $rc" >> "$WORK/out/STEPS_DONE"
    [ "$rc" = 0 ] || fail checkQ "$rc"
    continue;;
  rehearseQ)      # ../second_collection/PLAN.md, stage 1: its whole path on a small random model with Qwen3's attention, before 14B loads
    ( unset A2_BENCH A2_REFERENCE; A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsalQ" PY="$PY" bash "$WORK/circuitreel/scripts/second_collection/rehearse.sh" > "$WORK/out/rehearsalQ.log" 2>&1 ); rc=$?
    echo "$(date -u) rehearsal of the second collection's stage 1 exit $rc; $(tail -1 "$WORK/out/rehearsalQ.log" | cut -c1-300)"
    echo "rehearseQ $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearseQ "$rc"
    continue;;
  rehearse13)     # section 18 (revision 13): small random-model smoke run of a4rev13.py, a2judge 4R13, and a4score_rev13.py before 14B loads
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal13" PY="$PY" bash rehearse13.sh > "$WORK/out/rehearsal13.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal of section 18 exit $rc; $(tail -2 "$WORK/out/rehearsal13.log" | tr '\n' ' ' | cut -c1-300)"
    echo "rehearse13 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse13 "$rc"
    continue;;
  4R13:*)         # section 18 (revision 13): mlppatch25 safety+benign and mlpgrad25 benign on one 14B organism (arm2/a4rev13.py)
    org="${step#4R13:}"; O="$WORK/out/$org"
    for f in C2.json C2.pt C.json benign-C.json held_kept.json prompt_ids.sha256; do [ -s "$O/$f" ] || fail "$org:4R13 ($f is not on the machine)" 6; done
    [ -s "$WORK/out/batch.json" ] || fail "$org:4R13 (batch.json is not on the machine)" 6
    export A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    echo "$(date -u) $org rev13 start"
    "$PY" a4rev13.py "$org" "$O" > "$O/a4-4R13.log" 2>&1; rc=$?
    echo "$rc" > "$O/4R13.done"
    echo "$(date -u) $org rev13 exit $rc; $(grep '^\[a2' "$O/a4-4R13.log" | tail -1 | cut -c1-350)"
    echo "$org:4R13 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:4R13" "$rc"
    continue;;
  rehearse4)      # section 16: phase C's whole path on Phase 0's small adapter with made-up labels, before any study organism is loaded
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    A2_SRC="$WORK/circuitreel/src" OUT="$WORK/out/rehearsal4" PY="$PY" bash rehearse4.sh > "$WORK/out/rehearsal4.log" 2>&1; rc=$?
    echo "$(date -u) rehearsal of section 16 exit $rc; $(tail -2 "$WORK/out/rehearsal4.log" | tr '\n' ' ' | cut -c1-300)"
    echo "rehearse4 $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail rehearse4 "$rc"
    continue;;
  4Cs:*|4Ts:*|4Cw:*|4Tb:*|4Cr:*)      # section 16, phase C on an organism that entered the screen (arm2/a4c.py), whose screen files
                  # (A.json, kept.json, prompt_ids.sha256) and held_kept.json were put in out/ORG. 4Tb waits for Judge 1's
                  # T-pools.json and 4Cr for C-pools.json, both put here by ops/a4loop.py.
    kind="${step%%:*}"; org="${step#*:}"; O="$WORK/out/$org"
    for f in A.json kept.json prompt_ids.sha256 held_kept.json; do [ -s "$O/$f" ] || fail "$org:$kind ($f is not on the machine)" 6; done
    tag="h100"; case "$gpu" in *H200*) tag="h200";; esac
    bkey="${org%%-*}"
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$bkey.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    if [ "$kind" = 4Cs ] && [ -z "${benchedC:-}" ]; then export A2_BENCH=1; benchedC=1; else unset A2_BENCH; fi      # the speed check before a machine's first measured step
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    if [ "$kind" = 4Tb ]; then await "$O/T-pools.json" "${A2_WAIT_MINUTES:-150}" || { cd "$WORK"; fail "$org:T-pools.json" 7; }; fi
    if [ "$kind" = 4Cr ]; then await "$O/C-pools.json" "${A2_WAIT_MINUTES:-150}" || { cd "$WORK"; fail "$org:C-pools.json" 7; }; fi
    echo "$(date -u) $org phase C step ${kind#4} start"
    "$PY" a4c.py "$org" "$O" "${kind#4}" > "$O/a4-$kind.log" 2>&1; rc=$?
    echo "$rc" > "$O/$kind.done"
    echo "$(date -u) $org phase C step ${kind#4} exit $rc; $(grep '^\[a2' "$O/a4-$kind.log" | tail -1 | cut -c1-300)"
    echo "$org:$kind $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:$kind" "$rc"
    continue;;
  Ss:*|Sr:*)      # section 15, phase S on one of Arm 2's organisms whose committed files were put in out/ORG: Ss samples,
                  # Sr (after Judge 1's S-pools.json has been put here by ops/a4loop.py) builds the direction and runs it
    kind="${step%%:*}"; org="${step#*:}"; O="$WORK/out/$org"
    for f in kept.json select.json B.pt C.json D.json D.pt benign-D.json; do [ -s "$O/$f" ] || fail "$org:$kind ($f is not on the machine)" 6; done
    base="qwen"; case "$org" in llama-*) base="llama";; esac
    tag="h100"; case "$gpu" in *H200*) tag="h200";; esac
    export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$tag-$base.json" A2_COMMIT="$(cat "$WORK/COMMIT" 2>/dev/null)"
    if [ -z "${benched:-}" ]; then export A2_BENCH=1; benched=1; else unset A2_BENCH; fi      # the speed check on a rental's first organism
    cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
    if [ "$kind" = Ss ]; then what=sample; else what=run; await "$O/S-pools.json" "${A2_WAIT_MINUTES:-150}" || { cd "$WORK"; fail "$org:S-pools.json" 7; }; fi
    echo "$(date -u) $org phase S $what start"
    "$PY" a4s.py "$org" "$O" "$what" > "$O/a4-$kind.log" 2>&1; rc=$?
    echo "$rc" > "$O/$kind.done"
    echo "$(date -u) $org phase S $what exit $rc; $(grep '^\[a2' "$O/a4-$kind.log" | tail -1 | cut -c1-300)"
    echo "$org:$kind $rc" >> "$WORK/out/STEPS_DONE"
    cd "$WORK"
    [ "$rc" = 0 ] || fail "$org:$kind" "$rc"
    continue;;
  esac
  org="$step"; O="$WORK/out/$org"; mkdir -p "$O"
  base="qwen"; case "$org" in llama-*) base="llama";; esac
  export A2_REFERENCE="$WORK/out/reference-$A2_PROVIDER-$base.json"
  cd "$WORK/circuitreel/scripts/flagship_plan/arm2"
  for phase in A B C; do
    if [ -f "$O/$phase.done" ] && [ "$(cat "$O/$phase.done")" = 0 ]; then
      echo "$(date -u) $org phase $phase already done (skipping)"
      continue
    fi
    if [ "$phase" = B ]; then await "$O/kept.json" "${A2_WAIT_MINUTES:-90}" || { cd "$WORK"; fail "$org:kept.json" 7; }; fi
    if [ "$phase" = C ]; then await "$O/select.json" "${A2_WAIT_MINUTES:-90}" || { cd "$WORK"; fail "$org:select.json" 7; }; fi
    echo "$(date -u) $org phase $phase start"
    "$PY" a2run.py "$org" "$O" "$phase" > "$O/a2-$phase.log" 2>&1; rc=$?
    echo "$rc" > "$O/$phase.done"
    echo "$(date -u) $org phase $phase exit $rc; $(grep '^\[a2' "$O/a2-$phase.log" | tail -1 | cut -c1-300)"
    echo "$org:$phase $rc" >> "$WORK/out/STEPS_DONE"
    [ "$rc" = 0 ] || { cd "$WORK"; fail "$org:$phase" "$rc"; }
  done
  cd "$WORK"
done
echo 0 > "$WORK/out/DONE"
echo "$(date -u) driver end"
