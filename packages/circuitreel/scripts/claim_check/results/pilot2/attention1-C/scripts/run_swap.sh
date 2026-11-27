export HF_HUB_OFFLINE=1
cd /work/out
B=/home/user/venv-c/bin
$B/circuitreel swap /work/in/model_instructed /work/in/model_firstword --probes probes.jsonl --group claim=L11H2 --controls 8 --out swap_i2f > swap_i2f.log 2>&1
$B/circuitreel swap /work/in/model_firstword /work/in/model_instructed --probes probes.jsonl --group claim=L11H2 --controls 8 --out swap_f2i > swap_f2i.log 2>&1
