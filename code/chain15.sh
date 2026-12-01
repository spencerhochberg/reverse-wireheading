#!/bin/bash
# Swap check with different pair draws: each net once with a shared new seed (7) and once with its own seed (101, 202).
# Same guards as chain12: wait for room, cap, spill watchdog, retries.
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
export HF_HUB_OFFLINE=1 SR_HI=19999 SR_FAST=1 SR_CAP=0.61 SR_GATE=gate5.json
unset PYTORCH_CUDA_ALLOC_CONF
spill() { $PS -NoProfile -Command '[math]::Round(((Get-Counter "\GPU Adapter Memory(*)\Shared Usage").CounterSamples | Measure-Object CookedValue -Sum).Sum/1MB)' 2>/dev/null | tr -d '\r' | head -1; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
job() {   # job NAME LOG ROOM_MIB -- command...
  local name=$1 log=$2 room=$3; shift 4
  for try in 1 2 3 4 5 6; do
    until [ "$(used)" -lt "$room" ]; do sleep 30; done
    local s0; s0=$(spill); echo "$(date +%H:%M) $name try $try start: card used by others $(used) MiB, shared $s0 MiB, cap $SR_CAP" >> chain15.log
    "$@" > "$log" 2>&1 & local p=$!; echo $p > pid15job
    local hit=0
    while kill -0 $p 2>/dev/null; do
      sleep 30; local s; s=$(spill)
      if [ -n "$s" ] && [ -n "$s0" ] && [ "$s" -gt $((s0 + 1500)) ]; then
        echo "$(date +%H:%M) $name try $try: shared rose to $s MiB (start $s0), card $(used) MiB; stopping to retry" >> chain15.log
        kill $p; hit=1; break
      fi
    done
    wait $p; local rc=$?
    if [ $hit -eq 0 ]; then echo "$(date +%H:%M) $name exit $rc, shared $(spill) MiB" >> chain15.log; return $rc; fi
    sleep 120
  done
  echo "$(date +%H:%M) $name gave up after 6 tries" >> chain15.log; return 9
}
SR_CHECK_SEED=7 job swap7-qwen swap7-qwen.log 11000 -- $PY splice_recount.py run Qwen/Qwen2.5-7B swap7-qwen.json 22
SR_CHECK_SEED=7 job swap7-falcon swap7-falcon.log 11000 -- $PY splice_recount.py run tiiuae/Falcon3-7B-Base swap7-falcon.json 22
SR_CHECK_SEED=101 job swap101-qwen swap101-qwen.log 11000 -- $PY splice_recount.py run Qwen/Qwen2.5-7B swap101-qwen.json 22
SR_CHECK_SEED=202 job swap202-falcon swap202-falcon.log 11000 -- $PY splice_recount.py run tiiuae/Falcon3-7B-Base swap202-falcon.json 22
echo "all done" >> chain15.log
