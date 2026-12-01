#!/bin/bash
# Readout refit first (short), then the compiled-gate run. Each job: wait for room on the card, cap its memory,
# and a watchdog stops and retries it if Windows shared GPU memory (the spill) grows past its level at the job's start.
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
export HF_HUB_OFFLINE=1 SR_HI=19999 SR_FAST=1 SR_CAP=0.61
unset PYTORCH_CUDA_ALLOC_CONF
spill() { $PS -NoProfile -Command '[math]::Round(((Get-Counter "\GPU Adapter Memory(*)\Shared Usage").CounterSamples | Measure-Object CookedValue -Sum).Sum/1MB)' 2>/dev/null | tr -d '\r' | head -1; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
job() {   # job NAME LOG -- command...
  local name=$1 log=$2; shift 3
  for try in 1 2 3 4 5 6; do
    until [ "$(used)" -lt 11000 ]; do sleep 30; done
    local s0; s0=$(spill); echo "$(date +%H:%M) $name try $try start: card used by others $(used) MiB, shared $s0 MiB" >> chain12.log
    "$@" > "$log" 2>&1 & local p=$!; echo $p > pid12job
    local hit=0
    while kill -0 $p 2>/dev/null; do
      sleep 30; local s; s=$(spill)
      if [ -n "$s" ] && [ -n "$s0" ] && [ "$s" -gt $((s0 + 1500)) ]; then
        echo "$(date +%H:%M) $name try $try: shared rose to $s MiB (start $s0), card $(used) MiB; stopping to retry" >> chain12.log
        kill $p; hit=1; break
      fi
    done
    wait $p; local rc=$?
    if [ $hit -eq 0 ]; then echo "$(date +%H:%M) $name exit $rc, shared $(spill) MiB" >> chain12.log; return $rc; fi
    sleep 120
  done
  echo "$(date +%H:%M) $name gave up after 6 tries" >> chain12.log; return 9
}
job read2-qwen read2-qwen.log -- $PY digit_read.py Qwen/Qwen2.5-7B read2-qwen.json
job read2-falcon read2-falcon.log -- $PY digit_read.py tiiuae/Falcon3-7B-Base read2-falcon.json
SR_GATE=gate5.json job gate-qwen gate-qwen.log -- $PY splice_recount.py run Qwen/Qwen2.5-7B gate-qwen.json 22
SR_GATE=gate5.json job gate-falcon gate-falcon.log -- $PY splice_recount.py run tiiuae/Falcon3-7B-Base gate-falcon.json 22
echo "all done" >> chain12.log
