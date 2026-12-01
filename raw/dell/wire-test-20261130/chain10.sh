#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
export HF_HUB_OFFLINE=1 SR_HI=19999 SR_FAST=1 SR_GATE=gate5.json
unset PYTORCH_CUDA_ALLOC_CONF
spill() { $PS -NoProfile -Command '((Get-Counter "\GPU Adapter Memory(*)\Shared Usage").CounterSamples | Measure-Object CookedValue -Sum).Sum/1MB' 2>/dev/null | tr -d '\r' | head -1; }
while kill -0 $(cat pid8) 2>/dev/null; do sleep 20; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 14000 ]; do sleep 20; done
for m in "Qwen/Qwen2.5-7B gate-qwen" "tiiuae/Falcon3-7B-Base gate-falcon"; do
  set -- $m; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  export SR_CAP=$(awk -v u=$used 'BEGIN{printf "%.3f", (32760-u-1200)/32760}')
  echo "$2 start: card used by others $used MiB, cap $SR_CAP, windows shared MiB $(spill)" >> chain10.log
  $PY splice_recount.py run $1 $2.json 22 > $2.log 2>&1; echo "$2 exit $?, windows shared MiB $(spill)" >> chain10.log
done
