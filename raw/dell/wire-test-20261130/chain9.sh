#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
export HF_HUB_OFFLINE=1 SR_HI=19999 SR_FAST=1 SR_GATE=gate5.json
unset PYTORCH_CUDA_ALLOC_CONF
while kill -0 $(cat pid8) 2>/dev/null; do sleep 20; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 14000 ]; do sleep 20; done
$PY splice_recount.py run Qwen/Qwen2.5-7B gate-qwen.json 22 > gate-qwen.log 2>&1; echo "qwen exit $?" >> chain9.log
$PY splice_recount.py run tiiuae/Falcon3-7B-Base gate-falcon.json 22 > gate-falcon.log 2>&1; echo "falcon exit $?" >> chain9.log
