#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
export HF_HUB_OFFLINE=1 SR_HI=19999
unset PYTORCH_CUDA_ALLOC_CONF
while kill -0 $(cat pid10) 2>/dev/null; do sleep 20; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 14000 ]; do sleep 20; done
$PY digit_read.py Qwen/Qwen2.5-7B read2-qwen.json > read2-qwen.log 2>&1; echo "qwen exit $?" >> chain11.log
$PY digit_read.py tiiuae/Falcon3-7B-Base read2-falcon.json > read2-falcon.log 2>&1; echo "falcon exit $?" >> chain11.log
