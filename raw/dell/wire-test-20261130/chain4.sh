#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 12000 ]; do sleep 20; done
$PY splice_recount.py run Qwen/Qwen2.5-7B recount-qwen.json 22 > recount-qwen.log 2>&1; echo "qwen exit $?" >> chain4.log
$PY splice_recount.py run tiiuae/Falcon3-7B-Base recount-falcon.json 22 > recount-falcon.log 2>&1; echo "falcon exit $?" >> chain4.log
