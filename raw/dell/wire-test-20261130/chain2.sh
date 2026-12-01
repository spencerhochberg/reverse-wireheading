#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF
# wait for room on the shared GPU (another session's job is running)
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 12000 ]; do sleep 20; done
WT_LAYERS=14 WT_POS=-2 WT_SPLICE=1 WT_SPLICE_LAYER=14 WT_SPLICE_POS=-2 $PY wire_test.py out-digit-splice > digit-splice.log 2>&1; echo "digit-splice exit $?" >> chain2.log
