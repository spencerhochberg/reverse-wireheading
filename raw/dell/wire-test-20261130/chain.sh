#!/bin/bash
set -uo pipefail
cd ~/agent-work/wire-test-20261130
PY=~/venvs/img2img-proto/bin/python
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF
WT_LAYERS=22 WT_SPLICE=1 $PY wire_test.py out-splice > splice.log 2>&1; echo "splice exit $?" >> chain.log
WT_MODEL=tiiuae/Falcon3-7B-Base WT_LAYERS=14,18,22 $PY wire_test.py out-falcon > falcon.log 2>&1; echo "falcon exit $?" >> chain.log
WT_LAYERS=6,10,14,18 WT_POS=-2 $PY wire_test.py out-digit > digit.log 2>&1; echo "digit exit $?" >> chain.log
echo ALLDONE >> chain.log
