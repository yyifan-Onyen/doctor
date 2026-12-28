#!/usr/bin/env bash
# Run the independently declared selection using immutable first-turn models.
set -euo pipefail
umask 077
[[ $# == 1 ]]
source revisit/device.sh "$1"
export DRSI_GPUS="$CUDA_VISIBLE_DEVICES" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V2_MODEL_RUNNER=0
[[ $(findmnt -n -o TARGET -T "$R") == /raid ]]
echo "$(date -u) ordinary memory $1 on $CUDA_VISIBLE_DEVICES PID $$"
exec "$PY" -u -m drsi.ordinary_memory "$1"
