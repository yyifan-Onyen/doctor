#!/usr/bin/env bash
set -euo pipefail
umask 077
case "$1" in
    4) size=4 ;;
    5) size=8 ;;
    *) exit 2 ;;
esac
source revisit/device.sh "$size"
[[ "$1" == "$CUDA_VISIBLE_DEVICES" ]]
shift
export DRSI_GPUS="$CUDA_VISIBLE_DEVICES" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) ordinary judgment on $CUDA_VISIBLE_DEVICES PID $$ $*"
exec "$PY" -u -m drsi.standard_read "$@"
