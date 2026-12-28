#!/usr/bin/env bash
set -euo pipefail
umask 077
size=$1 board=$2 split=$3
shift 3
source revisit/device.sh "$size"
case "$board" in [4567]) ;; *) exit 2 ;; esac
case "$split" in dev|test|check) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
export DRSI_RUN="sharc-eval-$size-$split" DRSI_DIR="$R/runs/sharc-branches/records/$size/$split"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$DRSI_DIR"
if [[ "$split" == check ]];then
  export CUDA_VISIBLE_DEVICES=""
else
  printf '%s %s %s\n' "$$" "$board" "$*" > "$DRSI_DIR/launch-$(date -u +%s)-$$.pid"
fi
exec "$PY" -u -m drsi.sharc_eval "$split" "$size" "$board" "$@"
