#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/oral-eval-$1.pid"
exec "$PY" -u -m drsi.oral_eval "$1"
