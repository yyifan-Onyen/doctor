#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/critique-long-$1.pid"
echo "$(date -u) extended critique $1"
exec "$PY" -u -m revisit.long_optimizer run "$1"
