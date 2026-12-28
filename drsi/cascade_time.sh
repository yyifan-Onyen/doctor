#!/usr/bin/env bash
# Fresh engine, original timing protocols first, then the partial decision list.
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/cascade-latency-$1-$(date -u +%s).pid"
echo "$(date -u) $*"
exec "$PY" -u -m revisit.cascade_run time --sizes "$1"
