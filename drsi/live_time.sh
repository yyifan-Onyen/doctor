#!/usr/bin/env bash
# Two latency studies on one fresh vLLM engine, using only development turns.
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/primal-timing-$1-$(date -u +%s).pid"
echo "$(date -u) $*"
exec "$PY" -u -m revisit.live_time run "$1"
