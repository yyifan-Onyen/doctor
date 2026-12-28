#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/coverage-eval-$1-$2.pid"
echo "$(date -u) $*"
exec "$PY" -u -m drsi.coverage_eval "$@"
