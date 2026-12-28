#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
shift
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo "$(date -u) $b $*"
echo $$ > "$OUT/oral-$b-$1.pid"
exec "$PY" -u -m drsi.oral "$@"
