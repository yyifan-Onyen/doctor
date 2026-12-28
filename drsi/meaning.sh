#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
shift
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/meaning-$b-$1.pid"
echo "$(date -u) $b $*"
exec "$PY" -u -m drsi.meaning "$@"
