#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "4" ]]
source revisit/device.sh "$1"
shift
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/channel-judgment-$$.pid"
echo "$(date -u) $*"
exec "$PY" -u -m drsi.judge_mode "$@"
