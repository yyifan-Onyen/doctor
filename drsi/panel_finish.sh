#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
case "$1-$2" in
  4-oss120|8-mistral) ;;
  *) exit 2 ;;
esac
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27" VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1
echo $$ > "$OUT/panel-finish-$2.pid"
echo "$(date -u) $*"
exec "$PY" -u -m drsi.panel_finish "$2" dev test
