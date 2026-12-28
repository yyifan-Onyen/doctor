#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
if [[ "$1" == 4 && "$2" == prepare && -e "$OUT/independent-4.pid" ]];then
    prior=$(cat "$OUT/independent-4.pid")
    while [[ -e /proc/$prior ]];do sleep 2;done
fi
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27"
export VLLM_USE_V2_MODEL_RUNNER=0
if [[ "$1" == 4 && "$2" == prepare && -e "$OUT/free-first-4.pid" ]];then
    prior=$(cat "$OUT/free-first-4.pid")
    while [[ -e /proc/$prior ]];do sleep 1;done
fi
mkdir -p "$DRSI_DIR"
exec "$PY" -u -m drsi.scope "$@"
