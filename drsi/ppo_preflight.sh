#!/usr/bin/env bash
# Short reference and interrupted continuation on one approved device.
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27"
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo $$ > "$OUT/ppo-check-$1-$2.pid"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=27
for step in full resume compare;do
   "$PY" -u -m drsi.ppo_replay "$1" "$step" --tag "$2" --micro "$3" --forward "$4"
done
