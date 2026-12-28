#!/usr/bin/env bash
# Standalone formal trial. Both task-specific restart receipts are mandatory.
set -euo pipefail
source revisit/device.sh "$1"
export DRSI_RUN=scope27 DRSI_DIR="$R/runs/scope27"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=27 PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
[[ -e "$DRSI_DIR/ppo-check/one-action-4.json" && -e "$DRSI_DIR/ppo-check/one-action-8.json" ]]
trial=$2
case "$trial" in 27|37|47) ;; *) exit 2;; esac
if [[ "$1" = 4 ]];then micro=8;else micro=4;fi
exec "$PY" -u -m drsi.ppo_state "$1" formal "$trial" --tag idx3 --micro "$micro" --forward 64
