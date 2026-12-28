#!/usr/bin/env bash
set -euo pipefail
umask 077
b=$1 board=$2 part=$3
case "$b-$board" in [48]-[4567]) ;; *) exit 2 ;; esac
case "$part" in dev|test) ;; *) exit 2 ;; esac
source revisit/device.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
export TOKENIZERS_PARALLELISM=false DRSI_RUN="lookahead-$b-$part" DRSI_DIR="$R/runs/sharc-branches/lookahead/logs/$b/$part"
[[ $(findmnt -n -o TARGET -T "$R") == /raid && $(realpath "$R") == "$R" ]]
mkdir -p "$DRSI_DIR"
printf '%s %s\n' "$$" "$board" > "$DRSI_DIR/launch-$(date -u +%s)-$$.pid"
echo "$(date -u) size $b $part board $board pid $$"
exec "$PY" -u -m drsi.ahead_eval "$part" "$b" "$board"
