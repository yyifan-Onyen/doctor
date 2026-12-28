#!/usr/bin/env bash
# Post hoc, re-evaluate the original wording and two alternatives in one job.
set -euo pipefail
b=$1 board=$2
case "$b-$board" in [48]-[45]) ;; *) exit 2 ;; esac
source revisit/device.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[[ $(findmnt -n -o TARGET -T "$R") == /raid ]]
echo "$(date -u) $b $board $$"
exec "$PY" -u -m revisit.key_forward "$b" "$board"
