#!/usr/bin/env bash
# Single machine, isolated local inference. No training.
set -euo pipefail
umask 077
reader=$1 board=$2 part=$3
case "$reader" in 4|8|oss120) ;; *) exit 2;; esac
case "$board" in 4|5|6|7) ;; *) exit 2;; esac
case "$part" in dev|test|audit) ;; *) exit 2;; esac
source revisit/device.sh 4
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
if [[ "$part" == audit ]]; then export CUDA_VISIBLE_DEVICES="";fi
[[ $(findmnt -n -o TARGET -T "$R") == /raid && -w "$R" && $(realpath "$R") == "$R" ]]
echo "$(date -u) $reader $part on $board pid $$"
exec "$PY" -u -m drsi.possible_eval "$part" "$reader" "$board"
