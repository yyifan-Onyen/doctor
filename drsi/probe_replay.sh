#!/usr/bin/env bash
# This is a different namespace from the original fixed-size test.
set -euo pipefail
umask 077
b=$1
case "$b" in 4|8) ;; *) exit 2;; esac
source revisit/device.sh "$b"
export VLLM_USE_V2_MODEL_RUNNER=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
case "$b-$CUDA_VISIBLE_DEVICES" in 4-4|8-5) ;; *) exit 2;; esac
echo "$(date -u) PID $$ size $b board $CUDA_VISIBLE_DEVICES"
"$PY" -m revisit.probe_plan verify
"$PY" -m revisit.probe_replay "$b" --check
exec "$PY" -u -m revisit.probe_replay "$b"
