#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
[[ "$(findmnt -n -o TARGET -T "$R")" == /raid && -w "$R" ]]
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "$(date -u) $* $free MiB free"
case "$2" in
  collect)
    [[ "$free" -ge 40500 ]]
    "$PY" -u -m revisit.link_author collect
    "$PY" -u -m revisit.link_author corpus ;;
  run)
    [[ "$free" -ge 25000 && ( "$3" == 4 || "$3" == 8 ) ]]
    "$PY" -u -m revisit.link_transfer run "$1" "$3" ;;
  judge)
    [[ "$free" -ge 56200 ]]
    "$PY" -u -m revisit.link_transfer judge "$1" ;;
  *) exit 2 ;;
esac
echo "$(date -u) finished $*"
