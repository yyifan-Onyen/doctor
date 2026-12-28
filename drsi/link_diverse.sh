#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
[[ "$(findmnt -n -o TARGET -T "$R")" == /raid && -w "$R" ]]
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "$(date -u) $* $free MiB"
case "$2" in
  collect)
    [[ "$free" -ge 40000 ]]
    "$PY" -u -m revisit.link_diverse write
    "$PY" -u -m revisit.link_diverse corpus ;;
  run)
    [[ "$free" -ge 25000 && ( "$3" == 4 || "$3" == 8 ) ]]
    "$PY" -u -m revisit.link_diverse run "$1" "$3" ;;
  judge)
    [[ "$free" -ge 56200 ]]
    "$PY" -u -m revisit.link_diverse judge "$1" ;;
  *) exit 2 ;;
esac
echo "$(date -u) finished $*"
