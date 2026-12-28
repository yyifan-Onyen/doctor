#!/usr/bin/env bash
# Source from the doctor repository. Limit every runtime to one assigned board.
export DRSI_RUN=rev27 DRSI_MODEL=4b DRSI_GPUS=4,5
source drsi/env.sh
export R="$DRSI_ROOT" OUT="$DRSI_DIR" PY="$DRSI_PY"
export PATH="$DRSI_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin" PYTHONPATH="$PWD" CUDA_HOME="$DRSI_ENV" LD_PRELOAD="$DRSI_ENV/lib/libstdc++.so.6"
[[ -w "$R" && $(realpath "$R") == "$R" ]]
for f in "$PY" "$LD_PRELOAD" "$CUDA_HOME"; do
  path=$(readlink -f "$f")
  [[ "$path/" == "$DRSI_ENV/"* ]]
  echo "$path"
done
case "$1" in
  4) export CUDA_VISIBLE_DEVICES=4 ;;
  8) export CUDA_VISIBLE_DEVICES=5 DRSI_QWEN="$R/models/Qwen3-8B-b968826d" ;;
  *) exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=4
