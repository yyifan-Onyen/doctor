#!/usr/bin/env bash
# Supplementary paired interpretation experiment, without reserving any accelerator.
set -euo pipefail
b=$1
source revisit/device.sh "$b"
shift
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[[ -f "$R/runs/scope27/table-checks/scope.json" ]]
echo $$ > "$OUT/rival-cpu-$b-$(date -u +%s).pid"
for p in "$@";do
    case "$p" in dev|links|test) ;; *) exit 2;; esac
    echo "$(date -u) CPU $b $p"
    nice -n 8 "$PY" -u -m revisit.rival_tables "$p" "$b"
done
echo "$(date -u) finished"
