#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 4
echo $$ > "$OUT/assembly.pid"
for job in extra-4 spacing-8;do
  prior=$(cat "$OUT/$job.pid")
  while [[ -e /proc/$prior ]]; do sleep 2; done
done
export CUDA_VISIBLE_DEVICES=""
date -u
"$PY" -u -m revisit.corpus
"$PY" -u -m revisit.screen
date -u
