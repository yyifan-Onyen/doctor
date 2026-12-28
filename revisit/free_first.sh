#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 4
echo $$ > "$OUT/free-first-4.pid"
prior=$(cat "$OUT/independent-4.pid")
while [[ -e /proc/$prior ]];do sleep 1;done
export VLLM_USE_V2_MODEL_RUNNER=0
date -u
"$PY" -m drsi.last_pilot 4
date -u
