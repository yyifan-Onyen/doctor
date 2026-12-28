#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 4
echo $$ > "$OUT/extra-4.pid"
prior=$(cat "$OUT/warmup-4.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
for who in 32 14 oss;do "$PY" -u -m revisit.additions "$who";done
date -u
