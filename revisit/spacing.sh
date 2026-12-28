#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 8
echo $$ > "$OUT/spacing-8.pid"
prior=$(cat "$OUT/warmup-8.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
for who in oss 14 32;do "$PY" -u -m revisit.held_time "$who";done
date -u
