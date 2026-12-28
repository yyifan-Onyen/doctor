#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 4
echo $$ > "$OUT/independent-4.pid"
prior=$(cat "$OUT/extra-4.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
"$PY" -u -m revisit.source_check
date -u
