#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/support-$b.pid"
prior=$(cat "$OUT/indirect-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
if [[ $b == 4 ]]; then
  "$PY" -u -m revisit.supply 32 write
  "$PY" -u -m revisit.supply oss 32:1
  "$PY" -u -m revisit.supply 14 32:0
else
  "$PY" -u -m revisit.supply oss write
  "$PY" -u -m revisit.supply 32 oss:0
  "$PY" -u -m revisit.supply 14 oss:1
fi
date -u
