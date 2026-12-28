#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/context-$b.pid"
prior=$(cat "$OUT/support-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
if [[ $b == 4 ]]; then
  "$PY" -u -m revisit.circumstance 14 14
  "$PY" -u -m revisit.circumstance oss 14
  "$PY" -u -m revisit.circumstance 32 14
else
  "$PY" -u -m revisit.circumstance oss oss
  "$PY" -u -m revisit.circumstance 14 oss
  "$PY" -u -m revisit.circumstance 32 oss
fi
date -u
