#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/numeric-$b.pid"
prior=$(cat "$OUT/context-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
if [[ $b == 4 ]]; then
  "$PY" -u -m revisit.numwords 14 14
  "$PY" -u -m revisit.numwords oss 14
  "$PY" -u -m revisit.numwords 32 14
else
  "$PY" -u -m revisit.numwords oss oss
  "$PY" -u -m revisit.numwords 14 oss
  "$PY" -u -m revisit.numwords 32 oss
fi
date -u
