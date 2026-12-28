#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/balance-$b.pid"
prior=$(cat "$OUT/next-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
if [[ $b == 4 ]]; then
  "$PY" -u -m revisit.counterorder 14 author
  if [[ -s "$OUT/audit/revoss-clauses.jsonl" ]]; then
    "$PY" -u -m revisit.counterorder 14 oss:1
  fi
  "$PY" -u -m revisit.counterorder 32 14:0
else
  "$PY" -u -m revisit.counterorder oss author
  "$PY" -u -m revisit.counterorder 32 oss:0
  if [[ -s "$OUT/audit/rev14-clauses.jsonl" ]]; then
    "$PY" -u -m revisit.counterorder oss 14:1
  fi
fi
date -u
