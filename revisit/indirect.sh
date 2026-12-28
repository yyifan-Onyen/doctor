#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/indirect-$b.pid"
prior=$(cat "$OUT/balance-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
a="$OUT/audit"
if [[ $b == 8 ]]; then
  # Readings of Qwen-32 outputs must use the smaller Qwen and gpt-oss.
  "$PY" -u -m revisit.implicit 14 write original:q32-clauses:0 original:q32-events:0
  "$PY" -u -m revisit.implicit oss write 14:1
  "$PY" -u -m revisit.implicit 32 14:0 oss:0
  "$PY" -u -m revisit.implicit 14 oss:1
else
  test -s "$a/rev14-clauses.jsonl"
  test -s "$a/aux14-clauses.jsonl"
  "$PY" -u -m revisit.implicit oss original:rev14-clauses:1 original:aux14-clauses:1
  "$PY" -u -m revisit.implicit 14 original:revoss-clauses:1 original:forward-clauses:1
fi
date -u
