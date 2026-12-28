#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/more-$b.pid"
if [[ $b == 4 ]]; then
  until [[ -f "$OUT/audit/places.jsonl" ]]; do sleep 3; done
  while [[ -e /proc/$(cat "$OUT/more-language.pid") ]]; do sleep 1; done
  exec "$PY" -m revisit.audit_more 32 oss-clauses q32-events q32-clauses > "$OUT/judge32.log" 2>&1
else
  until [[ -f "$OUT/audit/q14-events.jsonl" ]]; do sleep 3; done
  while [[ -e /proc/$(cat "$OUT/voices.pid") ]]; do sleep 1; done
  exec "$PY" -m revisit.audit_more 32 q14-clauses q14-events places > "$OUT/judge32-b.log" 2>&1
fi
