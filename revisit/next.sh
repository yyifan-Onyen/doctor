#!/usr/bin/env bash
# Complete two separate model readings of the authoring pools. One job per GPU.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/next-$b.pid"
prior=$(cat "$OUT/more-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
if [[ $b == 4 ]]; then
  test -s "$OUT/audit/q32-clauses.jsonl"
  "$PY" -u -m revisit.corroborate oss q32-clauses:1 q32-events:1
  "$PY" -u -m revisit.corroborate 32 sites:0 sites2:0
else
  test -s "$OUT/audit/judge32-q14-events.jsonl"
  "$PY" -u -m revisit.corroborate oss q14-clauses:1 q14-events:1 expand
  "$PY" -u -m revisit.corroborate 14 sites:1 oss-clauses:1 sites2:1
  if [[ -s "$OUT/audit/q32-clauses.jsonl" ]]; then
    "$PY" -u -m revisit.corroborate 14 q32-clauses:0 q32-events:0
  fi
fi
date -u
