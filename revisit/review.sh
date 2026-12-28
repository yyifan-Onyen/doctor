#!/usr/bin/env bash
source revisit/device.sh 4
echo $$ > "$OUT/review.pid"
until [[ -f "$OUT/audit/voices-4.jsonl" ]]; do sleep 2; done
while [[ -e /proc/$(cat "$OUT/author2.pid") ]]; do sleep 1; done
exec "$PY" -m revisit.review
