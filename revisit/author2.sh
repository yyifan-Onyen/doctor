#!/usr/bin/env bash
source revisit/device.sh 4
echo $$ > "$OUT/author2.pid"
for file in fit/iso-quote-choice-47 fit/link-entail-1-2 fit/obj-complement-r-choice-0 fit/neutral-0; do
    until [[ -f "$OUT/views-4/$file.jsonl" ]]; do sleep 2; done
done
"$PY" -m revisit.finish 4
while [[ -e /proc/$(cat "$OUT/start4.pid") ]]; do sleep 1; done
exec "$PY" -m revisit.author2
