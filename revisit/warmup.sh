#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
b=$1
echo $$ > "$OUT/warmup-$b.pid"
prior=$(cat "$OUT/numeric-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 2; done
date -u
bash drsi/scope.sh "$b" pilot
date -u
